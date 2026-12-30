use super::SelfFeedingTopology;
use crate::coefficients::to_milli;
use quip_solver_core::IsingGraph;

/// One coefficient in kernel units: `milli / scale_milli`, exactly.
fn scaled<T: TryFrom<i64>>(v: f64, scale_milli: i64) -> Result<T, String> {
    let milli = to_milli(v).ok_or_else(|| format!("coefficient {v} is not a whole milli value"))?;
    if milli % scale_milli != 0 {
        return Err(format!(
            "coefficient {v} is not a multiple of {scale_milli} milli"
        ));
    }
    T::try_from(milli / scale_milli).map_err(|_| {
        format!("coefficient {v} at {scale_milli} milli per unit does not fit the kernel type")
    })
}

/// Write one job's `h`/`J`, in kernel units, into the topology's CSR layout.
///
/// `scale_milli` comes from [`crate::coefficients::plan`]. `T` is `i8` for the
/// int8 kernels and `i32` for the wide SA kernel. A value that is off the
/// scale or does not fit `T` is an error, never a rounded or saturated value:
/// the plan already admitted this job, so an error here is a bug between the
/// two, and the caller refuses the job.
///
/// Correct placement of `J` requires that the caller's graph matches the
/// establishing graph's node count and edge order (checked by the session layer).
///
/// `j_csr` has length `topology.nnz`, and `h` has length `graph.h.len()`.
/// Positions that no edge touches stay `0`. Out-of-range edge indices are
/// skipped, and a missing `j[k]` counts as `0`. A self-loop writes only the
/// forward CSR half.
///
/// # Errors
///
/// A message if `scale_milli` is zero or out of range.
/// A message naming the first coefficient that is not exact in `T` at
/// `scale_milli`.
///
/// # Examples
///
/// ```
/// use quip_solver_cuda::{IsingGraph, topology::{SelfFeedingTopology, fill_coefficients}};
///
/// let graph = IsingGraph::new(vec![1.0, -1.0], vec![5.0], vec![(0, 1)]);
/// let topology = SelfFeedingTopology::build(&graph);
/// let (j_csr, h) = fill_coefficients::<i8>(&topology, &graph, 1000)?;
/// assert_eq!(h, vec![1, -1]);
/// assert_eq!(j_csr, vec![5, 5]); // both directed halves
/// # Ok::<(), String>(())
/// ```
pub fn fill_coefficients<T>(
    topology: &SelfFeedingTopology,
    graph: &IsingGraph,
    scale_milli: u64,
) -> Result<(Vec<T>, Vec<T>), String>
where
    T: Copy + Default + TryFrom<i64>,
{
    if scale_milli == 0 {
        return Err("scale must be positive".to_string());
    }
    let scale = i64::try_from(scale_milli)
        .map_err(|_| format!("scale {scale_milli} milli is out of range"))?;
    if scale == 1000 && crate::coefficients::is_unit_mining(graph) {
        // Select the converter once, after validating every literal coefficient.
        return fill_converted(topology, graph, |v| {
            let units = if v == 0.0 {
                0
            } else if v.is_sign_negative() {
                -1
            } else {
                1
            };
            T::try_from(units).map_err(|_| {
                format!("coefficient {v} at 1000 milli per unit does not fit the kernel type")
            })
        });
    }
    fill_converted(topology, graph, |v| scaled(v, scale))
}

pub(crate) fn fill_real_coefficients(
    topology: &SelfFeedingTopology,
    graph: &IsingGraph,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    fill_converted(topology, graph, real_coefficient)
}

#[allow(clippy::cast_possible_truncation)] // Real entry points explicitly select f32 storage.
pub(crate) fn real_coefficient(value: f64) -> Result<f32, String> {
    let narrowed = value as f32;
    if !narrowed.is_finite() || (value != 0.0 && narrowed.abs() < f32::MIN_POSITIVE) {
        return Err(format!(
            "real coefficient {value} is outside the finite f32 range"
        ));
    }
    Ok(narrowed)
}

fn check_destination(
    topology: &SelfFeedingTopology,
    k: usize,
    u: usize,
    v: usize,
    pos_ij: u32,
    pos_ji: u32,
) -> Result<(), String> {
    let mismatch = || format!("topology mismatch for edge {k} ({u}, {v})");
    let pos_ij_idx = pos_ij as usize;
    let pos_ji_idx = pos_ji as usize;
    if pos_ij_idx >= topology.nnz || (u != v && pos_ji_idx >= topology.nnz) {
        return Err(mismatch());
    }
    if topology.row_ptr.is_empty() {
        let expected_ij = u
            .checked_mul(topology.n)
            .and_then(|base| base.checked_add(v));
        let expected_ji = v
            .checked_mul(topology.n)
            .and_then(|base| base.checked_add(u));
        if expected_ij != Some(pos_ij_idx) || (u != v && expected_ji != Some(pos_ji_idx)) {
            return Err(mismatch());
        }
    } else {
        let in_row = |row: usize, target: usize, pos: usize| -> bool {
            let Some(start) = topology
                .row_ptr
                .get(row)
                .and_then(|&x| usize::try_from(x).ok())
            else {
                return false;
            };
            let Some(end) = topology
                .row_ptr
                .get(row + 1)
                .and_then(|&x| usize::try_from(x).ok())
            else {
                return false;
            };
            pos >= start
                && pos < end
                && topology
                    .col_ind
                    .get(pos)
                    .and_then(|&c| usize::try_from(c).ok())
                    == Some(target)
        };
        if !in_row(u, v, pos_ij_idx) || (u != v && !in_row(v, u, pos_ji_idx)) {
            return Err(mismatch());
        }
    }
    Ok(())
}

fn fill_converted<T: Copy + Default>(
    topology: &SelfFeedingTopology,
    graph: &IsingGraph,
    convert: impl Fn(f64) -> Result<T, String>,
) -> Result<(Vec<T>, Vec<T>), String> {
    let mut j_csr = vec![T::default(); topology.nnz];
    for (k, &(pos_ij, pos_ji)) in topology.edge_pos.iter().enumerate() {
        // quip-miner-cuda-2sg: fallible get. edge_pos is sized from the
        // establishing graph, and the caller's graph.edges may be shorter.
        let Some(&(u, v)) = graph.edges.get(k) else {
            continue;
        };
        if u >= topology.n || v >= topology.n {
            continue;
        }
        // Dense diagonals stay zero. Self-loops are constant terms included
        // by host scoring and must not contribute to spin-flip deltas.
        if u == v && topology.row_ptr.is_empty() {
            continue;
        }
        check_destination(topology, k, u, v, pos_ij, pos_ji)?;
        let val = convert(graph.j.get(k).copied().unwrap_or(0.0))?;
        j_csr[pos_ij as usize] = val;
        if u != v {
            j_csr[pos_ji as usize] = val;
        }
    }
    let h = graph
        .h
        .iter()
        .map(|&v| convert(v))
        .collect::<Result<Vec<T>, _>>()?;
    Ok((j_csr, h))
}
