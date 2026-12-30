use crate::cuda_device::CudaDevice;
use crate::topology::SelfFeedingTopology;
use crate::IsingGraph;
use cudarc::driver::sys::CUdevice_attribute;
use quip_solver_core::TopologyView;

/// Largest node degree the kernel handles (`SCR_MAX_DEG`).
pub const MAX_DEGREE: usize = 20;
/// One probe group is indivisible. This sweep cap bounds stop latency.
pub const MAX_PROBE_SWEEPS: usize = 2048;
pub(in crate::screen) const CUT_ENTRIES: usize = 64;
pub(in crate::screen) const STATIC_SHARED_BYTES: usize = 128;

/// A reason to use ordinary MSA instead of the sign-only screen.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum NotScreenable {
    /// The screen requires exactly one allowed field, zero.
    #[error("screen fields must be [0]")]
    Fields,
    /// The screen requires both unit couplings, in either order.
    #[error("screen couplings must be [-1000, 1000] or [1000, -1000]")]
    Couplings,
    /// Packed node indices reserve 0xffff as a sentinel.
    #[error("screen node count {0} must be below 65535")]
    NodeCount(usize),
    /// Packed edge indices reserve 0xffff as a sentinel.
    #[error("screen edge count {0} must be below 65535")]
    EdgeCount(usize),
    /// An endpoint is outside the topology or an edge is a self-loop.
    #[error("screen edge ({u}, {v}) is invalid")]
    Edge {
        /// First dense endpoint.
        u: usize,
        /// Second dense endpoint.
        v: usize,
    },
    /// The padded adjacency row cannot hold this node's incident edges.
    #[error("screen node {node} has more than 20 incident edges")]
    Degree {
        /// Dense node index.
        node: usize,
    },
    /// Dynamic and static shared memory together exceed the opt-in limit.
    #[error("screen needs {need} B shared memory per block; device allows {have} B")]
    SharedMemory {
        /// Total bytes required.
        need: usize,
        /// Device opt-in limit.
        have: usize,
    },
    /// Probe dimensions cannot be represented by the kernel.
    #[error("screen requires reads_log2 2..=5, sweeps in 1..={}, and 32..=1024 threads in multiples of 32", MAX_PROBE_SWEEPS)]
    Shape,
    /// The device could not report its opt-in shared-memory limit.
    #[error("screen device budget unavailable: {0}")]
    Device(String),
}

/// Probe budget and block shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScreenParams {
    /// Reads per nonce = `1 << reads_log2`, with exponent 2..=5.
    pub reads_log2: u32,
    /// Sweeps per probe, in `1..=MAX_PROBE_SWEEPS`.
    pub sweeps: usize,
    /// Threads per block, a multiple of 32 in 32..=1024.
    pub threads: u32,
}

impl Default for ScreenParams {
    fn default() -> Self {
        Self {
            reads_log2: 2,
            sweeps: 512,
            threads: 256,
        }
    }
}

#[derive(Debug)]
pub(in crate::screen) struct ScreenTopology {
    pub(in crate::screen) edges: std::sync::Arc<[(usize, usize)]>,
    /// `n * MAX_DEGREE` entries `neighbour << 16 | edge`, `u32::MAX` = none.
    pub(in crate::screen) adj: Vec<u32>,
    pub(in crate::screen) color_starts: Vec<i32>,
    pub(in crate::screen) color_counts: Vec<i32>,
    pub(in crate::screen) color_nodes: Vec<i32>,
    pub(in crate::screen) num_colors: i32,
    pub(in crate::screen) edge_u: Vec<i32>,
    pub(in crate::screen) edge_v: Vec<i32>,
    pub(in crate::screen) neg_bit: i32,
    pub(in crate::screen) unit_graph: IsingGraph,
}

/// Validated topology, probe parameters, and dynamic shared-memory requirement.
/// Produced only by [`ScreenDomain::check`].
#[derive(Debug)]
pub struct ScreenShape {
    pub(in crate::screen) topo: ScreenTopology,
    pub(in crate::screen) params: ScreenParams,
    pub(in crate::screen) shared: usize,
}

/// Admission to the screen's exact sign-only domain.
#[derive(Debug)]
pub struct ScreenDomain;

impl ScreenDomain {
    /// Check the topology, probe parameters, and this device's opt-in budget.
    /// `TopologyView` has dense positions. Its protocol constructor rejects
    /// duplicate node identifiers before constructing the view.
    ///
    /// # Errors
    /// Returns the fallback reason without turning it into a wire error.
    pub fn check(
        device: &CudaDevice,
        topology: &TopologyView,
        params: ScreenParams,
    ) -> Result<ScreenShape, NotScreenable> {
        Self::check_with_budget(topology, params, shared_budget(device)?)
    }

    fn check_with_budget(
        topology: &TopologyView,
        params: ScreenParams,
        budget: usize,
    ) -> Result<ScreenShape, NotScreenable> {
        check_probe_shape(params)?;
        check_fields(&topology.allowed_h_milli)?;
        let neg_bit = coupling_neg_bit(&topology.allowed_j_milli)?;
        let n = topology.num_nodes;
        let edges = &topology.edges;
        check_index_limits(n, edges.len())?;
        let shared = shared_bytes(n, edges.len());
        check_shared(shared, budget)?;
        let adj = pack_adjacency(n, edges)?;
        Ok(shape_from_packed(n, edges, adj, neg_bit, params, shared))
    }
}

fn check_probe_shape(params: ScreenParams) -> Result<(), NotScreenable> {
    if !(2..=5).contains(&params.reads_log2)
        || params.sweeps == 0
        || params.sweeps > MAX_PROBE_SWEEPS
        || params.threads == 0
        || params.threads > 1024
        || !params.threads.is_multiple_of(32)
    {
        return Err(NotScreenable::Shape);
    }
    Ok(())
}

fn check_fields(allowed_h_milli: &[i32]) -> Result<(), NotScreenable> {
    if allowed_h_milli != [0] {
        return Err(NotScreenable::Fields);
    }
    Ok(())
}

fn coupling_neg_bit(allowed_j_milli: &[i32]) -> Result<i32, NotScreenable> {
    match allowed_j_milli {
        [-1000, 1000] => Ok(0),
        [1000, -1000] => Ok(1),
        _ => Err(NotScreenable::Couplings),
    }
}

fn check_index_limits(n: usize, edges: usize) -> Result<(), NotScreenable> {
    if n >= 0xffff {
        return Err(NotScreenable::NodeCount(n));
    }
    if edges >= 0xffff {
        return Err(NotScreenable::EdgeCount(edges));
    }
    Ok(())
}

fn shared_bytes(n: usize, edges: usize) -> usize {
    CUT_ENTRIES * 8 + n * 4 + edges.div_ceil(16) * 16
}

fn pack_adjacency(n: usize, edges: &[(usize, usize)]) -> Result<Vec<u32>, NotScreenable> {
    let mut adj = vec![u32::MAX; n * MAX_DEGREE];
    let mut degree = vec![0usize; n];
    for (k, &(u, v)) in edges.iter().enumerate() {
        if u >= n || v >= n || u == v {
            return Err(NotScreenable::Edge { u, v });
        }
        for (a, b) in [(u, v), (v, u)] {
            if degree[a] == MAX_DEGREE {
                return Err(NotScreenable::Degree { node: a });
            }
            // Counts were checked below 0xffff before packing either id.
            let entry = (u32::try_from(b).unwrap() << 16) | u32::try_from(k).unwrap();
            adj[a * MAX_DEGREE + degree[a]] = entry;
            degree[a] += 1;
        }
    }
    Ok(adj)
}

fn shape_from_packed(
    n: usize,
    edges: &[(usize, usize)],
    adj: Vec<u32>,
    neg_bit: i32,
    params: ScreenParams,
    shared: usize,
) -> ScreenShape {
    let unit_graph = IsingGraph::new(vec![0.0; n], vec![1.0; edges.len()], edges.to_vec());
    let topo = SelfFeedingTopology::build(&unit_graph);
    ScreenShape {
        topo: ScreenTopology {
            edges: std::sync::Arc::clone(&unit_graph.edges),
            adj,
            color_starts: topo.colors.starts,
            color_counts: topo.colors.counts,
            color_nodes: topo.colors.nodes,
            num_colors: topo.colors.num_colors,
            edge_u: edges
                .iter()
                .map(|&(u, _)| i32::try_from(u).unwrap())
                .collect(),
            edge_v: edges
                .iter()
                .map(|&(_, v)| i32::try_from(v).unwrap())
                .collect(),
            neg_bit,
            unit_graph,
        },
        params,
        shared,
    }
}

pub(in crate::screen) fn shared_budget(device: &CudaDevice) -> Result<usize, NotScreenable> {
    device
        .ctx
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
        .map_err(|e| NotScreenable::Device(e.to_string()))
        .and_then(|v| usize::try_from(v).map_err(|e| NotScreenable::Device(e.to_string())))
}

pub(in crate::screen) fn check_shared(dynamic: usize, have: usize) -> Result<(), NotScreenable> {
    let need = dynamic + STATIC_SHARED_BYTES;
    if need > have {
        Err(NotScreenable::SharedMemory { need, have })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(n: usize) -> TopologyView {
        TopologyView {
            num_nodes: n,
            edges: (0..n).map(|i| (i, (i + 1) % n)).collect(),
            allowed_h_milli: vec![0],
            allowed_j_milli: vec![-1000, 1000],
        }
    }

    fn check(topology: &TopologyView) -> Result<ScreenShape, NotScreenable> {
        ScreenDomain::check_with_budget(topology, ScreenParams::default(), usize::MAX)
    }

    #[test]
    fn every_row_entry_points_back_to_its_original_edge() {
        let mut view = ring(6);
        view.edges.rotate_left(3);
        let shape = check(&view).unwrap();
        assert_eq!(shape.topo.edges.as_ref(), view.edges.as_slice());
        for v in 0..6 {
            let row = &shape.topo.adj[v * MAX_DEGREE..(v + 1) * MAX_DEGREE];
            let used: Vec<u32> = row.iter().copied().filter(|&e| e != u32::MAX).collect();
            assert_eq!(used.len(), 2);
            for e in used {
                let (nb, k) = ((e >> 16) as usize, (e & 0xffff) as usize);
                let (a, b) = view.edges[k];
                assert!((a, b) == (v, nb) || (a, b) == (nb, v));
            }
        }
    }

    #[test]
    fn both_unit_coupling_orders_are_screenable() {
        for (couplings, neg_bit) in [([-1000, 1000], 0), ([1000, -1000], 1)] {
            let mut view = ring(4);
            view.allowed_j_milli = couplings.to_vec();
            assert_eq!(check(&view).unwrap().topo.neg_bit, neg_bit);
        }
    }

    #[test]
    fn non_unit_couplings_are_not_screenable() {
        for couplings in [
            vec![-2000, 2000],
            vec![-1000, 2000],
            vec![-1000, 0, 1000],
            vec![],
            vec![1000, 1000],
        ] {
            let mut view = ring(4);
            view.allowed_j_milli = couplings;
            assert!(matches!(check(&view), Err(NotScreenable::Couplings)));
        }
    }

    #[test]
    fn only_a_single_zero_field_is_screenable() {
        for fields in [vec![1], vec![-1000, 0, 1000], vec![], vec![0, 0]] {
            let mut view = ring(4);
            view.allowed_h_milli = fields;
            assert!(matches!(check(&view), Err(NotScreenable::Fields)));
        }
    }

    #[test]
    fn packed_counts_must_be_below_65535() {
        let mut view = ring(4);
        view.num_nodes = 65535;
        assert!(matches!(check(&view), Err(NotScreenable::NodeCount(65535))));
        view.num_nodes = 65534;
        assert!(check(&view).is_ok());
        view.edges = vec![(0, 1); 65535];
        assert!(matches!(check(&view), Err(NotScreenable::EdgeCount(65535))));
        // A 65,534-edge ring has degree two, so the edge boundary fits.
        view.edges = (0..65534).map(|i| (i, (i + 1) % 65534)).collect();
        assert!(check(&view).is_ok());
    }

    #[test]
    fn invalid_endpoints_and_self_loops_are_not_screenable() {
        for edge in [(0, 4), (4, 0), (2, 2)] {
            let mut view = ring(4);
            view.edges = vec![edge];
            assert!(matches!(check(&view), Err(NotScreenable::Edge { .. })));
        }
    }

    #[test]
    fn degree_twenty_fits_but_twenty_one_does_not() {
        let mut view = ring(22);
        view.edges = (1..=20).map(|v| (0, v)).collect();
        assert!(check(&view).is_ok());
        view.edges.push((0, 21));
        assert!(matches!(
            check(&view),
            Err(NotScreenable::Degree { node: 0 })
        ));
    }

    #[test]
    fn shared_budget_includes_padding_and_static_memory() {
        let view = ring(6);
        // 512 cut + 24 state + 16 padded signs + 128 lane counts.
        let need = 680;
        let params = ScreenParams::default();
        assert!(ScreenDomain::check_with_budget(&view, params, need).is_ok());
        assert!(matches!(
            ScreenDomain::check_with_budget(&view, params, need - 1),
            Err(NotScreenable::SharedMemory {
                need: 680,
                have: 679
            })
        ));
    }

    #[test]
    fn probe_sweep_limit_bounds_indivisible_work() {
        let params = ScreenParams {
            sweeps: 2048,
            ..ScreenParams::default()
        };
        assert!(ScreenDomain::check_with_budget(&ring(4), params, usize::MAX).is_ok());
        let reason = ScreenDomain::check_with_budget(
            &ring(4),
            ScreenParams {
                sweeps: 2049,
                ..params
            },
            usize::MAX,
        )
        .unwrap_err();
        assert_eq!(reason, NotScreenable::Shape);
        assert!(reason.to_string().contains("2048"));
    }

    #[test]
    fn invalid_probe_shapes_are_not_screenable() {
        let params = ScreenParams::default();
        for shape in [
            ScreenParams {
                reads_log2: 1,
                ..params
            },
            ScreenParams {
                reads_log2: 6,
                ..params
            },
            ScreenParams {
                sweeps: 0,
                ..params
            },
            ScreenParams {
                sweeps: usize::MAX,
                ..params
            },
            ScreenParams {
                threads: 0,
                ..params
            },
            ScreenParams {
                threads: 33,
                ..params
            },
            ScreenParams {
                threads: 1056,
                ..params
            },
        ] {
            assert!(matches!(
                ScreenDomain::check_with_budget(&ring(4), shape, usize::MAX),
                Err(NotScreenable::Shape)
            ));
        }
    }
}
