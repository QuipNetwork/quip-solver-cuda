/// Chromatic color-block partition of a CSR graph's dense node indices.
///
/// `nodes` is grouped by color; `starts`/`counts` index into it per color.
/// Same-color nodes are pairwise non-adjacent (independent set), which is
/// all the kernel's per-color parallel update requires.
///
/// Field layout (crate-private; same-crate code may read them directly):
/// - color `c` owns `nodes[starts[c] as usize .. (starts[c] + counts[c]) as usize]`
/// - `starts.len() == counts.len() == num_colors as usize`
/// - `counts.iter().sum::<i32>() == nodes.len() as i32` (equals `n`)
///
/// # Examples
///
/// External callers only observe coloring through the public topology +
/// `fill_coefficients` surface; the partition fields are `pub(crate)`.
///
/// ```
/// use quip_solver_cuda::{IsingGraph, topology::{SelfFeedingTopology, fill_coefficients}};
///
/// let graph = IsingGraph::new(
///     vec![0.0, 0.0, 0.0, 0.0],
///     vec![1.0, 1.0, 1.0, 1.0],
///     vec![(0, 1), (1, 2), (2, 3), (3, 0)],
/// );
/// let topology = SelfFeedingTopology::build(&graph);
/// // Proper coloring is an internal invariant of `build`; public surface is
/// // the exact CSR layout produced by `fill_coefficients`.
/// let (j_csr, h_i8) = fill_coefficients::<i8>(&topology, &graph, 1000)?;
/// assert_eq!(h_i8, vec![0, 0, 0, 0]);
/// assert_eq!(j_csr.len(), 8); // 4 undirected edges × 2 directed halves
/// assert!(j_csr.iter().all(|&v| v == 1));
/// # Ok::<(), String>(())
/// ```
#[derive(Clone, Debug)]
pub struct ColorBlocks {
    pub(crate) starts: Vec<i32>,
    pub(crate) counts: Vec<i32>,
    pub(crate) nodes: Vec<i32>,
    pub(crate) num_colors: i32,
}

impl ColorBlocks {
    /// Dense Gibbs updates nodes serially, so every node can own a colour.
    pub(crate) fn serial(n: usize) -> Self {
        let num_colors = i32::try_from(n).expect("validated kernel node count");
        Self {
            starts: (0..num_colors).collect(),
            counts: vec![1; n],
            nodes: (0..num_colors).collect(),
            num_colors,
        }
    }
}

/// Greedy (Welsh-Powell) coloring of a CSR adjacency: process nodes in
/// degree-descending order, assign the smallest color unused by any
/// already-colored neighbor. Not the Zephyr-optimal 4-coloring, but valid
/// for any graph and typically close to it for sparse Ising topologies.
///
/// Working types stay `usize` for the traversal; convert to `i32` only when
/// packing `ColorBlocks` for the kernel ABI. CSR `row_ptr`/`col_ind` values
/// are non-negative and in-range by construction of [`crate::topology::SelfFeedingTopology::build`]
/// (out-of-range endpoints are skipped; self-loops and sorted adj stay ≥ 0).
#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
pub(super) fn greedy_color(n: usize, row_ptr: &[i32], col_ind: &[i32]) -> ColorBlocks {
    if n == 0 {
        return ColorBlocks {
            starts: Vec::new(),
            counts: Vec::new(),
            nodes: Vec::new(),
            num_colors: 0,
        };
    }
    // CSR i32 → usize for host indexing; values non-negative by construction.
    let degree = |i: usize| (row_ptr[i + 1] - row_ptr[i]) as usize;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&i| std::cmp::Reverse(degree(i)));

    pack_color_blocks(n, &color_in_order(n, row_ptr, col_ind, &order))
}

#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn color_in_order(n: usize, row_ptr: &[i32], col_ind: &[i32], order: &[usize]) -> Vec<usize> {
    // `usize::MAX` = uncolored; colors otherwise in `0..n`.
    let mut color_of = vec![usize::MAX; n];
    let mut used = vec![false; n]; // reused scratch, cleared per node
    let mut touched: Vec<usize> = Vec::new();
    for &node in order {
        let start = row_ptr[node] as usize;
        let end = row_ptr[node + 1] as usize;
        for &nbr in &col_ind[start..end] {
            // nbr is a node id written by build; always in 0..n.
            let c = color_of[nbr as usize];
            if c != usize::MAX {
                used[c] = true;
                touched.push(c);
            }
        }
        let mut c = 0usize;
        while c < n && used[c] {
            c += 1;
        }
        color_of[node] = c;
        for t in touched.drain(..) {
            used[t] = false;
        }
    }
    color_of
}

#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn pack_color_blocks(n: usize, color_of: &[usize]) -> ColorBlocks {
    let num_colors = color_of
        .iter()
        .copied()
        .filter(|&c| c != usize::MAX)
        .max()
        .map_or(0, |m| m + 1);
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); num_colors];
    for (i, &c) in color_of.iter().enumerate() {
        if c != usize::MAX {
            groups[c].push(i);
        }
    }
    // Pack ColorBlocks: host usize → kernel i32 only at this boundary.
    let mut starts = Vec::with_capacity(groups.len());
    let mut counts = Vec::with_capacity(groups.len());
    let mut nodes = Vec::with_capacity(n);
    let mut cur = 0i32;
    for g in &groups {
        starts.push(cur);
        counts.push(g.len() as i32);
        nodes.extend(g.iter().map(|&i| i as i32));
        cur += g.len() as i32;
    }
    ColorBlocks {
        starts,
        counts,
        nodes,
        num_colors: num_colors as i32,
    }
}
