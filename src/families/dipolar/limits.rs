//! Fixed kernel widths and the host proposal schedule.

/// Maximum admitted nodes and move length, matching CPU-13 sides 2 and 3.
pub const MAX_LINKS: usize = 24;
pub(super) const MAX_VERTICES: usize = 16;
pub(super) const KERNEL_THREADS: u32 = 32;
pub(super) const MAX_INCIDENT_LINKS: usize = 4;
/// Maximum retained proposals per replica.
pub const MAX_PROPOSALS: usize = 8192;
/// Maximum independent replicas per batch.
pub const MAX_REPLICAS: usize = 4096;

/// Fixed proposal work. The physical coefficient range determines the betas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Schedule {
    /// Proposals per independent replica, including walks without a move.
    pub proposals: usize,
    /// Maximum number of links in a walk, in 1 through 24.
    pub max_move: usize,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            proposals: 256,
            max_move: MAX_LINKS,
        }
    }
}
