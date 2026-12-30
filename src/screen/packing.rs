use super::ScreenError;
use quip_solver_core::TopologyView;

/// Protocol coupling signs for the first group, in original edge order.
///
/// # Errors
/// Returns a protocol draw error for invalid allowed tables.
pub fn reference_masks(
    nonces: &[[u8; 32]],
    reads_log2: u32,
    topo: &TopologyView,
) -> Result<Vec<u32>, ScreenError> {
    let npg = 32usize >> reads_log2;
    let mut masks = vec![0u32; topo.edges.len()];
    for lane in 0..32usize {
        let Some(nonce) = nonces.get(lane % npg) else {
            continue;
        };
        let (_, j) = topo
            .draw(*nonce)
            .map_err(|e| ScreenError::Param(e.to_string()))?;
        for (mask, &v) in masks.iter_mut().zip(&j) {
            if v < 0 {
                *mask |= 1 << lane;
            }
        }
    }
    Ok(masks)
}

/// Exact protocol milli energy of one debug lane's final spins.
///
/// # Errors
/// Returns a protocol draw error for invalid allowed tables.
pub fn reference_energy(
    nonce: [u8; 32],
    state: &[u32],
    lane: usize,
    topo: &TopologyView,
) -> Result<i64, ScreenError> {
    let (h, j) = topo
        .draw(nonce)
        .map_err(|e| ScreenError::Param(e.to_string()))?;
    let spins: Vec<i8> = state
        .iter()
        .map(|w| if (w >> lane) & 1 == 1 { -1 } else { 1 })
        .collect();
    let h: Vec<f64> = h.iter().map(|&v| f64::from(v) / 1000.0).collect();
    let j: Vec<f64> = j.iter().map(|&v| f64::from(v) / 1000.0).collect();
    Ok(quip_protocol::scoring::energy_milli(
        &spins,
        &h,
        &j,
        &topo.edges,
    ))
}
