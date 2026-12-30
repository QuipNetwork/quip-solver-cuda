use super::ScreenError;
use quip_solver_core::TopologyView;

/// Protocol coupling signs for the first group, in original edge order.
///
/// # Errors
/// Returns [`ScreenError::Param`] for an unsupported `reads_log2` exponent or
/// a protocol draw error for invalid allowed tables.
pub fn reference_masks(
    nonces: &[[u8; 32]],
    reads_log2: u32,
    topo: &TopologyView,
) -> Result<Vec<u32>, ScreenError> {
    if !(2..=5).contains(&reads_log2) {
        return Err(ScreenError::Param(format!(
            "reads_log2 {reads_log2} is outside the supported range 2..=5"
        )));
    }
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
/// Returns [`ScreenError::Param`] for `lane >= 32` or a protocol draw error
/// for invalid allowed tables.
pub fn reference_energy(
    nonce: [u8; 32],
    state: &[u32],
    lane: usize,
    topo: &TopologyView,
) -> Result<i64, ScreenError> {
    if lane >= 32 {
        return Err(ScreenError::Param(format!(
            "lane {lane} is outside the 32-lane warp range"
        )));
    }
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

#[cfg(test)]
mod tests {
    use super::{reference_energy, reference_masks, ScreenError};
    use quip_solver_core::TopologyView;

    fn sample_topo() -> TopologyView {
        TopologyView {
            num_nodes: 2,
            edges: vec![(0, 1)],
            allowed_h_milli: vec![0],
            allowed_j_milli: vec![-1000, 1000],
        }
    }

    #[test]
    fn reference_masks_rejects_unsupported_reads_log2() {
        let topo = sample_topo();
        for bad in [0, 1, 6, 32] {
            assert!(matches!(
                reference_masks(&[[0u8; 32]], bad, &topo),
                Err(ScreenError::Param(_))
            ));
        }
    }

    #[test]
    fn reference_energy_rejects_lane_out_of_range() {
        let topo = sample_topo();
        for bad in [32, 64] {
            assert!(matches!(
                reference_energy([0u8; 32], &[0u32, 0u32], bad, &topo),
                Err(ScreenError::Param(_))
            ));
        }
    }
}
