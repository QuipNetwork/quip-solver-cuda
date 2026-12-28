//! Oracle coefficient construction.

use std::collections::BTreeMap;

use quip_solver_core::ising_generators::dipolar::Entry;
use quip_solver_core::ising_generators::square::{Axis, SquareLattice};

use super::error::DipolarError;
use super::request::Request;

/// The generator seed of read `r`: `SplitMix64` of the job seed and the read
/// index. It never reads the instance nonce.
#[must_use]
pub const fn read_seed(seed: u64, r: u64) -> u64 {
    let mut z = seed.wrapping_add(r.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The weight `U` of the contract penalty bound.
pub(super) fn penalty_weight(request: &Request, links: u32, kept_magnitude: u64) -> Option<u64> {
    let per_axis = u64::from(links / 2);
    let field = u64::from(request.field_x.unsigned_abs())
        .checked_add(u64::from(request.field_y.unsigned_abs()))?;
    let magnitude = kept_magnitude.checked_add(per_axis.checked_mul(field)?)?;
    let mut weight = magnitude.checked_mul(2)? / 2 + 1;
    if weight % 2 == 1 {
        weight = weight.checked_add(1)?;
    }
    Some(weight)
}

/// The inverse temperatures in 1 / milli: hot accepts an uphill move of the
/// largest coefficient with probability one half, cold accepts an uphill
/// move of the smallest nonzero coefficient with probability 1 / 1000.
pub(super) fn schedule(kept: &[Entry], request: &Request) -> (f64, f64) {
    let magnitudes = kept
        .iter()
        .map(|e| e.q.unsigned_abs())
        .chain([
            request.field_x.unsigned_abs(),
            request.field_y.unsigned_abs(),
        ])
        .filter(|&m| m > 0);
    let (low, high) = magnitudes.fold((u32::MAX, 1), |(lo, hi), m| (lo.min(m), hi.max(m)));
    let low = if low == u32::MAX { 1 } else { low };
    (
        std::f64::consts::LN_2 / f64::from(high),
        1000f64.ln() / f64::from(low),
    )
}

/// The coefficients of step 6 of the contract.
pub(super) struct Coefficients {
    pub(super) h: Vec<i64>,
    pub(super) edges: Vec<(u32, u32)>,
    pub(super) j: Vec<i64>,
    pub(super) offset: i64,
}

fn position(request: &Request, e: u32) -> Option<usize> {
    request.positions.get(e as usize).map(|&p| p as usize)
}

fn add_pair(pairs: &mut BTreeMap<(u32, u32), i64>, a: usize, b: usize, value: i64) -> Option<()> {
    let (a, b) = (u32::try_from(a).ok()?, u32::try_from(b).ok()?);
    let slot = pairs.entry((a.min(b), a.max(b))).or_default();
    *slot = slot.checked_add(value)?;
    Some(())
}

fn apply_fields(lattice: &SquareLattice, request: &Request, h: &mut [i64]) -> Option<()> {
    for e in 0..lattice.link_count() {
        let field = match lattice.link(e)?.axis {
            Axis::X => request.field_x,
            Axis::Y => request.field_y,
        };
        let slot = h.get_mut(position(request, e)?)?;
        *slot = slot.checked_sub(i64::from(field))?;
    }
    Some(())
}

fn apply_kept(
    request: &Request,
    kept: &[Entry],
    pairs: &mut BTreeMap<(u32, u32), i64>,
) -> Option<()> {
    for entry in kept {
        add_pair(
            pairs,
            position(request, entry.i)?,
            position(request, entry.j)?,
            i64::from(entry.q),
        )?;
    }
    Some(())
}

struct Penalty<'a> {
    u: i64,
    h: &'a mut [i64],
    pairs: &'a mut BTreeMap<(u32, u32), i64>,
}

fn penalize_incident(
    request: &Request,
    pen: &mut Penalty<'_>,
    q: i64,
    e: u32,
    ie: i8,
    rest: &[(u32, i8)],
) -> Option<()> {
    let slot = pen.h.get_mut(position(request, e)?)?;
    *slot = slot.checked_sub(pen.u.checked_mul(q * i64::from(ie))?)?;
    for &(f, jf) in rest {
        add_pair(
            pen.pairs,
            position(request, e)?,
            position(request, f)?,
            pen.u.checked_mul(i64::from(ie) * i64::from(jf))?,
        )?;
    }
    Some(())
}

fn penalize_label(
    lattice: &SquareLattice,
    request: &Request,
    pen: &mut Penalty<'_>,
    v: u32,
    q: i64,
    offset: i64,
) -> Option<i64> {
    let at = lattice.incident(v);
    let degree = i64::try_from(at.len()).ok()?;
    let offset = offset.checked_add((pen.u / 2).checked_mul(degree.checked_add(q * q)?)?)?;
    for (k, &(e, ie)) in at.iter().enumerate() {
        penalize_incident(request, pen, q, e, ie, at.get(k + 1..)?)?;
    }
    Some(offset)
}

fn apply_label_penalties(
    lattice: &SquareLattice,
    request: &Request,
    u: i64,
    h: &mut [i64],
    pairs: &mut BTreeMap<(u32, u32), i64>,
    mut offset: i64,
) -> Option<i64> {
    let mut pen = Penalty { u, h, pairs };
    for (v, label) in (0u32..).zip(&request.labels) {
        let Some(q) = label.map(i64::from) else {
            continue;
        };
        offset = penalize_label(lattice, request, &mut pen, v, q, offset)?;
    }
    Some(offset)
}

fn apply_pin_penalties(request: &Request, u: i64, h: &mut [i64], mut offset: i64) -> Option<i64> {
    for &e in &request.pins {
        let slot = h.get_mut(position(request, e)?)?;
        *slot = slot.checked_sub(u)?;
        offset = offset.checked_add(u)?;
    }
    Some(offset)
}

impl Coefficients {
    pub(super) fn build(
        lattice: &SquareLattice,
        request: &Request,
        kept: &[Entry],
        weight: u64,
    ) -> Option<Self> {
        let u = i64::try_from(weight).ok()?;
        let mut h = vec![0i64; request.positions.len()];
        let mut pairs: BTreeMap<(u32, u32), i64> = BTreeMap::new();
        apply_fields(lattice, request, &mut h)?;
        apply_kept(request, kept, &mut pairs)?;
        let offset = apply_label_penalties(lattice, request, u, &mut h, &mut pairs, 0)?;
        let offset = apply_pin_penalties(request, u, &mut h, offset)?;
        let (edges, j) = pairs.into_iter().filter(|&(_, v)| v != 0).unzip();
        Some(Self {
            h,
            edges,
            j,
            offset,
        })
    }
}

/// Prove that scores, local fields, delta reductions, and offsets fit i64.
/// The factor eight covers the CPU-13 delta formula, lines 1410-1440.
///
/// # Errors
/// Returns overflow if any absolute value or the conservative bound overflows.
pub fn check_integer_range(h: &[i64], j: &[i64], offset: i64) -> Result<(), DipolarError> {
    let mut bound = offset.checked_abs().ok_or(DipolarError::Overflow)?;
    for &v in h.iter().chain(j) {
        bound = bound
            .checked_add(v.checked_abs().ok_or(DipolarError::Overflow)?)
            .ok_or(DipolarError::Overflow)?;
    }
    bound.checked_mul(8).ok_or(DipolarError::Overflow)?;
    Ok(())
}
