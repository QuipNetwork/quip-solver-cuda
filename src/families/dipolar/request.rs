//! Defects-static request decoding.

use quip_solver_core::ising_generators::descriptor::{Params, Value};
use quip_solver_core::ising_generators::instance::Instance;

use super::error::DipolarError;
use super::wire::{
    FREE_LABEL, KIND_CHARGES, KIND_DEFECTS, KIND_INCIDENCE, TAG_FIELD_X, TAG_FIELD_Y, TAG_SIDE,
};

/// A defects-static request on the open lattice of side `side`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    /// The lattice side `L`.
    pub side: u16,
    /// One label per vertex in vertex order. `None` is a free vertex.
    pub labels: Vec<Option<i8>>,
    /// The dense node position of each link, in link order.
    pub positions: Vec<u32>,
    /// Obstacle vertices, strictly ascending.
    pub obstacles: Vec<u32>,
    /// Pinned links, strictly ascending.
    pub pins: Vec<u32>,
    /// The field along `+x` in milli.
    pub field_x: i32,
    /// The field along `+y` in milli.
    pub field_y: i32,
}

/// The values that kind 8 stores.
pub(super) struct Stored {
    pub(super) weight: u64,
    pub(super) dropped: u64,
    pub(super) commitment: [u8; 32],
}

/// A little-endian reader over one metadata payload.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n)?;
        self.0 = tail;
        Some(head)
    }

    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn ids(&mut self) -> Option<Vec<u32>> {
        let count = self.u16()?;
        (0..count).map(|_| self.u32()).collect()
    }
}

/// A signed parameter value.
fn signed(params: &Params<'_>, tag: u16) -> Option<i32> {
    match params.get(tag) {
        Some(Value::Signed(v)) => i32::try_from(v).ok(),
        _ => None,
    }
}

/// An unsigned parameter value.
fn unsigned(params: &Params<'_>, tag: u16) -> Option<u64> {
    match params.get(tag) {
        Some(Value::Unsigned(v)) => Some(v),
        _ => None,
    }
}

fn fields(params: &Params<'_>) -> Result<(u16, i32, i32), DipolarError> {
    let side = unsigned(params, TAG_SIDE)
        .and_then(|s| u16::try_from(s).ok())
        .ok_or(DipolarError::Params)?;
    let field_x = signed(params, TAG_FIELD_X).ok_or(DipolarError::Params)?;
    let field_y = signed(params, TAG_FIELD_Y).ok_or(DipolarError::Params)?;
    Ok((side, field_x, field_y))
}

fn charge_labels(
    region: &[u8],
    side: u16,
    missing: &DipolarError,
) -> Result<Vec<Option<i8>>, DipolarError> {
    let mut charges = Reader(section(region, KIND_CHARGES).ok_or_else(|| missing.clone())?);
    if charges.u16() != Some(side) {
        return Err(DipolarError::Metadata("the charge side is not the side"));
    }
    Ok(charges
        .0
        .iter()
        .map(|&b| {
            let label = i8::from_le_bytes([b]);
            (label != FREE_LABEL).then_some(label)
        })
        .collect())
}

fn incidence_positions(region: &[u8], missing: &DipolarError) -> Result<Vec<u32>, DipolarError> {
    let mut incidence = Reader(section(region, KIND_INCIDENCE).ok_or_else(|| missing.clone())?);
    incidence.take(4).ok_or_else(|| missing.clone())?;
    let (chunks, tail) = incidence.0.as_chunks::<4>();
    if !tail.is_empty() {
        return Err(missing.clone());
    }
    Ok(chunks.iter().map(|c| u32::from_le_bytes(*c)).collect())
}

fn defect_record(
    region: &[u8],
    missing: &DipolarError,
) -> Result<(Stored, Vec<u32>, Vec<u32>), DipolarError> {
    let mut defects = Reader(section(region, KIND_DEFECTS).ok_or_else(|| missing.clone())?);
    let weight = defects.u64().ok_or_else(|| missing.clone())?;
    let dropped = defects.u64().ok_or_else(|| missing.clone())?;
    let commitment: [u8; 32] = defects
        .take(32)
        .and_then(|c| c.try_into().ok())
        .ok_or_else(|| missing.clone())?;
    let obstacles = defects.ids().ok_or_else(|| missing.clone())?;
    let pins = defects.ids().ok_or_else(|| missing.clone())?;
    if !defects.0.is_empty() {
        return Err(missing.clone());
    }
    Ok((
        Stored {
            weight,
            dropped,
            commitment,
        },
        obstacles,
        pins,
    ))
}

impl Request {
    /// The request of a validated instance, and what kind 8 stores.
    pub(super) fn from_instance(
        params: &Params<'_>,
        instance: &Instance,
    ) -> Result<(Self, Stored), DipolarError> {
        let (side, field_x, field_y) = fields(params)?;
        let region = instance.metadata();
        let missing = DipolarError::Metadata("a section is missing or malformed");
        let labels = charge_labels(region, side, &missing)?;
        let positions = incidence_positions(region, &missing)?;
        let (stored, obstacles, pins) = defect_record(region, &missing)?;
        Ok((
            Self {
                side,
                labels,
                positions,
                obstacles,
                pins,
                field_x,
                field_y,
            },
            stored,
        ))
    }
}

// CPU-13 otsuka_sampler.rs:71-83, section framing shared by family metadata.
fn section(metadata: &[u8], kind: u16) -> Option<&[u8]> {
    let (count, mut rest) = metadata.split_first_chunk::<2>()?;
    for _ in 0..u16::from_le_bytes(*count) {
        let (head, tail) = rest.split_first_chunk::<6>()?;
        let len = usize::try_from(u32::from_le_bytes([head[2], head[3], head[4], head[5]])).ok()?;
        let (payload, next) = tail.split_at_checked(len)?;
        if u16::from_le_bytes([head[0], head[1]]) == kind {
            return Some(payload);
        }
        rest = next;
    }
    None
}
