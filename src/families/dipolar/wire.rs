//! Revision-1 constants shared by request decoding and admission.

/// The search policy, versioned apart from the family revision.
pub const DIPOLAR_POLICY: &str = "cuda-dipolar-strings/1";

/// The largest lattice side that the tests cover. Revision 1 admits sides 2
/// and 3 only.
pub const MAX_TESTED_SIDE: u16 = 3;

/// The dipolar constant `D` of revision 1.
pub(super) const DIPOLAR_D: i32 = 1;
/// The dipolar scale `S` of revision 1: a table entry is milli of `D`.
pub(super) const DIPOLAR_SCALE: u32 = 1000;
/// The squared truncation radius `R2` of revision 1.
pub(super) const DIPOLAR_R2: u32 = 4;
/// The metadata value of a free vertex.
pub(super) const FREE_LABEL: i8 = 127;
/// Metadata kind of the charge labels.
pub(super) const KIND_CHARGES: u16 = 4;
/// Metadata kind of the window and the link positions.
pub(super) const KIND_INCIDENCE: u16 = 5;
/// Metadata kind of the weight, the table summary, the obstacles, and the pins.
pub(super) const KIND_DEFECTS: u16 = 8;
/// Parameter tags of revision 1.
pub(super) const TAG_SIDE: u16 = 3;
pub(super) const TAG_FIELD_X: u16 = 7;
pub(super) const TAG_FIELD_Y: u16 = 8;
