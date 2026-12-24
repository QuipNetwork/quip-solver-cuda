//! Exact milli conversion for descent coefficients.

/// The exact milli value of a coefficient, or `None` when it is not a whole
/// number of milli inside the `i32` wire range.
#[must_use]
pub fn milli(c: f64) -> Option<i64> {
    let scaled = (c * 1000.0).round();
    if !scaled.is_finite() || scaled.abs() > f64::from(i32::MAX) {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the value is a whole number inside the i32 range"
    )]
    let m = scaled as i32;
    #[expect(
        clippy::float_cmp,
        reason = "a wire coefficient is exactly the decoded milli value over 1000"
    )]
    let exact = f64::from(m) / 1000.0 == c;
    exact.then_some(i64::from(m))
}
