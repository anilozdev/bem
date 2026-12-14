//! Sin/cos Taylor series evaluators (compensated Horner with a
//! plain-f64 derivative correction) shared by `trig.rs`;
//! coefficient tables are DD values derived once from the
//! reciprocal-factorial cache in `exp.rs`.

use crate::dd::DD;
use crate::exp::factorial_reciprocals;
use std::sync::OnceLock;

pub(crate) fn sin_coeffs() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let f = factorial_reciprocals();
        (0..19usize)
            .map(|k| f.get(2 * k + 1).copied().unwrap_or(DD::ZERO))
            .collect()
    })
}

pub(crate) fn cos_coeffs() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let f = factorial_reciprocals();
        (0..19usize)
            .map(|k| f.get(2 * k).copied().unwrap_or(DD::ZERO))
            .collect()
    })
}

pub(crate) fn sin_deriv_coeffs() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let c = sin_coeffs();
        (0..18usize)
            .map(|k| {
                c.get(k + 1)
                    .copied()
                    .unwrap_or(DD::ZERO)
                    .mul_f64((k + 1) as f64)
            })
            .collect()
    })
}

pub(crate) fn cos_deriv_coeffs() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let c = cos_coeffs();
        (0..18usize)
            .map(|k| {
                c.get(k + 1)
                    .copied()
                    .unwrap_or(DD::ZERO)
                    .mul_f64((k + 1) as f64)
            })
            .collect()
    })
}

/// Compensated-Horner sin on the reduced interval:
/// `P(z)` at `z.hi` plus the derivative correction for `z.lo`, where
/// `z = -r²` in DD. Accurate to a few DD ulps (fingerprint-verified).
pub(crate) fn trig_deg(ar: f64) -> usize {
    // First omitted term (sin and cos) is < ~1e-32 at every tier
    // bound (z = ar² ≤ 0.0156 / 0.0625 / 0.141 / 0.25 / 0.617;
    // mpmath-prototyped; the cos series is always the tight one).
    if ar <= 0.125 {
        8
    } else if ar <= 0.25 {
        10
    } else if ar <= 0.375 {
        11
    } else if ar <= 0.5 {
        12
    } else {
        13
    }
}

/// Plain f64 Horner over DD coefficient leading words. Used for
/// the derivative-correction polynomial, whose result is only
/// ever multiplied by `z.lo` (|z.lo| ≤ ~2⁻⁵³·|z|): a few-ulp
/// f64 error there contributes ≲2⁻¹⁰⁰ relative to the result.
/// Separate mul/add (no FMA contraction) keeps it bit-identical
/// across optimisation profiles.
pub(crate) fn polyval_f64(coeffs: &[DD], x: f64) -> f64 {
    let top = coeffs.last().copied().unwrap_or(DD::ONE);
    let mut p = top.hi;
    for coeff in coeffs.iter().rev().skip(1) {
        p = p * x + coeff.hi;
    }
    p
}

#[inline(always)]
pub(crate) fn sin_series_compensated<const FMA: bool>(r: DD) -> DD {
    let deg = trig_deg(r.hi.abs());
    let z = r.mul_at::<FMA>(r).neg();
    let p = DD::polyval_compensated_qts_at::<FMA>(sin_coeffs().get(..=deg).unwrap_or(&[]), z.hi);
    // dp is capped at 8 terms: the omitted dp tail (≤ ~2e-18
    // absolute at |z| ≤ 0.617) times z.lo (≤ ~3e-17) contributes
    // ≲1e-34 to P — far below DD epsilon.
    let dp = polyval_f64(sin_deriv_coeffs().get(..deg.min(8)).unwrap_or(&[]), z.hi);
    p.add(DD::from_f64(dp).mul_f64_at::<FMA>(z.lo))
        .mul_at::<FMA>(r)
}

/// Compensated-Horner cos on the reduced interval.
#[inline(always)]
pub(crate) fn cos_series_compensated<const FMA: bool>(r: DD) -> DD {
    let deg = trig_deg(r.hi.abs());
    let z = r.mul_at::<FMA>(r).neg();
    let p = DD::polyval_compensated_qts_at::<FMA>(cos_coeffs().get(..=deg).unwrap_or(&[]), z.hi);
    let dp = polyval_f64(cos_deriv_coeffs().get(..deg.min(8)).unwrap_or(&[]), z.hi);
    p.add(DD::from_f64(dp).mul_f64_at::<FMA>(z.lo))
}
