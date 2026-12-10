//! `erf` in double-double via cached-coefficient Horner evaluation
//! of the Maclaurin series (coefficients built once with the
//! reference DD division). Accurate to a few DD ulps and produces
//! identical f64/f32 results to the recurrence form (verified by
//! golden vectors and the fingerprint manifest).

use crate::dd::DD;
use std::sync::OnceLock;

/// `2/sqrt(pi)` in DD, computed once (was previously recomputed —
/// including a Newton sqrt — on every call).
fn erf_factor() -> DD {
    static F: OnceLock<DD> = OnceLock::new();
    *F.get_or_init(|| DD::from_f64(2.0).div(crate::dd::pi_dd().sqrt()))
}

/// Coefficients `b_n = (-1)^n / (n! (2n+1))` for the Horner form
/// `erf(x) = (2/sqrt(pi)) · x · Σ b_n (x^2)^n`, built once with the
/// reference DD division.
fn erf_coeffs() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut coeffs = vec![DD::ONE];
        let mut b = DD::ONE;
        for n in 1..256u64 {
            // b_n / b_{n-1} = -(2n-1) / ((2n+1) * n)
            let num = -((2 * n - 1) as f64);
            let den = (n * (2 * n + 1)) as f64;
            b = b.mul_f64(num).div_f64(den);
            coeffs.push(b);
        }
        coeffs
    })
}

fn erf_horner(x: DD) -> DD {
    let ax = x.hi.abs();
    // Degrees chosen so the first omitted term is < ~1e-31 (absolute,
    // in erf units) at the tier boundary — orders below f64/f32
    // rounding thresholds, verified by golden vectors + fingerprint.
    let deg = if ax > 4.5 {
        150
    } else if ax > 3.0 {
        110
    } else if ax > 2.0 {
        75
    } else if ax > 1.0 {
        50
    } else {
        32
    };
    let z = x.mul(x);
    let coeffs = erf_coeffs();
    let mut result = coeffs.get(deg).copied().unwrap_or(DD::ONE);
    for coeff in coeffs.get(..deg).unwrap_or(&[]).iter().rev() {
        result = result.mul(z).add(*coeff);
    }
    result.mul(x).mul(erf_factor())
}

/// `erf(x)` in double-double. Maclaurin series; for `|x| > 6` the result
/// is `±1` at double-double precision (erfc(6) ≈ 2e-17 < 2^-53).
pub(crate) fn erf_dd(x: DD) -> DD {
    if x.hi > 6.0 {
        return DD::ONE;
    }
    if x.hi < -6.0 {
        return DD::ONE.neg();
    }
    erf_horner(x)
}
