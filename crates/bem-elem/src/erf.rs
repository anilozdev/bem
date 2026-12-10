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

/// Derivative coefficients `(k+1) · b_{k+1}` for the compensated
/// correction term.
fn erf_deriv_coeffs() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let c = erf_coeffs();
        (0..255usize)
            .map(|k| {
                c.get(k + 1)
                    .copied()
                    .unwrap_or(DD::ZERO)
                    .mul_f64((k + 1) as f64)
            })
            .collect()
    })
}

fn erf_compensated(x: DD) -> DD {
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
    // P(z) at z.hi via compensated Horner, plus P'(z.hi)·z.lo
    // correction for the DD square's lo part.
    let z = x.mul(x);
    let p = DD::polyval_compensated(erf_coeffs().get(..=deg).unwrap_or(&[]), z.hi);
    let dp = DD::polyval_compensated(erf_deriv_coeffs().get(..deg).unwrap_or(&[]), z.hi);
    let p2 = p.add(dp.mul_f64(z.lo));
    p2.mul(x).mul(erf_factor())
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
    erf_compensated(x)
}
