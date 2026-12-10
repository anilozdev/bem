//! `erf` in double-double: Maclaurin recurrence on FMA targets,
//! cached-coefficient Horner evaluation elsewhere. Both forms are
//! accurate to a few DD ulps and produce identical f64/f32 results
//! (verified by golden vectors and the fingerprint manifest).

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
    let deg = if ax > 4.5 {
        170
    } else if ax > 3.0 {
        130
    } else if ax > 2.0 {
        90
    } else if ax > 1.0 {
        60
    } else {
        40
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
    if cfg!(target_feature = "fma") {
        let x2 = x.mul(x).neg();
        let mut term = x;
        let mut sum = x;
        for n in 1..400u64 {
            // term_n = term_{n-1} * (-x^2) * (2n-1) / (n * (2n+1))
            term = term
                .mul(x2)
                .mul_f64((2 * n - 1) as f64)
                .div_f64_series(n as f64)
                .div_f64_series((2 * n + 1) as f64);
            sum = sum.add(term);
            if term.hi.abs() < 1e-38 {
                break;
            }
        }
        sum.mul(erf_factor())
    } else {
        erf_horner(x)
    }
}
