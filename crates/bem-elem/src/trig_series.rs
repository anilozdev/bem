//! Sin/cos Taylor series evaluators (Horner, Estrin, and compensated
//! forms) shared by `trig.rs`; coefficient tables are DD values
//! derived once from the reciprocal-factorial cache in `exp.rs`.

use crate::dd::DD;
use crate::exp::factorial_reciprocals;
use std::sync::OnceLock;

fn estrin_poly(z: DD, coeff: impl Fn(usize) -> DD) -> DD {
    let block = |base: usize| {
        coeff(base + 2)
            .mul(z)
            .add(coeff(base + 1))
            .mul(z)
            .add(coeff(base))
    };
    let b0 = block(0);
    let b1 = block(3);
    let b2 = block(6);
    let b3 = block(9);
    let b4 = block(12);
    let b5 = block(15);
    let z2 = z.mul(z);
    let z3 = z2.mul(z);
    let z6 = z3.mul(z3);
    let z12 = z6.mul(z6);
    let t0 = b0.add(b1.mul(z3));
    let t1 = b2.add(b3.mul(z3));
    let t2 = b4.add(b5.mul(z3));
    let u0 = t0.add(t1.mul(z6));
    u0.add(t2.mul(z12))
}

/// Estrin form of the sin series on the reduced interval (FMA
/// targets): `sin(r) = r · P(-r²)`, `P` via parallel blocks.
pub(crate) fn sin_series_estrin(r: DD) -> DD {
    let coeffs = factorial_reciprocals();
    let z = r.mul(r).neg();
    let p = estrin_poly(z, |k| coeffs.get(2 * k + 1).copied().unwrap_or(DD::ZERO));
    p.mul(r)
}

/// Estrin form of the cos series on the reduced interval.
pub(crate) fn cos_series_estrin(r: DD) -> DD {
    let coeffs = factorial_reciprocals();
    let z = r.mul(r).neg();
    estrin_poly(z, |k| coeffs.get(2 * k).copied().unwrap_or(DD::ZERO))
}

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

/// Compensated-Horner sin on the reduced interval (non-FMA targets):
/// `P(z)` at `z.hi` plus the derivative correction for `z.lo`, where
/// `z = -r²` in DD. Accurate to a few DD ulps (fingerprint-verified).
pub(crate) fn trig_deg(ar: f64) -> usize {
    if ar <= 0.25 {
        11
    } else if ar <= 0.5 {
        14
    } else {
        18
    }
}

pub(crate) fn sin_series_compensated(r: DD) -> DD {
    let deg = trig_deg(r.hi.abs());
    let z = r.mul(r).neg();
    let p = DD::polyval_compensated(sin_coeffs().get(..=deg).unwrap_or(&[]), z.hi);
    let dp = DD::polyval_compensated(sin_deriv_coeffs().get(..deg).unwrap_or(&[]), z.hi);
    p.add(dp.mul_f64(z.lo)).mul(r)
}

/// Compensated-Horner cos on the reduced interval.
pub(crate) fn cos_series_compensated(r: DD) -> DD {
    let deg = trig_deg(r.hi.abs());
    let z = r.mul(r).neg();
    let p = DD::polyval_compensated(cos_coeffs().get(..=deg).unwrap_or(&[]), z.hi);
    let dp = DD::polyval_compensated(cos_deriv_coeffs().get(..deg).unwrap_or(&[]), z.hi);
    p.add(dp.mul_f64(z.lo))
}
