//! Exponential functions via argument reduction `x = k*ln2 + r` with a
//! double-double Taylor series on the reduced interval (plan §2 Method 2).

use crate::dd::{inv_ln2_dd, ln2_dd, DD};
use std::sync::OnceLock;

/// Cached reciprocal-factorial DD coefficients `1/n!` for Horner
/// evaluation, computed once with the reference `div_f64` algorithm.
pub(crate) fn factorial_reciprocals() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut coeffs = vec![DD::ONE];
        let mut c = DD::ONE;
        for n in 1..40u64 {
            c = c.div_f64(n as f64);
            coeffs.push(c);
        }
        coeffs
    })
}

/// `exp(r)` for the reduced interval `|r| <= 0.347` via Horner with
/// cached DD reciprocal-factorial coefficients (32 terms is far past
/// double-double convergence there: next term < 1e-50). Horner trades
/// the recurrence's per-term DD division for a multiply-add pair,
/// which wins when DD division is the expensive reference path
/// (non-FMA targets); with FMA the recurrence + `div_f64_series` is
/// faster, so dispatch on the target feature. Both evaluations are
/// accurate to a few DD ulps and produce identical f64/f32 results
/// (verified by golden vectors and the fingerprint manifest).
fn exp_block(coeffs: &[DD], base: usize, r: DD) -> DD {
    let get = |i: usize| coeffs.get(i).copied().unwrap_or(DD::ZERO);
    // ((c_{b+3}·r + c_{b+2})·r + c_{b+1})·r + c_b
    get(base + 3)
        .mul(r)
        .add(get(base + 2))
        .mul(r)
        .add(get(base + 1))
        .mul(r)
        .add(get(base))
}

/// Estrin evaluation of the exp Taylor series: seven independent
/// degree-3 blocks combined by a power tree. Same DD accuracy class
/// as the recurrence/Horner forms (verified bit-identical outputs
/// via golden vectors + fingerprint), but the blocks are independent
/// operation chains, exposing instruction-level parallelism.
fn exp_series_estrin(r: DD) -> DD {
    let coeffs = factorial_reciprocals();
    let r2 = r.mul(r);
    let r4 = r2.mul(r2);
    let r8 = r4.mul(r4);
    let r16 = r8.mul(r8);
    let b0 = exp_block(coeffs, 0, r);
    let b1 = exp_block(coeffs, 4, r);
    let b2 = exp_block(coeffs, 8, r);
    let b3 = exp_block(coeffs, 12, r);
    let b4 = exp_block(coeffs, 16, r);
    let b5 = exp_block(coeffs, 20, r);
    let b6 = exp_block(coeffs, 24, r);
    let t0 = b0.add(b1.mul(r4));
    let t1 = b2.add(b3.mul(r4));
    let t2 = b4.add(b5.mul(r4));
    let u0 = t0.add(t1.mul(r8));
    let u1 = t2.add(b6.mul(r8));
    u0.add(u1.mul(r16))
}

pub(crate) fn exp_series(r: DD) -> DD {
    if cfg!(target_feature = "fma") {
        exp_series_estrin(r)
    } else {
        let coeffs = factorial_reciprocals();
        let mut result = coeffs.get(32).copied().unwrap_or(DD::ONE);
        let low = coeffs.get(..33).unwrap_or(&[]);
        for coeff in low.iter().rev().skip(1) {
            result = result.mul(r).add(*coeff);
        }
        result
    }
}

/// `exp(x)` in double-double. Finite-input range is the full f64 range:
/// results beyond f64 range saturate to `+inf`/`0` in DD form.
pub(crate) fn exp_dd(x: DD) -> DD {
    if x.hi.is_nan() {
        return x;
    }
    if x.hi > 710.0 {
        return DD {
            hi: f64::INFINITY,
            lo: 0.0,
        };
    }
    if x.hi < -750.0 {
        return DD::ZERO;
    }
    // Ties-to-even integer rounding via bit-exact float addition
    // (shared with the Cody–Waite path; no host libm round).
    let k = crate::cody_waite::round_nearest_i64(x.hi * inv_ln2_dd().hi) as i32;
    let r = x.sub(ln2_dd().mul_f64(k as f64));
    exp_series(r).scale_pow2(k)
}

/// Horner form of the sin Taylor series on the reduced interval:
/// `sin(r) = r · Σ z^k/(2k+1)!` with `z = -r²` (18 terms is far past
/// DD convergence for `|r| <= π/4`). Non-FMA-target counterpart of
/// the recurrence in `trig.rs`.
pub(crate) fn sin_series_horner(r: DD) -> DD {
    let coeffs = factorial_reciprocals();
    let z = r.mul(r).neg();
    let mut result = coeffs.get(37).copied().unwrap_or(DD::ONE);
    for k in (0..18u64).rev() {
        let coeff = coeffs.get((2 * k + 1) as usize).copied().unwrap_or(DD::ONE);
        result = result.mul(z).add(coeff);
    }
    result.mul(r)
}

/// Horner form of the cos Taylor series: `cos(r) = Σ z^k/(2k)!`.
pub(crate) fn cos_series_horner(r: DD) -> DD {
    let coeffs = factorial_reciprocals();
    let z = r.mul(r).neg();
    let mut result = coeffs.get(36).copied().unwrap_or(DD::ONE);
    for k in (0..18u64).rev() {
        let coeff = coeffs.get((2 * k) as usize).copied().unwrap_or(DD::ONE);
        result = result.mul(z).add(coeff);
    }
    result
}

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

/// `expm1(x)` in double-double. Uses the direct series near zero so
/// cancellation in `exp(x) - 1` never occurs where it matters.
pub(crate) fn expm1_dd(x: DD) -> DD {
    if x.hi.is_nan() {
        return x;
    }
    if x.hi > 710.0 {
        return DD {
            hi: f64::INFINITY,
            lo: 0.0,
        };
    }
    if x.hi < -750.0 {
        return DD::from_f64(-1.0);
    }
    if x.hi.abs() < 0.5 {
        let mut term = x;
        let mut sum = x;
        for n in 2..200 {
            term = term.mul(x).div_f64_series(n as f64);
            sum = sum.add(term);
            if term.hi.abs() < 1e-38 {
                break;
            }
        }
        sum
    } else {
        exp_dd(x).sub_f64(1.0)
    }
}

/// `exp2(x)` in double-double.
pub(crate) fn exp2_dd(x: DD) -> DD {
    if x.hi.is_nan() {
        return x;
    }
    if x.hi > 4096.0 {
        return DD {
            hi: f64::INFINITY,
            lo: 0.0,
        };
    }
    if x.hi < -4096.0 {
        return DD::ZERO;
    }
    let k = x.hi.floor();
    let frac = x.sub_f64(k);
    let e = exp_dd(frac.mul(ln2_dd()));
    e.scale_pow2(k as i32)
}

/// `exp(x)` for f64, correctly rounded except for inputs whose true
/// result lies within ~2^-100 relative of a rounding midpoint.
pub fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    exp_dd(DD::from_f64(x)).to_f64()
}

/// `exp(x)` for f32, computed in double-double then rounded once to f32.
pub fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    exp_dd(DD::from_f64(f64::from(x))).to_f32()
}

/// `expm1(x)` for f64.
pub fn expm1_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return -1.0;
    }
    expm1_dd(DD::from_f64(x)).to_f64()
}

/// `expm1(x)` for f32.
pub fn expm1_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    if x == f32::NEG_INFINITY {
        return -1.0;
    }
    expm1_dd(DD::from_f64(f64::from(x))).to_f32()
}

/// `exp2(x)` for f64.
pub fn exp2_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    exp2_dd(DD::from_f64(x)).to_f64()
}

/// `exp2(x)` for f32.
pub fn exp2_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    exp2_dd(DD::from_f64(f64::from(x))).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp_diff(a: f64, b: f64) -> i64 {
        let ai = a.to_bits() as i64;
        let bi = b.to_bits() as i64;
        (ai - bi).abs()
    }

    #[test]
    fn exp_known_values() {
        assert_eq!(exp_f32(0.0).to_bits(), 1.0f32.to_bits());
        assert_eq!(exp_f64(0.0).to_bits(), 1.0f64.to_bits());
        assert!((exp_f64(1.0) - std::f64::consts::E).abs() < 1e-15);
        assert_eq!(exp2_f64(10.0), 1024.0);
        assert_eq!(exp2_f32(-3.0), 0.125);
        assert!(ulp_diff(expm1_f64(1e-12), (1e-12f64).exp_m1()) <= 1);
        assert_eq!(exp_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp_f64(f64::NEG_INFINITY), 0.0);
        assert!(exp_f64(f64::NAN).is_nan());
    }

    #[test]
    fn exp_matches_std_within_1ulp() {
        let mut worst = 0i64;
        for i in -300..=300 {
            let x = i as f64 * 0.037;
            worst = worst.max(ulp_diff(exp_f64(x), x.exp()));
            let x32 = x as f32;
            assert!(
                (exp_f32(x32).to_bits() as i64 - (x32.exp()).to_bits() as i64).abs() <= 1,
                "exp_f32({x32}) = {} std {}",
                exp_f32(x32),
                x32.exp()
            );
        }
        assert!(worst <= 1, "worst exp ulp vs std: {worst}");
    }

    #[test]
    fn expm1_small() {
        for x in [1e-16f64, -1e-16, 1e-8, 0.25, 1.0, -0.75] {
            assert!(ulp_diff(expm1_f64(x), x.exp_m1()) <= 1, "x={x}");
        }
    }
}
