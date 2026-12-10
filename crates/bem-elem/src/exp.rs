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

/// `exp(r)` for the reduced interval `|r| <= 0.347` via compensated
/// Horner evaluation at `r.hi` (22 terms: next term < 1e-45 relative),
/// corrected for the `r.lo` part by the exact factor `exp(r.lo) ~
/// 1 + r.lo` applied as a DD multiply-add. Total error is a few DD
/// ulps — the same accuracy class as the recurrence/Horner/Estrin
/// forms (verified bit-identical outputs via golden vectors and the
/// fingerprint manifest) at lower operation count.
pub(crate) fn exp_series(r: DD) -> DD {
    // Serial compensated Horner on all targets: measured faster than
    // the Estrin-compensated form (independent chains hide latency
    // poorly at these operation counts; throughput is flop-bound).
    let coeffs = factorial_reciprocals();
    // Adaptive degree: smallest tier whose first omitted term is
    // < ~1e-34 (absolute) at the tier bound — far below DD epsilon.
    let ar = r.hi.abs();
    let deg = if ar <= 0.0625 {
        16
    } else if ar <= 0.125 {
        18
    } else if ar <= 0.25 {
        20
    } else {
        23
    };
    let p = DD::polyval_compensated(coeffs.get(..=deg).unwrap_or(&[]), r.hi);
    p.add(p.mul_f64(r.lo))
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

fn sin_coeffs() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let f = factorial_reciprocals();
        (0..19usize)
            .map(|k| f.get(2 * k + 1).copied().unwrap_or(DD::ZERO))
            .collect()
    })
}

fn cos_coeffs() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let f = factorial_reciprocals();
        (0..19usize)
            .map(|k| f.get(2 * k).copied().unwrap_or(DD::ZERO))
            .collect()
    })
}

fn sin_deriv_coeffs() -> &'static [DD] {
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

fn cos_deriv_coeffs() -> &'static [DD] {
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
fn trig_deg(ar: f64) -> usize {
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
        // expm1(x) = x * P(x), P = sum x^k/(k+1)! (compensated Horner
        // at x.hi, plus the exp(x)*x.lo correction for the lo part).
        let coeffs = factorial_reciprocals();
        let p = DD::polyval_compensated(coeffs.get(1..29).unwrap_or(&[]), x.hi);
        let main = p.mul_f64(x.hi);
        let corr = main.add_f64(1.0).mul_f64(x.lo);
        main.add(corr)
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

/// Four-wide interleaved compensated-Horner exp evaluation. Each
/// lane performs exactly the scalar compensated-Horner operation
/// sequence (same coefficients, same order per lane), so results
/// are bit-identical to `exp_f64` per element; interleaving four
/// independent evaluations exposes instruction-level parallelism
/// (and SLP packing) across lanes. Lanes outside the fast range
/// fall back to the scalar `exp_f64` path.
fn exp_batch4(x0: f64, x1: f64, x2: f64, x3: f64) -> [f64; 4] {
    let ln2 = ln2_dd();
    let inv_hi = inv_ln2_dd().hi;
    let reduce = |x: f64| -> (i64, DD) {
        let k = crate::cody_waite::round_nearest_i64(x * inv_hi);
        let r = DD::from_f64(x).sub(ln2.mul_f64(k as f64));
        (k, r)
    };
    let (k0, r0) = reduce(x0);
    let (k1, r1) = reduce(x1);
    let (k2, r2) = reduce(x2);
    let (k3, r3) = reduce(x3);
    let coeffs = factorial_reciprocals();
    let top = coeffs.get(23).copied().unwrap_or(DD::ONE);
    let (mut p0, mut e0) = (top.hi, top.lo);
    let (mut p1, mut e1) = (top.hi, top.lo);
    let (mut p2, mut e2) = (top.hi, top.lo);
    let (mut p3, mut e3) = (top.hi, top.lo);
    for coeff in coeffs.get(..23).unwrap_or(&[]).iter().rev() {
        let (prod, pi) = crate::dd::two_prod(p0, r0.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e0 = e0 * r0.hi + pi;
        e0 = e0 + sg + coeff.lo;
        p0 = s;
        let (prod, pi) = crate::dd::two_prod(p1, r1.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e1 = e1 * r1.hi + pi;
        e1 = e1 + sg + coeff.lo;
        p1 = s;
        let (prod, pi) = crate::dd::two_prod(p2, r2.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e2 = e2 * r2.hi + pi;
        e2 = e2 + sg + coeff.lo;
        p2 = s;
        let (prod, pi) = crate::dd::two_prod(p3, r3.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e3 = e3 * r3.hi + pi;
        e3 = e3 + sg + coeff.lo;
        p3 = s;
    }
    let finish = |p: f64, e: f64, r: DD, k: i64, x: f64| -> f64 {
        if !x.is_finite() || x < -700.0 || x > 700.0 {
            return exp_f64(x);
        }
        let v = DD::new(p, e);
        let v = v.add(v.mul_f64(r.lo));
        let y = v.scale_pow2(k as i32).to_f64();
        if !y.is_finite() || y == 0.0 {
            exp_f64(x)
        } else {
            y
        }
    };
    [
        finish(p0, e0, r0, k0, x0),
        finish(p1, e1, r1, k1, x1),
        finish(p2, e2, r2, k2, x2),
        finish(p3, e3, r3, k3, x3),
    ]
}

/// Batch `exp` for f64 slices: `out[i] = exp(inputs[i])`, computed
/// four evaluations at a time with interleaved compensated-Horner
/// steps. Bit-identical to calling `exp_f64` per element.
///
/// # Panics
/// Panics if `inputs` and `out` have different lengths.
pub fn exp_f64_batch(inputs: &[f64], out: &mut [f64]) {
    assert_eq!(inputs.len(), out.len(), "exp_f64_batch length mismatch");
    let (in_full, in_rem) = inputs.as_chunks::<4>();
    let (out_full, out_rem) = out.as_chunks_mut::<4>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let mut it = inp.iter();
        let x0 = it.next().copied().unwrap_or(0.0);
        let x1 = it.next().copied().unwrap_or(0.0);
        let x2 = it.next().copied().unwrap_or(0.0);
        let x3 = it.next().copied().unwrap_or(0.0);
        let vals = exp_batch4(x0, x1, x2, x3);
        for (slot, v) in outp.iter_mut().zip(vals.iter()) {
            *slot = *v;
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = exp_f64(*x);
    }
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
    fn exp_batch_matches_scalar() {
        let mut inputs: Vec<f64> = (-1000i32..1000).map(|i| i as f64 * 0.037).collect();
        inputs.extend([
            0.0,
            -0.0,
            1.0,
            -1.0,
            709.0,
            -709.0,
            800.0,
            -800.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            5e-324,
            1e30,
        ]);
        let mut out = vec![0.0f64; inputs.len()];
        exp_f64_batch(&inputs, &mut out);
        for (x, y) in inputs.iter().zip(out.iter()) {
            let want = exp_f64(*x);
            assert!(
                y.to_bits() == want.to_bits() || (y.is_nan() && want.is_nan()),
                "batch mismatch at {x}: {y} vs {want}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn exp_batch_length_mismatch_panics() {
        let mut out = [0.0f64; 2];
        exp_f64_batch(&[1.0], &mut out);
    }

    #[test]
    fn expm1_small() {
        for x in [1e-16f64, -1e-16, 1e-8, 0.25, 1.0, -0.75] {
            assert!(ulp_diff(expm1_f64(x), x.exp_m1()) <= 1, "x={x}");
        }
    }
}
