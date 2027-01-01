//! Logarithms, powers, and square root.
//!
//! `ln` uses exact exponent extraction plus an atanh series in
//! double-double on `[sqrt(1/2), sqrt(2))`. General `pow` composes
//! `exp(y * ln(x))` in double-double; small integer exponents use binary
//! exponentiation in double-double. `sqrt` delegates to the hardware
//! instruction, which IEEE 754 mandates be correctly rounded.

use crate::dd::{ln2_dd, DD};
use crate::exp::exp_dd;

const SQRT2: f64 = std::f64::consts::SQRT_2;

/// Cached DD reciprocals `1/(2k+1)` for the Horner atanh form.
pub(crate) fn odd_reciprocals() -> &'static [DD] {
    static TABLE: std::sync::OnceLock<Vec<DD>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (0..64u64)
            .map(|k| DD::ONE.div_f64((2 * k + 1) as f64))
            .collect()
    })
}

/// Derivative coefficients `(k+1)/(2k+3)` for the atanh Horner form.
pub(crate) fn odd_deriv_coeffs() -> &'static [DD] {
    static TABLE: std::sync::OnceLock<Vec<DD>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let c = odd_reciprocals();
        (0..30usize)
            .map(|k| {
                c.get(k + 1)
                    .copied()
                    .unwrap_or(DD::ZERO)
                    .mul_f64((k + 1) as f64)
            })
            .collect()
    })
}

/// `2*atanh(z)` via compensated Horner in `w = z^2` (non-FMA targets;
/// `|z| <= 0.172` after range reduction, so `w <= 0.0295` and 20 terms
/// leave a tail < 6e-33 in `P` — ~0.5 DD ulp, and ≤2e-33 absolute in
/// `ln(m)` after the `2z` factor), with the derivative correction
/// for `w.lo`.
#[inline(always)]
fn atanh_horner_two<const FMA: bool>(z: DD) -> DD {
    let w = z.mul_at::<FMA>(z);
    let coeffs = odd_reciprocals();
    // Adaptive degree by w (tail < ~6e-33 in P at each bound).
    let aw = w.hi.abs();
    let deg = if aw <= 3.0e-5 {
        7
    } else if aw <= 0.000117 {
        8
    } else if aw <= 0.0018 {
        12
    } else if aw <= 0.0074 {
        15
    } else if aw <= 0.0169 {
        18
    } else {
        20
    };
    let p = DD::polyval_compensated_qts_at::<FMA>(coeffs.get(..deg).unwrap_or(&[]), w.hi);
    let dp = DD::from_f64(crate::trig_series::polyval_f64(
        odd_deriv_coeffs().get(..deg - 1).unwrap_or(&[]),
        w.hi,
    ));
    let p2 = p.add(dp.mul_f64_at::<FMA>(w.lo));
    p2.mul_at::<FMA>(z).mul_f64_at::<FMA>(2.0)
}

/// Geometric mantissa table for ln: grid points `2^(j/32)`,
/// j = −16..16, with their DD logs and boundary thresholds
/// (f64 midpoints in log scale) for nearest-point selection.
#[allow(dead_code)] // split fields are read only by simd_ln (AVX-512)
pub(crate) struct LnTable {
    ln: [DD; 33],
    m1: [DD; 33],
    thresh: [f64; 32],
    // Split hi/lo components for vector gathers in simd_ln.
    pub(crate) ln_hi: [f64; 33],
    pub(crate) ln_lo: [f64; 33],
    pub(crate) m1_hi: [f64; 33],
    pub(crate) m1_lo: [f64; 33],
}

pub(crate) fn ln_table() -> &'static LnTable {
    static TABLE: std::sync::OnceLock<LnTable> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut ln = [DD::ZERO; 33];
        let mut m1 = [DD::ONE; 33];
        for (idx, slot) in ln.iter_mut().enumerate() {
            let frac = (idx as i32 - 16) as f64 * 0.03125;
            *slot = ln2_dd().mul_f64(frac);
        }
        for (idx, slot) in m1.iter_mut().enumerate() {
            let l = ln.get(idx).copied().unwrap_or(DD::ZERO);
            // Compile-time product, not the runtime tier: the table is
            // process-global and must not depend on which tier first touched it.
            *slot = crate::exp::exp_dd_impl::<{ cfg!(target_feature = "fma") }>(l);
        }
        let mut thresh = [0.0f64; 32];
        for (idx, slot) in thresh.iter_mut().enumerate() {
            let frac = (idx as i32 - 16) as f64 * 0.03125 + 0.015625;
            *slot =
                crate::exp::exp_dd_impl::<{ cfg!(target_feature = "fma") }>(ln2_dd().mul_f64(frac))
                    .to_f64();
        }
        let mut ln_hi = [0.0f64; 33];
        let mut ln_lo = [0.0f64; 33];
        let mut m1_hi = [0.0f64; 33];
        let mut m1_lo = [0.0f64; 33];
        for idx in 0..33 {
            if let (Some(lh), Some(ll)) = (ln_hi.get_mut(idx), ln_lo.get_mut(idx)) {
                let v = ln.get(idx).copied().unwrap_or(DD::ZERO);
                *lh = v.hi;
                *ll = v.lo;
            }
            if let (Some(mh), Some(ml)) = (m1_hi.get_mut(idx), m1_lo.get_mut(idx)) {
                let v = m1.get(idx).copied().unwrap_or(DD::ONE);
                *mh = v.hi;
                *ml = v.lo;
            }
        }
        LnTable {
            ln,
            m1,
            thresh,
            ln_hi,
            ln_lo,
            m1_hi,
            m1_lo,
        }
    })
}

/// `ln(x)` in double-double for finite `x > 0`.
#[inline(always)]
pub(crate) fn ln_dd(x: DD) -> DD {
    crate::fma_dispatch::ln_dd(x)
}

#[inline(always)]
pub(crate) fn ln_dd_impl<const FMA: bool>(x: DD) -> DD {
    let mut d = x;
    let mut adj: i32 = 0;
    // Normalise subnormal hi (inputs are normally from_f64, so this loop
    // runs at most a few times; it also handles DD values from pow paths).
    while ((d.hi.to_bits() >> 52) & 0x7ff) == 0 && d.hi != 0.0 {
        d = d.scale_pow2(52);
        adj += 52;
        if adj > 1200 {
            break;
        }
    }
    let bits = d.hi.to_bits();
    let field = ((bits >> 52) & 0x7ff) as i32;
    let e_raw = field - 1023;
    let m_hi = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    let mut m = DD::new(m_hi, crate::dd::mul_pow2(d.lo, -e_raw));
    let mut e = e_raw - adj;
    if m.hi > SQRT2 {
        m = m.scale_pow2(-1);
        e += 1;
    }
    // ln(m) = ln(m1) + 2*atanh((m-m1)/(m+m1)) with m1 the nearest
    // geometric grid point (32nd-roots of two): |z| ≤ ~0.011, so
    // the atanh series needs only ~7-8 terms. One division total:
    // (m-m1)/(m+m1) equals (m2-1)/(m2+1) for m2 = m/m1.
    let table = ln_table();
    let idx = table.thresh.partition_point(|&t| m.hi >= t);
    let ln1 = table.ln.get(idx).copied().unwrap_or(DD::ZERO);
    let m1 = table.m1.get(idx).copied().unwrap_or(DD::ONE);
    let z = m.sub(m1).div_compensated_at::<FMA>(m.add(m1));
    atanh_horner_two::<FMA>(z)
        .add(ln1)
        .add(ln2_dd().mul_f64_at::<FMA>(e as f64))
}

/// `log2(x)` in double-double for finite `x > 0`.
#[inline(always)]
pub(crate) fn log2_dd(x: DD) -> DD {
    crate::fma_dispatch::log2_dd(x)
}

#[inline(always)]
pub(crate) fn log2_dd_impl<const FMA: bool>(x: DD) -> DD {
    ln_dd_impl::<FMA>(x).div_at::<FMA>(ln2_dd())
}

fn is_integer(y: f64) -> bool {
    y.is_finite() && y.fract() == 0.0
}

fn is_odd_integer(y: f64) -> bool {
    if !is_integer(y) {
        return false;
    }
    let a = y.abs();
    if a >= 4503599627370496.0 {
        return false; // >= 2^52: every f64 here is an even integer
    }
    ((a as i64) & 1) == 1
}

fn pow_int_dd(base: DD, exp: i64) -> DD {
    if exp == 0 {
        return DD::ONE;
    }
    let neg = exp < 0;
    let mut n = exp.unsigned_abs();
    let mut result = DD::ONE;
    let mut b = base;
    while n > 0 {
        if n & 1 == 1 {
            result = result.mul(b);
        }
        n >>= 1;
        if n > 0 {
            b = b.mul(b);
        }
    }
    if neg {
        // Reciprocal of an overflowed power is signed zero; of an
        // underflowed-to-zero power is signed infinity. (Without
        // these guards the DD division propagates inf/NaN terms
        // from the overflowed/underflowed result pair.)
        if !result.hi.is_finite() {
            return DD {
                hi: if result.hi < 0.0 { -0.0 } else { 0.0 },
                lo: 0.0,
            };
        }
        if result.hi == 0.0 {
            return DD {
                hi: if result.hi.is_sign_negative() {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                },
                lo: 0.0,
            };
        }
        DD::ONE.div(result)
    } else {
        result
    }
}

/// Core power evaluation in DD. Caller handles the IEEE special cases;
/// here `x` is finite, nonzero, and `y` finite. Negative `x` requires an
/// integer `y` (checked by callers).
fn pow_dd(x: f64, y: f64) -> DD {
    if is_integer(y) && y.abs() <= 10000.0 {
        return pow_int_dd(DD::from_f64(x), y as i64);
    }
    let mag = exp_dd(ln_dd(DD::from_f64(x.abs())).mul(DD::from_f64(y)));
    if x < 0.0 && is_odd_integer(y) {
        mag.neg()
    } else {
        mag
    }
}

/// Shared special-case handling on f64 values; returns `Some(result)` in
/// DD form if a special case applies.
fn pow_special(x: f64, y: f64) -> Option<DD> {
    if y == 0.0 {
        return Some(DD::ONE);
    }
    if x == 1.0 {
        return Some(DD::ONE);
    }
    if x.is_nan() || y.is_nan() {
        return Some(DD {
            hi: f64::NAN,
            lo: 0.0,
        });
    }
    if x == 0.0 {
        let odd = x.is_sign_negative() && is_odd_integer(y);
        if y > 0.0 {
            return Some(DD {
                hi: if odd { -0.0 } else { 0.0 },
                lo: 0.0,
            });
        }
        // y < 0
        return Some(DD {
            hi: if odd {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            },
            lo: 0.0,
        });
    }
    if x < 0.0 && !is_integer(y) {
        return Some(DD {
            hi: f64::NAN,
            lo: 0.0,
        });
    }
    None
}

/// `ln(x)` for f64.
pub fn ln_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 1.0 {
        return 0.0;
    }
    if let Some(y) = crate::quick::try_ln_f64(x) {
        return y;
    }
    ln_dd(DD::from_f64(x)).to_f64()
}

/// `ln(x)` for f32.
pub fn ln_f32(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    if x == 1.0 {
        return 0.0;
    }
    if let Some(y) = crate::quick_f32::try_ln_f32(x) {
        return y;
    }
    ln_dd(DD::from_f64(f64::from(x))).to_f32()
}

/// `log2(x)` for f64.
pub fn log2_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    log2_dd(DD::from_f64(x)).to_f64()
}

/// `log2(x)` for f32.
pub fn log2_f32(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    log2_dd(DD::from_f64(f64::from(x))).to_f32()
}

/// `pow(x, y)` for f64 following IEEE/C99 special-case rules.
pub fn pow_f64(x: f64, y: f64) -> f64 {
    if let Some(special) = pow_special(x, y) {
        return special.to_f64();
    }
    pow_dd(x, y).to_f64()
}

/// `pow(x, y)` for f32, computed in double-double then rounded once.
pub fn pow_f32(x: f32, y: f32) -> f32 {
    let (xf, yf) = (f64::from(x), f64::from(y));
    if let Some(special) = pow_special(xf, yf) {
        return special.to_f32();
    }
    pow_dd(xf, yf).to_f32()
}

/// `sqrt(x)` for f64. IEEE 754 requires the hardware square root to be
/// correctly rounded, so this delegates to it directly.
pub fn sqrt_f64(x: f64) -> f64 {
    x.sqrt()
}

/// `sqrt(x)` for f32 (IEEE-correctly-rounded hardware operation).
pub fn sqrt_f32(x: f32) -> f32 {
    x.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp_diff(a: f64, b: f64) -> i64 {
        (a.to_bits() as i64 - b.to_bits() as i64).abs()
    }

    #[test]
    fn ln_known_values() {
        assert_eq!(ln_f64(1.0).to_bits(), 0.0f64.to_bits());
        assert!((ln_f64(2.0) - std::f64::consts::LN_2).abs() < 1e-16);
        assert_eq!(ln_f64(0.0), f64::NEG_INFINITY);
        assert!(ln_f64(-1.0).is_nan());
        assert!((log2_f64(1024.0) - 10.0).abs() < 1e-13);
        assert_eq!(log2_f32(8.0), 3.0);
        assert_eq!(ln_f32(1.0).to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn ln_matches_std() {
        for i in 1..400 {
            let x = (i as f64) * 0.0137 + 1e-6;
            assert!(ulp_diff(ln_f64(x), x.ln()) <= 1, "ln({x})");
            assert!(ulp_diff(log2_f64(x), x.log2()) <= 1, "log2({x})");
            let x32 = x as f32;
            assert!(
                (ln_f32(x32).to_bits() as i64 - x32.ln().to_bits() as i64).abs() <= 1,
                "ln_f32({x32})"
            );
        }
        // Wide dynamic range.
        for x in [1e-300f64, 1e30, 5e-324, 1.7976931348623157e308] {
            assert!(ulp_diff(ln_f64(x), x.ln()) <= 1, "ln({x})");
        }
    }

    #[test]
    fn sqrt_correct() {
        assert_eq!(sqrt_f64(2.0).to_bits(), std::f64::consts::SQRT_2.to_bits());
        assert_eq!(sqrt_f32(2.0).to_bits(), std::f32::consts::SQRT_2.to_bits());
        assert!(sqrt_f64(-1.0).is_nan());
        assert_eq!(sqrt_f64(f64::INFINITY), f64::INFINITY);
    }

    #[test]
    fn pow_special_cases() {
        assert_eq!(pow_f64(0.0, 0.0), 1.0);
        assert_eq!(pow_f64(1.0, f64::NAN), 1.0);
        assert_eq!(pow_f64(f64::INFINITY, 0.0), 1.0);
        assert!(pow_f64(-2.0, 0.5).is_nan());
        assert_eq!(pow_f64(-0.0, 3.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(pow_f64(-0.0, 2.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(pow_f64(0.0, -2.0), f64::INFINITY);
        assert_eq!(pow_f64(-0.0, -3.0), f64::NEG_INFINITY);
        assert_eq!(pow_f32(-0.0f32, 3.0).to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn pow_general() {
        assert_eq!(pow_f64(2.0, 10.0), 1024.0);
        assert_eq!(pow_f64(-2.0, 3.0), -8.0);
        assert_eq!(pow_f64(-2.0, -2.0), 0.25);
        for (x, y) in [(2.0f64, 0.5f64), (3.7, -1.3), (0.125, 2.75), (10.0, -0.25)] {
            assert!(ulp_diff(pow_f64(x, y), x.powf(y)) <= 2, "pow({x},{y})");
        }
        assert!((pow_f32(2.0, 0.5) - std::f32::consts::SQRT_2).abs() < 1e-7);
    }
}
