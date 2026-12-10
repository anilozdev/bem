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

/// Sixteenth-turn factors `exp(j·ln2/16)`, j = 0..15, computed
/// once from the series itself (repeated DD multiplication by
/// the `j = 1` factor, which the series evaluates directly).
fn sixteenth_turns() -> &'static [DD; 16] {
    static TABLE: OnceLock<[DD; 16]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let c1 = exp_series(ln2_dd().mul_f64(0.0625));
        let mut table = [DD::ONE; 16];
        for j in 1..16 {
            let prev = table.get(j - 1).copied().unwrap_or(DD::ONE);
            if let Some(slot) = table.get_mut(j) {
                *slot = prev.mul(c1);
            }
        }
        table
    })
}

/// `exp(r)` for the reduced interval `|r| <= ln2/32 ≈ 0.022` via
/// compensated Horner evaluation at `r.hi` (first omitted term
/// < ~1e-34 at the tier bounds), corrected for the `r.lo` part
/// by the exact factor `exp(r.lo) ~ 1 + r.lo` applied as a DD
/// multiply-add. Total error is a few DD ulps.
pub(crate) fn exp_series(r: DD) -> DD {
    // Serial compensated Horner on all targets: measured faster than
    // the Estrin-compensated form (independent chains hide latency
    // poorly at these operation counts; throughput is flop-bound).
    let coeffs = factorial_reciprocals();
    // Adaptive degree: smallest tier whose first omitted term is
    // < ~1e-34 (absolute) at the tier bound — far below DD epsilon.
    let ar = r.hi.abs();
    let deg = if ar <= 0.0217 {
        13
    } else if ar <= 0.0434 {
        15
    } else if ar <= 0.0866 {
        17
    } else if ar <= 0.1733 {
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
    // Reduction modulo ln2/16 (finer grid => shorter series);
    // the sixteenth-turn remainder is restored from the table.
    let k16 = crate::cody_waite::round_nearest_i64(x.hi * inv_ln2_dd().hi * 16.0) as i32;
    let r = x.sub(ln2_dd().mul_f64(0.0625).mul_f64(k16 as f64));
    let turn = sixteenth_turns()
        .get(k16.rem_euclid(16) as usize)
        .copied()
        .unwrap_or(DD::ONE);
    exp_series(r).mul(turn).scale_pow2(k16.div_euclid(16))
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
