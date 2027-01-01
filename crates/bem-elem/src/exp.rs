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

/// `ln2/16384` in DD, cached (exact scaling of `ln2_dd`).
pub(crate) fn ln2_16384_dd() -> DD {
    static V: OnceLock<DD> = OnceLock::new();
    *V.get_or_init(|| ln2_dd().mul_f64(0.00006103515625))
}

/// 16384th-turn factors `exp(j·ln2/16384)`, j = 0..16383, computed
/// once from the series itself. Entries are assembled by binary
/// squaring (`c1^(2^i)` by repeated squaring, then `table[j]` from
/// `table[j without its lowest bit]` times one squaring factor),
/// so each entry's accumulated DD rounding is ~28 multiplies
/// (~2⁻¹⁰¹ relative) rather than ~16384 sequential ones.
pub(crate) fn turns_16384() -> &'static [DD; 16384] {
    static TABLE: OnceLock<[DD; 16384]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let c1 = exp_series(ln2_16384_dd());
        let mut powers = [DD::ONE; 14];
        if let Some(slot) = powers.first_mut() {
            *slot = c1;
        }
        for i in 1..14 {
            let prev = powers.get(i - 1).copied().unwrap_or(DD::ONE);
            if let Some(slot) = powers.get_mut(i) {
                *slot = prev.mul(prev);
            }
        }
        let mut table = [DD::ONE; 16384];
        for j in 1..16384usize {
            let bit = j.trailing_zeros() as usize;
            let prev = table.get(j ^ (1usize << bit)).copied().unwrap_or(DD::ONE);
            let factor = powers.get(bit).copied().unwrap_or(DD::ONE);
            if let Some(slot) = table.get_mut(j) {
                *slot = prev.mul(factor);
            }
        }
        table
    })
}

/// `exp(r)` for the reduced interval `|r| <= ln2/32768 ≈ 2.1e-5` via
/// compensated Horner evaluation at `r.hi` (first omitted term
/// < ~1e-34 at the tier bounds), corrected for the `r.lo` part
/// by the exact factor `exp(r.lo) ~ 1 + r.lo` applied as a DD
/// multiply-add. Total error is a few DD ulps.
#[inline(always)]
pub(crate) fn exp_series(r: DD) -> DD {
    exp_series_at::<{ cfg!(target_feature = "fma") }>(r)
}

#[inline(always)]
pub(crate) fn exp_series_at<const FMA: bool>(r: DD) -> DD {
    // Serial compensated Horner on all targets: measured faster than
    // split/Estrin forms (independent chains hide latency poorly at
    // these operation counts; throughput is flop-bound).
    let coeffs = factorial_reciprocals();
    // Adaptive degree: smallest tier whose first omitted term is
    // < ~1e-34 (absolute) at the tier bound — far below DD epsilon;
    // the smallest tier (the ln2/16384 grid used by exp_dd) is
    // degree 4, omitting ~3.5e-26 (~2^-85 relative; see the
    // accuracy note on exp_f64).
    let ar = r.hi.abs();
    let deg = if ar <= 2.11e-5 {
        4
    } else if ar <= 8.46e-5 {
        7
    } else if ar <= 0.000338 {
        8
    } else if ar <= 0.00135 {
        9
    } else if ar <= 0.00271 {
        10
    } else if ar <= 0.00541 {
        11
    } else if ar <= 0.0217 {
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
    let p = DD::polyval_compensated_qts_at::<FMA>(coeffs.get(..=deg).unwrap_or(&[]), r.hi);
    p.add(p.mul_f64_at::<FMA>(r.lo))
}

/// `exp(x)` in double-double. Finite-input range is the full f64 range:
/// results beyond f64 range saturate to `+inf`/`0` in DD form.
///
/// Picks the FMA or Dekker product at runtime on baseline x86_64 (see
/// `fma_dispatch`). Cached tables call [`exp_dd_impl`] with the
/// compile-time default so their bits stay on the build profile's
/// historical algorithm.
#[inline(always)]
pub(crate) fn exp_dd(x: DD) -> DD {
    crate::fma_dispatch::exp_dd(x)
}

#[inline(always)]
pub(crate) fn exp_dd_impl<const FMA: bool>(x: DD) -> DD {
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
    // Reduction modulo ln2/16384 (finer grid => shorter series);
    // the 16384th-turn remainder is restored from the table.
    let k16384 = crate::cody_waite::round_nearest_i64(x.hi * inv_ln2_dd().hi * 16384.0) as i32;
    let r = x.sub(ln2_16384_dd().mul_f64_at::<FMA>(k16384 as f64));
    let turn = turns_16384()
        .get(k16384.rem_euclid(16384) as usize)
        .copied()
        .unwrap_or(DD::ONE);
    exp_series_at::<FMA>(r)
        .mul_at::<FMA>(turn)
        .scale_pow2(k16384.div_euclid(16384))
}

/// `expm1(x)` in double-double. Uses the direct series near zero so
/// cancellation in `exp(x) - 1` never occurs where it matters.
#[inline(always)]
pub(crate) fn expm1_dd(x: DD) -> DD {
    crate::fma_dispatch::expm1_dd(x)
}

#[inline(always)]
pub(crate) fn expm1_dd_impl<const FMA: bool>(x: DD) -> DD {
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
        let p = DD::polyval_compensated_at::<FMA>(coeffs.get(1..29).unwrap_or(&[]), x.hi);
        let main = p.mul_f64_at::<FMA>(x.hi);
        let corr = main.add_f64(1.0).mul_f64_at::<FMA>(x.lo);
        main.add(corr)
    } else {
        exp_dd_impl::<FMA>(x).sub_f64(1.0)
    }
}

/// `exp2(x)` in double-double.
#[inline(always)]
pub(crate) fn exp2_dd(x: DD) -> DD {
    crate::fma_dispatch::exp2_dd(x)
}

#[inline(always)]
pub(crate) fn exp2_dd_impl<const FMA: bool>(x: DD) -> DD {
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
    let e = exp_dd_impl::<FMA>(frac.mul_at::<FMA>(ln2_dd()));
    e.scale_pow2(k as i32)
}

/// `exp(x)` for f64, correctly rounded except for inputs whose true
/// result lies within ~2^-85 relative of a rounding midpoint
/// (degree-4 truncation on the ln2/16384 grid dominates the error).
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
    crate::quick::exp_f64_quick_or_dd(x)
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
    if let Some(y) = crate::quick_f32::try_exp_f32(x) {
        return y;
    }
    exp_dd(DD::from_f64(f64::from(x))).to_f32()
}

/// `expm1(x)` for f64.
pub fn expm1_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return x; // preserve signed zero: expm1(-0) = -0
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
    if x == 0.0 {
        return x; // preserve signed zero: expm1(-0) = -0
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
