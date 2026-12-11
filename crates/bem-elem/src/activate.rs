//! Bit-exact `log1p` and the scalar ML activations (sigmoid, log-sigmoid,
//! softplus, SiLU, GELU).
//!
//! Every branch, threshold, and series length below is a fixed constant.
//! Nothing here reads the host libm, the FPU rounding mode beyond the
//! explicit IEEE operations in [`DD`](crate::dd::DD), or the platform.
//!
//! GELU is the exact error-function form
//! `0.5 * x * (1 + erf(x / sqrt(2)))`, never the tanh approximation.
//!
//! # f32 contract
//!
//! The f32 entry points preserve an f32 NaN payload and signed zero, then
//! evaluate the f64 kernel on the promoted value and cast back with a
//! single round-to-nearest-even. That is the double-rounding route both
//! the golden-vector generator (`float(mpmath)` packed as f32) and the
//! exhaustive sweep (`bem_f64(f64::from(x)) as f32`) compare against.

use crate::dd::{ln2_dd, pi_dd, DD};
use crate::erf::erf_dd;
use crate::exp::exp_dd;
use crate::log_pow::ln_dd;

use std::sync::OnceLock;

/// `|x| < 1/16`: `log1p` is the degree-20 series. The first omitted term
/// is below `2^-100` at the bound. Larger `|x|` uses `ln(1 + x)` in
/// double-double (exact `1 + x`, then [`ln_dd`]).
const LOG1P_SERIES_MAX: f64 = 0.0625;
/// Terms retained in the small-`x` series, counting the leading `x`.
const LOG1P_SERIES_TERMS: i32 = 20;

/// `sigmoid(x) = 1` for `x >= 40`. `exp(-40) < 2^-57 < 0.5 ulp(1)`.
const SIGMOID_ONE: f64 = 40.0;
/// `sigmoid(x) = +0` for `x <= -750`, the same cutoff as [`exp_dd`].
const SIGMOID_ZERO: f64 = -750.0;

/// `softplus(x) = x` for `x >= 40`. `log1p(exp(-x))` is below half an ulp of `x`.
const SOFTPLUS_LINEAR: f64 = 40.0;

/// `gelu(x) = x` for `x >= 10`. The `erfc` correction is far below half an ulp.
const GELU_LINEAR: f64 = 10.0;
/// `gelu(x) = -0` for `x <= -50`. The true value has already flushed to `-0`
/// by `x ≈ -38.58`; the formula path covers the open interval above this.
const GELU_FLUSH: f64 = -50.0;
/// `|x / sqrt(2)| <= 4` uses the erf series. Past that, an erfc continued
/// fraction (the erf series has cancelled away the bits we need).
const GELU_ERF_Z: f64 = 4.0;

/// `1/sqrt(2) = sqrt(2)/2`, from the integer-seeded square root.
fn inv_sqrt2() -> DD {
    static V: OnceLock<DD> = OnceLock::new();
    *V.get_or_init(|| DD::from_f64(2.0).sqrt().scale_pow2(-1))
}

fn sqrt_pi() -> DD {
    static V: OnceLock<DD> = OnceLock::new();
    *V.get_or_init(|| pi_dd().sqrt())
}

fn sqrt_2pi() -> DD {
    static V: OnceLock<DD> = OnceLock::new();
    *V.get_or_init(|| pi_dd().mul_f64(2.0).sqrt())
}

fn nan() -> DD {
    DD {
        hi: f64::NAN,
        lo: 0.0,
    }
}

fn neg_zero() -> DD {
    DD { hi: -0.0, lo: 0.0 }
}

/// Nearest integer, ties to even, for a non-negative value below `2^53`.
///
/// `f64::floor` of an integer-scale value is a single IEEE operation (the
/// same one `exp2` already uses). The parity test is an integer cast of a
/// value that is already an exact integer in this range.
fn round_ties_even_nonneg(x: f64) -> f64 {
    let f = x.floor();
    let diff = x - f;
    // Ties (diff == 0.5) step up only when `f` is odd, so the result is even.
    if diff > 0.5 || (diff == 0.5 && (f as u64) & 1 == 1) {
        f + 1.0
    } else {
        f
    }
}

/// `log1p(x) = ln(1 + x)` on a double-double argument.
pub(crate) fn log1p_dd(x: DD) -> DD {
    if x.hi.is_nan() {
        return nan();
    }
    // Signed zero must survive the series: `(-0)*(-0)` would become `+0`.
    if x.hi == 0.0 && x.lo == 0.0 {
        return x;
    }
    if x.hi.is_infinite() {
        return if x.hi.is_sign_positive() { x } else { nan() };
    }
    if x.hi < -1.0 || (x.hi == -1.0 && x.lo < 0.0) {
        return nan();
    }
    if x.hi == -1.0 && x.lo == 0.0 {
        return DD {
            hi: f64::NEG_INFINITY,
            lo: 0.0,
        };
    }
    if x.hi.abs() < LOG1P_SERIES_MAX {
        // term_k = (-1)^(k+1) * x^k / k, built as term *= -x * (k-1)/k.
        let mut term = x;
        let mut total = x;
        let neg = x.neg();
        for k in 2..=LOG1P_SERIES_TERMS {
            let coef = (k - 1) as f64 / k as f64;
            term = term.mul(neg).mul_f64(coef);
            total = total.add(term);
        }
        return total;
    }
    let s = DD::ONE.add(x);
    if s.hi.is_infinite() {
        return DD::from_f64(f64::INFINITY);
    }
    if s.hi == 0.0 && s.lo == 0.0 {
        return DD {
            hi: f64::NEG_INFINITY,
            lo: 0.0,
        };
    }
    if s.hi < 0.0 {
        return nan();
    }
    ln_dd(s)
}

/// `sigmoid(x) = 1 / (1 + exp(-x))`, split so neither side overflows.
pub(crate) fn sigmoid_dd(x: DD) -> DD {
    if x.hi.is_nan() {
        return nan();
    }
    if x.hi >= SIGMOID_ONE {
        return DD::ONE;
    }
    if x.hi <= SIGMOID_ZERO {
        return DD::ZERO;
    }
    if x.hi >= 0.0 {
        // 1 / (1 + exp(-x))
        let e = exp_dd(x.neg());
        DD::ONE.div(DD::ONE.add(e))
    } else {
        // exp(x) / (1 + exp(x))
        let e = exp_dd(x);
        e.div(DD::ONE.add(e))
    }
}

/// `softplus(x) = ln(1 + exp(x))`.
///
/// For `x > 0` this is `x + log1p(exp(-x))`, so a large positive argument
/// never asks `exp` for a value past the linear threshold.
pub(crate) fn softplus_dd(x: DD) -> DD {
    if x.hi.is_nan() {
        return nan();
    }
    if x.hi >= SOFTPLUS_LINEAR {
        return x;
    }
    if x.hi > 0.0 {
        x.add(log1p_dd(exp_dd(x.neg())))
    } else {
        log1p_dd(exp_dd(x))
    }
}

/// `log_sigmoid(x) = ln(sigmoid(x)) = -softplus(-x)`.
pub(crate) fn log_sigmoid_dd(x: DD) -> DD {
    softplus_dd(x.neg()).neg()
}

/// `silu(x) = x * sigmoid(x)`. Signed zero is preserved.
pub(crate) fn silu_dd(x: DD) -> DD {
    if x.hi.is_nan() {
        return nan();
    }
    if x.hi == 0.0 && x.lo == 0.0 {
        return x;
    }
    if x.hi >= SIGMOID_ONE {
        return x;
    }
    if x.hi <= SIGMOID_ZERO {
        return neg_zero();
    }
    x.mul(sigmoid_dd(x))
}

/// Continued-fraction depth for `erfc`. Fixed per bin; each depth was
/// checked against an 80-digit `erfc` so the truncated tail sits well
/// below an f64 ulp for every `z > 4` in that bin.
fn erfc_depth(z_hi: f64) -> usize {
    if z_hi >= 12.0 {
        24
    } else if z_hi >= 8.0 {
        28
    } else if z_hi >= 6.0 {
        50
    } else {
        80
    }
}

/// Denominator `f` of `erfc(z) = exp(-z^2) / (sqrt(pi) * f)`,
/// `f = z + (1/2)/(z + (2/2)/(z + ...))`, evaluated backwards.
fn erfc_cf_denom(z: DD) -> DD {
    let n = erfc_depth(z.hi);
    let mut f = z;
    for m in (1..=n).rev() {
        f = z.add(DD::from_f64((m as f64) * 0.5).div(f));
    }
    f
}

/// `erfc(z)` for `z > 4` (the moderate positive-GELU correction).
fn erfc_moderate(z: DD) -> DD {
    let e = exp_dd(z.mul(z).neg());
    e.div(sqrt_pi().mul(erfc_cf_denom(z)))
}

/// `|gelu(x)|` for `x < 0`, `z = -x/sqrt(2) > 4`, scaled through `exp`
/// so the subnormal tail (around `x ≈ -38`) is not flushed early.
///
/// `y = -z^2 = k·ln2 + r` with `k` rounded ties-to-even, `er = exp(r)`,
/// magnitude `z·er / (sqrt(2π)·f) · 2^k`. Subnormal results
/// (`k < -1022`) are rounded to an integer multiple of `2^-1074`.
fn gelu_negative_tail(z: DD) -> f64 {
    let y = z.mul(z).neg();
    let k = crate::cody_waite::round_nearest_i64(y.hi / ln2_dd().hi) as i32;
    let r = y.sub(ln2_dd().mul_f64(f64::from(k)));
    let er = exp_dd(r);
    let f = erfc_cf_denom(z);
    let mag = z.mul(er).div(sqrt_2pi().mul(f));
    if k >= -1022 {
        return mag.scale_pow2(k).to_f64();
    }
    // Shift onto an integer count of f64 subnormal steps (2^-1074).
    let shift = k + 1074;
    let scaled = mag.scale_pow2(shift).to_f64();
    let n = round_ties_even_nonneg(scaled);
    DD::from_f64(n).scale_pow2(-1074).to_f64()
}

/// `gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))`.
pub(crate) fn gelu_dd(x: DD) -> DD {
    if x.hi.is_nan() {
        return nan();
    }
    if x.hi >= GELU_LINEAR {
        return x;
    }
    if x.hi <= GELU_FLUSH {
        return neg_zero();
    }
    if x.hi == 0.0 && x.lo == 0.0 {
        return x;
    }
    let z = x.mul(inv_sqrt2());
    if z.hi.abs() <= GELU_ERF_Z {
        return x.mul_f64(0.5).mul(DD::ONE.add(erf_dd(z)));
    }
    if z.hi > 0.0 {
        let c = erfc_moderate(z);
        return x.sub(x.mul_f64(0.5).mul(c));
    }
    // Negative tail returns an f64 (the subnormal rounding is part of the
    // result). Wrapping it back into a DD preserves the sign of zero.
    DD::from_f64(-gelu_negative_tail(z.neg()))
}

fn f64_of(x: f64, kernel: fn(DD) -> DD) -> f64 {
    if x.is_nan() {
        return x;
    }
    kernel(DD::from_f64(x)).to_f64()
}

fn f32_of(x: f32, kernel: fn(f64) -> f64) -> f32 {
    if x.is_nan() {
        return x;
    }
    kernel(f64::from(x)) as f32
}

/// `ln(1 + x)`. `log1p(-0) = -0`, `log1p(-1) = -∞`, `x < -1` is NaN.
pub fn log1p_f64(x: f64) -> f64 {
    f64_of(x, log1p_dd)
}

/// f32 [`log1p_f64`], one final cast. See the module docs.
pub fn log1p_f32(x: f32) -> f32 {
    f32_of(x, log1p_f64)
}

/// `1 / (1 + exp(-x))`. Saturates to `1` at `+40` and to `+0` at `-750`.
pub fn sigmoid_f64(x: f64) -> f64 {
    f64_of(x, sigmoid_dd)
}

/// f32 [`sigmoid_f64`], one final cast.
pub fn sigmoid_f32(x: f32) -> f32 {
    f32_of(x, sigmoid_f64)
}

/// `ln(sigmoid(x)) = -softplus(-x)`. `+∞` gives `-0`, `-∞` gives `-∞`.
pub fn log_sigmoid_f64(x: f64) -> f64 {
    f64_of(x, log_sigmoid_dd)
}

/// f32 [`log_sigmoid_f64`], one final cast.
pub fn log_sigmoid_f32(x: f32) -> f32 {
    f32_of(x, log_sigmoid_f64)
}

/// `ln(1 + exp(x))`. Linear (`softplus(x) = x`) for `x >= 40`.
pub fn softplus_f64(x: f64) -> f64 {
    f64_of(x, softplus_dd)
}

/// f32 [`softplus_f64`], one final cast.
pub fn softplus_f32(x: f32) -> f32 {
    f32_of(x, softplus_f64)
}

/// `x * sigmoid(x)`. Signed zero in, signed zero out. `-∞` gives `-0`.
pub fn silu_f64(x: f64) -> f64 {
    f64_of(x, silu_dd)
}

/// f32 [`silu_f64`], one final cast.
pub fn silu_f32(x: f32) -> f32 {
    f32_of(x, silu_f64)
}

/// `0.5 * x * (1 + erf(x / sqrt(2)))`. Linear for `x >= 10`; `-0` for
/// `x <= -50` and for `-∞`.
pub fn gelu_f64(x: f64) -> f64 {
    f64_of(x, gelu_dd)
}

/// f32 [`gelu_f64`], one final cast.
pub fn gelu_f32(x: f32) -> f32 {
    f32_of(x, gelu_f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(x: f64) -> u64 {
        x.to_bits()
    }

    #[test]
    fn log1p_specials() {
        assert!(log1p_f64(f64::NAN).is_nan());
        assert_eq!(bits(log1p_f64(0.0)), bits(0.0));
        assert_eq!(bits(log1p_f64(-0.0)), bits(-0.0));
        assert_eq!(log1p_f64(f64::INFINITY), f64::INFINITY);
        assert!(log1p_f64(f64::NEG_INFINITY).is_nan());
        assert_eq!(log1p_f64(-1.0), f64::NEG_INFINITY);
        assert!(log1p_f64(-1.0 - f64::EPSILON).is_nan());
        assert!(log1p_f64(-2.0).is_nan());
        let sub = f64::from_bits(1);
        assert_eq!(bits(log1p_f64(sub)), bits(sub));
        assert_eq!(bits(log1p_f64(-sub)), bits(-sub));
        // The two-term Taylor sum is an exact midpoint here; the cubic
        // term breaks the tie toward the more negative neighbor.
        let x = -f64::from_bits(0x3cb0_0000_0000_0000); // -2^-52
        assert_eq!(x, -2.0f64.powi(-52));
        assert_ne!(bits(log1p_f64(x)), bits(x));
        assert!(log1p_f64(x) < x);
    }

    #[test]
    fn log1p_matches_ln1p_within_one_ulp() {
        let mut x = -0.99;
        while x < 20.0 {
            let got = log1p_f64(x);
            let want = x.ln_1p();
            // Same-sign finite values: the integer distance of the bit
            // patterns is the ulp distance.
            let ulp = got.to_bits().abs_diff(want.to_bits());
            assert!(
                got.is_sign_negative() == want.is_sign_negative() && ulp <= 1,
                "log1p({x}) = {got} vs ln_1p {want}, Δ={ulp}"
            );
            x += 0.05;
        }
    }

    #[test]
    fn sigmoid_specials() {
        assert!(sigmoid_f64(f64::NAN).is_nan());
        assert_eq!(sigmoid_f64(f64::INFINITY), 1.0);
        assert_eq!(bits(sigmoid_f64(f64::NEG_INFINITY)), bits(0.0));
        assert_eq!(sigmoid_f64(0.0), 0.5);
        assert_eq!(sigmoid_f64(-0.0), 0.5);
        assert_eq!(sigmoid_f64(40.0), 1.0);
        assert_eq!(sigmoid_f64(80.0), 1.0);
        assert_eq!(bits(sigmoid_f64(-750.0)), bits(0.0));
        assert_eq!(bits(sigmoid_f64(-800.0)), bits(0.0));
        // Just inside the saturation cutoffs the value is not yet the limit.
        assert!(sigmoid_f64(37.0) < 1.0);
        assert!(sigmoid_f64(-745.0) > 0.0);
    }

    #[test]
    fn softplus_and_log_sigmoid_specials() {
        assert!(softplus_f64(f64::NAN).is_nan());
        assert_eq!(softplus_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(bits(softplus_f64(f64::NEG_INFINITY)), bits(0.0));
        let ln2 = crate::log_pow::ln_f64(2.0);
        assert_eq!(bits(softplus_f64(0.0)), bits(ln2));
        assert_eq!(bits(softplus_f64(-0.0)), bits(ln2));
        assert_eq!(softplus_f64(40.0), 40.0);
        assert_eq!(softplus_f64(100.0), 100.0);

        assert!(log_sigmoid_f64(f64::NAN).is_nan());
        assert_eq!(bits(log_sigmoid_f64(f64::INFINITY)), bits(-0.0));
        assert_eq!(log_sigmoid_f64(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(bits(log_sigmoid_f64(0.0)), bits(-ln2));
        assert_eq!(log_sigmoid_f64(40.0), -softplus_f64(-40.0));
    }

    #[test]
    fn silu_specials() {
        assert!(silu_f64(f64::NAN).is_nan());
        assert_eq!(bits(silu_f64(0.0)), bits(0.0));
        assert_eq!(bits(silu_f64(-0.0)), bits(-0.0));
        assert_eq!(silu_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(bits(silu_f64(f64::NEG_INFINITY)), bits(-0.0));
        assert_eq!(silu_f64(40.0), 40.0);
        assert_eq!(silu_f64(100.0), 100.0);
        assert_eq!(bits(silu_f64(-750.0)), bits(-0.0));
        assert_eq!(bits(silu_f64(-800.0)), bits(-0.0));
        let x = f32::from_bits(1);
        assert_eq!(
            silu_f32(x).to_bits(),
            (silu_f64(f64::from(x)) as f32).to_bits()
        );
        assert_eq!(
            silu_f32(-x).to_bits(),
            (silu_f64(f64::from(-x)) as f32).to_bits()
        );
    }

    #[test]
    fn gelu_specials() {
        assert!(gelu_f64(f64::NAN).is_nan());
        assert_eq!(bits(gelu_f64(0.0)), bits(0.0));
        assert_eq!(bits(gelu_f64(-0.0)), bits(-0.0));
        assert_eq!(gelu_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(bits(gelu_f64(f64::NEG_INFINITY)), bits(-0.0));
        assert_eq!(gelu_f64(10.0), 10.0);
        assert_eq!(gelu_f64(100.0), 100.0);
        assert_eq!(bits(gelu_f64(-50.0)), bits(-0.0));
        assert_eq!(bits(gelu_f64(-40.0)), bits(-0.0));
        assert_eq!(bits(gelu_f64(-100.0)), bits(-0.0));
        // Still a nonzero subnormal just above the flush-to-zero point.
        let near = gelu_f64(-38.0);
        assert!(near.is_sign_negative() && near != 0.0, "{near}");
        let x = f32::from_bits(1);
        assert_eq!(
            gelu_f32(x).to_bits(),
            (gelu_f64(f64::from(x)) as f32).to_bits()
        );
    }

    #[test]
    fn f32_matches_f64_cast_on_edge_patterns() {
        let patterns: [u32; 8] = [
            0x0000_0001,
            0x8000_0001,
            0x0000_0000,
            0x8000_0000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
            0x7f7f_ffff,
        ];
        for b in patterns {
            let x = f32::from_bits(b);
            for (got, via) in [
                (log1p_f32(x), log1p_f64(f64::from(x)) as f32),
                (sigmoid_f32(x), sigmoid_f64(f64::from(x)) as f32),
                (log_sigmoid_f32(x), log_sigmoid_f64(f64::from(x)) as f32),
                (softplus_f32(x), softplus_f64(f64::from(x)) as f32),
                (silu_f32(x), silu_f64(f64::from(x)) as f32),
                (gelu_f32(x), gelu_f64(f64::from(x)) as f32),
            ] {
                if x.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), via.to_bits(), "{b:08x}");
                }
            }
        }
    }

    #[test]
    fn f32_nan_payload_survives() {
        let x = f32::from_bits(0x7f80_1234);
        assert_eq!(log1p_f32(x).to_bits(), x.to_bits());
        assert_eq!(sigmoid_f32(x).to_bits(), x.to_bits());
        assert_eq!(gelu_f32(x).to_bits(), x.to_bits());
        assert_eq!(silu_f32(x).to_bits(), x.to_bits());
        assert_eq!(softplus_f32(x).to_bits(), x.to_bits());
        assert_eq!(log_sigmoid_f32(x).to_bits(), x.to_bits());
    }
}
