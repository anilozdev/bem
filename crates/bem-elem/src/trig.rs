//! Trigonometric functions, `tanh`, and `erf`.
//!
//! sin/cos argument reduction: a double-double Cody–Waite fast path
//! (`cody_waite.rs`) handles `|x| <= 2^20` outside a guarded
//! cancellation zone near multiples of π/2; everything else falls back
//! to Payne–Hanek reduction — the exact product `q * (π/2)` formed with
//! big-integer arithmetic at a scale adapted to the argument's
//! exponent (π computed to that many bits by Machin's formula), accurate
//! for finite arguments of any magnitude. Both paths feed the same
//! double-double Taylor kernel below and are bit-identical (tested).

use crate::bigint::{pi_scaled, scaled_to_dd, BigUint};
use crate::cody_waite;
use crate::dd::DD;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Cached `floor((π/2) · 2^w)` shared via `Arc` (no clone/shift of
/// the limb vector on every Payne–Hanek reduction).
fn half_pi_cached(w: usize) -> std::sync::Arc<BigUint> {
    static CACHE: OnceLock<Mutex<HashMap<usize, std::sync::Arc<BigUint>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(v) = cache.lock().unwrap().get(&w) {
        return std::sync::Arc::clone(v);
    }
    let v = std::sync::Arc::new(pi_scaled(w).shr(1));
    cache.lock().unwrap().insert(w, std::sync::Arc::clone(&v));
    v
}

/// Reduce `x >= 0` (finite) modulo π/2: Cody–Waite fast path when it
/// applies, exact Payne–Hanek reduction otherwise. Bit-identical
/// results either way (see `cody_waite` tests).
pub(crate) fn reduce_pi2(x: f64) -> (DD, u64) {
    match cody_waite::try_reduce_pi2(x) {
        Some(reduced) => reduced,
        None => reduce_pi2_payne_hanek(x),
    }
}

/// Payne–Hanek reduction: `x >= 0` (finite) modulo π/2. Returns
/// `(r, q mod 4)` with `r` in `[-π/4, π/4]` as a double-double and
/// `x = q*(π/2) + r`. Uses the allocation-free fixed-array
/// implementation (`payne_fixed.rs`, bit-identical) for
/// `e ≤ 127`; larger exponents keep the big-integer path below.
pub(crate) fn reduce_pi2_payne_hanek(x: f64) -> (DD, u64) {
    if x >= 0.8 {
        if let Some(reduced) = crate::payne_fixed::reduce_fixed(x) {
            return reduced;
        }
    }
    reduce_pi2_payne_hanek_slow(x)
}

/// Original big-integer Payne–Hanek reduction (allocating,
/// mutex-cached π/2), retained for `e > 127` and as the
/// bit-identity oracle for `payne_fixed.rs` in tests.
pub(crate) fn reduce_pi2_payne_hanek_slow(x: f64) -> (DD, u64) {
    debug_assert!(x >= 0.0 && x.is_finite());
    if x < 0.8 {
        return (DD::from_f64(x), 0);
    }
    let bits = x.to_bits();
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    let e = exp_field - 1023;
    // x = M * 2^(e-52), M a 53-bit integer.
    let mantissa: u64 = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    // Working scale: enough absolute bits that the pi truncation error
    // times q (~2^e) stays far below 2^-100.
    let w: usize = (240 + e.max(0)) as usize;
    // X = x * 2^w as an integer.
    let shift = (w as i32 + e - 52) as usize;
    let big_x = BigUint::from_u64(mantissa).shl(shift);
    // half_pi = floor((π/2) * 2^w).
    let half_pi = half_pi_cached(w);
    let (mut q, mut r) = big_x.divmod(&half_pi);
    // Round q to nearest: if 2r >= half_pi, increment q.
    let twice_r = r.mul_small(2);
    if twice_r.cmp_mag(&half_pi) != std::cmp::Ordering::Less {
        q = q.add(&BigUint::one());
        // recompute residual sign below via product comparison
        let prod = q.mul(&half_pi);
        if big_x.cmp_mag(&prod) == std::cmp::Ordering::Less {
            return (scaled_to_dd(&prod.sub(&big_x), true, w), q.low_u64() & 3);
        }
        r = big_x.sub(&prod);
        return (scaled_to_dd(&r, false, w), q.low_u64() & 3);
    }
    (scaled_to_dd(&r, false, w), q.low_u64() & 3)
}

#[inline(always)]
fn sin_series<const FMA: bool>(r: DD) -> DD {
    crate::trig_series::sin_series_compensated::<FMA>(r)
}

#[inline(always)]
fn cos_series<const FMA: bool>(r: DD) -> DD {
    crate::trig_series::cos_series_compensated::<FMA>(r)
}

/// Shared kernel: `(sin, cos)` of the original non-negative argument
/// from its reduction `(r, q)`, where `x = q·(π/2) + r`.
/// Test-only since `sin_dd`/`cos_dd` evaluate just the needed series.
#[cfg(test)]
pub(crate) fn trig_pair_from_reduction(r: DD, q: u64) -> (DD, DD) {
    let s = sin_series::<{ cfg!(target_feature = "fma") }>(r);
    let c = cos_series::<{ cfg!(target_feature = "fma") }>(r);
    match q {
        0 => (s, c),
        1 => (c, s.neg()),
        2 => (s.neg(), c.neg()),
        _ => (c.neg(), s),
    }
}

/// `sin(x)` in double-double for finite f64 `x` (fast reduction path).
/// Evaluates only the series the quadrant actually needs.
#[inline(always)]
pub(crate) fn sin_dd(x: f64) -> DD {
    crate::fma_dispatch::sin_dd(x)
}

#[inline(always)]
pub(crate) fn sin_dd_impl<const FMA: bool>(x: f64) -> DD {
    let sign = x.is_sign_negative();
    let (r, q) = reduce_pi2(x.abs());
    let v = match q {
        0 => sin_series::<FMA>(r),
        1 => cos_series::<FMA>(r),
        2 => sin_series::<FMA>(r).neg(),
        _ => cos_series::<FMA>(r).neg(),
    };
    if sign {
        v.neg()
    } else {
        v
    }
}

/// `sin(x)` forced through Payne–Hanek reduction (bit-identity oracle
/// for the fast path; not used by the public wrappers).
#[cfg(test)]
pub(crate) fn sin_dd_payne_hanek(x: f64) -> DD {
    let sign = x.is_sign_negative();
    let (r, q) = reduce_pi2_payne_hanek_slow(x.abs());
    let (s, _) = trig_pair_from_reduction(r, q);
    if sign {
        s.neg()
    } else {
        s
    }
}

/// `cos(x)` in double-double for finite f64 `x` (fast reduction path).
/// Evaluates only the series the quadrant actually needs.
#[inline(always)]
pub(crate) fn cos_dd(x: f64) -> DD {
    crate::fma_dispatch::cos_dd(x)
}

#[inline(always)]
pub(crate) fn cos_dd_impl<const FMA: bool>(x: f64) -> DD {
    let (r, q) = reduce_pi2(x.abs());
    match q {
        0 => cos_series::<FMA>(r),
        1 => sin_series::<FMA>(r).neg(),
        2 => cos_series::<FMA>(r).neg(),
        _ => sin_series::<FMA>(r),
    }
}

/// `cos(x)` forced through Payne–Hanek reduction (see `sin_dd_payne_hanek`).
#[cfg(test)]
pub(crate) fn cos_dd_payne_hanek(x: f64) -> DD {
    let (r, q) = reduce_pi2_payne_hanek_slow(x.abs());
    trig_pair_from_reduction(r, q).1
}

/// `tanh(x)` in double-double.
#[inline(always)]
pub(crate) fn tanh_dd(x: DD) -> DD {
    crate::fma_dispatch::tanh_dd(x)
}

#[inline(always)]
pub(crate) fn tanh_dd_impl<const FMA: bool>(x: DD) -> DD {
    if x.hi > 20.0 {
        return DD::ONE;
    }
    if x.hi < -20.0 {
        return DD::ONE.neg();
    }
    if x.hi.abs() < 0.5 {
        // tanh(x) = expm1(2x) / (expm1(2x) + 2): no cancellation.
        let e = crate::exp::expm1_dd_impl::<FMA>(x.mul_f64_at::<FMA>(2.0));
        e.div_compensated_at::<FMA>(e.add_f64(2.0))
    } else {
        let e = crate::exp::exp_dd_impl::<FMA>(x.mul_f64_at::<FMA>(2.0));
        e.sub_f64(1.0).div_compensated_at::<FMA>(e.add_f64(1.0))
    }
}

use crate::erf::erf_dd;

/// `sin(x)` for f64.
pub fn sin_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x; // preserve signed zero
    }
    sin_dd(x).to_f64()
}

/// `sin(x)` for f32, computed in double-double then rounded once to f32.
pub fn sin_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return f32::NAN;
    }
    if x == 0.0 {
        return x;
    }
    sin_dd(f64::from(x)).to_f32()
}

/// `cos(x)` for f64.
pub fn cos_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return f64::NAN;
    }
    cos_dd(x).to_f64()
}

/// `cos(x)` for f32, computed in double-double then rounded once to f32.
pub fn cos_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return f32::NAN;
    }
    cos_dd(f64::from(x)).to_f32()
}

/// `(sin(x), cos(x))` for f64 with a single argument reduction.
pub fn sin_cos_f64(x: f64) -> (f64, f64) {
    (sin_f64(x), cos_f64(x))
}

/// `tanh(x)` for f64.
pub fn tanh_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    if x == f64::NEG_INFINITY {
        return -1.0;
    }
    if x == 0.0 {
        return x;
    }
    tanh_dd(DD::from_f64(x)).to_f64()
}

/// `tanh(x)` for f32, computed in double-double then rounded once to f32.
pub fn tanh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x == f32::INFINITY {
        return 1.0;
    }
    if x == f32::NEG_INFINITY {
        return -1.0;
    }
    if x == 0.0 {
        return x;
    }
    tanh_dd(DD::from_f64(f64::from(x))).to_f32()
}

/// `erf(x)` for f64.
pub fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    if x == f64::NEG_INFINITY {
        return -1.0;
    }
    if x == 0.0 {
        return x;
    }
    erf_dd(DD::from_f64(x)).to_f64()
}

/// `erf(x)` for f32.
pub fn erf_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x == f32::INFINITY {
        return 1.0;
    }
    if x == f32::NEG_INFINITY {
        return -1.0;
    }
    if x == 0.0 {
        return x;
    }
    erf_dd(DD::from_f64(f64::from(x))).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulp_diff(a: f64, b: f64) -> i64 {
        (a.to_bits() as i64 - b.to_bits() as i64).abs()
    }

    #[test]
    fn trig_known_values() {
        assert_eq!(sin_f64(0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(cos_f64(0.0), 1.0);
        assert_eq!(sin_f32(-0.0).to_bits(), (-0.0f32).to_bits());
        assert!((sin_f64(std::f64::consts::FRAC_PI_2) - 1.0).abs() < 1e-15);
        assert!((cos_f64(std::f64::consts::PI) + 1.0).abs() < 1e-15);
        assert!(sin_f64(f64::INFINITY).is_nan());
        assert!(cos_f64(f64::NAN).is_nan());
    }

    #[test]
    fn trig_matches_std_moderate() {
        for i in -200..=200 {
            let x = i as f64 * 0.173;
            assert!(ulp_diff(sin_f64(x), x.sin()) <= 1, "sin({x})");
            assert!(ulp_diff(cos_f64(x), x.cos()) <= 1, "cos({x})");
            let x32 = x as f32;
            assert!(
                (sin_f32(x32).to_bits() as i64 - x32.sin().to_bits() as i64).abs() <= 1,
                "sin_f32({x32})"
            );
            assert!(
                (cos_f32(x32).to_bits() as i64 - x32.cos().to_bits() as i64).abs() <= 1,
                "cos_f32({x32})"
            );
        }
    }

    #[test]
    fn trig_large_arguments() {
        // Std results themselves are platform libm here; the assertion is
        // agreement within 1 ulp for arguments where libm reduction is
        // also well-tested, exercising our big-integer reduction path.
        for x in [1e6f64, -1e8, 123456789.0, 1e12, -1e14] {
            assert!(ulp_diff(sin_f64(x), x.sin()) <= 1, "sin({x})");
            assert!(ulp_diff(cos_f64(x), x.cos()) <= 1, "cos({x})");
        }
    }

    #[test]
    fn tanh_erf_values() {
        assert_eq!(tanh_f64(0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(tanh_f64(100.0), 1.0);
        assert_eq!(tanh_f64(-100.0), -1.0);
        for i in -100..=100 {
            let x = i as f64 * 0.11;
            assert!(ulp_diff(tanh_f64(x), x.tanh()) <= 1, "tanh({x})");
        }
        // erf(1) = 0.8427007929497149..., erf values near saturation.
        assert!((erf_f64(1.0) - 0.8427007929497149).abs() < 1e-15);
        assert!((erf_f64(0.5) - 0.5204998778130465).abs() < 1e-15);
        assert_eq!(erf_f64(10.0), 1.0);
        assert_eq!(erf_f64(-10.0), -1.0);
        assert!((erf_f32(1.0) - 0.8427008f32).abs() < 1e-6);
    }
}
