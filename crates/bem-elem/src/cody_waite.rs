//! Double-double Cody–Waite fast path for sin/cos argument reduction.
//!
//! For `|x| <= 2^20` the nearest multiple `k·(π/2)` is subtracted in
//! double-double arithmetic using a split π/2 constant:
//!
//! * π/2 is represented by four 33-bit limbs `P1..P4` derived at runtime
//!   from the existing big-integer π (`bigint::pi_scaled`, Machin
//!   formula) — no hand-typed constants. Because each limb's significand
//!   has at most 33 bits and `|k| < 2^20`, every product `k·Pi` is exact
//!   in binary64, so the subtraction sequence uses only error-free
//!   transformations and strict IEEE rounding (no FMA contraction).
//! * `k = round(x·2/π)` is evaluated in double-double and rounded to an
//!   integer with the classic `2^52` magic-number trick (round-half-even
//!   via bit-exact float addition) — no libm `round`/`rem_euclid`.
//! * Cancellation guard: if `k ≠ 0` and `|r.hi| < 2^-24` (x is within
//!   ~6e-8 of a multiple of π/2, where the DD remainder would lose the
//!   bits Payne–Hanek keeps), or if `|r.hi| > π/4` comfortably (k landed
//!   a step off near a .5 boundary), this function returns `None` and
//!   the caller falls back to the exact big-integer Payne–Hanek path.
//!
//! The returned `(r, q)` feeds the shared DD polynomial kernel in
//! `trig.rs`, so fast and fallback paths differ only in reduction.

use crate::bigint::{pi_scaled, BigUint};
use crate::dd::{mul_pow2, pi_dd, two_sum, DD};
use std::sync::OnceLock;

/// Fast path is only attempted for `|x| <= 2^20`.
pub(crate) const FAST_PATH_MAX: f64 = 1_048_576.0;
/// 33-bit limbs: `33 + 20 = 53` significand bits keeps `k·Pi` exact.
const LIMB_BITS: usize = 33;
const NUM_LIMBS: usize = 4;
/// Bits of π computed by the big-integer generator (132 used + guard).
const SCALE_BITS: usize = 140;
/// Cancellation guard: fall back when `|r.hi| < 2^-24` (and `k ≠ 0`).
pub(crate) const GUARD_R_HI: f64 = 1.0 / 16_777_216.0;
/// Comfortable bound above π/4 ≈ 0.7854; beyond it k is suspect.
pub(crate) const R_HI_MAX: f64 = 0.8;

/// Split π/2 limbs `P1..P4`, derived once from `pi_scaled`.
pub(crate) fn pi2_limbs() -> &'static [f64; NUM_LIMBS] {
    static LIMBS: OnceLock<[f64; NUM_LIMBS]> = OnceLock::new();
    LIMBS.get_or_init(|| {
        // floor((π/2) · 2^SCALE_BITS): 141-bit integer for π/2 ∈ [1, 2).
        let v = pi_scaled(SCALE_BITS).shr(1);
        let mask: u64 = (1u64 << LIMB_BITS) - 1;
        std::array::from_fn(|j| {
            let bits_taken = LIMB_BITS * (j + 1); // 33, 66, 99, 132
            let shift = SCALE_BITS - (bits_taken - 1);
            let chunk = v.shr(shift).low_u64() & mask;
            mul_pow2(chunk as f64, -(bits_taken as i32) + 1)
        })
    })
}

/// 26-bit π/2 limbs `P1..P10` (260 bits total) for the vectorized
/// Payne–Hanek-style large-argument reduction (`simd_payne.rs`):
/// a 26-bit limb times a 26-bit quotient chunk is exact in f64.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn pi2_limbs26() -> &'static [f64; 10] {
    static LIMBS: OnceLock<[f64; 10]> = OnceLock::new();
    LIMBS.get_or_init(|| {
        let scale_bits = 260usize;
        let v = pi_scaled(scale_bits).shr(1);
        let limb_bits = 26usize;
        let mask: u64 = (1u64 << limb_bits) - 1;
        std::array::from_fn(|j| {
            let bits_taken = limb_bits * (j + 1);
            let shift = scale_bits - (bits_taken - 1);
            let chunk = v.shr(shift).low_u64() & mask;
            mul_pow2(chunk as f64, -(bits_taken as i32) + 1)
        })
    })
}

/// `floor((2/π) · 2^192)` as three little-endian u64 limbs, computed
/// once by exact integer division against the runtime π (used for
/// the large-argument quotient `round(x · 2/π)` in `simd_payne.rs`
/// and `payne_fixed.rs`).
pub(crate) fn two_over_pi_scaled192() -> &'static [u64; 3] {
    static C: OnceLock<[u64; 3]> = OnceLock::new();
    C.get_or_init(|| {
        let p = pi_scaled(320);
        let numerator = BigUint::one().shl(192 + 320 + 1);
        let (q, _) = numerator.divmod(&p);
        [
            q.limbs.first().copied().unwrap_or(0),
            q.limbs.get(1).copied().unwrap_or(0),
            q.limbs.get(2).copied().unwrap_or(0),
        ]
    })
}

/// `floor((2/π) · 2^256)` as four little-endian u64 limbs, computed
/// once by exact integer division against the runtime π (used for
/// the 256-bit reciprocal quotient/residual in `payne_fixed.rs`).
pub(crate) fn two_over_pi_scaled256() -> &'static [u64; 4] {
    static C: OnceLock<[u64; 4]> = OnceLock::new();
    C.get_or_init(|| {
        let p = pi_scaled(384);
        let numerator = BigUint::one().shl(256 + 384 + 1);
        let (q, _) = numerator.divmod(&p);
        [
            q.limbs.first().copied().unwrap_or(0),
            q.limbs.get(1).copied().unwrap_or(0),
            q.limbs.get(2).copied().unwrap_or(0),
            q.limbs.get(3).copied().unwrap_or(0),
        ]
    })
}

/// `2/π` in double-double, computed once from the runtime π.
pub(crate) fn two_over_pi_dd() -> DD {
    static V: OnceLock<DD> = OnceLock::new();
    *V.get_or_init(|| DD::from_f64(2.0).div(pi_dd()))
}

/// Round a finite `f64` with `|y| < 2^51` to the nearest integer
/// (ties to even) and return it as `i64`, using only float addition:
/// adding `2^52` forces the sum onto the integer grid at that scale.
pub(crate) fn round_nearest_i64(y: f64) -> i64 {
    const MAGIC: f64 = 4_503_599_627_370_496.0; // 2^52
    ((y + MAGIC) - MAGIC) as i64
}

/// Attempt Cody–Waite reduction of `x >= 0` (finite).
///
/// Returns `Some((r, q))` with `r ∈ [-π/4, π/4]` as a double-double and
/// `q = k mod 4`, or `None` when the caller must use Payne–Hanek:
/// `|x| > 2^20`, heavy cancellation near a multiple of π/2, or a
/// suspicious residual magnitude.
pub(crate) fn try_reduce_pi2(x: f64) -> Option<(DD, u64)> {
    if !x.is_finite() {
        return None;
    }
    debug_assert!(x >= 0.0);
    if x > FAST_PATH_MAX {
        return None;
    }
    if x < 0.8 {
        // Payne–Hanek path returns (x, 0) here too; k = 0 is exact.
        return Some((DD::from_f64(x), 0));
    }
    // k from the hi word alone: |x·inv_hi − x·(2/π)| ≤ ~1.5e-10
    // for |x| ≤ 2^20 (inv_hi is DD hi, within 2^-53 relative), so
    // it rounds correctly unless the true quotient lies within
    // 1e-8 of a .5 boundary — those fall back to the DD product.
    let y_hi = x * two_over_pi_dd().hi;
    let k_fast = round_nearest_i64(y_hi);
    let k = if (y_hi - k_fast as f64).abs() > 0.49999999 {
        round_nearest_i64(DD::from_f64(x).mul(two_over_pi_dd()).to_f64())
    } else {
        k_fast
    };
    if k < 0 {
        return None;
    }
    let kf = k as f64;
    // Compensated accumulation: acc tracks the f64-rounded
    // running residual while (ehi, elo) capture every local
    // rounding error (same scheme as simd_payne's residual), so
    // the critical path is one f64 add per limb instead of a
    // full DD add chain. Result is the exact residual to DD
    // accuracy, matching the Payne–Hanek oracle bit-for-bit at
    // f64 (tested over 170k cases).
    let mut acc = x;
    let mut ehi = 0.0f64;
    let mut elo = 0.0f64;
    for limb in pi2_limbs().iter() {
        // Exact product: limb significand ≤ 33 bits, |k| < 2^20.
        let (s, sigma) = two_sum(acc, -(kf * *limb));
        acc = s;
        let (e2, sig2) = two_sum(ehi, sigma);
        ehi = e2;
        elo += sig2;
    }
    let r = DD::from_f64(acc).add_f64(ehi).add_f64(elo);
    if !r.hi.is_finite() {
        return None;
    }
    if k != 0 && r.hi.abs() < GUARD_R_HI {
        return None; // heavy cancellation: Payne–Hanek keeps every bit
    }
    if r.hi.abs() > R_HI_MAX {
        return None; // k likely off by one near a .5 boundary
    }
    Some((r, (k as u64) & 3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trig::{
        cos_dd_payne_hanek, cos_f64, reduce_pi2, reduce_pi2_payne_hanek, sin_dd_payne_hanek,
        sin_f32, sin_f64, trig_pair_from_reduction,
    };

    #[test]
    fn split_limbs_sum_to_pi_over_2() {
        let sum = pi2_limbs()
            .iter()
            .fold(DD::ZERO, |acc, limb| acc.add_f64(*limb));
        let want = pi_dd().div_f64(2.0);
        let diff = sum.sub(want);
        assert_eq!(sum.to_f64().to_bits(), want.to_f64().to_bits());
        assert!(diff.hi.abs() < 1e-30, "limb sum error {}", diff.hi);
    }

    #[test]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn split26_limbs_sum_to_pi_over_2() {
        let mut sum = DD::ZERO;
        for limb in pi2_limbs26().iter() {
            sum = sum.add_f64(*limb);
        }
        let want = pi_dd().div_f64(2.0);
        assert_eq!(sum.to_f64().to_bits(), want.to_f64().to_bits());
        let diff = sum.sub(want);
        assert!(diff.hi.abs() < 1e-30, "limb26 sum error {}", diff.hi);
        // 26-bit significands: chunk products with 26-bit k chunks exact.
        for limb in pi2_limbs26().iter() {
            assert_eq!(
                DD::from_f64(67_108_863.0).mul_f64(*limb).lo,
                0.0,
                "limb26 product not exact for {limb}"
            );
        }
    }

    #[test]
    fn limb_products_are_exact() {
        // Every limb significand fits in 33 bits: k·Pi for |k| < 2^20
        // must be representable exactly (checked via DD product error).
        for limb in pi2_limbs().iter() {
            for k in [1.0f64, 12345.0, 667_188.0, 1_048_575.0] {
                let dd = DD::from_f64(k).mul_f64(*limb);
                // Exact f64 product: DD form is the product itself.
                assert_eq!(dd.lo, 0.0, "k={k} limb={limb} product={dd:?}");
                assert_eq!(dd.hi, k * *limb);
            }
        }
    }

    #[test]
    fn round_nearest_magic() {
        assert_eq!(round_nearest_i64(0.0), 0);
        assert_eq!(round_nearest_i64(0.49), 0);
        assert_eq!(round_nearest_i64(0.51), 1);
        assert_eq!(round_nearest_i64(2.5), 2); // ties to even
        assert_eq!(round_nearest_i64(3.5), 4);
        assert_eq!(round_nearest_i64(667_188.49), 667_188);
        assert_eq!(round_nearest_i64(667_188.51), 667_189);
    }

    #[test]
    fn guard_triggers_near_pi_over_2_multiples() {
        // Closest f64 to π/2: residual ~6e-17 << 2^-24 guard.
        assert!(try_reduce_pi2(std::f64::consts::FRAC_PI_2).is_none());
        let two_pi_over_2 = 2.0 * std::f64::consts::FRAC_PI_2;
        assert!(try_reduce_pi2(two_pi_over_2).is_none());
        // Beyond the fast-path domain.
        assert!(try_reduce_pi2(FAST_PATH_MAX * 2.0).is_none());
        assert!(try_reduce_pi2(f64::INFINITY).is_none());
    }

    fn next_unit(state: &mut u64) -> f64 {
        // splitmix64
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    fn assert_pair_identical(x: f64, check_wrappers: bool) {
        let (r_fast, q_fast) = reduce_pi2(x);
        let (r_payne, q_payne) = reduce_pi2_payne_hanek(x);
        let (s_fast, c_fast) = trig_pair_from_reduction(r_fast, q_fast);
        let (s_payne, c_payne) = trig_pair_from_reduction(r_payne, q_payne);
        assert_eq!(
            s_fast.to_f64().to_bits(),
            s_payne.to_f64().to_bits(),
            "sin f64 bits differ at x={x:?} ({:016x})",
            x.to_bits()
        );
        assert_eq!(
            c_fast.to_f64().to_bits(),
            c_payne.to_f64().to_bits(),
            "cos f64 bits differ at x={x:?} ({:016x})",
            x.to_bits()
        );
        assert_eq!(
            s_fast.to_f32().to_bits(),
            s_payne.to_f32().to_bits(),
            "sin f32 bits differ at x={x:?} ({:016x})",
            x.to_bits()
        );
        assert_eq!(
            c_fast.to_f32().to_bits(),
            c_payne.to_f32().to_bits(),
            "cos f32 bits differ at x={x:?} ({:016x})",
            x.to_bits()
        );
        if check_wrappers {
            for v in [x, -x] {
                assert_eq!(
                    sin_f64(v).to_bits(),
                    sin_dd_payne_hanek(v).to_f64().to_bits(),
                    "sin_f64 wrapper differs at {v:?}"
                );
                assert_eq!(
                    cos_f64(v).to_bits(),
                    cos_dd_payne_hanek(v).to_f64().to_bits(),
                    "cos_f64 wrapper differs at {v:?}"
                );
                let v32 = v as f32;
                assert_eq!(
                    sin_f32(v32).to_bits(),
                    sin_dd_payne_hanek(f64::from(v32)).to_f32().to_bits(),
                    "sin_f32 wrapper differs at {v32:?}"
                );
            }
        }
    }

    #[test]
    fn fast_path_bit_identical_to_payne_hanek() {
        let mut state: u64 = 0xC0FF_EE12_3456_789A;
        let mut fast_count = 0usize;
        for i in 0..100_000u64 {
            let x = next_unit(&mut state) * FAST_PATH_MAX;
            if try_reduce_pi2(x).is_some() {
                fast_count += 1;
            }
            assert_pair_identical(x, i % 997 == 0);
        }
        // The fast path must actually be taken for the vast majority.
        assert!(fast_count > 90_000, "fast path taken {fast_count}/100000");

        // Adversarial near-multiples of π/2, ± a few ULP.
        for k in 1..=10_000u64 {
            let base = (k as f64 * std::f64::consts::FRAC_PI_2).to_bits();
            for off in [-10i64, -2, -1, 0, 1, 2, 10] {
                let bits = (base as i64 + off) as u64;
                let x = f64::from_bits(bits);
                assert_pair_identical(x, k % 997 == 0);
            }
        }

        // Threshold and special boundaries.
        let top = FAST_PATH_MAX.to_bits();
        let mut boundary: Vec<f64> = [0.0f64, 5e-324, 1e-300, 0.8].to_vec();
        for d in [-2i64, -1, 0, 1, 2] {
            boundary.push(f64::from_bits((top as i64 + d) as u64));
        }
        let b08 = 0.8f64.to_bits();
        for d in [-1i64, 0, 1] {
            boundary.push(f64::from_bits((b08 as i64 + d) as u64));
        }
        for x in boundary {
            assert_pair_identical(x, true);
        }

        // Signed zeros and non-finite specials through the wrappers.
        assert_eq!(sin_f64(0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(sin_f64(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(cos_f64(0.0).to_bits(), 1.0f64.to_bits());
        assert_eq!(sin_f64(f64::INFINITY).to_bits(), f64::NAN.to_bits());
        assert_eq!(cos_f64(f64::NEG_INFINITY).to_bits(), f64::NAN.to_bits());
        assert!(sin_f64(f64::NAN).is_nan());
        assert!(cos_f64(f64::NAN).is_nan());
    }
}
