//! NEON 2-lane backend for the shared batch kernels (aarch64).
//!
//! Isolated `unsafe` module. NEON is baseline on aarch64, so these
//! wrappers do not need `#[target_feature]`. Products use Dekker
//! splitting, matching the aarch64 scalar path (`use_fma` is false
//! because there is no `target_feature = "fma"` cfg). Rounding uses
//! the magic number matching `cody_waite::round_nearest_i64`.

#![allow(unsafe_code)]

use crate::simd_lane::SimdF64;
use std::arch::aarch64::{
    float64x2_t, vabsq_f64, vaddq_f64, vdivq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmulq_f64,
    vnegq_f64, vst1q_f64, vsubq_f64,
};

/// Packed 2×f64 NEON register.
#[derive(Clone, Copy)]
pub(crate) struct NeonF64(pub float64x2_t);

impl SimdF64 for NeonF64 {
    const WIDTH: usize = 2;

    #[inline(always)]
    unsafe fn splat(x: f64) -> Self {
        Self(vdupq_n_f64(x))
    }

    #[inline(always)]
    unsafe fn loadu(ptr: *const f64) -> Self {
        Self(vld1q_f64(ptr))
    }

    #[inline(always)]
    unsafe fn storeu(self, ptr: *mut f64) {
        vst1q_f64(ptr, self.0);
    }

    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        Self(vaddq_f64(self.0, o.0))
    }

    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        Self(vsubq_f64(self.0, o.0))
    }

    #[inline(always)]
    unsafe fn mul(self, o: Self) -> Self {
        Self(vmulq_f64(self.0, o.0))
    }

    #[inline(always)]
    unsafe fn div(self, o: Self) -> Self {
        Self(vdivq_f64(self.0, o.0))
    }

    #[inline(always)]
    unsafe fn fmadd(self, b: Self, c: Self) -> Self {
        // vfmaq_f64(c, a, b) = c + a*b, matching a.mul_add(b, c).
        Self(vfmaq_f64(c.0, self.0, b.0))
    }

    #[inline(always)]
    unsafe fn abs(self) -> Self {
        Self(vabsq_f64(self.0))
    }

    #[inline(always)]
    unsafe fn neg(self) -> Self {
        Self(vnegq_f64(self.0))
    }

    #[inline(always)]
    unsafe fn bits(self) -> [u64; 4] {
        let vals = self.extract();
        [
            vals.first().copied().unwrap_or(0.0).to_bits(),
            vals.get(1).copied().unwrap_or(0.0).to_bits(),
            0,
            0,
        ]
    }

    #[inline(always)]
    unsafe fn from_bits(bits: [u64; 4]) -> Self {
        let vals = [
            f64::from_bits(bits.first().copied().unwrap_or(0)),
            f64::from_bits(bits.get(1).copied().unwrap_or(0)),
        ];
        Self(vld1q_f64(vals.as_ptr()))
    }

    #[inline(always)]
    unsafe fn extract(self) -> [f64; 4] {
        let mut out = [0.0f64; 4];
        vst1q_f64(out.as_mut_ptr(), self.0);
        out
    }
}

/// Bit-identity probe for the NEON quick `exp` / `ln` images.
/// Production NEON batch `exp` / `ln` stay on the DD kernels.
#[cfg(test)]
pub(crate) fn exp_f64_batch_quick_for_tests(inputs: &[f64], out: &mut [f64]) {
    unsafe { crate::simd_lane::exp_f64_batch_quick::<NeonF64, false>(inputs, out) }
}

#[cfg(test)]
pub(crate) fn ln_f64_batch_quick_for_tests(inputs: &[f64], out: &mut [f64]) {
    unsafe { crate::simd_lane::ln_f64_batch_quick::<NeonF64, false>(inputs, out) }
}

#[inline(always)]
pub(crate) fn exp_f64_batch(inputs: &[f64], out: &mut [f64]) {
    // AArch64 scalar kernels use Dekker products (`use_fma` is false).
    // Keep the same product so batch bits match `exp_f64` / `ln_f64` /
    // `sin_f64` / `cos_f64` / `erf_f64`.
    unsafe { crate::simd_lane::exp_f64_batch::<NeonF64, false>(inputs, out) }
}

#[inline(always)]
pub(crate) fn ln_f64_batch(inputs: &[f64], out: &mut [f64]) {
    unsafe { crate::simd_lane::ln_f64_batch::<NeonF64, false>(inputs, out) }
}

#[inline(always)]
pub(crate) fn erf_f64_batch(inputs: &[f64], out: &mut [f64]) {
    unsafe { crate::simd_lane::erf_f64_batch::<NeonF64, false>(inputs, out) }
}

#[inline(always)]
pub(crate) fn sin_f64_batch(inputs: &[f64], out: &mut [f64]) {
    unsafe { crate::simd_lane::trig_f64_batch::<NeonF64, false>(inputs, out, true) }
}

#[inline(always)]
pub(crate) fn cos_f64_batch(inputs: &[f64], out: &mut [f64]) {
    unsafe { crate::simd_lane::trig_f64_batch::<NeonF64, false>(inputs, out, false) }
}

#[inline(always)]
pub(crate) fn exp_dd_batch(args: &[crate::dd::DD], out: &mut [crate::dd::DD]) {
    // AArch64 scalar `exp_dd` uses Dekker products. Keep the same
    // product so the DD pair (hi and lo) matches `exp_dd`.
    unsafe { crate::simd_lane::exp_dd_batch::<NeonF64, false>(args, out) }
}
