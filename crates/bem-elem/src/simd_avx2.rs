//! AVX2+FMA 4-lane backend for the shared batch kernels.
//!
//! Isolated `unsafe` module: crate root is `#![deny(unsafe_code)]`.
//! Every intrinsic is the 4-wide equivalent of the AVX-512 lane
//! operation. AVX-512-only ops are replaced with bit-exact forms:
//! `scalef` is unused here (the shared kernels scale with `mul_pow2`),
//! `cvtpd_epi64` is the magic-number ties-to-even round, and table
//! lookups are scalar loads.

#![allow(unsafe_code)]

use crate::simd_lane::SimdF64;
use std::arch::x86_64::{
    __m256d, _mm256_add_pd, _mm256_and_pd, _mm256_div_pd, _mm256_fmadd_pd, _mm256_loadu_pd,
    _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd, _mm256_xor_pd,
};

/// Packed 4×f64 AVX2 register.
#[derive(Clone, Copy)]
pub(crate) struct Avx2F64(pub __m256d);

impl SimdF64 for Avx2F64 {
    const WIDTH: usize = 4;

    #[inline(always)]
    unsafe fn splat(x: f64) -> Self {
        Self(_mm256_set1_pd(x))
    }

    #[inline(always)]
    unsafe fn loadu(ptr: *const f64) -> Self {
        Self(_mm256_loadu_pd(ptr))
    }

    #[inline(always)]
    unsafe fn storeu(self, ptr: *mut f64) {
        _mm256_storeu_pd(ptr, self.0);
    }

    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        Self(_mm256_add_pd(self.0, o.0))
    }

    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        Self(_mm256_sub_pd(self.0, o.0))
    }

    #[inline(always)]
    unsafe fn mul(self, o: Self) -> Self {
        Self(_mm256_mul_pd(self.0, o.0))
    }

    #[inline(always)]
    unsafe fn div(self, o: Self) -> Self {
        Self(_mm256_div_pd(self.0, o.0))
    }

    #[inline(always)]
    unsafe fn fmadd(self, b: Self, c: Self) -> Self {
        Self(_mm256_fmadd_pd(self.0, b.0, c.0))
    }

    #[inline(always)]
    unsafe fn abs(self) -> Self {
        let mask = _mm256_set1_pd(f64::from_bits(0x7FFF_FFFF_FFFF_FFFF));
        Self(_mm256_and_pd(self.0, mask))
    }

    #[inline(always)]
    unsafe fn neg(self) -> Self {
        let sign = _mm256_set1_pd(f64::from_bits(0x8000_0000_0000_0000));
        Self(_mm256_xor_pd(self.0, sign))
    }

    #[inline(always)]
    unsafe fn bits(self) -> [u64; 4] {
        let mut out = [0.0f64; 4];
        _mm256_storeu_pd(out.as_mut_ptr(), self.0);
        [
            out.first().copied().unwrap_or(0.0).to_bits(),
            out.get(1).copied().unwrap_or(0.0).to_bits(),
            out.get(2).copied().unwrap_or(0.0).to_bits(),
            out.get(3).copied().unwrap_or(0.0).to_bits(),
        ]
    }

    #[inline(always)]
    unsafe fn from_bits(bits: [u64; 4]) -> Self {
        let vals = [
            f64::from_bits(bits.first().copied().unwrap_or(0)),
            f64::from_bits(bits.get(1).copied().unwrap_or(0)),
            f64::from_bits(bits.get(2).copied().unwrap_or(0)),
            f64::from_bits(bits.get(3).copied().unwrap_or(0)),
        ];
        Self(_mm256_loadu_pd(vals.as_ptr()))
    }

    #[inline(always)]
    unsafe fn extract(self) -> [f64; 4] {
        let mut out = [0.0f64; 4];
        _mm256_storeu_pd(out.as_mut_ptr(), self.0);
        out
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn exp_f64_batch_avx2(inputs: &[f64], out: &mut [f64]) {
    crate::simd_lane::exp_f64_batch::<Avx2F64, true>(inputs, out);
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn ln_f64_batch_avx2(inputs: &[f64], out: &mut [f64]) {
    crate::simd_lane::ln_f64_batch::<Avx2F64, true>(inputs, out);
}

/// Bit-identity probe for the AVX2 quick `ln` image. Production
/// AVX2 `ln` stays on the DD kernel.
#[cfg(test)]
pub(crate) fn ln_f64_batch_quick_for_tests(inputs: &[f64], out: &mut [f64]) {
    unsafe { crate::simd_lane::ln_f64_batch_quick::<Avx2F64, true>(inputs, out) }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn erf_f64_batch_avx2(inputs: &[f64], out: &mut [f64]) {
    crate::simd_lane::erf_f64_batch::<Avx2F64, true>(inputs, out);
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn sin_f64_batch_avx2(inputs: &[f64], out: &mut [f64]) {
    crate::simd_lane::trig_f64_batch::<Avx2F64, true>(inputs, out, true);
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn cos_f64_batch_avx2(inputs: &[f64], out: &mut [f64]) {
    crate::simd_lane::trig_f64_batch::<Avx2F64, true>(inputs, out, false);
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn exp_dd_batch_avx2(args: &[crate::dd::DD], out: &mut [crate::dd::DD]) {
    crate::simd_lane::exp_dd_batch::<Avx2F64, true>(args, out);
}

/// Bit-identity probe for the AVX2 quick `exp` image. Production
/// AVX2 `exp` stays on the DD kernel.
#[cfg(test)]
pub(crate) fn exp_f64_batch_quick_for_tests(inputs: &[f64], out: &mut [f64]) {
    unsafe { crate::simd_lane::exp_f64_batch_quick::<Avx2F64, true>(inputs, out) }
}

#[inline(always)]
pub(crate) fn exp_f64_batch(inputs: &[f64], out: &mut [f64]) {
    unsafe { exp_f64_batch_avx2(inputs, out) }
}

#[inline(always)]
pub(crate) fn ln_f64_batch(inputs: &[f64], out: &mut [f64]) {
    unsafe { ln_f64_batch_avx2(inputs, out) }
}

#[inline(always)]
pub(crate) fn erf_f64_batch(inputs: &[f64], out: &mut [f64]) {
    unsafe { erf_f64_batch_avx2(inputs, out) }
}

#[inline(always)]
pub(crate) fn sin_f64_batch(inputs: &[f64], out: &mut [f64]) {
    unsafe { sin_f64_batch_avx2(inputs, out) }
}

#[inline(always)]
pub(crate) fn cos_f64_batch(inputs: &[f64], out: &mut [f64]) {
    unsafe { cos_f64_batch_avx2(inputs, out) }
}

#[inline(always)]
pub(crate) fn exp_dd_batch(args: &[crate::dd::DD], out: &mut [crate::dd::DD]) {
    unsafe { exp_dd_batch_avx2(args, out) }
}
