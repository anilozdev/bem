//! Batch `sin`/`cos` for f64 slices: eight packed evaluations on
//! AVX-512 targets (`simd_trig`), scalar per element elsewhere.
//! Packed lanes execute exactly the scalar Cody-Waite /
//! compensated-Horner operation sequences (same coefficients, same
//! order), so per-element results are bit-identical to
//! `sin_f64`/`cos_f64`. Lanes outside the Cody-Waite domain fall
//! back to the scalar wrappers (Payne-Hanek where required).

use crate::trig::{cos_f64, sin_f64};

/// Batch `sin` for f64 slices: `out[i] = sin(inputs[i])`, computed
/// eight packed evaluations at a time on AVX-512 targets.
///
/// # Panics
/// Panics if `inputs` and `out` have different lengths.
pub fn sin_f64_batch(inputs: &[f64], out: &mut [f64]) {
    assert_eq!(inputs.len(), out.len(), "sin_f64_batch length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if bem_core::use_avx512_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_trig::sin_f64_batch_avx512(inputs, out);
            return;
        }
        if bem_core::use_avx2_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_avx2::sin_f64_batch(inputs, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bem_core::use_neon_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_neon::sin_f64_batch(inputs, out);
            return;
        }
    }
    #[cfg(test)]
    crate::fma_dispatch::note_batch_path(false);
    for (x, o) in inputs.iter().zip(out.iter_mut()) {
        *o = sin_f64(*x);
    }
}

/// Batch `cos` for f64 slices: `out[i] = cos(inputs[i])`.
///
/// # Panics
/// Panics if `inputs` and `out` have different lengths.
pub fn cos_f64_batch(inputs: &[f64], out: &mut [f64]) {
    assert_eq!(inputs.len(), out.len(), "cos_f64_batch length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if bem_core::use_avx512_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_trig::cos_f64_batch_avx512(inputs, out);
            return;
        }
        if bem_core::use_avx2_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_avx2::cos_f64_batch(inputs, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bem_core::use_neon_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_neon::cos_f64_batch(inputs, out);
            return;
        }
    }
    #[cfg(test)]
    crate::fma_dispatch::note_batch_path(false);
    for (x, o) in inputs.iter().zip(out.iter_mut()) {
        *o = cos_f64(*x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_batch(inputs: &[f64], scalar: fn(f64) -> f64, batch: fn(&[f64], &mut [f64])) {
        let mut out = vec![0.0f64; inputs.len()];
        batch(inputs, &mut out);
        for (x, y) in inputs.iter().zip(out.iter()) {
            let want = scalar(*x);
            assert!(
                y.to_bits() == want.to_bits() || (y.is_nan() && want.is_nan()),
                "batch mismatch at {x}: {y} vs {want}"
            );
        }
    }

    #[test]
    fn sin_cos_batch_match_scalar() {
        let mut inputs: Vec<f64> = (-2000i32..2000).map(|i| i as f64 * 0.049).collect();
        inputs.extend([0.0, -0.0, 1.0, -1.0, 1e30, -1e30, 1e6]);
        check_batch(&inputs, sin_f64, sin_f64_batch);
        check_batch(&inputs, cos_f64, cos_f64_batch);
    }

    #[test]
    fn sin_cos_batch_large_match_scalar() {
        // Deterministic large lanes across exponents 20..=127
        // (the vectorized Payne–Hanek domain) built from raw bits,
        // plus out-of-domain extremes that must scalar-fallback.
        let mut inputs: Vec<f64> = Vec::new();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for i in 0..3000u64 {
            let e = 20 + (i % 108);
            let mant = next() & ((1u64 << 52) - 1);
            let sign = if i % 3 == 0 { 1u64 << 63 } else { 0 };
            inputs.push(f64::from_bits(sign | ((e + 1023) << 52) | mant));
        }
        inputs.extend([
            1e30,
            -1e30,
            f64::MAX,
            -f64::MAX,
            f64::from_bits(((127u64 + 1023) << 52) | ((1u64 << 52) - 1)),
            f64::from_bits(((128u64 + 1023) << 52) | ((1u64 << 52) - 1)),
        ]);
        check_batch(&inputs, sin_f64, sin_f64_batch);
        check_batch(&inputs, cos_f64, cos_f64_batch);
    }
}
