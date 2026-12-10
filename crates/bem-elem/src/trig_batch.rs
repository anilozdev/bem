//! Batch `sin`/`cos` for f64 slices: eight packed evaluations on
//! AVX-512 targets (`simd_trig`), scalar per element elsewhere.
//! Packed lanes execute exactly the scalar Cody-Waite /
//! compensated-Horner operation sequences (same coefficients, same
//! order), so per-element results are bit-identical to
//! `sin_f64`/`cos_f64`. Lanes outside the Cody-Waite domain fall
//! back to the scalar wrappers (Payne-Hanek where required).

#[cfg(any(not(target_feature = "avx512f"), test))]
use crate::trig::{cos_f64, sin_f64};

/// Batch `sin` for f64 slices: `out[i] = sin(inputs[i])`, computed
/// eight packed evaluations at a time on AVX-512 targets.
///
/// # Panics
/// Panics if `inputs` and `out` have different lengths.
pub fn sin_f64_batch(inputs: &[f64], out: &mut [f64]) {
    assert_eq!(inputs.len(), out.len(), "sin_f64_batch length mismatch");
    #[cfg(target_feature = "avx512f")]
    crate::simd_trig::sin_f64_batch_avx512(inputs, out);
    #[cfg(not(target_feature = "avx512f"))]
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
    #[cfg(target_feature = "avx512f")]
    crate::simd_trig::cos_f64_batch_avx512(inputs, out);
    #[cfg(not(target_feature = "avx512f"))]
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
}
