//! AVX-512 vectorized batch `erf` (isolated intrinsics module).
//!
//! Eight lanes execute the scalar compensated-Horner operation
//! sequence packed into `__m512d` registers (`z = x²` in DD, `P(z)`
//! and `P'(z)` compensated evaluations, derivative correction for
//! `z.lo`, then `· x · (2/√π)`), so per-lane results are
//! bit-identical to the scalar compensated path. Lanes outside
//! the fast range fall back to scalar `erf_f64`.

#![allow(unsafe_code)]

use crate::erf::{erf_coeffs, erf_deriv_coeffs, erf_factor};
use crate::simd_exp::{dd_add512, dd_mul512, dd_mul_f64_512, polyval_compensated512};
use crate::trig::erf_f64;
#[cfg(target_feature = "avx512f")]
use std::arch::x86_64::{_mm512_add_pd, _mm512_loadu_pd, _mm512_set1_pd, _mm512_storeu_pd};

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn erf8_avx512(inputs: &[f64], out: &mut [f64]) {
    let coeffs = erf_coeffs();
    let derivs = erf_deriv_coeffs();
    let factor = erf_factor();
    let (in_full, in_rem) = inputs.as_chunks::<8>();
    let (out_full, out_rem) = out.as_chunks_mut::<8>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let max_ax = inp.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let deg = if max_ax > 4.5 {
            150
        } else if max_ax > 3.0 {
            110
        } else if max_ax > 2.0 {
            75
        } else if max_ax > 1.0 {
            50
        } else {
            32
        };
        let xv = _mm512_loadu_pd(inp.as_ptr());
        let zero = _mm512_set1_pd(0.0);
        let (z_hi, z_lo) = dd_mul512(xv, zero, xv, zero);
        let (p_hi, p_lo) = polyval_compensated512(coeffs.get(..=deg).unwrap_or(&[]), z_hi);
        let (dp_hi, dp_lo) = polyval_compensated512(derivs.get(..deg).unwrap_or(&[]), z_hi);
        let (c_hi, c_lo) = dd_mul_f64_512(dp_hi, dp_lo, z_lo);
        let (p2_hi, p2_lo) = dd_add512(p_hi, p_lo, c_hi, c_lo);
        let (t_hi, t_lo) = dd_mul512(p2_hi, p2_lo, xv, zero);
        let (r_hi, r_lo) = dd_mul512(
            t_hi,
            t_lo,
            _mm512_set1_pd(factor.hi),
            _mm512_set1_pd(factor.lo),
        );
        let y = _mm512_add_pd(r_hi, r_lo);
        _mm512_storeu_pd(outp.as_mut_ptr(), y);
        for lane in 0..8 {
            let x = inp.get(lane).copied().unwrap_or(0.0);
            let got = outp.get(lane).copied().unwrap_or(0.0);
            let bad = x == 0.0 || !x.is_finite() || x.abs() > 6.0 || !got.is_finite();
            if bad {
                if let Some(slot) = outp.get_mut(lane) {
                    *slot = erf_f64(x);
                }
            }
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = erf_f64(*x);
    }
}

/// Batch erf entry point used on AVX-512+FMA targets.
#[cfg(target_feature = "avx512f")]
pub(crate) fn erf_f64_batch_avx512(inputs: &[f64], out: &mut [f64]) {
    debug_assert_eq!(inputs.len(), out.len());
    unsafe { erf8_avx512(inputs, out) }
}
