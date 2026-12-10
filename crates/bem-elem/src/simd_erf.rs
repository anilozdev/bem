//! AVX-512 vectorized batch `erf` (isolated intrinsics module).
//!
//! Eight lanes execute the scalar positive-term series packed
//! into `__m512d` registers: `z = x²` in DD, `P(z)` compensated
//! Horner plus plain-f64 `P'(z)` derivative correction (all terms
//! positive, so no cancellation), then `· x · (2/√π) · exp(-z)`
//! with the packed DD exp core from `simd_exp`. Per-lane results
//! are bit-identical to the scalar positive-series path. Lanes
//! outside the fast range fall back to scalar `erf_f64`.

#![allow(unsafe_code)]

use crate::dd::inv_ln2_dd;
use crate::erf::{erf_factor, erf_pos_coeffs, erf_pos_deriv_coeffs};
use crate::exp::{factorial_reciprocals, ln2_16384_dd, turns_16384};
use crate::simd_exp::{
    dd_add512, dd_mul512, dd_mul_f64_512, exp8_dd512, polyval_compensated512, polyval_f64_512,
};
use crate::trig::erf_f64;
#[cfg(target_feature = "avx512f")]
use std::arch::x86_64::{
    _mm512_add_pd, _mm512_loadu_pd, _mm512_set1_pd, _mm512_storeu_pd, _mm512_sub_pd,
};

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn erf8_avx512(inputs: &[f64], out: &mut [f64]) {
    let coeffs = erf_pos_coeffs();
    let derivs = erf_pos_deriv_coeffs();
    let factor = erf_factor();
    let ln2_16384 = ln2_16384_dd();
    let inv16384_hi = inv_ln2_dd().hi * 16384.0;
    let turns = turns_16384();
    let exp_coeffs = factorial_reciprocals();
    let (in_full, in_rem) = inputs.as_chunks::<8>();
    let (out_full, out_rem) = out.as_chunks_mut::<8>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let max_ax = inp.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let deg = if max_ax > 4.5 {
            130
        } else if max_ax > 4.0 {
            96
        } else if max_ax > 3.0 {
            85
        } else if max_ax > 2.0 {
            65
        } else if max_ax > 1.0 {
            47
        } else {
            30
        };
        let xv = _mm512_loadu_pd(inp.as_ptr());
        let zero = _mm512_set1_pd(0.0);
        let (z_hi, z_lo) = dd_mul512(xv, zero, xv, zero);
        let (p_hi, p_lo) = polyval_compensated512(coeffs.get(..=deg).unwrap_or(&[]), z_hi);
        let dp = polyval_f64_512(derivs.get(..deg).unwrap_or(&[]), z_hi);
        let (c_hi, c_lo) = dd_mul_f64_512(dp, zero, z_lo);
        let (p2_hi, p2_lo) = dd_add512(p_hi, p_lo, c_hi, c_lo);
        let (t_hi, t_lo) = dd_mul512(p2_hi, p2_lo, xv, zero);
        let (t_hi, t_lo) = dd_mul512(
            t_hi,
            t_lo,
            _mm512_set1_pd(factor.hi),
            _mm512_set1_pd(factor.lo),
        );
        let (e_hi, e_lo) = exp8_dd512(
            _mm512_sub_pd(zero, z_hi),
            _mm512_sub_pd(zero, z_lo),
            ln2_16384,
            inv16384_hi,
            turns,
            exp_coeffs,
        );
        let (r_hi, r_lo) = dd_mul512(t_hi, t_lo, e_hi, e_lo);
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
