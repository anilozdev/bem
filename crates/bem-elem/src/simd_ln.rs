//! AVX-512 vectorized batch `ln` (isolated intrinsics module).
//!
//! Eight lanes execute the scalar `ln_dd` operation sequence
//! packed into `__m512d` registers: exponent extraction and
//! mantissa formation in integer vectors, the compensated
//! `(m-1)/(m+1)` quotient, and compensated-Horner atanh evaluation
//! with derivative correction. Per-lane results are bit-identical
//! to the scalar compensated path; out-of-range lanes (non-finite,
//! non-positive, subnormal inputs, non-finite results) fall back
//! to scalar `ln_f64`.

#![allow(unsafe_code)]

use crate::dd::ln2_dd;
use crate::log_pow::{ln_f64, odd_deriv_coeffs, odd_reciprocals};
use crate::simd_exp::{
    dd_add512, dd_mul512, dd_mul_f64_512, polyval_compensated512, quick_two_sum512, two_prod512,
    two_sum512,
};
#[cfg(target_feature = "avx512f")]
use std::arch::x86_64::{
    __m512d, __mmask8, _mm512_add_epi64, _mm512_add_pd, _mm512_and_si512, _mm512_castpd_si512,
    _mm512_castsi512_pd, _mm512_cmplt_pd_mask, _mm512_cvtepi64_pd, _mm512_div_pd, _mm512_loadu_pd,
    _mm512_mask_mov_pd, _mm512_maskz_mov_epi64, _mm512_mul_pd, _mm512_or_si512, _mm512_set1_epi64,
    _mm512_set1_pd, _mm512_srli_epi64, _mm512_storeu_pd, _mm512_sub_epi64, _mm512_sub_pd,
};

const SQRT2: f64 = std::f64::consts::SQRT_2;

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dd_add_f64_512(hi: __m512d, lo: __m512d, b: __m512d) -> (__m512d, __m512d) {
    let (s, e0) = two_sum512(hi, b);
    let e = _mm512_add_pd(e0, lo);
    quick_two_sum512(s, e)
}

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn div_compensated512(
    a_hi: __m512d,
    a_lo: __m512d,
    b_hi: __m512d,
    b_lo: __m512d,
) -> (__m512d, __m512d) {
    let zero = _mm512_set1_pd(0.0);
    let q1 = _mm512_div_pd(a_hi, b_hi);
    let (p, e) = two_prod512(q1, b_hi);
    let (s, es) = two_sum512(a_hi, _mm512_sub_pd(zero, p));
    let r_lo = _mm512_add_pd(
        _mm512_sub_pd(_mm512_sub_pd(a_lo, e), _mm512_mul_pd(q1, b_lo)),
        es,
    );
    let (r_hi, _r_lo) = quick_two_sum512(s, r_lo);
    let q2 = _mm512_div_pd(r_hi, b_hi);
    quick_two_sum512(q1, q2)
}

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn ln8_avx512(inputs: &[f64], out: &mut [f64]) {
    let ln2 = ln2_dd();
    let coeffs = odd_reciprocals();
    let derivs = odd_deriv_coeffs();
    let (in_full, in_rem) = inputs.as_chunks::<8>();
    let (out_full, out_rem) = out.as_chunks_mut::<8>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let xv = _mm512_loadu_pd(inp.as_ptr());
        let zero = _mm512_set1_pd(0.0);
        let bits = _mm512_castpd_si512(xv);
        let exp_field = _mm512_and_si512(_mm512_srli_epi64(bits, 52), _mm512_set1_epi64(0x7FF));
        let mut e_vec = _mm512_sub_epi64(exp_field, _mm512_set1_epi64(1023));
        let m_bits = _mm512_or_si512(
            _mm512_and_si512(bits, _mm512_set1_epi64(0x000F_FFFF_FFFF_FFFF)),
            _mm512_set1_epi64(1023i64 << 52),
        );
        let mut m_hi = _mm512_castsi512_pd(m_bits);
        let m_lo = zero;
        let mask_gt: __mmask8 = _mm512_cmplt_pd_mask(_mm512_set1_pd(SQRT2), m_hi);
        m_hi = _mm512_mask_mov_pd(m_hi, mask_gt, _mm512_mul_pd(m_hi, _mm512_set1_pd(0.5)));
        e_vec = _mm512_add_epi64(e_vec, _mm512_maskz_mov_epi64(mask_gt, _mm512_set1_epi64(1)));
        let (mm_hi, mm_lo) = dd_add_f64_512(m_hi, m_lo, _mm512_set1_pd(-1.0));
        let (mp_hi, mp_lo) = dd_add_f64_512(m_hi, m_lo, _mm512_set1_pd(1.0));
        let (z_hi, z_lo) = div_compensated512(mm_hi, mm_lo, mp_hi, mp_lo);
        let (w_hi, w_lo) = dd_mul512(z_hi, z_lo, z_hi, z_lo);
        let (p_hi, p_lo) = polyval_compensated512(coeffs.get(..22).unwrap_or(&[]), w_hi);
        let dp = crate::simd_exp::polyval_f64_512(derivs.get(..21).unwrap_or(&[]), w_hi);
        let (c_hi, c_lo) = dd_mul_f64_512(dp, _mm512_set1_pd(0.0), w_lo);
        let (p2_hi, p2_lo) = dd_add512(p_hi, p_lo, c_hi, c_lo);
        let (t_hi, t_lo) = dd_mul512(p2_hi, p2_lo, z_hi, z_lo);
        let (lm_hi, lm_lo) = dd_mul_f64_512(t_hi, t_lo, _mm512_set1_pd(2.0));
        let e_f = _mm512_cvtepi64_pd(e_vec);
        let (e_hi, e_lo) = dd_mul_f64_512(_mm512_set1_pd(ln2.hi), _mm512_set1_pd(ln2.lo), e_f);
        let (r_hi, r_lo) = dd_add512(lm_hi, lm_lo, e_hi, e_lo);
        let y = _mm512_add_pd(r_hi, r_lo);
        _mm512_storeu_pd(outp.as_mut_ptr(), y);
        for lane in 0..8 {
            let x = inp.get(lane).copied().unwrap_or(0.0);
            let got = outp.get(lane).copied().unwrap_or(0.0);
            let exp_zero = ((x.to_bits() >> 52) & 0x7ff) == 0;
            let bad = !x.is_finite() || x <= 0.0 || exp_zero || !got.is_finite();
            if bad {
                if let Some(slot) = outp.get_mut(lane) {
                    *slot = ln_f64(x);
                }
            }
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = ln_f64(*x);
    }
}

/// Batch ln entry point used on AVX-512 targets.
#[cfg(target_feature = "avx512f")]
pub(crate) fn ln_f64_batch_avx512(inputs: &[f64], out: &mut [f64]) {
    debug_assert_eq!(inputs.len(), out.len());
    unsafe { ln8_avx512(inputs, out) }
}
