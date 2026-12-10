//! AVX-512 vectorized batch `sin`/`cos` (isolated intrinsics module).
//!
//! Eight lanes execute the scalar Cody–Waite reduction packed into
//! `__m512d`/`__m512i` registers (DD multiply by `2/π`, magic-style
//! ties-to-even rounding via the hardware convert, and the four
//! exact limb subtractions), then the compensated-Horner series
//! with derivative correction — the same operation sequences as
//! the scalar compensated path, so per-lane results are identical
//! on the fast-path domain. Lanes outside that domain (non-finite,
//! `|x| > 2^20`, cancellation guard, suspicious residual) are
//! recomputed via the scalar wrappers (which take the Payne–Hanek
//! path where required).

#![allow(unsafe_code)]

use crate::cody_waite::{pi2_limbs, two_over_pi_dd, FAST_PATH_MAX, GUARD_R_HI, R_HI_MAX};
use crate::dd::DD;
use crate::simd_exp::{
    dd_add512, dd_mul512, dd_mul_f64_512, polyval_compensated512, quick_two_sum512, two_sum512,
};
use crate::trig::{cos_f64, sin_f64};
use crate::trig_series::{cos_coeffs, cos_deriv_coeffs, sin_coeffs, sin_deriv_coeffs, trig_deg};
#[cfg(target_feature = "avx512f")]
use std::arch::x86_64::{
    __m512d, __m512i, __mmask8, _mm512_add_pd, _mm512_and_pd, _mm512_and_si512,
    _mm512_castpd_si512, _mm512_cmpeq_epi64_mask, _mm512_cvtepi64_pd, _mm512_cvtpd_epi64,
    _mm512_loadu_pd, _mm512_mask_mov_pd, _mm512_movepi64_mask, _mm512_mul_pd, _mm512_set1_epi64,
    _mm512_set1_pd, _mm512_srai_epi64, _mm512_storeu_pd, _mm512_storeu_si512, _mm512_sub_pd,
};

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dd_neg512(hi: __m512d, lo: __m512d) -> (__m512d, __m512d) {
    let zero = _mm512_set1_pd(0.0);
    (_mm512_sub_pd(zero, hi), _mm512_sub_pd(zero, lo))
}

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dd_add_f64_512(hi: __m512d, lo: __m512d, b: __m512d) -> (__m512d, __m512d) {
    let (s, e0) = two_sum512(hi, b);
    let e = _mm512_add_pd(e0, lo);
    quick_two_sum512(s, e)
}

/// Vectorized Cody–Waite reduction of packed `|x|` lanes.
/// Returns `(r_hi, r_lo, k_epi64)`.
#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn reduce512(xv: __m512d) -> (__m512d, __m512d, __m512i) {
    let zero = _mm512_set1_pd(0.0);
    let two_over_pi = two_over_pi_dd();
    let (y_hi, y_lo) = dd_mul512(
        xv,
        zero,
        _mm512_set1_pd(two_over_pi.hi),
        _mm512_set1_pd(two_over_pi.lo),
    );
    let y = _mm512_add_pd(y_hi, y_lo);
    // Round-to-nearest-even via the 2^52 magic addition, then convert.
    let magic = _mm512_set1_pd(4_503_599_627_370_496.0);
    let rounded = _mm512_sub_pd(_mm512_add_pd(y, magic), magic);
    let kv: __m512i = _mm512_cvtpd_epi64(rounded);
    let kf = _mm512_cvtepi64_pd(kv);
    let mut r_hi = xv;
    let mut r_lo = zero;
    for limb in pi2_limbs().iter() {
        let prod = _mm512_mul_pd(kf, _mm512_set1_pd(*limb));
        let (next_hi, next_lo) = dd_add_f64_512(r_hi, r_lo, _mm512_sub_pd(zero, prod));
        r_hi = next_hi;
        r_lo = next_lo;
    }
    (r_hi, r_lo, kv)
}

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn batch_p512(
    z_hi: __m512d,
    z_lo: __m512d,
    coeffs: &[DD],
    derivs: &[DD],
) -> (__m512d, __m512d) {
    let (p_hi, p_lo) = polyval_compensated512(coeffs, z_hi);
    let (dp_hi, dp_lo) = polyval_compensated512(derivs, z_hi);
    let (c_hi, c_lo) = dd_mul_f64_512(dp_hi, dp_lo, z_lo);
    dd_add512(p_hi, p_lo, c_hi, c_lo)
}

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn trig_batch8_avx512(inputs: &[f64], out: &mut [f64], is_sin: bool) {
    let (in_full, in_rem) = inputs.as_chunks::<8>();
    let (out_full, out_rem) = out.as_chunks_mut::<8>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let xv = _mm512_loadu_pd(inp.as_ptr());
        let abs_mask = _mm512_set1_pd(f64::from_bits(0x7FFF_FFFF_FFFF_FFFF));
        let x_abs = _mm512_and_pd(xv, abs_mask);
        let (r_hi, r_lo, kv) = reduce512(x_abs);
        let mut r_hi_arr = [0.0f64; 8];
        let mut k_arr = [0i64; 8];
        _mm512_storeu_pd(r_hi_arr.as_mut_ptr(), r_hi);
        _mm512_storeu_si512(k_arr.as_mut_ptr().cast::<__m512i>(), kv);
        let max_ar = r_hi_arr.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let deg = trig_deg(max_ar);
        let (z_hi0, z_lo0) = dd_mul512(r_hi, r_lo, r_hi, r_lo);
        let zero = _mm512_set1_pd(0.0);
        let z_hi = _mm512_sub_pd(zero, z_hi0);
        let z_lo = _mm512_sub_pd(zero, z_lo0);
        let (ps_hi, ps_lo) = batch_p512(
            z_hi,
            z_lo,
            sin_coeffs().get(..=deg).unwrap_or(&[]),
            sin_deriv_coeffs().get(..deg).unwrap_or(&[]),
        );
        let (pc_hi, pc_lo) = batch_p512(
            z_hi,
            z_lo,
            cos_coeffs().get(..=deg).unwrap_or(&[]),
            cos_deriv_coeffs().get(..deg).unwrap_or(&[]),
        );
        let (s_hi, s_lo) = dd_mul512(ps_hi, ps_lo, r_hi, r_lo);
        let qv = _mm512_and_si512(kv, _mm512_set1_epi64(3));
        let m1: __mmask8 = _mm512_cmpeq_epi64_mask(qv, _mm512_set1_epi64(1));
        let m2: __mmask8 = _mm512_cmpeq_epi64_mask(qv, _mm512_set1_epi64(2));
        let (mut res_hi, mut res_lo) = if is_sin { (s_hi, s_lo) } else { (pc_hi, pc_lo) };
        if is_sin {
            res_hi = _mm512_mask_mov_pd(res_hi, m1, pc_hi);
            res_lo = _mm512_mask_mov_pd(res_lo, m1, pc_lo);
            let (ns_hi, ns_lo) = dd_neg512(s_hi, s_lo);
            res_hi = _mm512_mask_mov_pd(res_hi, m2, ns_hi);
            res_lo = _mm512_mask_mov_pd(res_lo, m2, ns_lo);
            let (nc_hi, nc_lo) = dd_neg512(pc_hi, pc_lo);
            res_hi = _mm512_mask_mov_pd(
                res_hi,
                _mm512_cmpeq_epi64_mask(qv, _mm512_set1_epi64(3)),
                nc_hi,
            );
            res_lo = _mm512_mask_mov_pd(
                res_lo,
                _mm512_cmpeq_epi64_mask(qv, _mm512_set1_epi64(3)),
                nc_lo,
            );
            let sign_mask: __mmask8 =
                _mm512_movepi64_mask(_mm512_srai_epi64::<63>(_mm512_castpd_si512(xv)));
            let factor = _mm512_mask_mov_pd(_mm512_set1_pd(1.0), sign_mask, _mm512_set1_pd(-1.0));
            res_hi = _mm512_mul_pd(res_hi, factor);
            res_lo = _mm512_mul_pd(res_lo, factor);
        } else {
            res_hi = _mm512_mask_mov_pd(res_hi, m1, _mm512_sub_pd(zero, s_hi));
            res_lo = _mm512_mask_mov_pd(res_lo, m1, _mm512_sub_pd(zero, s_lo));
            let (nc_hi, nc_lo) = dd_neg512(pc_hi, pc_lo);
            res_hi = _mm512_mask_mov_pd(res_hi, m2, nc_hi);
            res_lo = _mm512_mask_mov_pd(res_lo, m2, nc_lo);
            res_hi = _mm512_mask_mov_pd(
                res_hi,
                _mm512_cmpeq_epi64_mask(qv, _mm512_set1_epi64(3)),
                s_hi,
            );
            res_lo = _mm512_mask_mov_pd(
                res_lo,
                _mm512_cmpeq_epi64_mask(qv, _mm512_set1_epi64(3)),
                s_lo,
            );
        }
        let y = _mm512_add_pd(res_hi, res_lo);
        _mm512_storeu_pd(outp.as_mut_ptr(), y);
        // Per-lane fallback: anything outside the Cody-Waite domain
        // or the cancellation guard goes through the scalar path
        // (which itself falls back to Payne-Hanek where required).
        for lane in 0..8 {
            let x = inp.get(lane).copied().unwrap_or(0.0);
            let r_hi_lane = r_hi_arr.get(lane).copied().unwrap_or(0.0);
            let k_lane = k_arr.get(lane).copied().unwrap_or(0);
            let bad = !x.is_finite()
                || x.abs() > FAST_PATH_MAX
                || (k_lane != 0 && r_hi_lane.abs() < GUARD_R_HI)
                || r_hi_lane.abs() > R_HI_MAX;
            if bad {
                if let Some(slot) = outp.get_mut(lane) {
                    *slot = if is_sin { sin_f64(x) } else { cos_f64(x) };
                }
            }
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = if is_sin { sin_f64(*x) } else { cos_f64(*x) };
    }
}

/// Batch sin entry point used on AVX-512 targets.
#[cfg(target_feature = "avx512f")]
pub(crate) fn sin_f64_batch_avx512(inputs: &[f64], out: &mut [f64]) {
    debug_assert_eq!(inputs.len(), out.len());
    unsafe { trig_batch8_avx512(inputs, out, true) }
}

/// Batch cos entry point used on AVX-512 targets.
#[cfg(target_feature = "avx512f")]
pub(crate) fn cos_f64_batch_avx512(inputs: &[f64], out: &mut [f64]) {
    debug_assert_eq!(inputs.len(), out.len());
    unsafe { trig_batch8_avx512(inputs, out, false) }
}
