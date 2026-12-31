//! AVX-512 vectorized Ziv quick path for batch `exp` and `ln`.
//!
//! Eight lanes evaluate the same per-lane sequence as the scalar
//! quick path. Table lookups use gathers of the split hi/lo arrays.
//! Each lane then runs the scalar Ziv test; a reject falls back to
//! the scalar `exp_f64` / `ln_f64` kernel (quick-or-DD), which is
//! bit-identical to the DD oracle.

#![allow(unsafe_code)]

use crate::bounds::ziv_round_f64_ulp_abs;
use crate::dd::ln2_dd;
use crate::quick::{
    exp_quick_table, ln_quick_table, ziv_exp, ABS_QUICK_LN, EPS_DD_LN, EXP_LOG2_TABLE,
    EXP_QUICK_X_MAX, EXP_QUICK_X_MIN, EXP_TABLE_LEN, LN_LOG2_TABLE, LN_TINY,
};
use crate::quick_batch::{exp_dd_lane, ln_dd_lane};
use crate::simd_exp::{
    dd_add512, dd_mul512, dd_mul_f64_512, quick_two_sum512, two_prod512, two_sum512,
};
use std::arch::x86_64::{
    __m512d, __m512i, _mm512_add_pd, _mm512_and_si512, _mm512_cmp_pd_mask, _mm512_cvtepi64_pd,
    _mm512_cvtpd_epi64, _mm512_i64gather_pd, _mm512_loadu_pd, _mm512_loadu_si512,
    _mm512_mask_blend_pd, _mm512_mul_pd, _mm512_set1_epi64, _mm512_set1_pd, _mm512_srai_epi64,
    _mm512_storeu_pd, _mm512_storeu_si512, _mm512_sub_pd, _CMP_GE_OQ,
};

const MAGIC: f64 = 4_503_599_627_370_496.0;
const SQRT2: f64 = std::f64::consts::SQRT_2;

#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn round_nearest_i64_signed512(y: __m512d) -> __m512i {
    let mag = _mm512_set1_pd(MAGIC);
    let pos = _mm512_sub_pd(_mm512_add_pd(y, mag), mag);
    let neg = _mm512_add_pd(_mm512_sub_pd(y, mag), mag);
    let ge0 = _mm512_cmp_pd_mask(y, _mm512_set1_pd(0.0), _CMP_GE_OQ);
    _mm512_cvtpd_epi64(_mm512_mask_blend_pd(ge0, neg, pos))
}

#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn gather_table(idx: __m512i, table: &[f64]) -> __m512d {
    _mm512_i64gather_pd::<8>(idx, table.as_ptr())
}

/// Packed image of [`crate::quick::try_exp_f64_at`] before the Ziv test.
#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn exp8_quick_pair(x: __m512d) -> (__m512d, __m512d, [i64; 8], [f64; 8]) {
    let table = exp_quick_table();
    let kv = round_nearest_i64_signed512(_mm512_mul_pd(x, _mm512_set1_pd(table.inv_ln2_n)));
    let kf = _mm512_cvtepi64_pd(kv);
    let (prod_hi, prod_lo) = dd_mul_f64_512(
        _mm512_set1_pd(table.ln2_n.hi),
        _mm512_set1_pd(table.ln2_n.lo),
        kf,
    );
    let zero = _mm512_set1_pd(0.0);
    let (r_hi, r_lo) = dd_add512(
        x,
        zero,
        _mm512_sub_pd(zero, prod_hi),
        _mm512_sub_pd(zero, prod_lo),
    );
    let rh = r_hi;
    let s2 = _mm512_mul_pd(rh, rh);
    let h = _mm512_add_pd(
        _mm512_set1_pd(table.c3),
        _mm512_mul_pd(
            rh,
            _mm512_add_pd(
                _mm512_set1_pd(table.c4),
                _mm512_mul_pd(
                    rh,
                    _mm512_add_pd(
                        _mm512_set1_pd(table.c5),
                        _mm512_mul_pd(rh, _mm512_set1_pd(table.c6)),
                    ),
                ),
            ),
        ),
    );
    let tail = _mm512_mul_pd(s2, _mm512_add_pd(_mm512_set1_pd(0.5), _mm512_mul_pd(rh, h)));
    let (s, e) = quick_two_sum512(_mm512_set1_pd(1.0), rh);
    let (p_hi, p_lo) = two_sum512(s, _mm512_add_pd(_mm512_add_pd(r_lo, tail), e));
    let j = _mm512_and_si512(kv, _mm512_set1_epi64((EXP_TABLE_LEN as i64) - 1));
    let t_hi = gather_table(j, &table.t_hi);
    let t_lo = gather_table(j, &table.t_lo);
    let (y_hi, y_lo) = dd_mul512(p_hi, p_lo, t_hi, t_lo);
    let k_scale = _mm512_srai_epi64::<{ EXP_LOG2_TABLE as u32 }>(kv);
    let mut k_shift = [0i64; 8];
    _mm512_storeu_si512(k_shift.as_mut_ptr().cast::<__m512i>(), k_scale);
    let mut scale = [1.0f64; 8];
    for lane in 0..8 {
        let k = k_shift.get(lane).copied().unwrap_or(0) as i32;
        if let Some(slot) = scale.get_mut(lane) {
            *slot = if (-1022..=1022).contains(&k) {
                f64::from_bits(((k + 1023) as u64) << 52)
            } else {
                f64::NAN
            };
        }
    }
    let sv = _mm512_loadu_pd(scale.as_ptr());
    let mut r_hi_arr = [0.0f64; 8];
    _mm512_storeu_pd(r_hi_arr.as_mut_ptr(), r_hi);
    (
        _mm512_mul_pd(y_hi, sv),
        _mm512_mul_pd(y_lo, sv),
        k_shift,
        r_hi_arr,
    )
}

#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn exp8_quick_or_dd(inputs: &[f64], out: &mut [f64]) {
    let (in_full, in_rem) = inputs.as_chunks::<8>();
    let (out_full, out_rem) = out.as_chunks_mut::<8>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let xv = _mm512_loadu_pd(inp.as_ptr());
        let (y_hi, y_lo, k_shift, r_hi_arr) = exp8_quick_pair(xv);
        let mut hi = [0.0f64; 8];
        let mut lo = [0.0f64; 8];
        _mm512_storeu_pd(hi.as_mut_ptr(), y_hi);
        _mm512_storeu_pd(lo.as_mut_ptr(), y_lo);
        for lane in 0..8 {
            let x = inp.get(lane).copied().unwrap_or(0.0);
            let h = hi.get(lane).copied().unwrap_or(0.0);
            let l = lo.get(lane).copied().unwrap_or(0.0);
            let k = k_shift.get(lane).copied().unwrap_or(0) as i32;
            let r = r_hi_arr.get(lane).copied().unwrap_or(1.0);
            let limbs_ok = h.is_finite()
                && l.is_finite()
                && h >= f64::MIN_POSITIVE
                && (l == 0.0 || l.abs() >= f64::MIN_POSITIVE);
            let ziv = if x > EXP_QUICK_X_MIN
                && x < EXP_QUICK_X_MAX
                && (-1022..=1022).contains(&k)
                && r.abs() <= 0.0007
                && limbs_ok
            {
                ziv_exp(h, l)
            } else {
                None
            };
            if let Some(slot) = outp.get_mut(lane) {
                *slot = ziv.unwrap_or_else(|| exp_dd_lane(x));
            }
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = exp_dd_lane(*x);
    }
}

#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn ln8_quick_or_dd(inputs: &[f64], out: &mut [f64]) {
    let table = ln_quick_table();
    let ln2 = ln2_dd();
    let (in_full, in_rem) = inputs.as_chunks::<8>();
    let (out_full, out_rem) = out.as_chunks_mut::<8>();
    let mut recip = [0.0f64; 9];
    for (k, slot) in recip.iter_mut().enumerate() {
        *slot = 1.0 / ((k + 1) as f64);
    }
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let mut e_arr = [0.0f64; 8];
        let mut m_arr = [1.0f64; 8];
        let mut idx_arr = [0i64; 8];
        let mut ok = [false; 8];
        for lane in 0..8 {
            let x = inp.get(lane).copied().unwrap_or(0.0);
            if !(x.is_finite() && x >= f64::MIN_POSITIVE) {
                continue;
            }
            let bits = x.to_bits();
            let field = ((bits >> 52) & 0x7ff) as i32;
            let mut e = field - 1023;
            let mut m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
            if m > SQRT2 {
                m *= 0.5;
                e += 1;
            }
            let m_bits = m.to_bits();
            let m_field = ((m_bits >> 52) & 0x7ff) as i32;
            let m_norm = if m_field == 1022 {
                e -= 1;
                m * 2.0
            } else {
                m
            };
            if !(1.0..2.0).contains(&m_norm) {
                continue;
            }
            let frac_bits = m_norm.to_bits() & ((1u64 << 52) - 1);
            let idx = (frac_bits >> (52 - LN_LOG2_TABLE as u32)) as i64;
            if let Some(slot) = e_arr.get_mut(lane) {
                *slot = e as f64;
            }
            if let Some(slot) = m_arr.get_mut(lane) {
                *slot = m_norm;
            }
            if let Some(slot) = idx_arr.get_mut(lane) {
                *slot = idx;
            }
            if let Some(slot) = ok.get_mut(lane) {
                *slot = true;
            }
        }
        let mv = _mm512_loadu_pd(m_arr.as_ptr());
        let idx = _mm512_loadu_si512(idx_arr.as_ptr().cast::<__m512i>());
        let inv_hi = gather_table(idx, &table.inv_hi);
        let inv_lo = gather_table(idx, &table.inv_lo);
        let ln_hi = gather_table(idx, &table.ln_hi);
        let ln_lo = gather_table(idx, &table.ln_lo);
        let (z_hi0, z_lo0) = dd_mul_f64_512(inv_hi, inv_lo, mv);
        let (z_hi, z_lo) = dd_add512(z_hi0, z_lo0, _mm512_set1_pd(-1.0), _mm512_set1_pd(0.0));
        let (z2h, z2e) = two_prod512(z_hi, z_hi);
        let z2_lo = _mm512_add_pd(z2e, _mm512_mul_pd(_mm512_add_pd(z_hi, z_hi), z_lo));
        let (half_hi, half_lo) = dd_mul_f64_512(z2h, z2_lo, _mm512_set1_pd(0.5));
        let zero = _mm512_set1_pd(0.0);
        let (lead_hi, lead_lo) = dd_add512(
            z_hi,
            z_lo,
            _mm512_sub_pd(zero, half_hi),
            _mm512_sub_pd(zero, half_lo),
        );
        let zh = z_hi;
        let tail_poly = _mm512_add_pd(
            _mm512_set1_pd(recip.get(2).copied().unwrap_or(0.0)),
            _mm512_mul_pd(
                zh,
                _mm512_add_pd(
                    _mm512_sub_pd(zero, _mm512_set1_pd(recip.get(3).copied().unwrap_or(0.0))),
                    _mm512_mul_pd(
                        zh,
                        _mm512_add_pd(
                            _mm512_set1_pd(recip.get(4).copied().unwrap_or(0.0)),
                            _mm512_mul_pd(
                                zh,
                                _mm512_add_pd(
                                    _mm512_sub_pd(
                                        zero,
                                        _mm512_set1_pd(recip.get(5).copied().unwrap_or(0.0)),
                                    ),
                                    _mm512_mul_pd(
                                        zh,
                                        _mm512_add_pd(
                                            _mm512_set1_pd(recip.get(6).copied().unwrap_or(0.0)),
                                            _mm512_mul_pd(
                                                zh,
                                                _mm512_sub_pd(
                                                    zero,
                                                    _mm512_set1_pd(
                                                        recip.get(7).copied().unwrap_or(0.0),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        );
        let tail = _mm512_mul_pd(_mm512_mul_pd(z2h, zh), tail_poly);
        let (s, e0) = two_sum512(lead_hi, tail);
        let (ln1p_hi, ln1p_lo) = quick_two_sum512(s, _mm512_add_pd(e0, lead_lo));
        let (ln_m_hi, ln_m_lo) = dd_add512(ln_hi, ln_lo, ln1p_hi, ln1p_lo);
        let ev = _mm512_loadu_pd(e_arr.as_ptr());
        let (e_hi, e_lo) = dd_mul_f64_512(_mm512_set1_pd(ln2.hi), _mm512_set1_pd(ln2.lo), ev);
        let (y_hi, y_lo) = dd_add512(ln_m_hi, ln_m_lo, e_hi, e_lo);
        let mut hi = [0.0f64; 8];
        let mut lo = [0.0f64; 8];
        let mut zabs = [0.0f64; 8];
        _mm512_storeu_pd(hi.as_mut_ptr(), y_hi);
        _mm512_storeu_pd(lo.as_mut_ptr(), y_lo);
        _mm512_storeu_pd(zabs.as_mut_ptr(), z_hi);
        for lane in 0..8 {
            let x = inp.get(lane).copied().unwrap_or(0.0);
            let h = hi.get(lane).copied().unwrap_or(0.0);
            let l = lo.get(lane).copied().unwrap_or(0.0);
            let z = zabs.get(lane).copied().unwrap_or(1.0);
            let limbs_ok = h.is_finite()
                && l.is_finite()
                && h.abs() >= f64::MIN_POSITIVE
                && (l == 0.0 || l.abs() >= f64::MIN_POSITIVE);
            let abs_dd = EPS_DD_LN * h.abs() + ABS_QUICK_LN;
            let ziv = if ok.get(lane).copied().unwrap_or(false)
                && z.abs() <= 0.002
                && limbs_ok
                && h.abs() >= LN_TINY
            {
                ziv_round_f64_ulp_abs(h, l, ABS_QUICK_LN + abs_dd)
            } else {
                None
            };
            if let Some(slot) = outp.get_mut(lane) {
                *slot = ziv.unwrap_or_else(|| ln_dd_lane(x));
            }
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = ln_dd_lane(*x);
    }
}

pub(crate) fn exp_f64_batch_avx512(inputs: &[f64], out: &mut [f64]) {
    debug_assert_eq!(inputs.len(), out.len());
    unsafe { exp8_quick_or_dd(inputs, out) }
}

pub(crate) fn ln_f64_batch_avx512(inputs: &[f64], out: &mut [f64]) {
    debug_assert_eq!(inputs.len(), out.len());
    unsafe { ln8_quick_or_dd(inputs, out) }
}
