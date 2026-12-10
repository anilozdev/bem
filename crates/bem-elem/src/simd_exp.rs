#![allow(unsafe_code)]

//! AVX-512 vectorized batch `exp` (isolated intrinsics module).
//!
//! This is the sole `unsafe` module in `bem-elem` (crate root is
//! `#![deny(unsafe_code)]`; this module is explicitly allowed).
//! Eight independent compensated-Horner evaluations are packed
//! lane-wise into `__m512d` registers: every arithmetic step is the
//! elementwise equivalent of the scalar DD sequence (two_prod via
//! FMA, two_sum, error-term accumulation, DD reduction), so each
//! lane's result is bit-identical to the scalar compensated path.
//! Lanes outside the fast range (non-finite, |x| > 700, or a
//! non-normal/non-finite result) are recomputed via scalar paths.

use crate::dd::{inv_ln2_dd, DD};
use crate::exp::{exp_f64, factorial_reciprocals, ln2_16384_dd, turns_16384};
#[cfg(target_feature = "avx512f")]
use std::arch::x86_64::{
    __m512d, __m512i, _mm512_add_pd, _mm512_cvtepi64_pd, _mm512_cvtpd_epi64, _mm512_fmadd_pd,
    _mm512_loadu_pd, _mm512_mul_pd, _mm512_scalef_pd, _mm512_set1_pd, _mm512_srai_epi64,
    _mm512_storeu_pd, _mm512_storeu_si512, _mm512_sub_pd,
};

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn two_sum512(a: __m512d, b: __m512d) -> (__m512d, __m512d) {
    let s = _mm512_add_pd(a, b);
    let bb = _mm512_sub_pd(s, a);
    let e = _mm512_add_pd(_mm512_sub_pd(a, _mm512_sub_pd(s, bb)), _mm512_sub_pd(b, bb));
    (s, e)
}

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn quick_two_sum512(a: __m512d, b: __m512d) -> (__m512d, __m512d) {
    let s = _mm512_add_pd(a, b);
    let e = _mm512_sub_pd(b, _mm512_sub_pd(s, a));
    (s, e)
}

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn two_prod512(a: __m512d, b: __m512d) -> (__m512d, __m512d) {
    let p = _mm512_mul_pd(a, b);
    // e = fl(a*b - p) via FMA, exactly like scalar mul_add(a, b, -p)
    // (fnmadd would negate the error term and break bit-identity).
    let e = _mm512_fmadd_pd(a, b, _mm512_sub_pd(_mm512_set1_pd(0.0), p));
    (p, e)
}

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn dd_add512(
    a_hi: __m512d,
    a_lo: __m512d,
    b_hi: __m512d,
    b_lo: __m512d,
) -> (__m512d, __m512d) {
    let (s, e0) = two_sum512(a_hi, b_hi);
    let (t, e2) = two_sum512(a_lo, b_lo);
    let e1 = _mm512_add_pd(e0, t);
    let (s, e1) = quick_two_sum512(s, e1);
    let e = _mm512_add_pd(e1, e2);
    quick_two_sum512(s, e)
}

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn dd_mul_f64_512(hi: __m512d, lo: __m512d, b: __m512d) -> (__m512d, __m512d) {
    let (p, e0) = two_prod512(hi, b);
    let e = _mm512_add_pd(e0, _mm512_mul_pd(lo, b));
    quick_two_sum512(p, e)
}

/// Packed DD `exp` core: DD result (hi, lo) for packed DD inputs,
/// mirroring scalar `exp_dd` operation sequences (ln2/16384 grid,
/// degree-4 compensated series, turn table, power-of-two scale).
/// Used by batch exp (lo = 0) and by batch erf for `exp(-z)`.
#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn exp8_dd512(
    x_hi: __m512d,
    x_lo: __m512d,
    ln2_16384: DD,
    inv16384_hi: f64,
    turns: &[DD; 16384],
    coeffs: &[DD],
) -> (__m512d, __m512d) {
    // k16384 = round-to-nearest-even(x * 16384/inv_ln2) elementwise
    // (ln2/16384 grid, mirroring scalar exp_dd).
    let kv = _mm512_cvtpd_epi64(_mm512_mul_pd(x_hi, _mm512_set1_pd(inv16384_hi)));
    let kf = _mm512_cvtepi64_pd(kv);
    // r = DD(x) - k16384 * (ln2/16384) (DD mul_f64 then DD sub).
    let (prod_hi, prod_lo) = dd_mul_f64_512(
        _mm512_set1_pd(ln2_16384.hi),
        _mm512_set1_pd(ln2_16384.lo),
        kf,
    );
    let zero = _mm512_set1_pd(0.0);
    let (r_hi, r_lo) = dd_add512(
        x_hi,
        x_lo,
        _mm512_sub_pd(zero, prod_hi),
        _mm512_sub_pd(zero, prod_lo),
    );
    // Compensated Horner at r.hi, degree 4 (|r| <= ln2/32768).
    let top = coeffs.get(4).copied().unwrap_or(DD::ONE);
    let mut p = _mm512_set1_pd(top.hi);
    let mut e = _mm512_set1_pd(top.lo);
    for coeff in coeffs.get(..4).unwrap_or(&[]).iter().rev() {
        let (prod, pi) = two_prod512(p, r_hi);
        let (s, sg) = two_sum512(prod, _mm512_set1_pd(coeff.hi));
        e = _mm512_add_pd(_mm512_mul_pd(e, r_hi), pi);
        e = _mm512_add_pd(_mm512_add_pd(e, sg), _mm512_set1_pd(coeff.lo));
        p = s;
    }
    let (v_hi, v_lo) = quick_two_sum512(p, e);
    // Correction for r.lo: v * (1 + r.lo) as DD multiply-add.
    let (c_hi, c_lo) = dd_mul_f64_512(v_hi, v_lo, r_lo);
    let (v_hi, v_lo) = dd_add512(v_hi, v_lo, c_hi, c_lo);
    // 16384th-turn factor exp((k16384 mod 16384)·ln2/16384) by
    // per-lane table lookup (k16384 & 16383 is the Euclidean
    // remainder for two's-complement lanes).
    let mut k_arr = [0i64; 8];
    _mm512_storeu_si512(k_arr.as_mut_ptr().cast::<__m512i>(), kv);
    let mut turn_hi = [0.0f64; 8];
    let mut turn_lo = [0.0f64; 8];
    for lane in 0..8 {
        let idx = (k_arr.get(lane).copied().unwrap_or(0) & 16383) as usize;
        let turn = turns.get(idx).copied().unwrap_or(DD::ONE);
        if let Some(slot) = turn_hi.get_mut(lane) {
            *slot = turn.hi;
        }
        if let Some(slot) = turn_lo.get_mut(lane) {
            *slot = turn.lo;
        }
    }
    let (v_hi, v_lo) = dd_mul512(
        v_hi,
        v_lo,
        _mm512_loadu_pd(turn_hi.as_ptr()),
        _mm512_loadu_pd(turn_lo.as_ptr()),
    );
    // Scale by 2^(k16384/16384) (arithmetic shift = Euclidean div).
    let qf = _mm512_cvtepi64_pd(_mm512_srai_epi64::<14>(kv));
    let scaled_hi = _mm512_scalef_pd(v_hi, qf);
    let scaled_lo = _mm512_scalef_pd(v_lo, qf);
    (scaled_hi, scaled_lo)
}

/// Vectorized batch exp over full 8-element chunks; the trailing
/// remainder (< 8 elements) is computed scalar-wise by the caller
/// contract of this helper (it handles only full chunks).
#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn exp8_avx512(inputs: &[f64], out: &mut [f64]) {
    let ln2_16384 = ln2_16384_dd();
    let inv16384_hi = inv_ln2_dd().hi * 16384.0;
    let turns = turns_16384();
    let coeffs = factorial_reciprocals();
    let (in_full, in_rem) = inputs.as_chunks::<8>();
    let (out_full, out_rem) = out.as_chunks_mut::<8>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let xv = _mm512_loadu_pd(inp.as_ptr());
        let (scaled_hi, scaled_lo) = exp8_dd512(
            xv,
            _mm512_set1_pd(0.0),
            ln2_16384,
            inv16384_hi,
            turns,
            coeffs,
        );
        let y = _mm512_add_pd(scaled_hi, scaled_lo);
        _mm512_storeu_pd(outp.as_mut_ptr(), y);
        // Per-lane fallback for out-of-range / non-normal results.
        for lane in 0..8 {
            let x = inp.get(lane).copied().unwrap_or(0.0);
            let got = outp.get(lane).copied().unwrap_or(0.0);
            let bad = !x.is_finite()
                || x < -700.0
                || x > 700.0
                || !got.is_finite()
                || got == 0.0
                || got.is_subnormal();
            if bad {
                if let Some(slot) = outp.get_mut(lane) {
                    *slot = exp_f64(x);
                }
            }
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = exp_f64(*x);
    }
}

/// DD × DD multiply, vectorized (mirrors `DD::mul` operation order).
#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn dd_mul512(
    a_hi: __m512d,
    a_lo: __m512d,
    b_hi: __m512d,
    b_lo: __m512d,
) -> (__m512d, __m512d) {
    let (p, e0) = two_prod512(a_hi, b_hi);
    let cross = _mm512_add_pd(_mm512_mul_pd(a_hi, b_lo), _mm512_mul_pd(a_lo, b_hi));
    let e = _mm512_add_pd(e0, cross);
    quick_two_sum512(p, e)
}

/// Compensated Horner evaluation over packed lanes (mirrors
/// `DD::polyval_compensated` operation order per lane).
#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn polyval_compensated512(coeffs: &[DD], x: __m512d) -> (__m512d, __m512d) {
    let top = coeffs.last().copied().unwrap_or(DD::ONE);
    let mut p = _mm512_set1_pd(top.hi);
    let mut e = _mm512_set1_pd(top.lo);
    for coeff in coeffs.iter().rev().skip(1) {
        let (prod, pi) = two_prod512(p, x);
        let (s, sg) = two_sum512(prod, _mm512_set1_pd(coeff.hi));
        e = _mm512_add_pd(_mm512_mul_pd(e, x), pi);
        e = _mm512_add_pd(_mm512_add_pd(e, sg), _mm512_set1_pd(coeff.lo));
        p = s;
    }
    quick_two_sum512(p, e)
}

/// Plain f64 Horner over DD coefficient leading words, packed
/// (mirrors `trig_series::polyval_f64` operation order). Used for
/// derivative-correction polynomials whose result is only ever
/// multiplied by a `lo` part (~2⁻⁵³ relative), so a few-ulp f64
/// error contributes ≲2⁻¹⁰⁰ relative — at a fraction of the
/// compensated evaluation's cost.
#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn polyval_f64_512(coeffs: &[DD], x: __m512d) -> __m512d {
    let top = coeffs.last().copied().unwrap_or(DD::ONE);
    let mut p = _mm512_set1_pd(top.hi);
    for coeff in coeffs.iter().rev().skip(1) {
        p = _mm512_add_pd(_mm512_mul_pd(p, x), _mm512_set1_pd(coeff.hi));
    }
    p
}

/// Batch exp entry point used on AVX-512 targets.
#[cfg(target_feature = "avx512f")]
pub(crate) fn exp_f64_batch_avx512(inputs: &[f64], out: &mut [f64]) {
    debug_assert_eq!(inputs.len(), out.len());
    unsafe { exp8_avx512(inputs, out) }
}
