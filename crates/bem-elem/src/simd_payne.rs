//! Vectorized Payne–Hanek-style reduction for large batch sin/cos
//! lanes (isolated intrinsics module; see `simd_trig.rs`).
//!
//! Domain: finite `|x|` with binary exponent `e` in `[20, 127]`
//! (the Cody–Waite fast path in `simd_trig.rs` covers the rest of
//! the small domain; anything else falls back to the scalar
//! big-integer Payne–Hanek in `trig.rs`).
//!
//! * Quotient: `k = round(x · 2/π)` is computed *exactly* with
//!   integer arithmetic per lane — `x = M·2^(e-52)` (53-bit `M`)
//!   times `C = floor((2/π)·2^192)` gives a 244-bit product whose
//!   rounding shift yields `k < 2^128`. Lanes whose fractional
//!   part lies within `2^-40` (absolute, in `y = x·2/π` units) of
//!   the `.5` rounding boundary are rejected (the `C` truncation
//!   error there is `< 2^-64`, so the guard has huge margin) and
//!   fall back to the scalar path.
//! * Residual: `r = x − k·(π/2)` with π/2 split into ten 26-bit
//!   limbs and `k` into 26-bit chunks (every partial product is
//!   exact in f64), subtracted largest-first into a compensated
//!   accumulator (`acc` plus a two-word error term). The result
//!   matches the exact residual rounded to double-double in
//!   practice (0 mismatches in 1500-case prototype sampling);
//!   π/2 truncation contributes `< 2^-130` absolute error.

#![allow(unsafe_code)]

use crate::cody_waite::{pi2_limbs26, two_over_pi_scaled192};
use crate::dd::mul_pow2;
use crate::simd_exp::{quick_two_sum512, two_sum512};
#[cfg(target_feature = "avx512f")]
use std::arch::x86_64::{
    __m512d, _mm512_add_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_set1_pd, _mm512_sub_pd,
};

/// Chunk/limb width for the exact partial products (26 + 26 ≤ 53).
const CHUNK_BITS: u32 = 26;
/// Largest exponent handled here (quotient fits in `u128`).
const MAX_E: i32 = 127;
/// Smallest exponent handled here (Cody–Waite covers `|x| ≤ 2^20`).
const MIN_E: i32 = 20;

#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dd_add_f64_512(hi: __m512d, lo: __m512d, b: __m512d) -> (__m512d, __m512d) {
    let (s, e0) = two_sum512(hi, b);
    let e = _mm512_add_pd(e0, lo);
    quick_two_sum512(s, e)
}

/// Extract `count` (≤ 64) bits of the little-endian limb array
/// starting at bit `start`.
#[cfg(target_feature = "avx512f")]
fn bits_at(p: &[u64; 4], start: usize, count: usize) -> u64 {
    let word = start / 64;
    let offset = start % 64;
    let lo = p.get(word).copied().unwrap_or(0) >> offset;
    let mut out = lo;
    if offset + count > 64 {
        let hi = p.get(word + 1).copied().unwrap_or(0);
        out |= hi << (64 - offset);
    }
    if count < 64 {
        out &= (1u64 << count) - 1;
    }
    out
}

/// Add `val` into the 4-limb accumulator at limb `idx`, propagating carry.
#[cfg(target_feature = "avx512f")]
fn add_at(p: &mut [u64; 4], mut idx: usize, mut val: u64) {
    while val != 0 && idx < 4 {
        match p.get_mut(idx) {
            Some(slot) => {
                let cur = *slot as u128 + val as u128;
                *slot = cur as u64;
                val = (cur >> 64) as u64;
            }
            None => break,
        }
        idx += 1;
    }
}

/// Exact quotient `k = round(|x| · 2/π)` for one lane, or `None`
/// outside the domain / near the `.5` boundary. Returns `(k, e)`.
#[cfg(target_feature = "avx512f")]
fn large_quotient(x_abs: f64) -> Option<(u128, i32)> {
    let bits = x_abs.to_bits();
    let e = (((bits >> 52) & 0x7ff) as i32) - 1023;
    if !(MIN_E..=MAX_E).contains(&e) {
        return None;
    }
    // x = M · 2^(e-52), M a 53-bit integer.
    let mant: u64 = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    let c = two_over_pi_scaled192();
    // P = M · C (244 bits, 4 limbs).
    let mut p = [0u64; 4];
    for (i, limb) in c.iter().enumerate() {
        let prod = mant as u128 * *limb as u128;
        add_at(&mut p, i, prod as u64);
        add_at(&mut p, i + 1, (prod >> 64) as u64);
    }
    // y = P · 2^(e-52-192); k = round(P / 2^shift), shift = 244 - e.
    let shift = (244 - e) as usize;
    // Guard: fractional top-40 field at the .5 boundary => reject.
    let field = bits_at(&p, shift - 40, 40);
    if field == (1u64 << 39) || field == (1u64 << 39) - 1 {
        return None;
    }
    let lo = bits_at(&p, shift, 64) as u128;
    let hi = bits_at(&p, shift + 64, 64) as u128;
    let mut k = lo | (hi << 64);
    // Round half up when the bit just below the shift is set.
    if bits_at(&p, shift - 1, 1) == 1 {
        k = k.checked_add(1)?;
    }
    Some((k, e))
}

/// Vectorized large-argument reduction of packed `|x|` lanes.
/// Returns `(r_hi, r_lo, q_mod4, ok)` packed/vector + per-lane
/// arrays; lanes with `ok == false` must use the scalar path.
#[cfg(target_feature = "avx512f")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn large_reduce512(
    x_abs: __m512d,
    inp: &[f64; 8],
) -> (__m512d, __m512d, [i64; 8], [bool; 8]) {
    let zero = _mm512_set1_pd(0.0);
    let mut chunks = [[0.0f64; 8]; 5];
    let mut qmod = [0i64; 8];
    let mut ok = [false; 8];
    let mut max_e: i32 = MIN_E;
    for lane in 0..8 {
        let x = inp.get(lane).copied().unwrap_or(0.0).abs();
        if let Some((k, e)) = large_quotient(x) {
            max_e = max_e.max(e);
            if let Some(slot) = ok.get_mut(lane) {
                *slot = true;
            }
            if let Some(slot) = qmod.get_mut(lane) {
                *slot = (k & 3) as i64;
            }
            for j in 0..5usize {
                let chunk = ((k >> (CHUNK_BITS * j as u32)) & 0x03FF_FFFF) as f64;
                let scaled = mul_pow2(chunk, (CHUNK_BITS * j as u32) as i32);
                if let Some(col) = chunks.get_mut(j) {
                    if let Some(slot) = col.get_mut(lane) {
                        *slot = scaled;
                    }
                }
            }
        }
    }
    if !ok.iter().any(|v| *v) {
        return (x_abs, zero, qmod, ok);
    }
    let nchunk = (((max_e + 2) as usize).div_ceil(CHUNK_BITS as usize)).clamp(1, 5);
    let nlimb = (((max_e + 131) as usize).div_ceil(CHUNK_BITS as usize)).clamp(1, 10);
    let limbs = pi2_limbs26();
    let mut kvec = [zero; 5];
    for (slot, col) in kvec.iter_mut().zip(chunks.iter()) {
        *slot = _mm512_loadu_pd(col.as_ptr());
    }
    // Compensated subtraction, largest partial products first
    // (diagonal d = j - i descending).
    let mut acc = x_abs;
    let mut ehi = zero;
    let mut elo = zero;
    for d in (-(nlimb as i32 - 1)..=(nchunk as i32 - 1)).rev() {
        for i in 0..nlimb {
            let j = i as i32 + d;
            if !(0..nchunk as i32).contains(&j) {
                continue;
            }
            let kc = match kvec.get(j as usize) {
                Some(v) => *v,
                None => continue,
            };
            let limb = limbs.get(i).copied().unwrap_or(0.0);
            let prod = _mm512_mul_pd(kc, _mm512_set1_pd(limb));
            let (s, sigma) = two_sum512(acc, _mm512_sub_pd(zero, prod));
            acc = s;
            let (e2, sig2) = two_sum512(ehi, sigma);
            ehi = e2;
            elo = _mm512_add_pd(elo, sig2);
        }
    }
    let (r_hi, r_lo) = dd_add_f64_512(acc, zero, ehi);
    let (r_hi, r_lo) = dd_add_f64_512(r_hi, r_lo, elo);
    (r_hi, r_lo, qmod, ok)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trig::reduce_pi2_payne_hanek;

    #[test]
    fn quotient_matches_payne_hanek_mod4() {
        // Deterministic pseudo-random large lanes (splitmix64 bits
        // reshaped into exponent range [20, 127]).
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut checked = 0usize;
        for i in 0..4000u64 {
            let e = 20 + i % 108;
            let mant = next() & ((1u64 << 52) - 1);
            let x = f64::from_bits(((e + 1023) << 52) | mant);
            let Some((k, _)) = large_quotient(x) else {
                continue;
            };
            let (_, qmod) = reduce_pi2_payne_hanek(x);
            assert_eq!(k & 3, qmod as u128, "qmod mismatch at x={x:?}");
            checked += 1;
        }
        assert!(checked > 3000, "checked {checked}");
    }
}
