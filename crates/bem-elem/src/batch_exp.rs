//! Batch `exp` for f64 slices: four (eight on AVX-512) independent
//! compensated-Horner evaluations interleaved step-by-step. Each
//! lane executes exactly the scalar operation sequence, so
//! per-element results are bit-identical to `exp_f64`.
//!
//! On the Generic tier the 4-lane loop first tries the Ziv quick
//! path and falls back per lane to the interleaved DD kernel. Other
//! tiers stay on the DD kernels.

use crate::dd::{inv_ln2_dd, DD};
use crate::exp::{exp_f64, factorial_reciprocals, ln2_16384_dd, turns_16384};

/// Four-wide interleaved compensated-Horner exp evaluation. Each
/// lane performs exactly the scalar compensated-Horner operation
/// sequence (same coefficients, same order per lane), so results
/// are bit-identical to `exp_f64` per element; interleaving four
/// independent evaluations exposes instruction-level parallelism
/// (and SLP packing) across lanes. Lanes outside the fast range
/// fall back to the scalar `exp_f64` path.
#[inline(always)]
pub(crate) fn exp_batch4<const FMA: bool>(x0: f64, x1: f64, x2: f64, x3: f64) -> [f64; 4] {
    let ln2_16384 = ln2_16384_dd();
    let turns = turns_16384();
    let inv_hi = inv_ln2_dd().hi;
    let reduce = |x: f64| -> (i64, DD) {
        let k = crate::cody_waite::round_nearest_i64(x * inv_hi * 16384.0);
        let r = DD::from_f64(x).sub(ln2_16384.mul_f64_at::<FMA>(k as f64));
        (k, r)
    };
    let (k0, r0) = reduce(x0);
    let (k1, r1) = reduce(x1);
    let (k2, r2) = reduce(x2);
    let (k3, r3) = reduce(x3);
    let coeffs = factorial_reciprocals();
    let top = coeffs.get(4).copied().unwrap_or(DD::ONE);
    let (mut p0, mut e0) = (top.hi, top.lo);
    let (mut p1, mut e1) = (top.hi, top.lo);
    let (mut p2, mut e2) = (top.hi, top.lo);
    let (mut p3, mut e3) = (top.hi, top.lo);
    for coeff in coeffs.get(..4).unwrap_or(&[]).iter().rev() {
        let (prod, pi) = crate::dd::two_prod_select::<FMA>(p0, r0.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e0 = e0 * r0.hi + pi;
        e0 = e0 + sg + coeff.lo;
        p0 = s;
        let (prod, pi) = crate::dd::two_prod_select::<FMA>(p1, r1.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e1 = e1 * r1.hi + pi;
        e1 = e1 + sg + coeff.lo;
        p1 = s;
        let (prod, pi) = crate::dd::two_prod_select::<FMA>(p2, r2.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e2 = e2 * r2.hi + pi;
        e2 = e2 + sg + coeff.lo;
        p2 = s;
        let (prod, pi) = crate::dd::two_prod_select::<FMA>(p3, r3.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e3 = e3 * r3.hi + pi;
        e3 = e3 + sg + coeff.lo;
        p3 = s;
    }
    let finish = |p: f64, e: f64, r: DD, k: i64, x: f64| -> f64 {
        if !x.is_finite() || x < -700.0 || x > 700.0 {
            return exp_f64(x);
        }
        let v = DD::new(p, e);
        let v = v.add(v.mul_f64_at::<FMA>(r.lo));
        let turn = turns
            .get(k.rem_euclid(16384) as usize)
            .copied()
            .unwrap_or(DD::ONE);
        let y = v
            .mul_at::<FMA>(turn)
            .scale_pow2(k.div_euclid(16384) as i32)
            .to_f64();
        if !y.is_finite() || y == 0.0 {
            exp_f64(x)
        } else {
            y
        }
    };
    [
        finish(p0, e0, r0, k0, x0),
        finish(p1, e1, r1, k1, x1),
        finish(p2, e2, r2, k2, x2),
        finish(p3, e3, r3, k3, x3),
    ]
}

pub fn exp_f64_batch(inputs: &[f64], out: &mut [f64]) {
    assert_eq!(inputs.len(), out.len(), "exp_f64_batch length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if bem_core::use_avx512_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_exp::exp_f64_batch_avx512(inputs, out);
            return;
        }
        if bem_core::use_avx2_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_avx2::exp_f64_batch(inputs, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bem_core::use_neon_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_neon::exp_f64_batch(inputs, out);
            return;
        }
    }
    #[cfg(test)]
    crate::fma_dispatch::note_batch_path(false);
    exp_batch4_chunks(inputs, out);
}

/// Four-wide interleaved `exp_dd` on double-double arguments.
/// Each lane follows `exp_dd_impl` (same reduction, series, turn
/// table, and `mul_pow2` scale), so the returned pairs match scalar
/// `exp_dd` bit for bit. Specials (`NaN`, `> 710`, `< -750`) take
/// the scalar exits.
#[inline(always)]
pub(crate) fn exp_dd_batch4<const FMA: bool>(args: [DD; 4]) -> [DD; 4] {
    let ln2_16384 = ln2_16384_dd();
    let turns = turns_16384();
    let inv_hi = inv_ln2_dd().hi;
    let mut special = [false; 4];
    let mut out = [DD::ZERO; 4];
    let mut ks = [0i32; 4];
    let mut rs = [DD::ZERO; 4];
    for lane in 0..4 {
        let x = args.get(lane).copied().unwrap_or(DD::ZERO);
        if x.hi.is_nan() {
            if let Some(slot) = special.get_mut(lane) {
                *slot = true;
            }
            if let Some(slot) = out.get_mut(lane) {
                *slot = x;
            }
            continue;
        }
        if x.hi > 710.0 {
            if let Some(slot) = special.get_mut(lane) {
                *slot = true;
            }
            if let Some(slot) = out.get_mut(lane) {
                *slot = DD {
                    hi: f64::INFINITY,
                    lo: 0.0,
                };
            }
            continue;
        }
        if x.hi < -750.0 {
            if let Some(slot) = special.get_mut(lane) {
                *slot = true;
            }
            continue;
        }
        let k = crate::cody_waite::round_nearest_i64(x.hi * inv_hi * 16384.0) as i32;
        let r = x.sub(ln2_16384.mul_f64_at::<FMA>(k as f64));
        if let Some(slot) = ks.get_mut(lane) {
            *slot = k;
        }
        if let Some(slot) = rs.get_mut(lane) {
            *slot = r;
        }
    }
    for lane in 0..4 {
        if special.get(lane).copied().unwrap_or(true) {
            continue;
        }
        let r = rs.get(lane).copied().unwrap_or(DD::ZERO);
        let k = ks.get(lane).copied().unwrap_or(0);
        let turn = turns
            .get(k.rem_euclid(16384) as usize)
            .copied()
            .unwrap_or(DD::ONE);
        // Same series, turn multiply, and `mul_pow2` scale as `exp_dd_impl`.
        let y = crate::exp::exp_series_at::<FMA>(r)
            .mul_at::<FMA>(turn)
            .scale_pow2(k.div_euclid(16384));
        if let Some(slot) = out.get_mut(lane) {
            *slot = y;
        }
    }
    out
}

/// Fill `out[i] = exp_dd(args[i])` four lanes at a time.
pub(crate) fn exp_dd_batch(args: &[DD], out: &mut [DD]) {
    debug_assert_eq!(args.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if bem_core::use_avx2_batch() {
            crate::simd_avx2::exp_dd_batch(args, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bem_core::use_neon_batch() {
            crate::simd_neon::exp_dd_batch(args, out);
            return;
        }
    }
    let (in_full, in_rem) = args.as_chunks::<4>();
    let (out_full, out_rem) = out.as_chunks_mut::<4>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let vals = crate::fma_dispatch::exp_dd_batch4([
            inp.first().copied().unwrap_or(DD::ZERO),
            inp.get(1).copied().unwrap_or(DD::ZERO),
            inp.get(2).copied().unwrap_or(DD::ZERO),
            inp.get(3).copied().unwrap_or(DD::ZERO),
        ]);
        for (slot, v) in outp.iter_mut().zip(vals.iter()) {
            *slot = *v;
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = crate::exp::exp_dd(*x);
    }
}

fn exp_batch4_chunks(inputs: &[f64], out: &mut [f64]) {
    let (in_full, in_rem) = inputs.as_chunks::<4>();
    let (out_full, out_rem) = out.as_chunks_mut::<4>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let mut it = inp.iter();
        let x0 = it.next().copied().unwrap_or(0.0);
        let x1 = it.next().copied().unwrap_or(0.0);
        let x2 = it.next().copied().unwrap_or(0.0);
        let x3 = it.next().copied().unwrap_or(0.0);
        // FMA-tier interleaved DD is already close to the scalar
        // quick path; keep DD there. Generic Dekker DD is slower, so
        // the 4-lane quick path runs on that tier.
        let vals = if bem_core::use_fma() {
            crate::fma_dispatch::exp_batch4(x0, x1, x2, x3)
        } else {
            crate::quick_batch::exp_quick4_or_dd(x0, x1, x2, x3)
        };
        for (slot, v) in outp.iter_mut().zip(vals.iter()) {
            *slot = *v;
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = exp_f64(*x);
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn exp_batch_matches_scalar() {
        let mut inputs: Vec<f64> = (-1000i32..1000).map(|i| i as f64 * 0.037).collect();
        inputs.extend([
            0.0,
            -0.0,
            1.0,
            -1.0,
            709.0,
            -709.0,
            800.0,
            -800.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            5e-324,
            1e30,
        ]);
        let mut out = vec![0.0f64; inputs.len()];
        super::exp_f64_batch(&inputs, &mut out);
        for (x, y) in inputs.iter().zip(out.iter()) {
            let want = crate::exp::exp_f64(*x);
            assert!(
                y.to_bits() == want.to_bits() || (y.is_nan() && want.is_nan()),
                "batch mismatch at {x}: {y} vs {want}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn exp_batch_length_mismatch_panics() {
        let mut out = [0.0f64; 2];
        super::exp_f64_batch(&[1.0], &mut out);
    }
}
