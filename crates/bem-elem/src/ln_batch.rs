//! Batch `ln` for f64 slices: four independent evaluations
//! interleaved step-by-step (same per-lane operation sequences as
//! the scalar compensated atanh path, so results are bit-identical
//! per element), exposing instruction-level parallelism across lanes.
//!
//! On the Generic and FMA tiers the 4-lane loop first tries the Ziv
//! quick path and falls back per lane to the interleaved DD kernel.
//! AVX2, AVX-512, and NEON stay on the existing DD kernels.

use crate::dd::{ln2_dd, mul_pow2, two_prod_select, two_sum, DD};
use crate::log_pow::{ln_f64, odd_deriv_coeffs, odd_reciprocals};

const SQRT2: f64 = std::f64::consts::SQRT_2;

/// Per-element reduction: returns `(e, z)` with `m = x / 2^e` in
/// `[sqrt(1/2), sqrt(2))` and `z = (m-1)/(m+1)` in DD, mirroring
/// the scalar `ln_dd` reduction exactly.
#[inline(always)]
fn reduce_ln<const FMA: bool>(x: f64) -> (i32, DD) {
    let mut d = DD::from_f64(x);
    let mut adj: i32 = 0;
    while ((d.hi.to_bits() >> 52) & 0x7ff) == 0 && d.hi != 0.0 {
        d = d.scale_pow2(52);
        adj += 52;
        if adj > 1200 {
            break;
        }
    }
    let bits = d.hi.to_bits();
    let field = ((bits >> 52) & 0x7ff) as i32;
    let e_raw = field - 1023;
    let m_hi = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    let mut m = DD::new(m_hi, mul_pow2(d.lo, -e_raw));
    let mut e = e_raw - adj;
    if m.hi > SQRT2 {
        m = m.scale_pow2(-1);
        e += 1;
    }
    let z = m.sub_f64(1.0).div_compensated_at::<FMA>(m.add_f64(1.0));
    (e, z)
}

#[inline(always)]
pub(crate) fn ln_batch4<const FMA: bool>(xs: [f64; 4]) -> [f64; 4] {
    let mut it = xs.iter();
    let x0 = it.next().copied().unwrap_or(0.0);
    let x1 = it.next().copied().unwrap_or(0.0);
    let x2 = it.next().copied().unwrap_or(0.0);
    let x3 = it.next().copied().unwrap_or(0.0);
    let (e0, z0) = reduce_ln::<FMA>(x0);
    let (e1, z1) = reduce_ln::<FMA>(x1);
    let (e2, z2) = reduce_ln::<FMA>(x2);
    let (e3, z3) = reduce_ln::<FMA>(x3);
    let w0 = z0.mul_at::<FMA>(z0);
    let w1 = z1.mul_at::<FMA>(z1);
    let w2 = z2.mul_at::<FMA>(z2);
    let w3 = z3.mul_at::<FMA>(z3);
    let coeffs = odd_reciprocals();
    let derivs = odd_deriv_coeffs();
    let top = coeffs.get(19).copied().unwrap_or(DD::ONE);
    let (mut p0, mut ep0) = (top.hi, top.lo);
    let (mut p1, mut ep1) = (top.hi, top.lo);
    let (mut p2, mut ep2) = (top.hi, top.lo);
    let (mut p3, mut ep3) = (top.hi, top.lo);
    for coeff in coeffs.get(..19).unwrap_or(&[]).iter().rev() {
        let (prod, pi) = two_prod_select::<FMA>(p0, w0.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ep0 = ep0 * w0.hi + pi;
        ep0 = ep0 + sg + coeff.lo;
        p0 = s;
        let (prod, pi) = two_prod_select::<FMA>(p1, w1.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ep1 = ep1 * w1.hi + pi;
        ep1 = ep1 + sg + coeff.lo;
        p1 = s;
        let (prod, pi) = two_prod_select::<FMA>(p2, w2.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ep2 = ep2 * w2.hi + pi;
        ep2 = ep2 + sg + coeff.lo;
        p2 = s;
        let (prod, pi) = two_prod_select::<FMA>(p3, w3.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ep3 = ep3 * w3.hi + pi;
        ep3 = ep3 + sg + coeff.lo;
        p3 = s;
    }
    let dtop = derivs.get(18).copied().unwrap_or(DD::ZERO);
    let (mut d0, mut ed0) = (dtop.hi, dtop.lo);
    let (mut d1, mut ed1) = (dtop.hi, dtop.lo);
    let (mut d2, mut ed2) = (dtop.hi, dtop.lo);
    let (mut d3, mut ed3) = (dtop.hi, dtop.lo);
    for coeff in derivs.get(..18).unwrap_or(&[]).iter().rev() {
        let (prod, pi) = two_prod_select::<FMA>(d0, w0.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ed0 = ed0 * w0.hi + pi;
        ed0 = ed0 + sg + coeff.lo;
        d0 = s;
        let (prod, pi) = two_prod_select::<FMA>(d1, w1.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ed1 = ed1 * w1.hi + pi;
        ed1 = ed1 + sg + coeff.lo;
        d1 = s;
        let (prod, pi) = two_prod_select::<FMA>(d2, w2.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ed2 = ed2 * w2.hi + pi;
        ed2 = ed2 + sg + coeff.lo;
        d2 = s;
        let (prod, pi) = two_prod_select::<FMA>(d3, w3.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ed3 = ed3 * w3.hi + pi;
        ed3 = ed3 + sg + coeff.lo;
        d3 = s;
    }
    let ln2 = ln2_dd();
    let finish = |p: f64, e: f64, dp: f64, de: f64, w: DD, z: DD, exp: i32, x: f64| -> f64 {
        if !x.is_finite() || x <= 0.0 {
            return ln_f64(x);
        }
        let p2 = DD::new(p, e).add(DD::new(dp, de).mul_f64_at::<FMA>(w.lo));
        let ln_m = p2.mul_at::<FMA>(z).mul_f64_at::<FMA>(2.0);
        ln_m.add(ln2.mul_f64_at::<FMA>(f64::from(exp))).to_f64()
    };
    [
        finish(p0, ep0, d0, ed0, w0, z0, e0, x0),
        finish(p1, ep1, d1, ed1, w1, z1, e1, x1),
        finish(p2, ep2, d2, ed2, w2, z2, e2, x2),
        finish(p3, ep3, d3, ed3, w3, z3, e3, x3),
    ]
}

/// Batch `ln` for f64 slices: `out[i] = ln(inputs[i])`, bit-identical
/// to calling `ln_f64` per element.
///
/// # Panics
/// Panics if `inputs` and `out` have different lengths.
pub fn ln_f64_batch(inputs: &[f64], out: &mut [f64]) {
    assert_eq!(inputs.len(), out.len(), "ln_f64_batch length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if bem_core::use_avx512_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_ln::ln_f64_batch_avx512(inputs, out);
            return;
        }
        if bem_core::use_avx2_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_avx2::ln_f64_batch(inputs, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bem_core::use_neon_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_neon::ln_f64_batch(inputs, out);
            return;
        }
    }
    #[cfg(test)]
    crate::fma_dispatch::note_batch_path(false);
    ln_batch4_chunks(inputs, out);
}

fn ln_batch4_chunks(inputs: &[f64], out: &mut [f64]) {
    let (in_full, in_rem) = inputs.as_chunks::<4>();
    let (out_full, out_rem) = out.as_chunks_mut::<4>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let mut it = inp.iter();
        let xs = [
            it.next().copied().unwrap_or(0.0),
            it.next().copied().unwrap_or(0.0),
            it.next().copied().unwrap_or(0.0),
            it.next().copied().unwrap_or(0.0),
        ];
        let vals = crate::quick_batch::ln_quick4_or_dd(xs);
        for (slot, v) in outp.iter_mut().zip(vals.iter()) {
            *slot = *v;
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = ln_f64(*x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_batch_matches_scalar() {
        let mut inputs: Vec<f64> = (-500i32..500).map(|i| (i as f64 * 0.019).exp2()).collect();
        inputs.extend([1.0, 0.5, 2.0, 1e30, 1e-30, f64::MIN_POSITIVE, 5e-324]);
        let mut out = vec![0.0f64; inputs.len()];
        ln_f64_batch(&inputs, &mut out);
        for (x, y) in inputs.iter().zip(out.iter()) {
            assert_eq!(
                y.to_bits(),
                crate::log_pow::ln_f64(*x).to_bits(),
                "ln batch mismatch at {x}"
            );
        }
    }
}
