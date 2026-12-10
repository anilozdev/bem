//! Batch `ln` for f64 slices: four independent evaluations
//! interleaved step-by-step (same per-lane operation sequences as
//! the scalar compensated atanh path, so results are bit-identical
//! per element), exposing instruction-level parallelism across lanes.

use crate::dd::{ln2_dd, mul_pow2, DD};
#[cfg(not(target_feature = "avx512f"))]
use crate::dd::{two_prod, two_sum};
use crate::log_pow::{ln_f64, odd_deriv_coeffs, odd_reciprocals};

const SQRT2: f64 = std::f64::consts::SQRT_2;

/// Per-element reduction: returns `(e, z)` with `m = x / 2^e` in
/// `[sqrt(1/2), sqrt(2))` and `z = (m-1)/(m+1)` in DD, mirroring
/// the scalar `ln_dd` reduction exactly.
fn reduce_ln(x: f64) -> (i32, DD) {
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
    let z = m.sub_f64(1.0).div_compensated(m.add_f64(1.0));
    (e, z)
}

#[cfg(not(target_feature = "avx512f"))]
fn ln_batch4(xs: [f64; 4]) -> [f64; 4] {
    let mut it = xs.iter();
    let x0 = it.next().copied().unwrap_or(0.0);
    let x1 = it.next().copied().unwrap_or(0.0);
    let x2 = it.next().copied().unwrap_or(0.0);
    let x3 = it.next().copied().unwrap_or(0.0);
    let (e0, z0) = reduce_ln(x0);
    let (e1, z1) = reduce_ln(x1);
    let (e2, z2) = reduce_ln(x2);
    let (e3, z3) = reduce_ln(x3);
    let w0 = z0.mul(z0);
    let w1 = z1.mul(z1);
    let w2 = z2.mul(z2);
    let w3 = z3.mul(z3);
    let coeffs = odd_reciprocals();
    let derivs = odd_deriv_coeffs();
    let top = coeffs.get(29).copied().unwrap_or(DD::ONE);
    let (mut p0, mut ep0) = (top.hi, top.lo);
    let (mut p1, mut ep1) = (top.hi, top.lo);
    let (mut p2, mut ep2) = (top.hi, top.lo);
    let (mut p3, mut ep3) = (top.hi, top.lo);
    for coeff in coeffs.get(..29).unwrap_or(&[]).iter().rev() {
        let (prod, pi) = two_prod(p0, w0.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ep0 = ep0 * w0.hi + pi;
        ep0 = ep0 + sg + coeff.lo;
        p0 = s;
        let (prod, pi) = two_prod(p1, w1.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ep1 = ep1 * w1.hi + pi;
        ep1 = ep1 + sg + coeff.lo;
        p1 = s;
        let (prod, pi) = two_prod(p2, w2.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ep2 = ep2 * w2.hi + pi;
        ep2 = ep2 + sg + coeff.lo;
        p2 = s;
        let (prod, pi) = two_prod(p3, w3.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ep3 = ep3 * w3.hi + pi;
        ep3 = ep3 + sg + coeff.lo;
        p3 = s;
    }
    let dtop = derivs.get(28).copied().unwrap_or(DD::ZERO);
    let (mut d0, mut ed0) = (dtop.hi, dtop.lo);
    let (mut d1, mut ed1) = (dtop.hi, dtop.lo);
    let (mut d2, mut ed2) = (dtop.hi, dtop.lo);
    let (mut d3, mut ed3) = (dtop.hi, dtop.lo);
    for coeff in derivs.get(..28).unwrap_or(&[]).iter().rev() {
        let (prod, pi) = two_prod(d0, w0.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ed0 = ed0 * w0.hi + pi;
        ed0 = ed0 + sg + coeff.lo;
        d0 = s;
        let (prod, pi) = two_prod(d1, w1.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ed1 = ed1 * w1.hi + pi;
        ed1 = ed1 + sg + coeff.lo;
        d1 = s;
        let (prod, pi) = two_prod(d2, w2.hi);
        let (s, sg) = two_sum(prod, coeff.hi);
        ed2 = ed2 * w2.hi + pi;
        ed2 = ed2 + sg + coeff.lo;
        d2 = s;
        let (prod, pi) = two_prod(d3, w3.hi);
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
        let p2 = DD::new(p, e).add(DD::new(dp, de).mul_f64(w.lo));
        let ln_m = p2.mul(z).mul_f64(2.0);
        ln_m.add(ln2.mul_f64(f64::from(exp))).to_f64()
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
#[cfg(target_feature = "avx512f")]
fn ln_batch8(xs: [f64; 8]) -> [f64; 8] {
    let mut it = xs.iter();
    let x0 = it.next().copied().unwrap_or(0.0);
    let x1 = it.next().copied().unwrap_or(0.0);
    let x2 = it.next().copied().unwrap_or(0.0);
    let x3 = it.next().copied().unwrap_or(0.0);
    let x4 = it.next().copied().unwrap_or(0.0);
    let x5 = it.next().copied().unwrap_or(0.0);
    let x6 = it.next().copied().unwrap_or(0.0);
    let x7 = it.next().copied().unwrap_or(0.0);
    let (e0, z0) = reduce_ln(x0);
    let (e1, z1) = reduce_ln(x1);
    let (e2, z2) = reduce_ln(x2);
    let (e3, z3) = reduce_ln(x3);
    let (e4, z4) = reduce_ln(x4);
    let (e5, z5) = reduce_ln(x5);
    let (e6, z6) = reduce_ln(x6);
    let (e7, z7) = reduce_ln(x7);
    let w0 = z0.mul(z0);
    let w1 = z1.mul(z1);
    let w2 = z2.mul(z2);
    let w3 = z3.mul(z3);
    let w4 = z4.mul(z4);
    let w5 = z5.mul(z5);
    let w6 = z6.mul(z6);
    let w7 = z7.mul(z7);
    let coeffs = odd_reciprocals();
    let derivs = odd_deriv_coeffs();
    macro_rules! step {
        ($p:ident, $e:ident, $w:ident, $c:expr) => {{
            let (prod, pi) = crate::dd::two_prod($p, $w.hi);
            let (s, sg) = crate::dd::two_sum(prod, $c.hi);
            $e = $e * $w.hi + pi;
            $e = $e + sg + $c.lo;
            $p = s;
        }};
    }
    let top = coeffs.get(29).copied().unwrap_or(DD::ONE);
    let (mut p0, mut ep0) = (top.hi, top.lo);
    let (mut p1, mut ep1) = (top.hi, top.lo);
    let (mut p2, mut ep2) = (top.hi, top.lo);
    let (mut p3, mut ep3) = (top.hi, top.lo);
    let (mut p4, mut ep4) = (top.hi, top.lo);
    let (mut p5, mut ep5) = (top.hi, top.lo);
    let (mut p6, mut ep6) = (top.hi, top.lo);
    let (mut p7, mut ep7) = (top.hi, top.lo);
    for coeff in coeffs.get(..29).unwrap_or(&[]).iter().rev() {
        step!(p0, ep0, w0, coeff);
        step!(p1, ep1, w1, coeff);
        step!(p2, ep2, w2, coeff);
        step!(p3, ep3, w3, coeff);
        step!(p4, ep4, w4, coeff);
        step!(p5, ep5, w5, coeff);
        step!(p6, ep6, w6, coeff);
        step!(p7, ep7, w7, coeff);
    }
    let dtop = derivs.get(28).copied().unwrap_or(DD::ZERO);
    let (mut d0, mut ed0) = (dtop.hi, dtop.lo);
    let (mut d1, mut ed1) = (dtop.hi, dtop.lo);
    let (mut d2, mut ed2) = (dtop.hi, dtop.lo);
    let (mut d3, mut ed3) = (dtop.hi, dtop.lo);
    let (mut d4, mut ed4) = (dtop.hi, dtop.lo);
    let (mut d5, mut ed5) = (dtop.hi, dtop.lo);
    let (mut d6, mut ed6) = (dtop.hi, dtop.lo);
    let (mut d7, mut ed7) = (dtop.hi, dtop.lo);
    for coeff in derivs.get(..28).unwrap_or(&[]).iter().rev() {
        step!(d0, ed0, w0, coeff);
        step!(d1, ed1, w1, coeff);
        step!(d2, ed2, w2, coeff);
        step!(d3, ed3, w3, coeff);
        step!(d4, ed4, w4, coeff);
        step!(d5, ed5, w5, coeff);
        step!(d6, ed6, w6, coeff);
        step!(d7, ed7, w7, coeff);
    }
    let ln2 = ln2_dd();
    let finish = |p: f64, e: f64, dp: f64, de: f64, w: DD, z: DD, exp: i32, x: f64| -> f64 {
        if !x.is_finite() || x <= 0.0 {
            return ln_f64(x);
        }
        let p2 = DD::new(p, e).add(DD::new(dp, de).mul_f64(w.lo));
        let ln_m = p2.mul(z).mul_f64(2.0);
        ln_m.add(ln2.mul_f64(f64::from(exp))).to_f64()
    };
    [
        finish(p0, ep0, d0, ed0, w0, z0, e0, x0),
        finish(p1, ep1, d1, ed1, w1, z1, e1, x1),
        finish(p2, ep2, d2, ed2, w2, z2, e2, x2),
        finish(p3, ep3, d3, ed3, w3, z3, e3, x3),
        finish(p4, ep4, d4, ed4, w4, z4, e4, x4),
        finish(p5, ep5, d5, ed5, w5, z5, e5, x5),
        finish(p6, ep6, d6, ed6, w6, z6, e6, x6),
        finish(p7, ep7, d7, ed7, w7, z7, e7, x7),
    ]
}

#[cfg(target_feature = "avx512f")]
fn ln_batch8_chunks(inputs: &[f64], out: &mut [f64]) {
    let (in_full, in_rem) = inputs.as_chunks::<8>();
    let (out_full, out_rem) = out.as_chunks_mut::<8>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let mut it = inp.iter();
        let xs = [
            it.next().copied().unwrap_or(0.0),
            it.next().copied().unwrap_or(0.0),
            it.next().copied().unwrap_or(0.0),
            it.next().copied().unwrap_or(0.0),
            it.next().copied().unwrap_or(0.0),
            it.next().copied().unwrap_or(0.0),
            it.next().copied().unwrap_or(0.0),
            it.next().copied().unwrap_or(0.0),
        ];
        let vals = ln_batch8(xs);
        for (slot, v) in outp.iter_mut().zip(vals.iter()) {
            *slot = *v;
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = ln_f64(*x);
    }
}

pub fn ln_f64_batch(inputs: &[f64], out: &mut [f64]) {
    assert_eq!(inputs.len(), out.len(), "ln_f64_batch length mismatch");
    #[cfg(target_feature = "avx512f")]
    ln_batch8_chunks(inputs, out);
    #[cfg(not(target_feature = "avx512f"))]
    ln_batch4_chunks(inputs, out);
}

#[cfg(not(target_feature = "avx512f"))]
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
        let vals = ln_batch4(xs);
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
                ln_f64(*x).to_bits(),
                "ln batch mismatch at {x}"
            );
        }
    }
}
