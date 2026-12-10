//! Batch `exp` for f64 slices: four (eight on AVX-512) independent
//! compensated-Horner evaluations interleaved step-by-step. Each
//! lane executes exactly the scalar operation sequence, so
//! per-element results are bit-identical to `exp_f64`.

use crate::dd::{inv_ln2_dd, ln2_dd, DD};
use crate::exp::{exp_f64, factorial_reciprocals};

/// Four-wide interleaved compensated-Horner exp evaluation. Each
/// lane performs exactly the scalar compensated-Horner operation
/// sequence (same coefficients, same order per lane), so results
/// are bit-identical to `exp_f64` per element; interleaving four
/// independent evaluations exposes instruction-level parallelism
/// (and SLP packing) across lanes. Lanes outside the fast range
/// fall back to the scalar `exp_f64` path.
#[cfg(not(target_feature = "avx512f"))]
fn exp_batch4(x0: f64, x1: f64, x2: f64, x3: f64) -> [f64; 4] {
    let ln2 = ln2_dd();
    let inv_hi = inv_ln2_dd().hi;
    let reduce = |x: f64| -> (i64, DD) {
        let k = crate::cody_waite::round_nearest_i64(x * inv_hi);
        let r = DD::from_f64(x).sub(ln2.mul_f64(k as f64));
        (k, r)
    };
    let (k0, r0) = reduce(x0);
    let (k1, r1) = reduce(x1);
    let (k2, r2) = reduce(x2);
    let (k3, r3) = reduce(x3);
    let coeffs = factorial_reciprocals();
    let top = coeffs.get(23).copied().unwrap_or(DD::ONE);
    let (mut p0, mut e0) = (top.hi, top.lo);
    let (mut p1, mut e1) = (top.hi, top.lo);
    let (mut p2, mut e2) = (top.hi, top.lo);
    let (mut p3, mut e3) = (top.hi, top.lo);
    for coeff in coeffs.get(..23).unwrap_or(&[]).iter().rev() {
        let (prod, pi) = crate::dd::two_prod(p0, r0.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e0 = e0 * r0.hi + pi;
        e0 = e0 + sg + coeff.lo;
        p0 = s;
        let (prod, pi) = crate::dd::two_prod(p1, r1.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e1 = e1 * r1.hi + pi;
        e1 = e1 + sg + coeff.lo;
        p1 = s;
        let (prod, pi) = crate::dd::two_prod(p2, r2.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e2 = e2 * r2.hi + pi;
        e2 = e2 + sg + coeff.lo;
        p2 = s;
        let (prod, pi) = crate::dd::two_prod(p3, r3.hi);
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
        let v = v.add(v.mul_f64(r.lo));
        let y = v.scale_pow2(k as i32).to_f64();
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

/// Eight-wide interleaved compensated-Horner exp evaluation
/// (AVX-512 targets): eight independent lanes with explicit
/// accumulators, identical per-lane operation order to the scalar
/// path, so the compiler can pack lanes into 512-bit vectors.
#[cfg(target_feature = "avx512f")]
#[allow(clippy::too_many_arguments)]
fn exp_batch8(x0: f64, x1: f64, x2: f64, x3: f64, x4: f64, x5: f64, x6: f64, x7: f64) -> [f64; 8] {
    let ln2 = ln2_dd();
    let inv_hi = inv_ln2_dd().hi;
    let reduce = |x: f64| -> (i64, DD) {
        let k = crate::cody_waite::round_nearest_i64(x * inv_hi);
        let r = DD::from_f64(x).sub(ln2.mul_f64(k as f64));
        (k, r)
    };
    let (k0, r0) = reduce(x0);
    let (k1, r1) = reduce(x1);
    let (k2, r2) = reduce(x2);
    let (k3, r3) = reduce(x3);
    let (k4, r4) = reduce(x4);
    let (k5, r5) = reduce(x5);
    let (k6, r6) = reduce(x6);
    let (k7, r7) = reduce(x7);
    let coeffs = factorial_reciprocals();
    let top = coeffs.get(23).copied().unwrap_or(DD::ONE);
    let (mut p0, mut e0) = (top.hi, top.lo);
    let (mut p1, mut e1) = (top.hi, top.lo);
    let (mut p2, mut e2) = (top.hi, top.lo);
    let (mut p3, mut e3) = (top.hi, top.lo);
    let (mut p4, mut e4) = (top.hi, top.lo);
    let (mut p5, mut e5) = (top.hi, top.lo);
    let (mut p6, mut e6) = (top.hi, top.lo);
    let (mut p7, mut e7) = (top.hi, top.lo);
    macro_rules! step {
        ($p:ident, $e:ident, $r:ident, $c:expr) => {{
            let (prod, pi) = crate::dd::two_prod($p, $r.hi);
            let (s, sg) = crate::dd::two_sum(prod, $c.hi);
            $e = $e * $r.hi + pi;
            $e = $e + sg + $c.lo;
            $p = s;
        }};
    }
    for coeff in coeffs.get(..23).unwrap_or(&[]).iter().rev() {
        step!(p0, e0, r0, coeff);
        step!(p1, e1, r1, coeff);
        step!(p2, e2, r2, coeff);
        step!(p3, e3, r3, coeff);
        step!(p4, e4, r4, coeff);
        step!(p5, e5, r5, coeff);
        step!(p6, e6, r6, coeff);
        step!(p7, e7, r7, coeff);
    }
    let finish = |p: f64, e: f64, r: DD, k: i64, x: f64| -> f64 {
        if !x.is_finite() || x < -700.0 || x > 700.0 {
            return exp_f64(x);
        }
        let v = DD::new(p, e);
        let v = v.add(v.mul_f64(r.lo));
        let y = v.scale_pow2(k as i32).to_f64();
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
        finish(p4, e4, r4, k4, x4),
        finish(p5, e5, r5, k5, x5),
        finish(p6, e6, r6, k6, x6),
        finish(p7, e7, r7, k7, x7),
    ]
}

/// Batch `exp` for f64 slices: `out[i] = exp(inputs[i])`, computed
/// four evaluations at a time with interleaved compensated-Horner
/// steps (eight at a time on AVX-512 targets). Bit-identical to
/// calling `exp_f64` per element.
///
/// # Panics
/// Panics if `inputs` and `out` have different lengths.
#[cfg(target_feature = "avx512f")]
fn exp_batch8_chunks(inputs: &[f64], out: &mut [f64]) {
    {
        let (in_full, in_rem) = inputs.as_chunks::<8>();
        let (out_full, out_rem) = out.as_chunks_mut::<8>();
        for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
            let mut it = inp.iter();
            let vals = exp_batch8(
                it.next().copied().unwrap_or(0.0),
                it.next().copied().unwrap_or(0.0),
                it.next().copied().unwrap_or(0.0),
                it.next().copied().unwrap_or(0.0),
                it.next().copied().unwrap_or(0.0),
                it.next().copied().unwrap_or(0.0),
                it.next().copied().unwrap_or(0.0),
                it.next().copied().unwrap_or(0.0),
            );
            for (slot, v) in outp.iter_mut().zip(vals.iter()) {
                *slot = *v;
            }
        }
        for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
            *o = exp_f64(*x);
        }
    }
}

pub fn exp_f64_batch(inputs: &[f64], out: &mut [f64]) {
    assert_eq!(inputs.len(), out.len(), "exp_f64_batch length mismatch");
    #[cfg(target_feature = "avx512f")]
    exp_batch8_chunks(inputs, out);
    #[cfg(not(target_feature = "avx512f"))]
    exp_batch4_chunks(inputs, out);
}

#[cfg(not(target_feature = "avx512f"))]
fn exp_batch4_chunks(inputs: &[f64], out: &mut [f64]) {
    let (in_full, in_rem) = inputs.as_chunks::<4>();
    let (out_full, out_rem) = out.as_chunks_mut::<4>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let mut it = inp.iter();
        let x0 = it.next().copied().unwrap_or(0.0);
        let x1 = it.next().copied().unwrap_or(0.0);
        let x2 = it.next().copied().unwrap_or(0.0);
        let x3 = it.next().copied().unwrap_or(0.0);
        let vals = exp_batch4(x0, x1, x2, x3);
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
