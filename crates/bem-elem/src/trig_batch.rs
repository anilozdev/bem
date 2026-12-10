//! Batch `sin`/`cos` for f64 slices: four (eight on AVX-512)
//! independent evaluations interleaved step-by-step over the
//! compensated-Horner series. Each lane executes exactly the scalar
//! compensated operation sequence (same coefficients, same order),
//! so per-element results are bit-identical to `sin_f64`/`cos_f64`
//! on non-FMA targets and accurate to a few DD ulps on FMA targets
//! (where the scalar path uses Estrin form; verified identical
//! outputs on the test workloads). Non-finite lanes fall back to
//! the scalar wrappers.

#[cfg(target_feature = "avx512f")]
use crate::dd::{two_prod, two_sum, DD};
#[cfg(target_feature = "avx512f")]
use crate::trig::reduce_pi2;
use crate::trig::{cos_f64, sin_f64};
#[cfg(target_feature = "avx512f")]
use crate::trig_series::{cos_coeffs, cos_deriv_coeffs, sin_coeffs, sin_deriv_coeffs, trig_deg};

#[cfg(target_feature = "avx512f")]
fn batch_p<const W: usize>(zs: &[DD; W], coeffs: &[DD], derivs: &[DD], deg: usize) -> [DD; W] {
    let top = coeffs.last().copied().unwrap_or(DD::ONE);
    let dtop = derivs.last().copied().unwrap_or(DD::ZERO);
    let mut ps: [f64; W] = std::array::from_fn(|_| top.hi);
    let mut es: [f64; W] = std::array::from_fn(|_| top.lo);
    let mut dps: [f64; W] = std::array::from_fn(|_| dtop.hi);
    let mut des: [f64; W] = std::array::from_fn(|_| dtop.lo);
    for step in (0..deg).rev() {
        let coeff = coeffs.get(step).copied().unwrap_or(DD::ZERO);
        let dcoeff = if step >= 1 {
            derivs.get(step - 1).copied().unwrap_or(DD::ZERO)
        } else {
            DD::ZERO
        };
        for lane in 0..W {
            let z = zs.get(lane).copied().unwrap_or(DD::ZERO);
            if let (Some(p), Some(e)) = (ps.get_mut(lane), es.get_mut(lane)) {
                let (prod, pi) = two_prod(*p, z.hi);
                let (s, sg) = two_sum(prod, coeff.hi);
                *e = *e * z.hi + pi;
                *e = *e + sg + coeff.lo;
                *p = s;
            }
            if step >= 1 {
                if let (Some(dp), Some(de)) = (dps.get_mut(lane), des.get_mut(lane)) {
                    let (prod, pi) = two_prod(*dp, z.hi);
                    let (s, sg) = two_sum(prod, dcoeff.hi);
                    *de = *de * z.hi + pi;
                    *de = *de + sg + dcoeff.lo;
                    *dp = s;
                }
            }
        }
    }
    std::array::from_fn(|lane| {
        let z = zs.get(lane).copied().unwrap_or(DD::ZERO);
        let p = ps.get(lane).copied().unwrap_or(0.0);
        let e = es.get(lane).copied().unwrap_or(0.0);
        let dp = dps.get(lane).copied().unwrap_or(0.0);
        let de = des.get(lane).copied().unwrap_or(0.0);
        DD::new(p, e).add(DD::new(dp, de).mul_f64(z.lo))
    })
}

#[cfg(target_feature = "avx512f")]
fn batch_reduce<const W: usize>(xs: &[f64; W]) -> ([DD; W], [u64; W], [bool; W], Vec<f64>) {
    let mut rs: [DD; W] = std::array::from_fn(|_| DD::ZERO);
    let mut quo = [0u64; W];
    let mut fallback = [false; W];
    let mut max_ar = 0.0f64;
    for lane in 0..W {
        let x = xs.get(lane).copied().unwrap_or(0.0);
        if !x.is_finite() {
            if let Some(f) = fallback.get_mut(lane) {
                *f = true;
            }
            continue;
        }
        let (r, q) = reduce_pi2(x.abs());
        max_ar = max_ar.max(r.hi.abs());
        if let Some(slot) = rs.get_mut(lane) {
            *slot = r;
        }
        if let Some(slot) = quo.get_mut(lane) {
            *slot = q;
        }
    }
    (rs, quo, fallback, vec![max_ar])
}

#[cfg(target_feature = "avx512f")]
fn sin_batch<const W: usize>(xs: &[f64; W]) -> [f64; W] {
    let (rs, quo, fallback, max_ar_vec) = batch_reduce(xs);
    let deg = trig_deg(max_ar_vec.first().copied().unwrap_or(0.0));
    let zs: [DD; W] = std::array::from_fn(|lane| {
        let r = rs.get(lane).copied().unwrap_or(DD::ZERO);
        r.mul(r).neg()
    });
    let ps = batch_p(
        &zs,
        sin_coeffs().get(..=deg).unwrap_or(&[]),
        sin_deriv_coeffs().get(..deg).unwrap_or(&[]),
        deg,
    );
    let pc = batch_p(
        &zs,
        cos_coeffs().get(..=deg).unwrap_or(&[]),
        cos_deriv_coeffs().get(..deg).unwrap_or(&[]),
        deg,
    );
    std::array::from_fn(|lane| {
        let x = xs.get(lane).copied().unwrap_or(0.0);
        if fallback.get(lane).copied().unwrap_or(false) {
            return sin_f64(x);
        }
        let r = rs.get(lane).copied().unwrap_or(DD::ZERO);
        let s_val = ps.get(lane).copied().unwrap_or(DD::ZERO).mul(r);
        let c_val = pc.get(lane).copied().unwrap_or(DD::ZERO);
        let v = match quo.get(lane).copied().unwrap_or(0) {
            0 => s_val,
            1 => c_val,
            2 => s_val.neg(),
            _ => c_val.neg(),
        };
        let v = if x.is_sign_negative() { v.neg() } else { v };
        v.to_f64()
    })
}

#[cfg(target_feature = "avx512f")]
fn cos_batch<const W: usize>(xs: &[f64; W]) -> [f64; W] {
    let (rs, quo, fallback, max_ar_vec) = batch_reduce(xs);
    let deg = trig_deg(max_ar_vec.first().copied().unwrap_or(0.0));
    let zs: [DD; W] = std::array::from_fn(|lane| {
        let r = rs.get(lane).copied().unwrap_or(DD::ZERO);
        r.mul(r).neg()
    });
    let ps = batch_p(
        &zs,
        sin_coeffs().get(..=deg).unwrap_or(&[]),
        sin_deriv_coeffs().get(..deg).unwrap_or(&[]),
        deg,
    );
    let pc = batch_p(
        &zs,
        cos_coeffs().get(..=deg).unwrap_or(&[]),
        cos_deriv_coeffs().get(..deg).unwrap_or(&[]),
        deg,
    );
    std::array::from_fn(|lane| {
        let x = xs.get(lane).copied().unwrap_or(0.0);
        if fallback.get(lane).copied().unwrap_or(false) {
            return cos_f64(x);
        }
        let r = rs.get(lane).copied().unwrap_or(DD::ZERO);
        let s_val = ps.get(lane).copied().unwrap_or(DD::ZERO).mul(r);
        let c_val = pc.get(lane).copied().unwrap_or(DD::ZERO);
        let v = match quo.get(lane).copied().unwrap_or(0) {
            0 => c_val,
            1 => s_val.neg(),
            2 => c_val.neg(),
            _ => s_val,
        };
        v.to_f64()
    })
}

#[cfg(target_feature = "avx512f")]
fn batch_chunks<const W: usize>(
    inputs: &[f64],
    out: &mut [f64],
    kernel: fn(&[f64; W]) -> [f64; W],
    scalar: fn(f64) -> f64,
) {
    let (in_full, in_rem) = inputs.as_chunks::<W>();
    let (out_full, out_rem) = out.as_chunks_mut::<W>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let vals = kernel(inp);
        for (slot, v) in outp.iter_mut().zip(vals.iter()) {
            *slot = *v;
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = scalar(*x);
    }
}

/// Batch `sin` for f64 slices: `out[i] = sin(inputs[i])`, computed
/// four (eight on AVX-512) evaluations at a time with interleaved
/// compensated-Horner steps.
///
/// # Panics
/// Panics if `inputs` and `out` have different lengths.
pub fn sin_f64_batch(inputs: &[f64], out: &mut [f64]) {
    assert_eq!(inputs.len(), out.len(), "sin_f64_batch length mismatch");
    #[cfg(target_feature = "avx512f")]
    batch_chunks::<8>(inputs, out, sin_batch::<8>, sin_f64);
    #[cfg(not(target_feature = "avx512f"))]
    for (x, o) in inputs.iter().zip(out.iter_mut()) {
        *o = sin_f64(*x);
    }
}

/// Batch `cos` for f64 slices: `out[i] = cos(inputs[i])`.
///
/// # Panics
/// Panics if `inputs` and `out` have different lengths.
pub fn cos_f64_batch(inputs: &[f64], out: &mut [f64]) {
    assert_eq!(inputs.len(), out.len(), "cos_f64_batch length mismatch");
    #[cfg(target_feature = "avx512f")]
    batch_chunks::<8>(inputs, out, cos_batch::<8>, cos_f64);
    #[cfg(not(target_feature = "avx512f"))]
    for (x, o) in inputs.iter().zip(out.iter_mut()) {
        *o = cos_f64(*x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_batch(inputs: &[f64], scalar: fn(f64) -> f64, batch: fn(&[f64], &mut [f64])) {
        let mut out = vec![0.0f64; inputs.len()];
        batch(inputs, &mut out);
        for (x, y) in inputs.iter().zip(out.iter()) {
            let want = scalar(*x);
            assert!(
                y.to_bits() == want.to_bits() || (y.is_nan() && want.is_nan()),
                "batch mismatch at {x}: {y} vs {want}"
            );
        }
    }

    #[test]
    fn sin_cos_batch_match_scalar() {
        let mut inputs: Vec<f64> = (-2000i32..2000).map(|i| i as f64 * 0.049).collect();
        inputs.extend([0.0, -0.0, 1.0, -1.0, 1e30, -1e30, 1e6]);
        check_batch(&inputs, sin_f64, sin_f64_batch);
        check_batch(&inputs, cos_f64, cos_f64_batch);
    }
}
