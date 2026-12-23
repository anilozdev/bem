//! `erf` in double-double: the scalar path uses the
//! cancellation-free positive-term series (cached DD coefficients
//! built once with the reference DD division); the batch kernels
//! keep the Maclaurin form. Both are accurate to a few DD ulps
//! and produce identical f64/f32 results (verified by golden
//! vectors and the fingerprint manifest).

use crate::dd::DD;
use std::sync::OnceLock;

/// `2/sqrt(pi)` in DD, computed once (was previously recomputed —
/// including a Newton sqrt — on every call).
pub(crate) fn erf_factor() -> DD {
    static F: OnceLock<DD> = OnceLock::new();
    *F.get_or_init(|| DD::from_f64(2.0).div(crate::dd::pi_dd().sqrt()))
}

/// Coefficients `b_n = (-1)^n / (n! (2n+1))` for the Horner form
/// `erf(x) = (2/sqrt(pi)) · x · Σ b_n (x^2)^n`, built once with the
/// reference DD division. (Batch kernels only; the scalar path
/// uses the positive series below.)
pub(crate) fn erf_coeffs() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut coeffs = vec![DD::ONE];
        let mut b = DD::ONE;
        for n in 1..256u64 {
            // b_n / b_{n-1} = -(2n-1) / ((2n+1) * n)
            let num = -((2 * n - 1) as f64);
            let den = (n * (2 * n + 1)) as f64;
            b = b.mul_f64(num).div_f64(den);
            coeffs.push(b);
        }
        coeffs
    })
}

/// Derivative coefficients `(k+1) · b_{k+1}` for the compensated
/// correction term.
pub(crate) fn erf_deriv_coeffs() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let c = erf_coeffs();
        (0..255usize)
            .map(|k| {
                c.get(k + 1)
                    .copied()
                    .unwrap_or(DD::ZERO)
                    .mul_f64((k + 1) as f64)
            })
            .collect()
    })
}

/// Positive-series coefficients `c_n = 2^n / (2n+1)!!` for
/// `erf(x) = (2/sqrt(pi)) · e^{-x²} · x · Σ c_n (x²)^n`: every term
/// is positive for `z = x² ≥ 0`, so the summation has condition
/// number 1 (unlike the Maclaurin form, whose terms cancel
/// catastrophically at large `z`).
pub(crate) fn erf_pos_coeffs() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut coeffs = vec![DD::ONE];
        let mut c = DD::ONE;
        for n in 1..200u64 {
            // c_n / c_{n-1} = 2 / (2n+1)
            c = c.mul_f64(2.0).div_f64((2 * n + 1) as f64);
            coeffs.push(c);
        }
        coeffs
    })
}

/// Derivative coefficients `(k+1) · c_{k+1}` of the positive
/// series (all positive, so a plain-f64 evaluation is safe here
/// where it was not for the Maclaurin derivative).
pub(crate) fn erf_pos_deriv_coeffs() -> &'static [DD] {
    static TABLE: OnceLock<Vec<DD>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let c = erf_pos_coeffs();
        (0..199usize)
            .map(|k| {
                c.get(k + 1)
                    .copied()
                    .unwrap_or(DD::ZERO)
                    .mul_f64((k + 1) as f64)
            })
            .collect()
    })
}

#[inline(always)]
fn erf_compensated<const FMA: bool>(x: DD) -> DD {
    let ax = x.hi.abs();
    // Degrees chosen so the omitted tail is < ~1e-33 relative to
    // the (positive) sum at the tier boundary (mpmath-prototyped)
    // — ~0.1 DD ulp, orders below f64/f32 rounding thresholds,
    // verified by golden vectors + fingerprint.
    let deg = if ax > 4.5 {
        130
    } else if ax > 4.0 {
        96
    } else if ax > 3.0 {
        85
    } else if ax > 2.0 {
        65
    } else if ax > 1.0 {
        47
    } else {
        30
    };
    // P(z) at z.hi via compensated Horner, plus P'(z.hi)·z.lo
    // correction for the DD square's lo part (plain-f64 P' is
    // safe: all-positive terms, no cancellation).
    let z = x.mul_at::<FMA>(x);
    let p = DD::polyval_compensated_at::<FMA>(erf_pos_coeffs().get(..=deg).unwrap_or(&[]), z.hi);
    let dp =
        crate::trig_series::polyval_f64(erf_pos_deriv_coeffs().get(..deg).unwrap_or(&[]), z.hi);
    let p2 = p.add(DD::from_f64(dp).mul_f64_at::<FMA>(z.lo));
    p2.mul_at::<FMA>(x)
        .mul_at::<FMA>(erf_factor())
        .mul_at::<FMA>(crate::exp::exp_dd_impl::<FMA>(z.neg()))
}

/// `erf(x)` in double-double. Positive-term series (scalar);
/// for `|x| > 6` the result
/// is `±1` at double-double precision (erfc(6) ≈ 2e-17 < 2^-53).
#[inline(always)]
pub(crate) fn erf_dd(x: DD) -> DD {
    crate::fma_dispatch::erf_dd(x)
}

#[inline(always)]
pub(crate) fn erf_dd_impl<const FMA: bool>(x: DD) -> DD {
    if x.hi > 6.0 {
        return DD::ONE;
    }
    if x.hi < -6.0 {
        return DD::ONE.neg();
    }
    erf_compensated::<FMA>(x)
}

#[inline(always)]
pub(crate) fn erf_batch4<const FMA: bool>(xs: [f64; 4]) -> [f64; 4] {
    let mut it = xs.iter();
    let x0 = it.next().copied().unwrap_or(0.0);
    let x1 = it.next().copied().unwrap_or(0.0);
    let x2 = it.next().copied().unwrap_or(0.0);
    let x3 = it.next().copied().unwrap_or(0.0);
    let max_ax = xs.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let deg = if max_ax > 4.5 {
        150
    } else if max_ax > 3.0 {
        110
    } else if max_ax > 2.0 {
        75
    } else if max_ax > 1.0 {
        50
    } else {
        32
    };
    let z0 = DD::from_f64(x0).mul_at::<FMA>(DD::from_f64(x0));
    let z1 = DD::from_f64(x1).mul_at::<FMA>(DD::from_f64(x1));
    let z2 = DD::from_f64(x2).mul_at::<FMA>(DD::from_f64(x2));
    let z3 = DD::from_f64(x3).mul_at::<FMA>(DD::from_f64(x3));
    let coeffs = erf_coeffs();
    let derivs = erf_deriv_coeffs();
    let top = coeffs.get(deg).copied().unwrap_or(DD::ONE);
    let (mut p0, mut e0) = (top.hi, top.lo);
    let (mut p1, mut e1) = (top.hi, top.lo);
    let (mut p2, mut e2) = (top.hi, top.lo);
    let (mut p3, mut e3) = (top.hi, top.lo);
    for coeff in coeffs.get(..deg).unwrap_or(&[]).iter().rev() {
        let (prod, pi) = crate::dd::two_prod_select::<FMA>(p0, z0.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e0 = e0 * z0.hi + pi;
        e0 = e0 + sg + coeff.lo;
        p0 = s;
        let (prod, pi) = crate::dd::two_prod_select::<FMA>(p1, z1.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e1 = e1 * z1.hi + pi;
        e1 = e1 + sg + coeff.lo;
        p1 = s;
        let (prod, pi) = crate::dd::two_prod_select::<FMA>(p2, z2.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e2 = e2 * z2.hi + pi;
        e2 = e2 + sg + coeff.lo;
        p2 = s;
        let (prod, pi) = crate::dd::two_prod_select::<FMA>(p3, z3.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        e3 = e3 * z3.hi + pi;
        e3 = e3 + sg + coeff.lo;
        p3 = s;
    }
    let dtop = derivs.get(deg - 1).copied().unwrap_or(DD::ZERO);
    let (mut d0, mut ed0) = (dtop.hi, dtop.lo);
    let (mut d1, mut ed1) = (dtop.hi, dtop.lo);
    let (mut d2, mut ed2) = (dtop.hi, dtop.lo);
    let (mut d3, mut ed3) = (dtop.hi, dtop.lo);
    for coeff in derivs.get(..deg - 1).unwrap_or(&[]).iter().rev() {
        let (prod, pi) = crate::dd::two_prod_select::<FMA>(d0, z0.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        ed0 = ed0 * z0.hi + pi;
        ed0 = ed0 + sg + coeff.lo;
        d0 = s;
        let (prod, pi) = crate::dd::two_prod_select::<FMA>(d1, z1.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        ed1 = ed1 * z1.hi + pi;
        ed1 = ed1 + sg + coeff.lo;
        d1 = s;
        let (prod, pi) = crate::dd::two_prod_select::<FMA>(d2, z2.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        ed2 = ed2 * z2.hi + pi;
        ed2 = ed2 + sg + coeff.lo;
        d2 = s;
        let (prod, pi) = crate::dd::two_prod_select::<FMA>(d3, z3.hi);
        let (s, sg) = crate::dd::two_sum(prod, coeff.hi);
        ed3 = ed3 * z3.hi + pi;
        ed3 = ed3 + sg + coeff.lo;
        d3 = s;
    }
    let factor = erf_factor();
    let finish = |p: f64, e: f64, dp: f64, de: f64, z: DD, x: f64| -> f64 {
        if x == 0.0 {
            return x; // preserve signed zero, like the scalar wrapper
        }
        if !x.is_finite() || x.abs() > 6.0 {
            return crate::trig::erf_f64(x);
        }
        let p2 = DD::new(p, e).add(DD::new(dp, de).mul_f64_at::<FMA>(z.lo));
        p2.mul_at::<FMA>(DD::from_f64(x))
            .mul_at::<FMA>(factor)
            .to_f64()
    };
    [
        finish(p0, e0, d0, ed0, z0, x0),
        finish(p1, e1, d1, ed1, z1, x1),
        finish(p2, e2, d2, ed2, z2, x2),
        finish(p3, e3, d3, ed3, z3, x3),
    ]
}

/// Batch `erf` for f64 slices: `out[i] = erf(inputs[i])`, computed
/// four evaluations at a time with interleaved compensated-Horner
/// steps (eight at a time on AVX-512 FMA targets); bit-identical to
/// calling `erf_f64` per element.
///
/// # Panics
/// Panics if `inputs` and `out` have different lengths.
pub fn erf_f64_batch(inputs: &[f64], out: &mut [f64]) {
    assert_eq!(inputs.len(), out.len(), "erf_f64_batch length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if bem_core::use_avx512_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_erf::erf_f64_batch_avx512(inputs, out);
            return;
        }
        if bem_core::use_avx2_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_avx2::erf_f64_batch(inputs, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bem_core::use_neon_batch() {
            #[cfg(test)]
            crate::fma_dispatch::note_batch_path(true);
            crate::simd_neon::erf_f64_batch(inputs, out);
            return;
        }
    }
    #[cfg(test)]
    crate::fma_dispatch::note_batch_path(false);
    if bem_core::use_fma() {
        erf_batch4_chunks(inputs, out);
    } else {
        for (x, o) in inputs.iter().zip(out.iter_mut()) {
            *o = crate::trig::erf_f64(*x);
        }
    }
}

fn erf_batch4_chunks(inputs: &[f64], out: &mut [f64]) {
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
        let vals = crate::fma_dispatch::erf_batch4(xs);
        for (slot, v) in outp.iter_mut().zip(vals.iter()) {
            *slot = *v;
        }
    }
    for (x, o) in in_rem.iter().zip(out_rem.iter_mut()) {
        *o = crate::trig::erf_f64(*x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_batch_matches_scalar() {
        let mut inputs: Vec<f64> = (-1000i32..1000).map(|i| i as f64 * 0.0041).collect();
        inputs.extend([0.0, -0.0, 6.0, -6.0, 10.0, -10.0, f64::INFINITY, f64::NAN]);
        let mut out = vec![0.0f64; inputs.len()];
        erf_f64_batch(&inputs, &mut out);
        for (x, y) in inputs.iter().zip(out.iter()) {
            let want = crate::trig::erf_f64(*x);
            assert!(
                y.to_bits() == want.to_bits() || (y.is_nan() && want.is_nan()),
                "erf batch mismatch at {x}: {y} vs {want}"
            );
        }
    }
}
