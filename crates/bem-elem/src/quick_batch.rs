//! Vectorized Ziv-style quick path for batch `exp_f64` and `ln_f64`.
//!
//! Each lane evaluates the same table-plus-polynomial approximation as
//! the scalar quick path in [`crate::quick`]. A lane is committed only
//! when the scalar slack-aware Ziv test accepts. Failed lanes (hard to
//! round, special, or out of domain) run the existing double-double
//! kernel. Output bits therefore match the current DD path.
//!
//! Production dispatch enables this path only where `bem-bench` showed
//! a speedup: Generic `exp`/`ln` and FMA-tier `ln`. The FMA `exp`
//! batch, AVX2 `exp`/`ln`, AVX-512 `exp`/`ln`, and NEON `exp`/`ln`
//! kernels stay on the existing DD path. SIMD images of the quick
//! path remain in `simd_quick.rs` / `simd_lane.rs` and are checked
//! bit-for-bit in tests.
//!
//! The proven bound is the scalar bound: SIMD evaluation is the
//! per-lane image of that sequence, so `ε_quick` and the domain
//! exclusions in `quick.rs` apply independently to every lane.

use crate::exp::exp_f64;
use crate::log_pow::ln_f64;

/// Try the scalar `exp` quick path on four lanes, then fill rejects
/// from the existing interleaved DD kernel.
#[inline(always)]
pub(crate) fn exp_quick4_or_dd(x0: f64, x1: f64, x2: f64, x3: f64) -> [f64; 4] {
    let q0 = crate::fma_dispatch::try_exp_f64(x0);
    let q1 = crate::fma_dispatch::try_exp_f64(x1);
    let q2 = crate::fma_dispatch::try_exp_f64(x2);
    let q3 = crate::fma_dispatch::try_exp_f64(x3);
    if let (Some(a), Some(b), Some(c), Some(d)) = (q0, q1, q2, q3) {
        return [a, b, c, d];
    }
    let dd = crate::fma_dispatch::exp_batch4(x0, x1, x2, x3);
    [
        q0.unwrap_or_else(|| dd.first().copied().unwrap_or_else(|| exp_f64(x0))),
        q1.unwrap_or_else(|| dd.get(1).copied().unwrap_or_else(|| exp_f64(x1))),
        q2.unwrap_or_else(|| dd.get(2).copied().unwrap_or_else(|| exp_f64(x2))),
        q3.unwrap_or_else(|| dd.get(3).copied().unwrap_or_else(|| exp_f64(x3))),
    ]
}

/// Try the scalar `ln` quick path on four lanes, then fill rejects
/// from the existing interleaved DD kernel.
#[inline(always)]
pub(crate) fn ln_quick4_or_dd(xs: [f64; 4]) -> [f64; 4] {
    let x0 = xs.first().copied().unwrap_or(0.0);
    let x1 = xs.get(1).copied().unwrap_or(0.0);
    let x2 = xs.get(2).copied().unwrap_or(0.0);
    let x3 = xs.get(3).copied().unwrap_or(0.0);
    let q0 = crate::fma_dispatch::try_ln_f64(x0);
    let q1 = crate::fma_dispatch::try_ln_f64(x1);
    let q2 = crate::fma_dispatch::try_ln_f64(x2);
    let q3 = crate::fma_dispatch::try_ln_f64(x3);
    if let (Some(a), Some(b), Some(c), Some(d)) = (q0, q1, q2, q3) {
        return [a, b, c, d];
    }
    let dd = crate::fma_dispatch::ln_batch4(xs);
    [
        q0.unwrap_or_else(|| dd.first().copied().unwrap_or_else(|| ln_f64(x0))),
        q1.unwrap_or_else(|| dd.get(1).copied().unwrap_or_else(|| ln_f64(x1))),
        q2.unwrap_or_else(|| dd.get(2).copied().unwrap_or_else(|| ln_f64(x2))),
        q3.unwrap_or_else(|| dd.get(3).copied().unwrap_or_else(|| ln_f64(x3))),
    ]
}

/// Per-lane DD fallback used by the SIMD quick paths.
#[cfg(test)]
#[inline(always)]
pub(crate) fn exp_dd_lane(x: f64) -> f64 {
    exp_f64(x)
}

/// Per-lane DD fallback used by the SIMD quick paths.
#[cfg(test)]
#[inline(always)]
pub(crate) fn ln_dd_lane(x: f64) -> f64 {
    ln_f64(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quick::{exp_f64_dd_oracle, ln_f64_dd_oracle, EXP_QUICK_X_MAX, EXP_QUICK_X_MIN};
    use bem_core::{
        dispatch_is_runtime_selectable, force_tier_for_tests, tier_supported_by_cpu, DispatchTier,
    };

    fn bits_eq(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    fn supported_tiers() -> Vec<DispatchTier> {
        [
            DispatchTier::Generic,
            DispatchTier::Fma,
            DispatchTier::Avx2,
            DispatchTier::Avx512,
            DispatchTier::Neon,
        ]
        .into_iter()
        .filter(|tier| tier_supported_by_cpu(*tier))
        .collect()
    }

    fn check_exp_batch(xs: &[f64]) {
        let mut out = vec![0.0; xs.len()];
        crate::exp_f64_batch(xs, &mut out);
        for (x, y) in xs.iter().zip(out.iter()) {
            assert!(
                bits_eq(*y, exp_f64_dd_oracle(*x)),
                "batch exp mismatch x={x:?} got={y:?} oracle={:?}",
                exp_f64_dd_oracle(*x)
            );
            assert!(
                bits_eq(*y, crate::exp_f64(*x)),
                "batch exp diverged from scalar at x={x:?}"
            );
        }
    }

    fn check_ln_batch(xs: &[f64]) {
        let mut out = vec![0.0; xs.len()];
        crate::ln_f64_batch(xs, &mut out);
        for (x, y) in xs.iter().zip(out.iter()) {
            assert!(
                bits_eq(*y, ln_f64_dd_oracle(*x)),
                "batch ln mismatch x={x:?} got={y:?} oracle={:?}",
                ln_f64_dd_oracle(*x)
            );
            assert_eq!(
                y.to_bits(),
                crate::ln_f64(*x).to_bits(),
                "batch ln diverged from scalar at x={x:?}"
            );
        }
    }

    fn exp_stress_inputs() -> Vec<f64> {
        let mut xs = Vec::new();
        let ln2 = std::f64::consts::LN_2;
        for k in -80..=80 {
            let base = (k as f64) * ln2;
            xs.push(base);
            xs.push(f64::from_bits(base.to_bits().wrapping_add(1)));
            xs.push(f64::from_bits(base.to_bits().wrapping_sub(1)));
        }
        for x in [
            EXP_QUICK_X_MIN,
            f64::from_bits(EXP_QUICK_X_MIN.to_bits() - 1),
            -629.0,
            -630.5,
            -640.5,
            -707.0,
            -708.0,
            -708.5,
            -745.0,
            -0.0,
            0.0,
            1e-20,
            -1e-20,
            1.0,
            -1.0,
            EXP_QUICK_X_MAX,
            f64::from_bits(EXP_QUICK_X_MAX.to_bits() - 1),
            709.0,
            709.7,
            710.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::MIN_POSITIVE,
            5e-324,
        ] {
            xs.push(x);
        }
        // Near-underflow band that the scalar path refuses.
        let mut x = -708.0;
        for _ in 0..256 {
            xs.push(x);
            x = f64::from_bits(x.to_bits() + 1);
        }
        // Dense samples just inside the accepted window.
        let mut x = EXP_QUICK_X_MIN;
        for _ in 0..256 {
            x = f64::from_bits(x.to_bits() - 1);
            xs.push(x);
        }
        xs
    }

    fn ln_stress_inputs() -> Vec<f64> {
        let mut xs = vec![
            f64::MIN_POSITIVE,
            f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1),
            f64::MAX,
            1.0,
            1.0 + f64::EPSILON,
            1.0 - f64::EPSILON / 2.0,
            2.0,
            0.5,
            std::f64::consts::SQRT_2,
            5e-324,
            1e-320,
            1e-30,
            1e30,
        ];
        for e in -1074..=1023 {
            let p = crate::dd::mul_pow2(1.0, e);
            if p.is_finite() && p > 0.0 {
                xs.push(p);
                if p > f64::MIN_POSITIVE {
                    xs.push(f64::from_bits(p.to_bits() - 1));
                    xs.push(f64::from_bits(p.to_bits() + 1));
                }
            }
        }
        xs
    }

    #[test]
    fn batch_quick_matches_dd_on_stress_vectors() {
        check_exp_batch(&exp_stress_inputs());
        check_ln_batch(&ln_stress_inputs());
    }

    #[test]
    fn batch_quick_matches_dd_across_tiers() {
        if !dispatch_is_runtime_selectable() {
            return;
        }
        let exp_xs = exp_stress_inputs();
        let ln_xs = ln_stress_inputs();
        for tier in supported_tiers() {
            let _guard = force_tier_for_tests(tier).expect("supported tier");
            check_exp_batch(&exp_xs);
            check_ln_batch(&ln_xs);
        }
    }

    #[test]
    fn mixed_lanes_keep_per_lane_fallback() {
        // One easy lane next to a hard / special / out-of-domain lane.
        let exp_xs = [
            0.25,
            800.0,
            -0.25,
            -800.0,
            0.5,
            f64::NAN,
            1.0,
            EXP_QUICK_X_MIN,
            -629.5,
            -707.0,
            708.5,
            f64::NEG_INFINITY,
        ];
        let ln_xs = [
            1.25,
            0.0,
            2.0,
            -1.0,
            f64::MIN_POSITIVE,
            5e-324,
            1.0 + 1e-16,
            f64::MAX,
        ];
        check_exp_batch(&exp_xs);
        check_ln_batch(&ln_xs);
        if dispatch_is_runtime_selectable() {
            for tier in supported_tiers() {
                let _guard = force_tier_for_tests(tier).expect("supported tier");
                check_exp_batch(&exp_xs);
                check_ln_batch(&ln_xs);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn check_simd_quick_avx512(exp_xs: &[f64], ln_xs: &[f64]) {
        if !bem_core::tier_supported_by_cpu(DispatchTier::Avx512) {
            return;
        }
        let mut exp_out = vec![0.0; exp_xs.len()];
        let mut ln_out = vec![0.0; ln_xs.len()];
        crate::simd_quick::exp_f64_batch_avx512(exp_xs, &mut exp_out);
        crate::simd_quick::ln_f64_batch_avx512(ln_xs, &mut ln_out);
        for (x, y) in exp_xs.iter().zip(exp_out.iter()) {
            assert!(
                bits_eq(*y, exp_f64_dd_oracle(*x)),
                "avx512 quick exp x={x:?}"
            );
        }
        for (x, y) in ln_xs.iter().zip(ln_out.iter()) {
            assert!(bits_eq(*y, ln_f64_dd_oracle(*x)), "avx512 quick ln x={x:?}");
        }
    }

    #[cfg(all(target_arch = "x86_64", test))]
    fn check_simd_quick_avx2(exp_xs: &[f64], ln_xs: &[f64]) {
        if !bem_core::tier_supported_by_cpu(DispatchTier::Avx2) {
            return;
        }
        let mut exp_out = vec![0.0; exp_xs.len()];
        crate::simd_avx2::exp_f64_batch_quick_for_tests(exp_xs, &mut exp_out);
        for (x, y) in exp_xs.iter().zip(exp_out.iter()) {
            assert!(bits_eq(*y, exp_f64_dd_oracle(*x)), "avx2 quick exp x={x:?}");
        }
        let mut ln_out = vec![0.0; ln_xs.len()];
        crate::simd_avx2::ln_f64_batch_quick_for_tests(ln_xs, &mut ln_out);
        for (x, y) in ln_xs.iter().zip(ln_out.iter()) {
            assert!(bits_eq(*y, ln_f64_dd_oracle(*x)), "avx2 quick ln x={x:?}");
        }
    }

    #[test]
    fn simd_quick_images_match_dd_oracle() {
        let exp_xs = exp_stress_inputs();
        let ln_xs = ln_stress_inputs();
        #[cfg(target_arch = "x86_64")]
        {
            check_simd_quick_avx512(&exp_xs, &ln_xs);
            if dispatch_is_runtime_selectable() {
                let _guard = force_tier_for_tests(DispatchTier::Avx2);
                check_simd_quick_avx2(&exp_xs, &ln_xs);
            } else {
                check_simd_quick_avx2(&exp_xs, &ln_xs);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if bem_core::tier_supported_by_cpu(DispatchTier::Neon) {
                let mut exp_out = vec![0.0; exp_xs.len()];
                let mut ln_out = vec![0.0; ln_xs.len()];
                crate::simd_neon::exp_f64_batch_quick_for_tests(&exp_xs, &mut exp_out);
                crate::simd_neon::ln_f64_batch_quick_for_tests(&ln_xs, &mut ln_out);
                for (x, y) in exp_xs.iter().zip(exp_out.iter()) {
                    assert!(bits_eq(*y, exp_f64_dd_oracle(*x)), "neon quick exp x={x:?}");
                }
                for (x, y) in ln_xs.iter().zip(ln_out.iter()) {
                    assert!(bits_eq(*y, ln_f64_dd_oracle(*x)), "neon quick ln x={x:?}");
                }
            }
        }
        let _ = (exp_xs, ln_xs);
    }

    #[test]
    fn generic_quick4_matches_scalar() {
        let xs = [0.1, -0.2, 1.5, -3.0];
        let got = exp_quick4_or_dd(xs[0], xs[1], xs[2], xs[3]);
        for (x, y) in xs.iter().zip(got.iter()) {
            assert!(bits_eq(*y, crate::exp_f64(*x)));
        }
        let ls = [0.5, 1.25, 2.0, 8.0];
        let got = ln_quick4_or_dd(ls);
        for (x, y) in ls.iter().zip(got.iter()) {
            assert_eq!(y.to_bits(), crate::ln_f64(*x).to_bits());
        }
    }
}
