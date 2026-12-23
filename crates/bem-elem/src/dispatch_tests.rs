//! Batch-vs-scalar identity across every tier this CPU can execute.
//!
//! Native builds and `--cfg bem_dispatch_tier` fold the tier, so these
//! tests no-op there. The CI matrix compiles one binary per tier and
//! runs the ordinary batch and golden-vector tests in that binary.

use bem_core::{
    dispatch_is_runtime_selectable, force_tier_for_tests, tier_supported_by_cpu, DispatchTier,
};

fn supported() -> Vec<DispatchTier> {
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

fn canon(x: f64) -> u64 {
    if x.is_nan() {
        0x7ff8_0000_0000_0001
    } else {
        x.to_bits()
    }
}

fn softmax_bits(xs: &[f64]) -> Vec<u64> {
    let mut bits = Vec::new();
    bits.push(canon(crate::logsumexp_f64(xs)));
    let mut sm = vec![0.0; xs.len()];
    let mut ls = vec![0.0; xs.len()];
    crate::softmax_f64(xs, &mut sm);
    crate::log_softmax_f64(xs, &mut ls);
    bits.extend(sm.iter().copied().map(canon));
    bits.extend(ls.iter().copied().map(canon));
    let x32: Vec<f32> = xs.iter().map(|v| *v as f32).collect();
    bits.push(crate::logsumexp_f32(&x32).to_bits() as u64);
    let mut sm32 = vec![0.0f32; x32.len()];
    let mut ls32 = vec![0.0f32; x32.len()];
    crate::softmax_f32(&x32, &mut sm32);
    crate::log_softmax_f32(&x32, &mut ls32);
    bits.extend(sm32.iter().map(|v| v.to_bits() as u64));
    bits.extend(ls32.iter().map(|v| v.to_bits() as u64));
    bits
}

fn assert_batch_matches_scalar(
    xs: &[f64],
    scalar: impl Fn(f64) -> f64,
    batch: impl Fn(&[f64], &mut [f64]),
) {
    let want: Vec<u64> = xs.iter().copied().map(&scalar).map(canon).collect();
    let mut out = vec![0.0; xs.len()];
    batch(xs, &mut out);
    let got: Vec<u64> = out.iter().copied().map(canon).collect();
    assert_eq!(want, got);
}

#[test]
fn batch_matches_scalar_across_tiers() {
    if !dispatch_is_runtime_selectable() {
        return;
    }
    let mut xs: Vec<f64> = (-80..80).map(|i| i as f64 * 0.25).collect();
    xs.extend([
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        2.0,
        1e-8,
        1e-20,
        20.0,
        -20.0,
        700.0,
        -700.0,
        800.0,
        -800.0,
        1e6,
        -1e6,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::MIN_POSITIVE,
    ]);
    let positive: Vec<f64> = xs.iter().copied().filter(|x| *x > 0.0).collect();
    let mut reference: Option<Vec<u64>> = None;
    for tier in supported() {
        let _guard = force_tier_for_tests(tier).expect("supported tier");
        assert_batch_matches_scalar(&xs, crate::exp_f64, crate::exp_f64_batch);
        assert_batch_matches_scalar(&positive, crate::ln_f64, crate::ln_f64_batch);
        assert_batch_matches_scalar(&xs, crate::sin_f64, crate::sin_f64_batch);
        assert_batch_matches_scalar(&xs, crate::cos_f64, crate::cos_f64_batch);
        assert_batch_matches_scalar(&xs, crate::erf_f64, crate::erf_f64_batch);
        let mut bits = Vec::new();
        bits.extend(softmax_bits(&xs));
        let mut spread = vec![0.0f64; 80];
        for (i, slot) in spread.iter_mut().enumerate().skip(1) {
            *slot = -700.0 - (i as f64);
        }
        bits.extend(softmax_bits(&spread));
        for &x in &xs {
            bits.push(canon(crate::exp_f64(x)));
            bits.push(canon(crate::sin_f64(x)));
            bits.push(canon(crate::cos_f64(x)));
            bits.push(canon(crate::tanh_f64(x)));
            bits.push(canon(crate::erf_f64(x)));
        }
        for &x in &positive {
            bits.push(canon(crate::ln_f64(x)));
        }
        match &reference {
            None => reference = Some(bits),
            Some(expect) => assert_eq!(expect, &bits, "{tier:?} scalar bits diverged"),
        }
    }
}

#[test]
fn simd_tier_selects_simd_batch_kernel() {
    if !dispatch_is_runtime_selectable() {
        return;
    }
    let xs = [0.2, -0.3, 0.5, 1.25, -2.0, 4.0, 0.0, 8.0];
    let positive = [0.2, 0.5, 1.25, 2.0, 4.0, 8.0, 1.5, 3.5];
    let mut out = [0.0; 8];
    for tier in supported() {
        let _guard = force_tier_for_tests(tier).expect("supported tier");
        crate::fma_dispatch::reset_batch_hits();
        crate::exp_f64_batch(&xs, &mut out);
        crate::ln_f64_batch(&positive, &mut out);
        crate::sin_f64_batch(&xs, &mut out);
        crate::cos_f64_batch(&xs, &mut out);
        crate::erf_f64_batch(&xs, &mut out);
        let (simd, fallback) = crate::fma_dispatch::batch_hits();
        let wants_simd = matches!(
            tier,
            DispatchTier::Avx512 | DispatchTier::Avx2 | DispatchTier::Neon
        );
        if wants_simd {
            assert_eq!(fallback, 0, "{tier:?} took the fallback path");
            assert_eq!(simd, 5, "expected one entry per batch kernel, got {simd}");
        } else {
            assert_eq!(simd, 0, "{tier:?} entered a SIMD batch kernel");
            assert_eq!(fallback, 5, "{tier:?} fallback hits {fallback}");
        }
    }
}

fn splitmix_inputs(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    (0..n)
        .map(|i| {
            let bits = next();
            let sign = bits & (1u64 << 63);
            let exp = 900 + (i as u64 % 200);
            let mant = bits & ((1u64 << 52) - 1);
            f64::from_bits(sign | (exp << 52) | mant)
        })
        .collect()
}

#[test]
fn lane_kernels_match_scalar_on_simd_tiers() {
    if !dispatch_is_runtime_selectable() {
        return;
    }
    let mut xs = splitmix_inputs(257, 0xA5A5_1234_9E37);
    xs.extend([
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        700.0,
        -700.0,
        700.0001,
        -700.0001,
        709.0,
        -745.0,
        1e-20,
        -1e-20,
        1e6,
        -1e6,
        1_048_576.0,
        -1_048_576.0,
        1_048_576.1,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        6.0,
        -6.0,
        6.0001,
        -6.0001,
    ]);
    // Boundary-straddling chunks: one lane in range, neighbours out.
    xs.extend([0.25, 800.0, -0.25, -800.0, 0.1, f64::NAN, 0.2, 1e30]);
    let positive: Vec<f64> = xs.iter().copied().filter(|x| *x > 0.0).collect();
    for tier in supported() {
        if !matches!(
            tier,
            DispatchTier::Avx2 | DispatchTier::Avx512 | DispatchTier::Neon
        ) {
            continue;
        }
        let _guard = force_tier_for_tests(tier).expect("simd tier");
        assert_batch_matches_scalar(&xs, crate::exp_f64, crate::exp_f64_batch);
        assert_batch_matches_scalar(&positive, crate::ln_f64, crate::ln_f64_batch);
        assert_batch_matches_scalar(&xs, crate::sin_f64, crate::sin_f64_batch);
        assert_batch_matches_scalar(&xs, crate::cos_f64, crate::cos_f64_batch);
        assert_batch_matches_scalar(&xs, crate::erf_f64, crate::erf_f64_batch);
        let simd_soft = softmax_bits(&xs);
        let generic_soft = {
            let _g = force_tier_for_tests(DispatchTier::Generic).expect("generic");
            softmax_bits(&xs)
        };
        assert_eq!(simd_soft, generic_soft, "{tier:?} softmax diverged");
    }
}
