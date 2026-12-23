//! Runtime CPU-feature tier for kernels that are bit-identical across ISAs.
//!
//! Detection uses `is_x86_feature_detected!` (std-only). The result is
//! cached in an atomic after the first lookup. A compile-time
//! `bem_dispatch_tier` cfg (CI) or a thread-local test override can force
//! a tier; neither is an environment variable, and production callers
//! never set the override.
//!
//! When the crate is compiled with the feature already enabled
//! (`target-cpu=native` on x86_64), the query folds to a constant and
//! does not load the atomic. AArch64 has no `target_feature = "fma"`
//! cfg (`fma` is an x86 feature name), so scalar `two_prod` stays
//! Dekker and GEMM stays width-4, as in v0.3.0. The batch
//! transcendental tier on aarch64 is `Neon` (2-lane kernels).

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

/// ISA tier. Higher tiers include the kernels of the lower ones:
/// `Avx512` uses FMA products, the width-16 GEMM kernel, and the
/// AVX-512 batch transcendentals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DispatchTier {
    /// Dekker `two_prod`, width-4 GEMM, scalar/interleaved batch loops.
    Generic = 1,
    /// Hardware FMA `two_prod`. GEMM stays width-4. No AVX-512 batches.
    Fma = 2,
    /// FMA `two_prod`, width-16 GEMM (AVX2 codegen), AVX2+FMA batches.
    /// Detected when `avx2` and `fma` are present without AVX-512.
    Avx2 = 3,
    /// FMA `two_prod`, width-16 GEMM (AVX-512 codegen), AVX-512 batches.
    Avx512 = 4,
    /// AArch64 NEON 2-lane batches. Scalar `two_prod` stays Dekker;
    /// GEMM stays width-4.
    Neon = 5,
}

const CACHE_EMPTY: u8 = 0;

thread_local! {
    static TIER_OVERRIDE: Cell<u8> = const { Cell::new(0) };
}

static CACHED_TIER: AtomicU8 = AtomicU8::new(CACHE_EMPTY);

/// Clears the thread-local test override when dropped.
#[doc(hidden)]
pub struct DispatchTierGuard {
    previous: u8,
}

impl Drop for DispatchTierGuard {
    fn drop(&mut self) {
        TIER_OVERRIDE.with(|slot| slot.set(self.previous));
    }
}

/// Compile-time tier forced by `--cfg bem_dispatch_tier="..."`.
/// `None` when the cfg is unset (production wheels and crates).
#[inline(always)]
pub fn compile_time_tier() -> Option<DispatchTier> {
    #[cfg(bem_dispatch_tier = "generic")]
    {
        return Some(DispatchTier::Generic);
    }
    #[cfg(bem_dispatch_tier = "fma")]
    {
        return Some(DispatchTier::Fma);
    }
    #[cfg(bem_dispatch_tier = "avx2")]
    {
        return Some(DispatchTier::Avx2);
    }
    #[cfg(bem_dispatch_tier = "avx512")]
    {
        return Some(DispatchTier::Avx512);
    }
    #[cfg(bem_dispatch_tier = "neon")]
    {
        return Some(DispatchTier::Neon);
    }
    #[cfg(not(any(
        bem_dispatch_tier = "generic",
        bem_dispatch_tier = "fma",
        bem_dispatch_tier = "avx2",
        bem_dispatch_tier = "avx512",
        bem_dispatch_tier = "neon",
    )))]
    {
        None
    }
}

/// `true` when a test can switch tiers on this thread.
///
/// Native x86_64 builds fold the tier to a constant, so the hot path
/// has no override load. CI `--cfg bem_dispatch_tier` likewise fixes
/// the tier for the whole binary. Baseline x86_64 and aarch64 stay
/// selectable so tests can force Generic vs the SIMD batch tier.
#[inline(always)]
pub fn dispatch_is_runtime_selectable() -> bool {
    compile_time_tier().is_none() && runtime_selectable_arch()
}

#[inline(always)]
fn runtime_selectable_arch() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        cfg!(not(target_feature = "fma"))
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

fn cpu_has_fma() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        cfg!(target_feature = "fma")
    }
}

fn cpu_has_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

fn cpu_has_avx512_batch() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        // `_mm512_cvtpd_epi64`, `_mm512_cvtepi64_pd`, and `_mm512_and_pd`
        // are AVX-512DQ instructions (vcvtpd2qq / vandps). AVX-512F alone
        // is not enough, even though rustc only inlines them when the
        // function also enables `avx512dq`.
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Whether this CPU can execute `tier` without illegal instructions.
#[doc(hidden)]
pub fn tier_supported_by_cpu(tier: DispatchTier) -> bool {
    match tier {
        DispatchTier::Generic => true,
        DispatchTier::Fma => cpu_has_fma(),
        DispatchTier::Avx2 => cpu_has_fma() && cpu_has_avx2(),
        DispatchTier::Avx512 => cpu_has_avx512_batch(),
        DispatchTier::Neon => cfg!(target_arch = "aarch64"),
    }
}

fn detect_tier() -> DispatchTier {
    #[cfg(target_arch = "aarch64")]
    {
        DispatchTier::Neon
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        if cpu_has_avx512_batch() {
            DispatchTier::Avx512
        } else if cpu_has_fma() && cpu_has_avx2() {
            DispatchTier::Avx2
        } else if cpu_has_fma() {
            DispatchTier::Fma
        } else {
            DispatchTier::Generic
        }
    }
}

fn decode_tier(tag: u8) -> DispatchTier {
    match tag {
        2 => DispatchTier::Fma,
        3 => DispatchTier::Avx2,
        4 => DispatchTier::Avx512,
        5 => DispatchTier::Neon,
        _ => DispatchTier::Generic,
    }
}

fn cached_detected_tier() -> DispatchTier {
    let cached = CACHED_TIER.load(Ordering::Relaxed);
    if cached != CACHE_EMPTY {
        return decode_tier(cached);
    }
    let detected = detect_tier();
    CACHED_TIER.store(detected as u8, Ordering::Relaxed);
    detected
}

fn runtime_tier() -> DispatchTier {
    let forced = TIER_OVERRIDE.with(|slot| slot.get());
    if forced != 0 {
        return decode_tier(forced);
    }
    cached_detected_tier()
}

/// Tier selected for this call.
///
/// Compile-time cfg wins, then features enabled for the whole crate
/// (constant-folded), then the cached runtime detection.
#[inline(always)]
pub fn effective_tier() -> DispatchTier {
    if let Some(tier) = compile_time_tier() {
        return tier;
    }
    // `target_feature = "fma"` is an x86 cfg. AArch64 has no feature
    // by that name, so scalar `two_prod` stays Dekker. The batch
    // transcendental kernels use the NEON tier unless a test override
    // or compile-time cfg selects Generic.
    #[cfg(target_arch = "aarch64")]
    {
        runtime_tier()
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        #[cfg(target_feature = "fma")]
        {
            return DispatchTier::Fma;
        }
        #[cfg(not(target_feature = "fma"))]
        {
            return DispatchTier::Generic;
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        x86_effective_tier()
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn x86_effective_tier() -> DispatchTier {
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "fma",
        target_feature = "avx2",
    ))]
    {
        return DispatchTier::Avx512;
    }
    #[cfg(not(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "fma",
        target_feature = "avx2",
    )))]
    {
        #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
        {
            return DispatchTier::Avx2;
        }
        #[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
        {
            #[cfg(target_feature = "fma")]
            {
                return DispatchTier::Fma;
            }
            #[cfg(not(target_feature = "fma"))]
            {
                runtime_tier()
            }
        }
    }
}

/// Hardware FMA `two_prod` (and FMA-interleaved batch loops).
#[inline(always)]
pub fn use_fma() -> bool {
    matches!(
        effective_tier(),
        DispatchTier::Fma | DispatchTier::Avx2 | DispatchTier::Avx512
    )
}

/// Width-16 GEMM micro-kernel (AVX2 or AVX-512 codegen).
#[inline(always)]
pub fn use_wide_gemm() -> bool {
    matches!(effective_tier(), DispatchTier::Avx2 | DispatchTier::Avx512)
}

/// AVX-512 batch exp / ln / trig / erf kernels.
#[inline(always)]
pub fn use_avx512_batch() -> bool {
    effective_tier() == DispatchTier::Avx512
}

/// AVX2+FMA 4-lane batch exp / ln / trig / erf kernels.
#[inline(always)]
pub fn use_avx2_batch() -> bool {
    effective_tier() == DispatchTier::Avx2
}

/// AArch64 NEON 2-lane batch exp / ln / trig / erf kernels.
#[inline(always)]
pub fn use_neon_batch() -> bool {
    effective_tier() == DispatchTier::Neon
}

/// AVX-512 codegen for the width-16 GEMM kernel (otherwise AVX2).
#[inline(always)]
pub fn use_avx512_gemm() -> bool {
    effective_tier() == DispatchTier::Avx512
}

/// Force `tier` on this thread until the guard drops.
///
/// Returns `None` when the binary folded the tier at compile time, or
/// when the CPU cannot execute `tier`. Production code never calls this.
#[doc(hidden)]
pub fn force_tier_for_tests(tier: DispatchTier) -> Option<DispatchTierGuard> {
    if !dispatch_is_runtime_selectable() || !tier_supported_by_cpu(tier) {
        return None;
    }
    let previous = TIER_OVERRIDE.with(|slot| {
        let previous = slot.get();
        slot.set(tier as u8);
        previous
    });
    Some(DispatchTierGuard { previous })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detected_tier_is_executable() {
        let previous = TIER_OVERRIDE.with(|slot| {
            let previous = slot.get();
            slot.set(0);
            previous
        });
        let tier = if compile_time_tier().is_some() || cfg!(target_feature = "fma") {
            effective_tier()
        } else {
            cached_detected_tier()
        };
        TIER_OVERRIDE.with(|slot| slot.set(previous));
        assert!(tier_supported_by_cpu(tier), "{tier:?} is not runnable here");
    }

    #[test]
    fn generic_tier_disables_fast_kernels_when_selectable() {
        if !dispatch_is_runtime_selectable() {
            return;
        }
        let _guard = force_tier_for_tests(DispatchTier::Generic).expect("generic");
        assert_eq!(effective_tier(), DispatchTier::Generic);
        assert!(!use_fma());
        assert!(!use_wide_gemm());
        assert!(!use_avx512_batch());
        assert!(!use_avx2_batch());
        assert!(!use_neon_batch());
    }

    #[test]
    fn each_supported_tier_is_selectable() {
        if !dispatch_is_runtime_selectable() {
            return;
        }
        for tier in [
            DispatchTier::Generic,
            DispatchTier::Fma,
            DispatchTier::Avx2,
            DispatchTier::Avx512,
            DispatchTier::Neon,
        ] {
            if !tier_supported_by_cpu(tier) {
                assert!(force_tier_for_tests(tier).is_none());
                continue;
            }
            let _guard = force_tier_for_tests(tier).expect("supported");
            assert_eq!(effective_tier(), tier);
            assert_eq!(
                use_fma(),
                matches!(
                    tier,
                    DispatchTier::Fma | DispatchTier::Avx2 | DispatchTier::Avx512
                )
            );
            assert_eq!(
                use_wide_gemm(),
                matches!(tier, DispatchTier::Avx2 | DispatchTier::Avx512)
            );
            assert_eq!(use_avx512_batch(), tier == DispatchTier::Avx512);
            assert_eq!(use_avx2_batch(), tier == DispatchTier::Avx2);
            assert_eq!(use_neon_batch(), tier == DispatchTier::Neon);
        }
    }

    #[test]
    fn gemm_bits_match_across_tiers() {
        if !dispatch_is_runtime_selectable() {
            return;
        }
        let m = 5usize;
        let k = 20usize;
        let n = 20usize;
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.017 - 1.3).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i * 3) as f32) * 0.011 + 0.4).collect();
        let mut reference: Option<Vec<f32>> = None;
        for tier in [
            DispatchTier::Generic,
            DispatchTier::Fma,
            DispatchTier::Avx2,
            DispatchTier::Avx512,
            DispatchTier::Neon,
        ] {
            if !tier_supported_by_cpu(tier) {
                continue;
            }
            let _guard = force_tier_for_tests(tier).expect("tier");
            let got = crate::gemm_f32(&a, &b, m, k, n);
            match &reference {
                None => reference = Some(got),
                Some(expect) => {
                    assert_eq!(expect, &got, "{tier:?} StrictSep bits diverged");
                }
            }
        }
        // Second pass: StrictFma must agree across tiers.
        let mut reference_fma: Option<Vec<f32>> = None;
        for tier in [
            DispatchTier::Generic,
            DispatchTier::Fma,
            DispatchTier::Avx2,
            DispatchTier::Avx512,
            DispatchTier::Neon,
        ] {
            if !tier_supported_by_cpu(tier) {
                continue;
            }
            let _guard = force_tier_for_tests(tier).expect("tier");
            let got = crate::gemm_f32_mode(&a, &b, m, k, n, crate::ReductionMode::StrictFma);
            match &reference_fma {
                None => reference_fma = Some(got),
                Some(expect) => {
                    assert_eq!(expect, &got, "{tier:?} StrictFma bits diverged");
                }
            }
        }
    }
}
