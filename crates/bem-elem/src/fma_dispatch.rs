//! Runtime FMA dispatch for scalar kernels.
//!
//! On a crate built with `target_feature = "fma"` (native x86_64) each
//! entry inlines `*_impl::<true>` and disappears. On baseline x86_64
//! the tier is one relaxed load (cached in `bem-core`) and the FMA
//! monomorphization lives in a `#[target_feature(enable = "fma")]`
//! function so `mul_add` is `vfmadd`, not a libm call. That attribute
//! is x86-only: AArch64 does not have a `target_feature = "fma"` cfg,
//! so it stays on `*_impl::<false>` (Dekker), which is what v0.3.0
//! compiled there. Dekker remains the generic tier.
//!
//! This module is the only `unsafe` in the scalar path. The unsafe
//! block is the call into the feature-gated function; the arithmetic
//! is the existing `*_impl`.

#![allow(unsafe_code)]

use crate::dd::DD;
use bem_core::use_fma;

macro_rules! dispatch_fma {
    ($name:ident, $fma_fn:ident, $module:ident, $impl_fn:ident, $arg:ty) => {
        #[cfg(all(
            not(target_feature = "fma"),
            any(target_arch = "x86", target_arch = "x86_64"),
        ))]
        #[target_feature(enable = "fma")]
        unsafe fn $fma_fn(x: $arg) -> DD {
            crate::$module::$impl_fn::<true>(x)
        }

        #[inline(always)]
        pub(crate) fn $name(x: $arg) -> DD {
            #[cfg(target_feature = "fma")]
            {
                let _ = use_fma;
                crate::$module::$impl_fn::<true>(x)
            }
            #[cfg(all(
                not(target_feature = "fma"),
                any(target_arch = "x86", target_arch = "x86_64"),
            ))]
            {
                if use_fma() {
                    unsafe { $fma_fn(x) }
                } else {
                    crate::$module::$impl_fn::<false>(x)
                }
            }
            #[cfg(all(
                not(target_feature = "fma"),
                not(any(target_arch = "x86", target_arch = "x86_64")),
            ))]
            {
                let _ = use_fma;
                crate::$module::$impl_fn::<false>(x)
            }
        }
    };
}

dispatch_fma!(exp_dd, exp_dd_fma, exp, exp_dd_impl, DD);

#[cfg(all(
    not(target_feature = "fma"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
#[target_feature(enable = "fma")]
unsafe fn try_exp_f64_fma(x: f64) -> Option<f64> {
    crate::quick::try_exp_f64_at::<true>(x)
}

#[cfg(all(
    not(target_feature = "fma"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
#[target_feature(enable = "fma")]
unsafe fn try_ln_f64_fma(x: f64) -> Option<f64> {
    crate::quick::try_ln_f64_at::<true>(x)
}

#[cfg(all(
    not(target_feature = "fma"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
#[target_feature(enable = "fma")]
unsafe fn exp_f64_quick_or_dd_fma(x: f64) -> f64 {
    if let Some(y) = crate::quick::try_exp_f64_at::<true>(x) {
        y
    } else {
        crate::exp::exp_dd_impl::<true>(DD::from_f64(x)).to_f64()
    }
}

/// Scalar `exp_f64`: one FMA choice for the quick attempt and the
/// unchanged DD fallback.
#[inline(always)]
pub(crate) fn exp_f64_quick_or_dd(x: f64) -> f64 {
    #[cfg(target_feature = "fma")]
    {
        let _ = use_fma;
        if let Some(y) = crate::quick::try_exp_f64_at::<true>(x) {
            y
        } else {
            crate::exp::exp_dd_impl::<true>(DD::from_f64(x)).to_f64()
        }
    }
    #[cfg(all(
        not(target_feature = "fma"),
        any(target_arch = "x86", target_arch = "x86_64"),
    ))]
    {
        if use_fma() {
            unsafe { exp_f64_quick_or_dd_fma(x) }
        } else if let Some(y) = crate::quick::try_exp_f64_at::<false>(x) {
            y
        } else {
            crate::exp::exp_dd_impl::<false>(DD::from_f64(x)).to_f64()
        }
    }
    #[cfg(all(
        not(target_feature = "fma"),
        not(any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    {
        let _ = use_fma;
        if let Some(y) = crate::quick::try_exp_f64_at::<false>(x) {
            y
        } else {
            crate::exp::exp_dd_impl::<false>(DD::from_f64(x)).to_f64()
        }
    }
}

/// Scalar `exp_f64` quick path with the same runtime FMA choice as
/// `exp_dd`. Returns `None` when the Ziv test rejects.
#[inline(always)]
pub(crate) fn try_exp_f64(x: f64) -> Option<f64> {
    #[cfg(target_feature = "fma")]
    {
        let _ = use_fma;
        crate::quick::try_exp_f64_at::<true>(x)
    }
    #[cfg(all(
        not(target_feature = "fma"),
        any(target_arch = "x86", target_arch = "x86_64"),
    ))]
    {
        if use_fma() {
            unsafe { try_exp_f64_fma(x) }
        } else {
            crate::quick::try_exp_f64_at::<false>(x)
        }
    }
    #[cfg(all(
        not(target_feature = "fma"),
        not(any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    {
        let _ = use_fma;
        crate::quick::try_exp_f64_at::<false>(x)
    }
}

/// Scalar `ln_f64` quick path with the same runtime FMA choice as
/// `ln_dd`. Returns `None` when the Ziv test rejects.
#[inline(always)]
pub(crate) fn try_ln_f64(x: f64) -> Option<f64> {
    #[cfg(target_feature = "fma")]
    {
        let _ = use_fma;
        crate::quick::try_ln_f64_at::<true>(x)
    }
    #[cfg(all(
        not(target_feature = "fma"),
        any(target_arch = "x86", target_arch = "x86_64"),
    ))]
    {
        if use_fma() {
            unsafe { try_ln_f64_fma(x) }
        } else {
            crate::quick::try_ln_f64_at::<false>(x)
        }
    }
    #[cfg(all(
        not(target_feature = "fma"),
        not(any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    {
        let _ = use_fma;
        crate::quick::try_ln_f64_at::<false>(x)
    }
}

#[cfg(all(
    not(target_feature = "fma"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
#[target_feature(enable = "fma")]
unsafe fn try_exp_f32_fma(x: f32) -> Option<f32> {
    crate::quick_f32::try_exp_f32_at::<true>(x)
}

#[cfg(all(
    not(target_feature = "fma"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
#[target_feature(enable = "fma")]
unsafe fn try_ln_f32_fma(x: f32) -> Option<f32> {
    crate::quick_f32::try_ln_f32_at::<true>(x)
}

/// Scalar `exp_f32` fast path with the same runtime FMA choice as
/// `exp_dd`. Returns `None` when the Ziv test rejects.
#[inline(always)]
pub(crate) fn try_exp_f32(x: f32) -> Option<f32> {
    #[cfg(target_feature = "fma")]
    {
        let _ = use_fma;
        crate::quick_f32::try_exp_f32_at::<true>(x)
    }
    #[cfg(all(
        not(target_feature = "fma"),
        any(target_arch = "x86", target_arch = "x86_64"),
    ))]
    {
        if use_fma() {
            unsafe { try_exp_f32_fma(x) }
        } else {
            crate::quick_f32::try_exp_f32_at::<false>(x)
        }
    }
    #[cfg(all(
        not(target_feature = "fma"),
        not(any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    {
        let _ = use_fma;
        crate::quick_f32::try_exp_f32_at::<false>(x)
    }
}

/// Scalar `ln_f32` fast path with the same runtime FMA choice as
/// `ln_dd`. Returns `None` when the Ziv test rejects.
#[inline(always)]
pub(crate) fn try_ln_f32(x: f32) -> Option<f32> {
    #[cfg(target_feature = "fma")]
    {
        let _ = use_fma;
        crate::quick_f32::try_ln_f32_at::<true>(x)
    }
    #[cfg(all(
        not(target_feature = "fma"),
        any(target_arch = "x86", target_arch = "x86_64"),
    ))]
    {
        if use_fma() {
            unsafe { try_ln_f32_fma(x) }
        } else {
            crate::quick_f32::try_ln_f32_at::<false>(x)
        }
    }
    #[cfg(all(
        not(target_feature = "fma"),
        not(any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    {
        let _ = use_fma;
        crate::quick_f32::try_ln_f32_at::<false>(x)
    }
}

dispatch_fma!(expm1_dd, expm1_dd_fma, exp, expm1_dd_impl, DD);
dispatch_fma!(exp2_dd, exp2_dd_fma, exp, exp2_dd_impl, DD);
dispatch_fma!(ln_dd, ln_dd_fma, log_pow, ln_dd_impl, DD);
dispatch_fma!(log2_dd, log2_dd_fma, log_pow, log2_dd_impl, DD);
dispatch_fma!(tanh_dd, tanh_dd_fma, trig, tanh_dd_impl, DD);
dispatch_fma!(erf_dd, erf_dd_fma, erf, erf_dd_impl, DD);
dispatch_fma!(sin_dd, sin_dd_fma, trig, sin_dd_impl, f64);
dispatch_fma!(cos_dd, cos_dd_fma, trig, cos_dd_impl, f64);

#[cfg(all(
    not(target_feature = "fma"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
#[target_feature(enable = "fma")]
unsafe fn exp_batch4_fma(x0: f64, x1: f64, x2: f64, x3: f64) -> [f64; 4] {
    crate::batch_exp::exp_batch4::<true>(x0, x1, x2, x3)
}

#[inline(always)]
pub(crate) fn exp_batch4(x0: f64, x1: f64, x2: f64, x3: f64) -> [f64; 4] {
    #[cfg(target_feature = "fma")]
    {
        let _ = use_fma;
        crate::batch_exp::exp_batch4::<true>(x0, x1, x2, x3)
    }
    #[cfg(all(
        not(target_feature = "fma"),
        any(target_arch = "x86", target_arch = "x86_64"),
    ))]
    {
        if use_fma() {
            unsafe { exp_batch4_fma(x0, x1, x2, x3) }
        } else {
            crate::batch_exp::exp_batch4::<false>(x0, x1, x2, x3)
        }
    }
    #[cfg(all(
        not(target_feature = "fma"),
        not(any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    {
        let _ = use_fma;
        crate::batch_exp::exp_batch4::<false>(x0, x1, x2, x3)
    }
}

#[cfg(all(
    not(target_feature = "fma"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
#[target_feature(enable = "fma")]
unsafe fn ln_batch4_fma(xs: [f64; 4]) -> [f64; 4] {
    crate::ln_batch::ln_batch4::<true>(xs)
}

#[inline(always)]
pub(crate) fn ln_batch4(xs: [f64; 4]) -> [f64; 4] {
    #[cfg(target_feature = "fma")]
    {
        let _ = use_fma;
        crate::ln_batch::ln_batch4::<true>(xs)
    }
    #[cfg(all(
        not(target_feature = "fma"),
        any(target_arch = "x86", target_arch = "x86_64"),
    ))]
    {
        if use_fma() {
            unsafe { ln_batch4_fma(xs) }
        } else {
            crate::ln_batch::ln_batch4::<false>(xs)
        }
    }
    #[cfg(all(
        not(target_feature = "fma"),
        not(any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    {
        let _ = use_fma;
        crate::ln_batch::ln_batch4::<false>(xs)
    }
}

#[cfg(all(
    not(target_feature = "fma"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
#[target_feature(enable = "fma")]
unsafe fn erf_batch4_fma(xs: [f64; 4]) -> [f64; 4] {
    crate::erf::erf_batch4::<true>(xs)
}

#[inline(always)]
pub(crate) fn erf_batch4(xs: [f64; 4]) -> [f64; 4] {
    #[cfg(target_feature = "fma")]
    {
        let _ = use_fma;
        crate::erf::erf_batch4::<true>(xs)
    }
    #[cfg(all(
        not(target_feature = "fma"),
        any(target_arch = "x86", target_arch = "x86_64"),
    ))]
    {
        if use_fma() {
            unsafe { erf_batch4_fma(xs) }
        } else {
            crate::erf::erf_batch4::<false>(xs)
        }
    }
    #[cfg(all(
        not(target_feature = "fma"),
        not(any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    {
        let _ = use_fma;
        crate::erf::erf_batch4::<false>(xs)
    }
}

#[cfg(all(
    not(target_feature = "fma"),
    any(target_arch = "x86", target_arch = "x86_64"),
))]
#[target_feature(enable = "fma")]
unsafe fn exp_dd_batch4_fma(args: [DD; 4]) -> [DD; 4] {
    crate::batch_exp::exp_dd_batch4::<true>(args)
}

#[inline(always)]
pub(crate) fn exp_dd_batch4(args: [DD; 4]) -> [DD; 4] {
    #[cfg(target_feature = "fma")]
    {
        let _ = use_fma;
        crate::batch_exp::exp_dd_batch4::<true>(args)
    }
    #[cfg(all(
        not(target_feature = "fma"),
        any(target_arch = "x86", target_arch = "x86_64"),
    ))]
    {
        if use_fma() {
            unsafe { exp_dd_batch4_fma(args) }
        } else {
            crate::batch_exp::exp_dd_batch4::<false>(args)
        }
    }
    #[cfg(all(
        not(target_feature = "fma"),
        not(any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    {
        let _ = use_fma;
        crate::batch_exp::exp_dd_batch4::<false>(args)
    }
}

#[cfg(test)]
thread_local! {
    static BATCH_HITS: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// `(avx512_entries, fallback_entries)` since the last reset, on this thread.
#[cfg(test)]
pub(crate) fn reset_batch_hits() {
    BATCH_HITS.with(|slot| slot.set((0, 0)));
}

#[cfg(test)]
pub(crate) fn batch_hits() -> (u32, u32) {
    BATCH_HITS.with(|slot| slot.get())
}

#[cfg(test)]
pub(crate) fn note_batch_path(avx512: bool) {
    BATCH_HITS.with(|slot| {
        let (avx, fallback) = slot.get();
        if avx512 {
            slot.set((avx.saturating_add(1), fallback));
        } else {
            slot.set((avx, fallback.saturating_add(1)));
        }
    });
}
