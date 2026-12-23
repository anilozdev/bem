//! `bem-core`: deterministic core arithmetic (layer 1).
//!
//! Provides an explicit FMA contract ([`ReductionMode`]) and a
//! fixed-topology reduction tree whose result bits are invariant to SIMD
//! width, thread count, and buffer alignment. The crate is
//! `#![deny(unsafe_code)]`. The only `unsafe` is the `target_feature`
//! call that enters the width-16 GEMM kernels on a baseline x86_64
//! build (`gemm_block` and `gemm_tile`); it does not change the
//! arithmetic.

#![deny(unsafe_code)]

mod dispatch;
mod fma;
mod gemm_block;
mod gemm_tile;
mod linalg;
mod reduce;
mod scratch;

#[doc(hidden)]
pub use dispatch::{
    compile_time_tier, dispatch_is_runtime_selectable, effective_tier, force_tier_for_tests,
    tier_supported_by_cpu, use_avx2_batch, use_avx512_batch, use_avx512_gemm, use_fma,
    use_neon_batch, use_wide_gemm, DispatchTier, DispatchTierGuard,
};

pub use fma::{mul_add_fused_f32, mul_add_fused_f64, mul_add_sep_f32, mul_add_sep_f64};
pub use linalg::{
    gemm_f32, gemm_f32_mode, gemm_f32_mode_parallel, gemm_f64, gemm_f64_mode,
    gemm_f64_mode_parallel, gemv_f32, gemv_f32_mode, gemv_f32_mode_parallel, gemv_f64,
    gemv_f64_mode, gemv_f64_mode_parallel,
};
pub use reduce::{
    dot_product_f32, dot_product_f32_parallel, dot_product_f64, dot_product_f64_parallel, sum_f32,
    sum_f64,
};

/// Execution contract for multiply-accumulate operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReductionMode {
    /// An IEEE rounding boundary is enforced between the multiply and the
    /// add: `round(round(a*b) + c)`. The compiler must not contract this
    /// into a hardware FMA.
    StrictSep,
    /// A single fused operation with one rounding: `round(a*b + c)` exactly,
    /// via hardware FMA where available.
    StrictFma,
}

impl ReductionMode {
    /// Apply `a * b + c` under this contract.
    #[inline]
    pub fn mul_add_f32(self, a: f32, b: f32, c: f32) -> f32 {
        match self {
            ReductionMode::StrictSep => mul_add_sep_f32(a, b, c),
            ReductionMode::StrictFma => mul_add_fused_f32(a, b, c),
        }
    }

    /// Apply `a * b + c` under this contract.
    #[inline]
    pub fn mul_add_f64(self, a: f64, b: f64, c: f64) -> f64 {
        match self {
            ReductionMode::StrictSep => mul_add_sep_f64(a, b, c),
            ReductionMode::StrictFma => mul_add_fused_f64(a, b, c),
        }
    }
}
