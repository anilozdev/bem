//! `bem-elem`: self-contained deterministic transcendental functions
//! (layer 2). No host `libm` is used anywhere: every function is
//! evaluated in double-double arithmetic (see `dd.rs`) with
//! runtime-computed constants, and sin/cos use exact big-integer
//! argument reduction. `sqrt` is the one exception — IEEE 754 mandates
//! the hardware operation be correctly rounded. Slice `logsumexp`,
//! `softmax`, and `log_softmax` sum shifted exponentials in
//! double-double on the fixed 64-leaf reduction tree (`softmax.rs`).
//! The crate is `#![deny(unsafe_code)]` except for the isolated
//! SIMD modules (`simd_*.rs`, including AVX2 and NEON lane kernels)
//! and `fma_dispatch` (the `#[target_feature]` calls). Which kernel
//! runs is a runtime tier on baseline x86_64 and aarch64
//! (`bem-core` dispatch); the arithmetic is the same as the v0.3.0
//! compile-time kernels.

#![deny(unsafe_code)]

mod activate;
mod batch_exp;
mod bigint;
mod bigint32;
mod bounds;
mod cody_waite;
mod dd;
#[cfg(test)]
mod dd_parity_tests;
#[cfg(test)]
mod dispatch_tests;
mod erf;
mod exp;
mod fma_dispatch;
mod ln_batch;
mod log_pow;
mod payne_fixed;
mod quick;
mod quick_batch;
mod quick_f32;
#[cfg(target_arch = "x86_64")]
mod simd_avx2;
#[cfg(target_arch = "x86_64")]
mod simd_erf;
#[cfg(target_arch = "x86_64")]
mod simd_exp;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod simd_lane;
#[cfg(target_arch = "x86_64")]
mod simd_ln;
#[cfg(target_arch = "aarch64")]
mod simd_neon;
#[cfg(target_arch = "x86_64")]
mod simd_payne;
#[cfg(all(test, target_arch = "x86_64"))]
mod simd_quick;
#[cfg(target_arch = "x86_64")]
mod simd_trig;
mod softmax;
mod trig;
mod trig_batch;
mod trig_series;

pub use activate::{
    gelu_f32, gelu_f64, log1p_f32, log1p_f64, log_sigmoid_f32, log_sigmoid_f64, sigmoid_f32,
    sigmoid_f64, silu_f32, silu_f64, softplus_f32, softplus_f64,
};
pub use batch_exp::exp_f64_batch;
pub use erf::erf_f64_batch;
pub use exp::{exp2_f32, exp2_f64, exp_f32, exp_f64, expm1_f32, expm1_f64};
pub use ln_batch::ln_f64_batch;
pub use log_pow::{ln_f32, ln_f64, log2_f32, log2_f64, pow_f32, pow_f64, sqrt_f32, sqrt_f64};
pub use quick_f32::{exp_f32_legacy, ln_f32_legacy};
pub use softmax::{
    log_softmax_f32, log_softmax_f64, logsumexp_f32, logsumexp_f64, softmax_f32, softmax_f64,
};
pub use trig::{
    cos_f32, cos_f64, erf_f32, erf_f64, sin_cos_f64, sin_f32, sin_f64, tanh_f32, tanh_f64,
};
pub use trig_batch::{cos_f64_batch, sin_f64_batch};

/// Reset per-thread Ziv quick-path counters (`quick_stats` feature).
#[cfg(any(test, feature = "quick_stats"))]
pub fn reset_quick_stats() {
    quick::reset_quick_stats();
    quick_f32::reset_f32_stats();
}

/// `(exp_attempts, exp_fallbacks, ln_attempts, ln_fallbacks)` on this thread.
#[cfg(feature = "quick_stats")]
pub fn quick_stats_snapshot() -> (u64, u64, u64, u64) {
    quick::quick_stats_snapshot()
}

/// f32 fast-path counters: `(exp_attempts, exp_fallbacks, ln_attempts, ln_fallbacks)`.
#[cfg(any(test, feature = "quick_stats"))]
pub fn f32_stats_snapshot() -> (u64, u64, u64, u64) {
    quick_f32::f32_stats_snapshot()
}
