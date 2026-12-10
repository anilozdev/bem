//! FMA primitives implementing the two execution contracts.
//!
//! `StrictSep` relies on Rust's floating-point semantics: ordinary
//! `a * b + c` is *not* fused into a single-rounding FMA by rustc/LLVM
//! (fusion happens only via the explicit `mul_add` intrinsic), at any
//! optimisation level or target-cpu setting. The distinguishing-vector
//! tests below (run in CI under debug, release, and native profiles)
//! pin this behaviour, and the fingerprint manifest would change if a
//! future toolchain ever contracted the pair.
//! `StrictFma` uses [`f32::mul_add`]/[`f64::mul_add`], which perform a
//! single-rounding fused operation (hardware `vfmadd` where available,
//! a software fallback otherwise).

/// `round(round(a * b) + c)` for `f32`: separate rounding boundaries.
#[inline]
pub fn mul_add_sep_f32(a: f32, b: f32, c: f32) -> f32 {
    let product = a * b;
    product + c
}

/// `round(a * b + c)` with a single rounding for `f32`.
#[inline]
pub fn mul_add_fused_f32(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

/// `round(round(a * b) + c)` for `f64`: separate rounding boundaries.
#[inline]
pub fn mul_add_sep_f64(a: f64, b: f64, c: f64) -> f64 {
    let product = a * b;
    product + c
}

/// `round(a * b + c)` with a single rounding for `f64`.
#[inline]
pub fn mul_add_fused_f64(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Distinguishing vector (found by exhaustive rational search): the
    // intermediate rounding changes the result by 1 ULP.
    const A: u32 = 0xc00c_6775;
    const B: u32 = 0x4005_6a20;
    const C: u32 = 0x3fca_9433;
    const SEP_BITS: u32 = 0xc03f_65b6;
    const FUSED_BITS: u32 = 0xc03f_65b7;

    #[test]
    fn strict_sep_forces_intermediate_rounding() {
        let (a, b, c) = (f32::from_bits(A), f32::from_bits(B), f32::from_bits(C));
        assert_eq!(mul_add_sep_f32(a, b, c).to_bits(), SEP_BITS);
    }

    #[test]
    fn strict_fma_rounds_once() {
        let (a, b, c) = (f32::from_bits(A), f32::from_bits(B), f32::from_bits(C));
        assert_eq!(mul_add_fused_f32(a, b, c).to_bits(), FUSED_BITS);
        assert_ne!(SEP_BITS, FUSED_BITS);
    }

    #[test]
    fn f64_sep_matches_stepwise_evaluation() {
        let a = 1.0000000001_f64;
        let b = 2.75_f64;
        let c = -2.75_f64;
        let sep = mul_add_sep_f64(a, b, c);
        let stepwise = core::hint::black_box(a * b) + c;
        assert_eq!(sep.to_bits(), stepwise.to_bits());
    }

    #[test]
    fn special_values_follow_ieee() {
        assert!(mul_add_sep_f32(f32::INFINITY, 0.0, 1.0).is_nan());
        assert!(mul_add_fused_f32(f32::INFINITY, 2.0, 1.0).is_infinite());
        assert_eq!(mul_add_sep_f32(2.0, 3.0, 4.0), 10.0);
        assert_eq!(mul_add_fused_f32(2.0, 3.0, 4.0), 10.0);
    }
}
