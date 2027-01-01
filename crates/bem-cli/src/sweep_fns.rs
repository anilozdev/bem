//! Per-function descriptors for the exhaustive `2^32` sweep.
//!
//! Each descriptor bundles the BEM f32 evaluator, the primary oracle
//! (BEM f64 evaluator cast to f32 — the workspace's established
//! f64-to-f32 route for these functions), and the secondary host-`std`
//! f32 oracle where one exists (`erf` has none and reports `N/A`).

/// A sweepable elementary function.
pub(crate) struct FnDesc {
    /// Base name (`"exp"`, `"sin"`, `"tanh"`, `"erf"`).
    pub(crate) name: &'static str,
    /// `bem_elem::<fn>_f32`.
    pub(crate) bem_f32: fn(f32) -> f32,
    /// `(bem_elem::<fn>_f64(x as f64)) as f32`.
    pub(crate) bem_f64_cast: fn(f32) -> f32,
    /// Host `std` f32 libm, or `None` where std exposes no equivalent.
    pub(crate) host_f32: Option<fn(f32) -> f32>,
    /// Pre-fast-path DD kernel, when a dedicated f32 path exists.
    pub(crate) legacy_f32: Option<fn(f32) -> f32>,
}

/// All sweepable functions, in `all` expansion order (legacy `tanh` first).
pub(crate) static DESCRIPTORS: &[FnDesc] = &[
    FnDesc {
        name: "tanh",
        bem_f32: bem_elem::tanh_f32,
        bem_f64_cast: |x| bem_elem::tanh_f64(f64::from(x)) as f32,
        host_f32: Some(|x| x.tanh()),
        legacy_f32: None,
    },
    FnDesc {
        name: "exp",
        bem_f32: bem_elem::exp_f32,
        bem_f64_cast: |x| bem_elem::exp_f64(f64::from(x)) as f32,
        host_f32: Some(|x| x.exp()),
        legacy_f32: Some(bem_elem::exp_f32_legacy),
    },
    FnDesc {
        name: "ln",
        bem_f32: bem_elem::ln_f32,
        bem_f64_cast: |x| bem_elem::ln_f64(f64::from(x)) as f32,
        host_f32: Some(|x| x.ln()),
        legacy_f32: Some(bem_elem::ln_f32_legacy),
    },
    FnDesc {
        name: "sin",
        bem_f32: bem_elem::sin_f32,
        bem_f64_cast: |x| bem_elem::sin_f64(f64::from(x)) as f32,
        host_f32: Some(|x| x.sin()),
        legacy_f32: None,
    },
    FnDesc {
        name: "erf",
        bem_f32: bem_elem::erf_f32,
        bem_f64_cast: |x| bem_elem::erf_f64(f64::from(x)) as f32,
        host_f32: None,
        legacy_f32: None,
    },
    FnDesc {
        name: "log1p",
        bem_f32: bem_elem::log1p_f32,
        bem_f64_cast: |x| bem_elem::log1p_f64(f64::from(x)) as f32,
        host_f32: Some(|x| x.ln_1p()),
        legacy_f32: None,
    },
    FnDesc {
        name: "sigmoid",
        bem_f32: bem_elem::sigmoid_f32,
        bem_f64_cast: |x| bem_elem::sigmoid_f64(f64::from(x)) as f32,
        host_f32: None,
        legacy_f32: None,
    },
    FnDesc {
        name: "log_sigmoid",
        bem_f32: bem_elem::log_sigmoid_f32,
        bem_f64_cast: |x| bem_elem::log_sigmoid_f64(f64::from(x)) as f32,
        host_f32: None,
        legacy_f32: None,
    },
    FnDesc {
        name: "softplus",
        bem_f32: bem_elem::softplus_f32,
        bem_f64_cast: |x| bem_elem::softplus_f64(f64::from(x)) as f32,
        host_f32: None,
        legacy_f32: None,
    },
    FnDesc {
        name: "silu",
        bem_f32: bem_elem::silu_f32,
        bem_f64_cast: |x| bem_elem::silu_f64(f64::from(x)) as f32,
        host_f32: None,
        legacy_f32: None,
    },
    FnDesc {
        name: "gelu",
        bem_f32: bem_elem::gelu_f32,
        bem_f64_cast: |x| bem_elem::gelu_f64(f64::from(x)) as f32,
        host_f32: None,
        legacy_f32: None,
    },
];

/// Look up a descriptor by bare name or `<name>_f32` token.
pub(crate) fn descriptor(token: &str) -> Option<&'static FnDesc> {
    let base = token.strip_suffix("_f32").unwrap_or(token);
    DESCRIPTORS.iter().find(|d| d.name == base)
}

/// All descriptors in expansion order.
pub(crate) fn all_descriptors() -> Vec<&'static FnDesc> {
    DESCRIPTORS.iter().collect()
}

/// Bit-identity except NaN-vs-NaN (any payloads) counts as matching.
/// Non-NaN pairs require exact bits, including the sign of ±0.0/±inf.
pub(crate) fn same_f32(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge_patterns() -> Vec<u32> {
        let mut patterns: Vec<u32> = vec![
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // +min subnormal
            0x8000_0001, // -min subnormal
            0x007F_FFFF, // +max subnormal
            0x807F_FFFF, // -max subnormal
            0x3F80_0000, // +1.0
            0xBF80_0000, // -1.0
            0x7F80_0000, // +inf
            0xFF80_0000, // -inf
            0x7FC0_0000, // quiet NaN
            0x7F80_0001, // signaling NaN
            0xFFC0_0000, // -quiet NaN
            0x7F7F_FFFF, // +max finite
            0xFF7F_FFFF, // -max finite
        ];
        // exp overflow/underflow neighbourhoods, erf saturation zone,
        // and the sin Cody-Waite/Payne-Hanek threshold (2^20) ± ULPs.
        let values: [f32; 18] = [
            88.0,
            89.0,
            100.0,
            -88.0,
            -89.0,
            -104.0,
            1_048_576.0,
            -1_048_576.0,
            3.0,
            4.0,
            6.0,
            -3.0,
            -4.0,
            -6.0,
            1e-45,
            1e-30,
            1e30,
            -1e30,
        ];
        patterns.extend(values.iter().map(|v| v.to_bits()));
        let top = 1_048_576.0f32.to_bits() as i64;
        let neg_top = (-1_048_576.0f32).to_bits() as u64;
        for d in [-2i64, -1, 0, 1, 2] {
            patterns.push((top + d) as u32);
            patterns.push(((neg_top as i64) - d) as u32);
        }
        patterns
    }

    #[test]
    fn edge_patterns_match_primary_oracle() {
        for desc in DESCRIPTORS.iter() {
            for bits in edge_patterns() {
                let x = f32::from_bits(bits);
                let bem = (desc.bem_f32)(x);
                let via = (desc.bem_f64_cast)(x);
                assert!(
                    same_f32(bem, via),
                    "{} bits={bits:08x} bem={:08x} f64route={:08x}",
                    desc.name,
                    bem.to_bits(),
                    via.to_bits()
                );
            }
        }
    }

    #[test]
    fn descriptor_lookup_and_host_availability() {
        assert_eq!(descriptor("tanh").map(|d| d.name), Some("tanh"));
        assert_eq!(descriptor("tanh_f32").map(|d| d.name), Some("tanh"));
        assert_eq!(descriptor("exp").map(|d| d.name), Some("exp"));
        assert_eq!(descriptor("sin_f32").map(|d| d.name), Some("sin"));
        assert_eq!(descriptor("erf").map(|d| d.name), Some("erf"));
        assert!(descriptor("all").is_none());
        assert!(descriptor("log").is_none());
        assert_eq!(descriptor("ln").map(|d| d.name), Some("ln"));
        assert!(descriptor("erf").expect("erf desc").host_f32.is_none());
        assert!(descriptor("log1p").expect("log1p desc").host_f32.is_some());
        assert!(descriptor("gelu").expect("gelu desc").host_f32.is_none());
        for name in ["tanh", "exp", "ln", "sin", "log1p"] {
            assert!(descriptor(name).expect("desc").host_f32.is_some());
        }
        assert!(descriptor("exp").expect("exp").legacy_f32.is_some());
        assert!(descriptor("ln").expect("ln").legacy_f32.is_some());
        assert_eq!(all_descriptors().len(), 11);
    }

    #[test]
    fn same_f32_rules() {
        assert!(same_f32(0.0, 0.0));
        assert!(!same_f32(0.0, -0.0));
        assert!(!same_f32(f32::INFINITY, f32::NEG_INFINITY));
        assert!(same_f32(
            f32::from_bits(0x7FC0_0000),
            f32::from_bits(0x7F80_0001)
        ));
        assert!(!same_f32(f32::NAN, 0.0));
    }
}
