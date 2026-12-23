//! Boundary stress tests: FMA vs Dekker `two_prod` parity and
//! end-to-end extreme-input behavior of the public transcendentals.
//! Findings (probed vs an exact rational oracle): bit-identical on
//! the normal domain; the Dekker split prescales overflowing
//! operands so finite products stay exact there too; remaining
//! divergences are overflow-product error terms (NaN vs ∓inf,
//! unused by DD::mul) and ≤1 subnormal ulp in subnormal regimes
//! (incl. ±0 sign), with `hi` always agreeing.

use crate::dd::{two_prod_dekker, two_prod_fma};

fn bits(x: f64) -> u64 {
    x.to_bits()
}

fn from_bits(b: u64) -> f64 {
    f64::from_bits(b)
}

/// Exact power of two `2^k` for k in [-1074, 1023] via raw bits.
fn pow2i(k: i32) -> f64 {
    if k >= -1022 {
        from_bits(((k + 1023) as u64) << 52)
    } else {
        from_bits(1u64 << (k + 1074))
    }
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next_u64() % ((hi - lo + 1) as u64)) as i64
    }
}

/// Random finite f64 with the given binary exponent (normal range).
fn rand_with_exp(rng: &mut Rng, e: i64) -> f64 {
    let sign = (rng.next_u64() & 1) << 63;
    let mant = rng.next_u64() & ((1u64 << 52) - 1);
    from_bits(sign | (((e + 1023) as u64) << 52) | mant)
}

#[cfg(test)]
fn assert_pair_eq(a: f64, b: f64) {
    let (pd, ed) = two_prod_dekker(a, b);
    let (pf, ef) = two_prod_fma(a, b);
    assert_eq!(
        (bits(pd), bits(ed)),
        (bits(pf), bits(ef)),
        "two_prod mismatch a={a:?} b={b:?}"
    );
}

#[test]
fn parity_safe_domain_random() {
    let mut rng = Rng(0xC0FF_EE12_3456_789A);
    let mut checked = 0usize;
    for _ in 0..20000 {
        let ea = rng.range_i64(-900, 996);
        let eb = rng.range_i64(-900, 996);
        if !(-1000..=900).contains(&(ea + eb)) {
            continue;
        }
        let a = rand_with_exp(&mut rng, ea);
        let b = rand_with_exp(&mut rng, eb);
        // Bit-exact except possibly in the subnormal error term
        // (≤1 subnormal ulp), which can occur when the exact
        // error is subnormal even for normal operands/product.
        let (pd, ed) = two_prod_dekker(a, b);
        let (pf, ef) = two_prod_fma(a, b);
        assert_eq!(bits(pd), bits(pf), "hi mismatch a={a:?} b={b:?}");
        if ed.abs() >= f64::MIN_POSITIVE || ef.abs() >= f64::MIN_POSITIVE {
            assert_eq!(bits(ed), bits(ef), "lo mismatch a={a:?} b={b:?}");
        } else {
            assert!(
                (ed - ef).abs() <= 1e-323,
                "subnormal lo diff too large a={a:?} b={b:?}"
            );
        }
        checked += 1;
        if checked >= 4000 {
            break;
        }
    }
    assert!(checked >= 4000, "checked {checked}");
}

#[test]
fn parity_structured_pairs() {
    let pairs: &[(f64, f64)] = &[
        (1.0000000000000002, 1.0000000000000002), // (1+2^-52)^2
        (0.9999999999999999, 1.0000000000000002), // (1-2^-53)(1+2^-52)
        (1.5, 2.5),
        (-1.5, 2.5),
        (123456789.0, 0.000000123456789),
        (9007199254740992.0, 9007199254740992.0), // 2^53 squared (exact)
        (0.1, 0.3),
        (f64::MIN_POSITIVE, 2.0),
    ];
    for &(a, b) in pairs.iter() {
        assert_pair_eq(a, b);
    }
}

#[test]
fn dekker_split_overflow_boundary() {
    let thresh_bits = (f64::MAX / 134217729.0).to_bits();
    let mut a_vals: Vec<f64> = Vec::new();
    for d in -3i64..=3 {
        a_vals.push(from_bits((thresh_bits as i64 + d) as u64));
        a_vals.push(-from_bits((thresh_bits as i64 + d) as u64));
    }
    a_vals.extend([pow2i(996), pow2i(997), f64::MAX, 1e308, -1e308]);
    let b_vals: [f64; 6] = [pow2i(-1000), pow2i(-1022), 5e-324, pow2i(-52), 0.5, 1.0];
    for &a in a_vals.iter() {
        for &b in b_vals.iter() {
            let (pd, ed) = two_prod_dekker(a, b);
            let (pf, ef) = two_prod_fma(a, b);
            assert_eq!(bits(pd), bits(pf), "hi mismatch a={a:?} b={b:?}");
            if pf.is_finite() {
                // Scaled Dekker split: error term stays finite and
                // matches FMA (subnormal tolerance as documented).
                assert!(
                    ed.is_finite() && ef.is_finite(),
                    "lo finite a={a:?} b={b:?}"
                );
                assert!(
                    bits(ed) == bits(ef) || (ed - ef).abs() <= 1e-323,
                    "lo mismatch a={a:?} b={b:?} ed={ed:?} ef={ef:?}"
                );
            }
        }
    }
}

#[test]
fn subnormal_regimes_bounded_lo_difference() {
    let mut rng = Rng(0x5EED_1234_5678_9ABC);
    // (a) subnormal operand x normal operand, normal product.
    let mut checked = 0usize;
    for _ in 0..20000 {
        let a = from_bits(rng.next_u64() & ((1u64 << 52) - 1));
        if a == 0.0 {
            continue;
        }
        let eb = rng.range_i64(0, 700);
        let b = rand_with_exp(&mut rng, eb);
        let p = a * b;
        if !(p >= f64::MIN_POSITIVE && p.is_finite()) {
            continue;
        }
        let (pd, ed) = two_prod_dekker(a, b);
        let (pf, ef) = two_prod_fma(a, b);
        assert_eq!(bits(pd), bits(pf), "hi mismatch a={a:?} b={b:?}");
        assert!(
            (ed - ef).abs() <= 1e-323,
            "lo diff too large a={a:?} b={b:?} ed={ed:?} ef={ef:?}"
        );
        checked += 1;
        if checked >= 2000 {
            break;
        }
    }
    assert!(checked >= 2000, "checked {checked}");
    // (b) normal operands with subnormal (or zero) product.
    let mut checked = 0usize;
    for _ in 0..20000 {
        let ea = rng.range_i64(-1022, -700);
        let sum = rng.range_i64(-1074, -1015);
        let eb = sum - ea;
        if !(-1022..=1023).contains(&eb) {
            continue;
        }
        let a = rand_with_exp(&mut rng, ea);
        let b = rand_with_exp(&mut rng, eb);
        if !a.is_finite() || !b.is_finite() {
            continue;
        }
        let (pd, ed) = two_prod_dekker(a, b);
        let (pf, ef) = two_prod_fma(a, b);
        assert_eq!(bits(pd), bits(pf), "hi mismatch a={a:?} b={b:?}");
        assert!(
            (ed - ef).abs() <= 1e-323,
            "lo diff too large a={a:?} b={b:?} ed={ed:?} ef={ef:?}"
        );
        checked += 1;
        if checked >= 2000 {
            break;
        }
    }
    assert!(checked >= 2000, "checked {checked}");
}

#[test]
fn specials_and_overflow_products() {
    let finite: &[(f64, f64)] = &[
        (0.0, 1.0),
        (-0.0, 1.0),
        (0.0, -1.0),
        (-0.0, -1.0),
        (1.0, 1.0),
        (-1.0, -1.0),
        (
            from_bits(0x3FF0_0000_0000_0001),
            from_bits(0x3FF0_0000_0000_0001),
        ),
        (
            from_bits(0x3FEF_FFFF_FFFF_FFFF),
            from_bits(0x3FF0_0000_0000_0001),
        ),
        (f64::MIN_POSITIVE, 0.5),
    ];
    for &(a, b) in finite.iter() {
        assert_pair_eq(a, b);
    }
    // Overflow products: hi agrees (+-inf); dekker lo is NaN (split
    // overflow), fma lo is the opposite-signed infinity.
    for &(a, b) in &[(f64::MAX, 2.0), (-f64::MAX, 2.0), (1e308, 10.0)] {
        let (pd, ed) = two_prod_dekker(a, b);
        let (pf, ef) = two_prod_fma(a, b);
        assert_eq!(bits(pd), bits(pf), "overflow hi a={a:?} b={b:?}");
        assert!(ed.is_nan(), "dekker lo NaN expected a={a:?} b={b:?}");
        assert!(ef.is_infinite(), "fma lo infinite expected a={a:?} b={b:?}");
        assert_eq!(ef.is_sign_negative(), pf > 0.0);
    }
    // Inf*nonzero: hi is inf identically, lo is NaN in both forms.
    for &(a, b) in &[(f64::INFINITY, 2.0), (2.0, f64::INFINITY)] {
        let (pd, ed) = two_prod_dekker(a, b);
        let (pf, ef) = two_prod_fma(a, b);
        assert_eq!(bits(pd), bits(pf), "hi mismatch a={a:?} b={b:?}");
        assert!(ed.is_nan() && ef.is_nan(), "lo NaN a={a:?} b={b:?}");
    }
    // Inf*0 and NaN operands: hi and lo are NaN in both forms.
    let specials: &[(f64, f64)] = &[
        (f64::INFINITY, 0.0),
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
        (f64::NAN, f64::NAN),
    ];
    for &(a, b) in specials.iter() {
        let (pd, ed) = two_prod_dekker(a, b);
        let (pf, ef) = two_prod_fma(a, b);
        assert!(pd.is_nan() && pf.is_nan(), "hi NaN a={a:?} b={b:?}");
        assert!(ed.is_nan() && ef.is_nan(), "lo NaN a={a:?} b={b:?}");
    }
}

fn ulp_diff(a: f64, b: f64) -> i64 {
    (a.to_bits() as i64 - b.to_bits() as i64).abs()
}

#[test]
fn end_to_end_extreme_inputs() {
    use crate::{
        cos_f64, erf_f64, exp2_f64, exp_f64, expm1_f64, ln_f64, log2_f64, pow_f32, pow_f64,
        sin_f64, sqrt_f64, tanh_f64,
    };
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    let sub = from_bits(1);
    // Exact special values (target-independent).
    assert_eq!(exp_f64(0.0).to_bits(), 1.0f64.to_bits());
    assert_eq!(exp_f64(-0.0).to_bits(), 1.0f64.to_bits());
    assert_eq!(exp_f64(inf), inf);
    assert_eq!(exp_f64(-inf), 0.0);
    assert!(exp_f64(nan).is_nan());
    assert_eq!(exp_f64(710.0), inf);
    assert_eq!(exp_f64(-750.0), 0.0);
    assert!(exp_f64(709.0).is_finite());
    assert_eq!(exp_f64(-745.0).to_bits(), 1);
    assert_eq!(exp_f64(f64::MAX), inf);
    assert_eq!(exp2_f64(0.0), 1.0);
    assert_eq!(exp2_f64(-1074.0).to_bits(), 1);
    assert_eq!(exp2_f64(-1075.0), 0.0);
    assert_eq!(exp2_f64(1024.0), inf);
    assert!(exp2_f64(nan).is_nan());
    assert_eq!(expm1_f64(0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(expm1_f64(-0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(expm1_f64(-inf), -1.0);
    assert_eq!(expm1_f64(inf), inf);
    assert_eq!(ln_f64(1.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(ln_f64(0.0), f64::NEG_INFINITY);
    assert_eq!(ln_f64(-0.0), f64::NEG_INFINITY);
    assert!(ln_f64(-1.0).is_nan());
    assert_eq!(ln_f64(inf), inf);
    assert!(ln_f64(nan).is_nan());
    assert_eq!(log2_f64(1.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(log2_f64(2.0), 1.0);
    assert_eq!(log2_f64(0.5), -1.0);
    assert!(log2_f64(-1.0).is_nan());
    assert_eq!(sin_f64(0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(sin_f64(-0.0).to_bits(), (-0.0f64).to_bits());
    assert!(sin_f64(inf).is_nan() && sin_f64(-inf).is_nan() && sin_f64(nan).is_nan());
    assert_eq!(sin_f64(sub).to_bits(), 1);
    assert_eq!(cos_f64(0.0), 1.0);
    assert_eq!(cos_f64(-0.0), 1.0);
    assert!(cos_f64(inf).is_nan() && cos_f64(nan).is_nan());
    assert_eq!(tanh_f64(0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(tanh_f64(-0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(tanh_f64(inf), 1.0);
    assert_eq!(tanh_f64(-inf), -1.0);
    assert_eq!(tanh_f64(f64::MAX), 1.0);
    assert!(tanh_f64(nan).is_nan());
    assert_eq!(erf_f64(0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(erf_f64(-0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(erf_f64(inf), 1.0);
    assert_eq!(erf_f64(-inf), -1.0);
    assert_eq!(erf_f64(f64::MAX), 1.0);
    assert!(erf_f64(nan).is_nan());
    assert_eq!(sqrt_f64(0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(sqrt_f64(-0.0).to_bits(), (-0.0f64).to_bits());
    assert!(sqrt_f64(-1.0).is_nan());
    assert_eq!(sqrt_f64(inf), inf);
    // pow specials (IEEE/C99 rules as implemented in pow_special).
    assert_eq!(pow_f64(0.0, 0.0), 1.0);
    assert_eq!(pow_f64(inf, 0.0), 1.0);
    assert_eq!(pow_f64(nan, 0.0), 1.0);
    assert_eq!(pow_f64(1.0, inf), 1.0);
    assert_eq!(pow_f64(0.0, 2.0), 0.0);
    assert_eq!(pow_f64(0.0, -1.0), inf);
    assert_eq!(pow_f64(2.0, 10.0), 1024.0);
    assert_eq!(pow_f64(2.0, -1.0), 0.5);
    assert!(pow_f64(-1.0, 0.5).is_nan());
    assert_eq!(pow_f64(f64::MAX, 2.0), inf);
    // pow overflow/underflow matrix (integer and general paths).
    let pow_cases: &[(f64, f64, f64)] = &[
        (-f64::MAX, 2.0, inf),
        (-f64::MAX, 3.0, f64::NEG_INFINITY),
        (f64::MAX, -2.0, 0.0),
        (f64::MIN_POSITIVE, 2.0, 0.0),
        (f64::MIN_POSITIVE, -2.0, inf),
        (2.0, 1024.0, inf),
        (0.5, -1075.0, inf),
    ];
    for &(x, y, want) in pow_cases.iter() {
        assert_eq!(pow_f64(x, y), want, "pow({x:?}, {y:?})");
    }
    assert_eq!(pow_f64(-f64::MAX, -3.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(pow_f32(f32::MAX, 2.0), f32::INFINITY);
    assert_eq!(pow_f32(f32::MAX, -1.0), 1.0f32 / f32::MAX);
    assert_eq!(pow_f32(f32::MIN_POSITIVE, -2.0), f32::INFINITY);
    assert_eq!(pow_f32(2.0, 10.0), 1024.0);
    // Finite extremes: no panic, finite where the true value is
    // finite and representable, and within 1 ulp of std libm for
    // the moderate magnitudes (sqrt is hardware-exact: bit-equal).
    let extremes: [f64; 10] = [
        sub,
        1e-320,
        f64::MIN_POSITIVE,
        1e-300,
        1e-100,
        0.5,
        2.0,
        10.0,
        100.0,
        1e30,
    ];
    for &x in extremes.iter() {
        assert_eq!(sqrt_f64(x).to_bits(), x.sqrt().to_bits(), "sqrt {x:?}");
        assert!(ulp_diff(sin_f64(x), x.sin()) <= 1, "sin {x:?}");
        assert!(ulp_diff(cos_f64(x), x.cos()) <= 1, "cos {x:?}");
        assert!(ulp_diff(exp_f64(x), x.exp()) <= 1, "exp {x:?}");
        assert!(ulp_diff(exp2_f64(x), x.exp2()) <= 1, "exp2 {x:?}");
        assert!(ulp_diff(expm1_f64(x), x.exp_m1()) <= 1, "expm1 {x:?}");
        assert!(ulp_diff(ln_f64(x), x.ln()) <= 1, "ln {x:?}");
        assert!(ulp_diff(log2_f64(x), x.log2()) <= 1, "log2 {x:?}");
        assert!(ulp_diff(tanh_f64(x), x.tanh()) <= 1, "tanh {x:?}");
        assert!(tanh_f64(x).abs() <= 1.0, "tanh range {x:?}");
        assert!(erf_f64(x).abs() <= 1.0, "erf range {x:?}");
    }
    for &x in [1e300f64, f64::MAX].iter() {
        assert!(sin_f64(x).is_finite() && cos_f64(x).is_finite());
        assert_eq!(sqrt_f64(x).to_bits(), x.sqrt().to_bits());
        assert!(ulp_diff(ln_f64(x), x.ln()) <= 1, "ln big {x:?}");
    }
}

/// Production callers stay out of the Dekker/FMA divergence domains:
/// every tier this CPU can run returns the same bits.
#[test]
fn end_to_end_matches_across_tiers() {
    use bem_core::{
        dispatch_is_runtime_selectable, force_tier_for_tests, tier_supported_by_cpu, DispatchTier,
    };
    if !dispatch_is_runtime_selectable() {
        return;
    }
    let samples = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.0,
        -1.0,
        2.0,
        -20.0,
        1e-20,
        1e20,
        709.0,
        -745.0,
        f64::MIN_POSITIVE,
    ];
    let mut reference: Option<Vec<u64>> = None;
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
        let mut bits = Vec::new();
        for &x in &samples {
            bits.push(crate::exp_f64(x).to_bits());
            bits.push(crate::exp2_f64(x).to_bits());
            bits.push(crate::expm1_f64(x).to_bits());
            bits.push(crate::sin_f64(x).to_bits());
            bits.push(crate::cos_f64(x).to_bits());
            bits.push(crate::tanh_f64(x).to_bits());
            bits.push(crate::erf_f64(x).to_bits());
            if x > 0.0 {
                bits.push(crate::ln_f64(x).to_bits());
                bits.push(crate::log2_f64(x).to_bits());
                bits.push(crate::pow_f64(x, 0.5).to_bits());
            }
        }
        match &reference {
            None => reference = Some(bits),
            Some(expect) => assert_eq!(expect, &bits, "{tier:?} diverged from generic"),
        }
    }
}
