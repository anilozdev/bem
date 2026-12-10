use super::*;
use crate::bigint::pi_scaled;
use crate::trig::reduce_pi2_payne_hanek_slow;

#[test]
fn half_pi_at_matches_pi_scaled_all_w() {
    for w in 240..=MAX_W {
        let want = pi_scaled(w).shr(1);
        let got = half_pi_at(w);
        for i in 0..6 {
            assert_eq!(
                got.get(i).copied().unwrap_or(0),
                want.limbs.get(i).copied().unwrap_or(0),
                "w={w} limb={i}"
            );
        }
        for i in 6..8 {
            assert_eq!(got.get(i).copied().unwrap_or(0), 0, "w={w} limb={i}");
        }
    }
}

#[test]
fn reduce_fixed_matches_slow_on_random_large() {
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut checked = 0usize;
    for i in 0..4000u64 {
        // Exponents -1..=127 (x >= 0.8 needs e >= -1).
        let e = -1i64 + (i % 129) as i64;
        let mant = next() & ((1u64 << 52) - 1);
        let x = f64::from_bits((((e + 1023) as u64) << 52) | mant);
        if x < 0.8 {
            continue;
        }
        let Some((r, q)) = reduce_fixed(x) else {
            panic!("reduce_fixed rejected x={x:?} e={e}");
        };
        let (rs, qs) = reduce_pi2_payne_hanek_slow(x);
        // The 256-bit reciprocal path's residual agrees with the
        // exact integer residual to ~2^-100 (a few DD ulps), not
        // necessarily bit-for-bit; q must match exactly.
        let diff = r.sub(rs);
        assert!(
            diff.hi.abs() < 1e-27 && diff.lo.abs() < 1e-27,
            "r diff {} at x={x:?} e={e}",
            diff.hi
        );
        assert_eq!(q, qs, "q at x={x:?} e={e}");
        checked += 1;
    }
    assert!(checked > 3000, "checked {checked}");
}

#[test]
fn reduce_fixed_matches_slow_near_half_boundaries() {
    // x near odd multiples of π/4 puts x·2/π near a .5 boundary,
    // exercising the reciprocal guard / division fallback.
    for m in (1u64..2000).step_by(2) {
        let base = (m as f64) * std::f64::consts::FRAC_PI_4;
        let base_bits = base.to_bits();
        for off in [-2i64, -1, 0, 1, 2] {
            let x = f64::from_bits((base_bits as i64 + off) as u64);
            if x < 0.8 {
                continue;
            }
            let Some((r, q)) = reduce_fixed(x) else {
                continue;
            };
            let (rs, qs) = reduce_pi2_payne_hanek_slow(x);
            let diff = r.sub(rs);
            assert!(
                diff.hi.abs() < 1e-27 && diff.lo.abs() < 1e-27,
                "r diff {} at x={x:?} m={m}",
                diff.hi
            );
            assert_eq!(q, qs, "q at x={x:?} m={m}");
        }
    }
}
