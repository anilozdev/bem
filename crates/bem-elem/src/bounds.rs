//! Proven double-word error bounds and slack-aware Ziv rounding tests.
//!
//! This module is documentation and helpers for upcoming quick paths
//! (f32 kernels, scalar f64 quick paths, vectorized f64 quick paths).
//! It does not participate in any existing kernel, so it cannot change
//! output bits.
//!
//! Notation follows Joldes–Muller–Popescu, ACM TOMS 2017: `u = 2^{-53}`
//! is the binary64 unit roundoff. Relative-error bounds apply only on
//! the papers' domain: normalized double-word inputs, round-to-nearest
//! binary64 arithmetic, and no overflow or underflow. Saturation,
//! subnormals, NaN, and infinities are excluded.
//!
//! A working bound that is *not* a published theorem is marked as such.
//! Quick paths must use a bound at least as large as the proven (or, for
//! the three-round divider, the conservative working) value: a bound
//! that is too small silently misrounds.

#![allow(dead_code)]

use crate::dd::DD;

/// Binary64 unit roundoff `u = 2^{-53}`. Equal to `f64::EPSILON / 2`.
pub(crate) const U_F64: f64 = f64::EPSILON / 2.0;

/// `u² = 2^{-106}`, the double-word unit in the last place.
pub(crate) const U2_F64: f64 = U_F64 * U_F64;

/// Binary32 unit roundoff `2^{-24}`.
pub(crate) const U_F32: f64 = 1.0 / ((1u32 << 24) as f64);

/// Knuth two-sum / Dekker Fast2Sum: the returned pair is exact
/// (`s + e = a + b`) when there is no overflow. Fast2Sum additionally
/// requires `|a| ≥ |b|` (or exponent(`a`) ≥ exponent(`b`)).
pub(crate) const EPS_TWO_SUM: f64 = 0.0;

/// FMA and Dekker `two_prod`: the returned pair is exact on the
/// production domain (finite normal product, error term not underflowed).
/// See the divergence note on [`crate::dd::two_prod_fma`].
pub(crate) const EPS_TWO_PROD: f64 = 0.0;

/// `DD::add_f64` / `sub_f64` implement DWPlusFP (JMP Algorithm 4).
/// Theorem 2.2: relative error ≤ `2 u²`. Asymptotically optimal.
pub(crate) const EPS_DW_ADD_F64: f64 = 2.0 * U2_F64;

/// `DD::add` / `sub` implement AccurateDWPlusDW (JMP Algorithm 6).
/// Theorem 3.1: relative error ≤ `3 u² / (1 − 4u) < 3 u² + 13 u³`.
/// The previously published `2 u²` bound is incorrect.
pub(crate) const EPS_DW_ADD: f64 = 3.0 * U2_F64 + 13.0 * U2_F64 * U_F64;

/// `DD::mul_f64` implements DWTimesFP2 (JMP Algorithm 8), including on
/// FMA targets: the cross term is `e + lo * b`, not the FMA form of
/// Algorithm 9. Theorem 4.2: relative error ≤ `3 u²`.
pub(crate) const EPS_DW_MUL_F64: f64 = 3.0 * U2_F64;

/// `DD::mul` implements DWTimesDW1 (JMP Algorithm 10) on both Dekker
/// and FMA `two_prod` tiers: the cross terms `hi_x * lo_y` and
/// `lo_x * hi_y` are rounded separately, so this is not Algorithm 11
/// or 12. Theorem 5.1: relative error ≤ `7 u² / (1+u)² < 7 u²`.
/// Muller–Rideau, ACM TOMS 2022, tightened the ties-to-even bound to
/// `5 u²`; quick paths keep the 2017 constant.
pub(crate) const EPS_DW_MUL_DEKKER: f64 = 7.0 * U2_F64;

/// Same sequence as [`EPS_DW_MUL_DEKKER`]. FMA changes only the
/// error-free product of the leading words, which JMP treats as an
/// interchangeable `2Prod`.
pub(crate) const EPS_DW_MUL_FMA: f64 = EPS_DW_MUL_DEKKER;

/// Conservative working bound for the three-round divider `DD::div`.
///
/// The executed sequence is Bailey–Hida–Li / QD `accurate_div`: three
/// quotient corrections with full DD residual updates, then
/// `Fast2Sum(q1, q2)` and `Fast2Sum(s, e + q3)`. It is **not** JMP
/// Algorithm 15, 16, 17, or 18. No JMP theorem is claimed. `8 u²` is
/// strictly larger than the largest relative error observed against
/// mpmath on adversarial normalized inputs in the normal finite range
/// (~2.3 u²) and is the value quick paths should treat as ε until a
/// published theorem for this exact sequence is adopted.
pub(crate) const EPS_DW_DIV: f64 = 8.0 * U2_F64;

/// Conservative working bound for three-round `DD::div_f64`. Observed
/// maximum on the same domain is ~0.5 u². Not JMP Algorithm 15
/// (that algorithm is two-round DWDivFP3 with bound `3 u²`).
pub(crate) const EPS_DW_DIV_F64: f64 = 4.0 * U2_F64;

/// Conservative working bound for two-round `DD::div_compensated`.
/// Observed maximum ~4.3 u². The residual reconstruction is cheaper
/// than JMP Algorithm 17 (DWDivDW2, proven `15 u² + 56 u³`).
pub(crate) const EPS_DW_DIV_COMPENSATED: f64 = 16.0 * U2_F64;

/// Working bound for `sqrt` (four Newton steps from `sqrt(hi)`).
/// Observed maximum ~1.3 u² on positive normal inputs. Not a JMP
/// building block; the last step composes `add`, `div`, and `div_f64`.
pub(crate) const EPS_DW_SQRT: f64 = 8.0 * U2_F64;

/// `to_f64` returns `RN(hi + lo)`, the correctly rounded sum of the
/// pair. Relative error versus the pair's exact real value is at most
/// `u / (1+u) < u`. This is **not** a correctly rounded rounding of a
/// preceding DW operation's true real result; Graillat–Muller–Ogita
/// 2026 Algorithms 8 and 9 address that harder problem.
pub(crate) const EPS_TO_F64: f64 = U_F64;

/// `to_f32` correctly rounds the pair's exact real value to binary32
/// (midpoint test). Relative error versus the pair is at most `2^{-24}`.
pub(crate) const EPS_TO_F32: f64 = U_F32;

/// Working relative bound for compensated Horner on a well-conditioned
/// polynomial of degree `n` (`cond` not much larger than 1). Observed
/// ~1 u² on the production exp / sin / ln series. Ill-conditioned
/// inputs need an extra factor of the evaluation condition number.
/// This is not an ARITH 2026 FASTFMA_DW bound: the executed kernel
/// keeps a running error word and is not Algorithm 4 of that paper.
pub(crate) fn eps_polyval_compensated(degree: u32) -> f64 {
    (4.0 + 2.0 * f64::from(degree)) * U2_F64
}

/// Relative-error composition for a product or quotient of two
/// approximations: `(1+a)(1+b) − 1 = a + b + a b`.
#[inline]
pub(crate) fn compose_rel_mul(eps_a: f64, eps_b: f64) -> f64 {
    eps_a + eps_b + eps_a * eps_b
}

/// Relative-error composition for a sum of two approximations of
/// comparable magnitude and the same sign. Cancellation needs the
/// condition number `|x| + |y|` over `|x+y|` as an extra factor.
#[inline]
pub(crate) fn compose_rel_add(eps_a: f64, eps_b: f64) -> f64 {
    if eps_a >= eps_b {
        eps_a
    } else {
        eps_b
    }
}

/// Absolute slack `|hi + lo| * err_bound / (1 − err_bound)`, a safe
/// enclosure of a relative error `err_bound` about the pair.
#[inline]
pub(crate) fn abs_error_bound(hi: f64, lo: f64, err_bound: f64) -> f64 {
    let mag = hi.abs() + lo.abs();
    if err_bound <= 0.0 {
        return 0.0;
    }
    if err_bound >= 1.0 {
        return f64::INFINITY;
    }
    mag * err_bound / (1.0 - err_bound)
}

/// `true` when the real interval `[v − abs_err, v + abs_err]` lies
/// entirely inside one binary64 rounding bin, so every real in the
/// interval rounds to the same `f64`. `v` is the exact pair sum.
pub(crate) fn ziv_f64_unambiguous(hi: f64, lo: f64, err_bound: f64) -> bool {
    ziv_round_f64(hi, lo, err_bound).is_some()
}

/// Ulp of a finite normal binary64 value.
#[inline]
fn ulp_normal_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    // For unbiased exponent ≥ −969 the ulp is itself a normal power
    // of two, so a bit construct replaces the `mul_pow2` loop.
    if exp > 52 {
        f64::from_bits(((exp - 52) as u64) << 52)
    } else {
        crate::dd::mul_pow2(1.0, exp - 1023 - 52)
    }
}

/// Distance from `y` down to the midpoint with the next-smaller
/// magnitude neighbour, and up to the midpoint with the next-larger
/// magnitude neighbour. At a power of two the lower gap is a quarter
/// ulp and the upper gap is half an ulp (or the reverse for negatives).
#[inline]
fn f64_bin_gaps(y: f64) -> Option<(f64, f64)> {
    if !y.is_finite() || y == 0.0 || y.abs() < f64::MIN_POSITIVE {
        return None;
    }
    let ulp = ulp_normal_f64(y);
    let half = 0.5 * ulp;
    let ay = y.abs();
    let is_pow2 = ay.to_bits() & ((1u64 << 52) - 1) == 0;
    if y > 0.0 {
        if is_pow2 {
            Some((0.25 * ulp, half))
        } else {
            Some((half, half))
        }
    } else if is_pow2 {
        Some((half, 0.25 * ulp))
    } else {
        Some((half, half))
    }
}

/// Cheap conservative Ziv test for binary64.
///
/// Let `v = hi + lo` exactly, `y = RN(v)`, and `e = v − y`. The
/// candidate is accepted only when
/// `e − A > −gap_down` and `e + A < gap_up`, with `A` an absolute
/// enclosure of the true error about `v`. That is the same open-bin
/// condition as [`ziv_round_f64`], expressed with ulp gaps instead of
/// double-word midpoint compares.
///
/// When `|lo| ≤ ulp(hi)/2` (the DW normalisation invariant),
/// `y − hi` is exact and `e = lo − (y − hi)` is the exact residual,
/// so a Knuth two-sum is unnecessary. `A` uses the multiply form
/// `mag · ε · (1 + 2ε)`, which is ≥ `mag · ε / (1 − ε)` for
/// `ε ≤ 1/2`, plus `32 u² |y|` so rounded comparisons cannot accept
/// a value the exact test would reject. A rejection is always safe.
///
/// Returns `RN(hi+lo)` on success. Non-finite, zero, and subnormal
/// candidates return `None`.
#[inline(always)]
pub(crate) fn ziv_round_f64_ulp(hi: f64, lo: f64, err_bound: f64) -> Option<f64> {
    if !hi.is_finite() || !lo.is_finite() {
        return None;
    }
    let y = hi + lo;
    if !y.is_finite() || y == 0.0 || y.abs() < f64::MIN_POSITIVE {
        return None;
    }
    let inflated = if err_bound <= 0.0 {
        0.0
    } else {
        err_bound * (1.0 + 8.0 * U_F64) + 8.0 * U2_F64
    };
    let mag = hi.abs() + lo.abs();
    // 1/(1−ε) ≤ 1+2ε for ε ≤ 1/2.
    let abs_err = mag * inflated * (1.0 + 2.0 * inflated) + 32.0 * U2_F64 * y.abs();
    if !abs_err.is_finite() {
        return None;
    }
    let e = lo - (y - hi);
    let ulp = ulp_normal_f64(y);
    let half = 0.5 * ulp;
    // Common case: y is not a power of two, so both gaps are half an ulp.
    if y.abs().to_bits() & ((1u64 << 52) - 1) != 0 {
        if e.abs() + abs_err < half {
            return Some(y);
        }
        return None;
    }
    let (gap_down, gap_up) = f64_bin_gaps(y)?;
    if e - abs_err > -gap_down && e + abs_err < gap_up {
        Some(y)
    } else {
        None
    }
}

/// Absolute-slack form of [`ziv_round_f64_ulp`]. Used when the
/// approximation error is naturally absolute (for example `ln` near
/// 1, where a relative bound would explode).
#[inline(always)]
pub(crate) fn ziv_round_f64_ulp_abs(hi: f64, lo: f64, abs_err: f64) -> Option<f64> {
    if !hi.is_finite() || !lo.is_finite() || !abs_err.is_finite() || abs_err < 0.0 {
        return None;
    }
    let y = hi + lo;
    if !y.is_finite() || y == 0.0 || y.abs() < f64::MIN_POSITIVE {
        return None;
    }
    let padded = abs_err + 32.0 * U2_F64 * y.abs() + 8.0 * U_F64 * abs_err;
    let e = lo - (y - hi);
    let ulp = ulp_normal_f64(y);
    let half = 0.5 * ulp;
    if y.abs().to_bits() & ((1u64 << 52) - 1) != 0 {
        if e.abs() + padded < half {
            return Some(y);
        }
        return None;
    }
    let (gap_down, gap_up) = f64_bin_gaps(y)?;
    if e - padded > -gap_down && e + padded < gap_up {
        Some(y)
    } else {
        None
    }
}

/// `true` when the same interval lies entirely inside one binary32
/// rounding bin.
pub(crate) fn ziv_f32_unambiguous(hi: f64, lo: f64, err_bound: f64) -> bool {
    ziv_round_f32(hi, lo, err_bound).is_some()
}

/// If the pair `(hi, lo)`, known to approximate a real `t` with
/// relative error at most `err_bound`, uniquely determines
/// `RN_f64(t)`, return that rounding. Otherwise return `None` and
/// the caller must fall back to a more accurate path.
///
/// Non-finite, zero, and subnormal candidates return `None`: those
/// regimes are outside the proven DW domain.
pub(crate) fn ziv_round_f64(hi: f64, lo: f64, err_bound: f64) -> Option<f64> {
    if !hi.is_finite() || !lo.is_finite() {
        return None;
    }
    let rounded = hi + lo;
    if !rounded.is_finite() || rounded == 0.0 || rounded.abs() < f64::MIN_POSITIVE {
        return None;
    }
    let abs_err = abs_error_bound(hi, lo, err_bound);
    if !abs_err.is_finite() {
        return None;
    }
    let (mid_lo, mid_hi) = f64_midpoints(rounded)?;
    // The exact pair sum is hi+lo. Compare that real value, shifted by
    // ±abs_err, against the two adjacent midpoints.
    if pair_minus_gt(hi, lo, abs_err, mid_lo) && pair_plus_lt(hi, lo, abs_err, mid_hi) {
        Some(rounded)
    } else {
        None
    }
}

/// Binary32 analogue of [`ziv_round_f64`]. Midpoints of adjacent
/// binary32 values are exact in binary64.
///
/// Zero, subnormal, and overflow candidates still return `None`.
/// The f32 `exp` / `ln` fast paths use [`ziv_round_f32_abs`], which
/// covers those bins with an absolute slack.
pub(crate) fn ziv_round_f32(hi: f64, lo: f64, err_bound: f64) -> Option<f32> {
    if !hi.is_finite() || !lo.is_finite() {
        return None;
    }
    let pair = DD { hi, lo };
    let rounded = pair.to_f32();
    if !rounded.is_finite() || rounded == 0.0 || rounded.abs() < f32::MIN_POSITIVE {
        return None;
    }
    let abs_err = abs_error_bound(hi, lo, err_bound);
    if !abs_err.is_finite() {
        return None;
    }
    let (mid_lo, mid_hi) = f32_midpoints(rounded)?;
    if pair_minus_gt_f64(hi, lo, abs_err, mid_lo) && pair_plus_lt_f64(hi, lo, abs_err, mid_hi) {
        Some(rounded)
    } else {
        None
    }
}

/// Absolute-slack binary32 Ziv test that uses the same midpoint
/// method as [`DD::to_f32`].
///
/// `y` approximates a real `t` with `|t − y| ≤ abs_err`. The
/// candidate is `DD::from_f64(y).to_f32()`. The interval
/// `[y − pad, y + pad]` must lie strictly inside that candidate's
/// rounding bin, including:
/// - subnormal binary32 results (constant ulp `2^{-149}`);
/// - underflow to signed zero (bin bounded by `±2^{-150}`);
/// - overflow to `±∞` (bin bounded by the `DD::to_f32` overflow
///   midpoint `±(f32::MAX + 2^{103})`).
///
/// `pad` inflates `abs_err` by a few binary64 ulps so a rounded
/// compare cannot accept a value the exact test would reject.
/// A rejection is always safe: the caller falls back to the DD
/// kernel. Returns `None` when the candidate is NaN.
pub(crate) fn ziv_round_f32_abs(y: f64, abs_err: f64) -> Option<f32> {
    if !y.is_finite() || !abs_err.is_finite() || abs_err < 0.0 {
        return None;
    }
    let rounded = DD::from_f64(y).to_f32();
    if rounded.is_nan() {
        return None;
    }
    let pad = abs_err + 8.0 * U_F64 * (y.abs() + abs_err) + 32.0 * U2_F64 * y.abs();
    if !pad.is_finite() {
        return None;
    }
    let lo = y - pad;
    let hi = y + pad;
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    let (mid_lo, mid_hi) = f32_bin_edges(rounded)?;
    if lo > mid_lo && hi < mid_hi {
        Some(rounded)
    } else {
        None
    }
}

/// Open bin edges `(mid_lo, mid_hi)` for a `DD::to_f32` candidate.
/// `±∞` uses an infinite outer edge. Midpoints match `dd.rs`.
fn f32_bin_edges(rounded: f32) -> Option<(f64, f64)> {
    if rounded.is_nan() {
        return None;
    }
    if rounded == f32::INFINITY {
        let mid = f64::from(f32::MAX) + crate::dd::mul_pow2(1.0, 103);
        return Some((mid, f64::INFINITY));
    }
    if rounded == f32::NEG_INFINITY {
        let mid = -(f64::from(f32::MAX) + crate::dd::mul_pow2(1.0, 103));
        return Some((f64::NEG_INFINITY, mid));
    }
    if !rounded.is_finite() {
        return None;
    }
    let up = next_up_f32(rounded)?;
    let down = next_down_f32(rounded)?;
    let mid_hi = f32_midpoint_edge(rounded, up)?;
    let mid_lo = f32_midpoint_edge(down, rounded)?;
    Some((mid_lo, mid_hi))
}

fn f32_midpoint_edge(a: f32, b: f32) -> Option<f64> {
    if a.is_finite() && b.is_finite() {
        return Some((f64::from(a) + f64::from(b)) / 2.0);
    }
    if a == f32::MAX && b == f32::INFINITY {
        return Some(f64::from(f32::MAX) + crate::dd::mul_pow2(1.0, 103));
    }
    if a == f32::NEG_INFINITY && b == -f32::MAX {
        return Some(-(f64::from(f32::MAX) + crate::dd::mul_pow2(1.0, 103)));
    }
    None
}

/// Adjacent binary64 midpoints around a finite normal `x`. Each
/// midpoint is a dyadic with at most 54 significand bits and is
/// represented exactly as a double-word.
fn f64_midpoints(x: f64) -> Option<(DD, DD)> {
    let up = next_up_f64(x)?;
    let down = next_down_f64(x)?;
    let mid_hi = midpoint_as_dd(x, up)?;
    let mid_lo = midpoint_as_dd(down, x)?;
    Some((mid_lo, mid_hi))
}

fn f32_midpoints(x: f32) -> Option<(f64, f64)> {
    let up = next_up_f32(x)?;
    let down = next_down_f32(x)?;
    Some((
        (f64::from(down) + f64::from(x)) / 2.0,
        (f64::from(x) + f64::from(up)) / 2.0,
    ))
}

fn midpoint_as_dd(a: f64, b: f64) -> Option<DD> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    // Adjacent binary64 values: a+b is exact as a two-sum pair, and
    // scaling by 1/2 is exact, so the midpoint is an exact DW.
    let (s, e) = crate::dd::two_sum(a, b);
    let hi = s * 0.5;
    let lo = e * 0.5;
    if hi.is_finite() {
        Some(DD { hi, lo })
    } else {
        None
    }
}

/// `(hi + lo) − delta > bound`, with `delta ≥ 0`.
fn pair_minus_gt(hi: f64, lo: f64, delta: f64, bound: DD) -> bool {
    let left = DD::new(hi, lo).add_f64(-delta);
    left.cmp_dd(bound) == std::cmp::Ordering::Greater
}

/// `(hi + lo) + delta < bound`.
fn pair_plus_lt(hi: f64, lo: f64, delta: f64, bound: DD) -> bool {
    let left = DD::new(hi, lo).add_f64(delta);
    left.cmp_dd(bound) == std::cmp::Ordering::Less
}

/// `(hi + lo) − delta > bound` when `bound` is an `f64` (binary32
/// midpoints are exact binary64 values).
fn pair_minus_gt_f64(hi: f64, lo: f64, delta: f64, bound: f64) -> bool {
    pair_minus_gt(hi, lo, delta, DD::from_f64(bound))
}

fn pair_plus_lt_f64(hi: f64, lo: f64, delta: f64, bound: f64) -> bool {
    pair_plus_lt(hi, lo, delta, DD::from_f64(bound))
}

fn next_up_f64(x: f64) -> Option<f64> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some(f64::from_bits(1));
    }
    let bits = x.to_bits();
    Some(if x > 0.0 {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    })
}

fn next_down_f64(x: f64) -> Option<f64> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some(-f64::from_bits(1));
    }
    let bits = x.to_bits();
    Some(if x > 0.0 {
        f64::from_bits(bits - 1)
    } else {
        f64::from_bits(bits + 1)
    })
}

fn next_up_f32(x: f32) -> Option<f32> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some(f32::from_bits(1));
    }
    let bits = x.to_bits();
    Some(if x > 0.0 {
        f32::from_bits(bits + 1)
    } else {
        f32::from_bits(bits - 1)
    })
}

fn next_down_f32(x: f32) -> Option<f32> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some(-f32::from_bits(1));
    }
    let bits = x.to_bits();
    Some(if x > 0.0 {
        f32::from_bits(bits - 1)
    } else {
        f32::from_bits(bits + 1)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dd::{quick_two_sum, two_prod_dekker, two_prod_fma, two_sum};

    const PREC: u32 = 240;

    /// Minimal unsigned big integer for the test oracle (std-only).
    #[derive(Clone, Debug)]
    struct Big {
        limbs: Vec<u64>,
    }

    impl Big {
        fn zero() -> Self {
            Self { limbs: vec![0] }
        }
        fn from_u64(x: u64) -> Self {
            Self { limbs: vec![x] }
        }
        fn trim(&mut self) {
            while self.limbs.len() > 1 && *self.limbs.last().unwrap() == 0 {
                self.limbs.pop();
            }
        }
        fn is_zero(&self) -> bool {
            self.limbs.iter().all(|&l| l == 0)
        }
        fn shl_bits(&self, bits: u32) -> Self {
            if self.is_zero() {
                return Self::zero();
            }
            let limb_shift = (bits / 64) as usize;
            let bit_shift = bits % 64;
            let mut out = vec![0u64; self.limbs.len() + limb_shift + 1];
            for (i, &limb) in self.limbs.iter().enumerate() {
                out[i + limb_shift] |= limb << bit_shift;
                if bit_shift != 0 {
                    out[i + limb_shift + 1] |= limb >> (64 - bit_shift);
                }
            }
            let mut v = Self { limbs: out };
            v.trim();
            v
        }
        fn add(&self, other: &Self) -> Self {
            let n = self.limbs.len().max(other.limbs.len());
            let mut out = vec![0u64; n + 1];
            let mut carry = 0u128;
            for (i, slot) in out.iter_mut().enumerate().take(n) {
                let a = *self.limbs.get(i).unwrap_or(&0) as u128;
                let b = *other.limbs.get(i).unwrap_or(&0) as u128;
                let s = a + b + carry;
                *slot = s as u64;
                carry = s >> 64;
            }
            out[n] = carry as u64;
            let mut v = Self { limbs: out };
            v.trim();
            v
        }
        fn cmp_abs(&self, other: &Self) -> std::cmp::Ordering {
            let na = self.limbs.len();
            let nb = other.limbs.len();
            if na != nb {
                return na.cmp(&nb);
            }
            for i in (0..na).rev() {
                match self.limbs[i].cmp(&other.limbs[i]) {
                    std::cmp::Ordering::Equal => {}
                    o => return o,
                }
            }
            std::cmp::Ordering::Equal
        }
        fn sub(&self, other: &Self) -> Self {
            // self >= other
            let mut out = vec![0u64; self.limbs.len()];
            let mut borrow = 0i128;
            for (i, slot) in out.iter_mut().enumerate() {
                let a = self.limbs[i] as i128;
                let b = *other.limbs.get(i).unwrap_or(&0) as i128;
                let mut s = a - b - borrow;
                if s < 0 {
                    s += 1i128 << 64;
                    borrow = 1;
                } else {
                    borrow = 0;
                }
                *slot = s as u64;
            }
            let mut v = Self { limbs: out };
            v.trim();
            v
        }
        fn mul(&self, other: &Self) -> Self {
            let mut out = vec![0u64; self.limbs.len() + other.limbs.len()];
            for (i, &a) in self.limbs.iter().enumerate() {
                let mut carry = 0u128;
                for (j, &b) in other.limbs.iter().enumerate() {
                    let idx = i + j;
                    let cur = out[idx] as u128 + (a as u128) * (b as u128) + carry;
                    out[idx] = cur as u64;
                    carry = cur >> 64;
                }
                let mut k = i + other.limbs.len();
                while carry != 0 {
                    let cur = out[k] as u128 + carry;
                    out[k] = cur as u64;
                    carry = cur >> 64;
                    k += 1;
                    if k == out.len() && carry != 0 {
                        out.push(0);
                    }
                }
            }
            let mut v = Self { limbs: out };
            v.trim();
            v
        }
        fn bit_len(&self) -> u32 {
            if self.is_zero() {
                return 0;
            }
            let last = *self.limbs.last().unwrap();
            (self.limbs.len() as u32 - 1) * 64 + (64 - last.leading_zeros())
        }
    }

    #[derive(Clone, Debug)]
    struct Real {
        sign: i8,
        mant: Big,
        exp: i32, // value = sign * mant * 2^exp
    }

    impl Real {
        fn zero() -> Self {
            Self {
                sign: 1,
                mant: Big::zero(),
                exp: 0,
            }
        }
        fn from_f64(x: f64) -> Self {
            if x == 0.0 {
                return Self::zero();
            }
            let bits = x.to_bits();
            let sign = if bits >> 63 == 1 { -1 } else { 1 };
            let exp_bits = ((bits >> 52) & 0x7ff) as i32;
            let frac = bits & ((1u64 << 52) - 1);
            if exp_bits == 0 {
                Self {
                    sign,
                    mant: Big::from_u64(frac),
                    exp: -1074,
                }
            } else {
                Self {
                    sign,
                    mant: Big::from_u64(frac | (1u64 << 52)),
                    exp: exp_bits - 1075,
                }
            }
        }
        fn neg(mut self) -> Self {
            if !self.mant.is_zero() {
                self.sign = -self.sign;
            }
            self
        }
        fn align_add(a: &Self, b: &Self) -> Self {
            if a.mant.is_zero() {
                return b.clone();
            }
            if b.mant.is_zero() {
                return a.clone();
            }
            let exp = a.exp.min(b.exp);
            let am = a.mant.shl_bits((a.exp - exp) as u32);
            let bm = b.mant.shl_bits((b.exp - exp) as u32);
            if a.sign == b.sign {
                Self {
                    sign: a.sign,
                    mant: am.add(&bm),
                    exp,
                }
            } else {
                match am.cmp_abs(&bm) {
                    std::cmp::Ordering::Equal => Self::zero(),
                    std::cmp::Ordering::Greater => Self {
                        sign: a.sign,
                        mant: am.sub(&bm),
                        exp,
                    },
                    std::cmp::Ordering::Less => Self {
                        sign: b.sign,
                        mant: bm.sub(&am),
                        exp,
                    },
                }
            }
        }
        fn add(&self, other: &Self) -> Self {
            Self::align_add(self, other)
        }
        fn sub(&self, other: &Self) -> Self {
            Self::align_add(self, &other.clone().neg())
        }
        fn mul(&self, other: &Self) -> Self {
            if self.mant.is_zero() || other.mant.is_zero() {
                return Self::zero();
            }
            Self {
                sign: self.sign * other.sign,
                mant: self.mant.mul(&other.mant),
                exp: self.exp + other.exp,
            }
        }
        fn abs_cmp(&self, other: &Self) -> std::cmp::Ordering {
            let exp = self.exp.min(other.exp);
            let am = self.mant.shl_bits((self.exp - exp) as u32);
            let bm = other.mant.shl_bits((other.exp - exp) as u32);
            am.cmp_abs(&bm)
        }
        /// Relative error `|approx − exact| / |exact|` as f64, using a
        /// long shift so the quotient has more than 53 bits of headroom
        /// before the final conversion.
        fn rel_err(approx: &Self, exact: &Self) -> f64 {
            if exact.mant.is_zero() {
                return if approx.mant.is_zero() {
                    0.0
                } else {
                    f64::INFINITY
                };
            }
            let diff = approx.sub(exact);
            if diff.mant.is_zero() {
                return 0.0;
            }
            // Compute floor(diff * 2^PREC / exact) then scale back.
            let num = diff.mant.shl_bits(PREC);
            let (quot, _) = div_big(&num, &exact.mant);
            let q = big_to_f64(&quot);
            let scale_exp = diff.exp - exact.exp - PREC as i32;
            q * pow2i_f64(scale_exp)
        }
    }

    fn div_big(num: &Big, den: &Big) -> (Big, Big) {
        // restoring division, bit by bit — inputs in these tests are small
        // enough (a few hundred bits).
        let mut quot = Big::zero();
        let mut rem = Big::zero();
        let nbits = num.bit_len();
        for i in (0..nbits).rev() {
            rem = rem.shl_bits(1);
            let limb = (i / 64) as usize;
            let bit = (num.limbs.get(limb).copied().unwrap_or(0) >> (i % 64)) & 1;
            if bit == 1 {
                rem.limbs[0] |= 1;
            }
            if rem.cmp_abs(den) != std::cmp::Ordering::Less {
                rem = rem.sub(den);
                let qlimb = (i / 64) as usize;
                if quot.limbs.len() <= qlimb {
                    quot.limbs.resize(qlimb + 1, 0);
                }
                quot.limbs[qlimb] |= 1u64 << (i % 64);
            }
        }
        quot.trim();
        rem.trim();
        (quot, rem)
    }

    fn big_to_f64(x: &Big) -> f64 {
        let bits = x.bit_len();
        if bits == 0 {
            return 0.0;
        }
        if bits <= 53 {
            let mut v = 0u128;
            for (i, &limb) in x.limbs.iter().enumerate() {
                v |= (limb as u128) << (64 * i as u32);
            }
            return v as f64;
        }
        let shift = bits - 53;
        let top = shr_bits(x, shift);
        let mut v = 0u128;
        for (i, &limb) in top.limbs.iter().enumerate() {
            v |= (limb as u128) << (64 * i as u32);
        }
        (v as f64) * pow2i_f64(shift as i32)
    }

    fn shr_bits(x: &Big, bits: u32) -> Big {
        let limb_shift = (bits / 64) as usize;
        let bit_shift = bits % 64;
        if limb_shift >= x.limbs.len() {
            return Big::zero();
        }
        let mut out = vec![0u64; x.limbs.len() - limb_shift];
        for i in 0..out.len() {
            out[i] = x.limbs[i + limb_shift] >> bit_shift;
            if bit_shift != 0 && i + limb_shift + 1 < x.limbs.len() {
                out[i] |= x.limbs[i + limb_shift + 1] << (64 - bit_shift);
            }
        }
        let mut v = Big { limbs: out };
        v.trim();
        v
    }

    fn pow2i_f64(k: i32) -> f64 {
        crate::dd::mul_pow2(1.0, k)
    }

    fn pair(hi: f64, lo: f64) -> Real {
        Real::from_f64(hi).add(&Real::from_f64(lo))
    }

    fn in_normal_domain(x: f64) -> bool {
        x.is_finite() && x != 0.0 && x.abs() >= pow2i_f64(-900) && x.abs() <= pow2i_f64(900)
    }

    fn check_bound(approx: Real, exact: Real, bound: f64, label: &str) {
        if exact.mant.is_zero() {
            return;
        }
        let err = Real::rel_err(&approx, &exact);
        assert!(
            err <= bound * (1.0 + 16.0 * U_F64) + pow2i_f64(-140),
            "{label}: relative error {err:e} exceeds bound {bound:e}"
        );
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
        fn unit(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
        }
        fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
            lo + (self.next_u64() % ((hi - lo + 1) as u64)) as i32
        }
    }

    fn rand_normal(rng: &mut Rng, emin: i32, emax: i32) -> f64 {
        let e = rng.range_i32(emin, emax);
        let mut m = 0.5 + 0.5 * rng.unit();
        if rng.next_u64() & 1 == 1 {
            m = -m;
        }
        crate::dd::mul_pow2(m, e)
    }

    fn rand_dd(rng: &mut Rng, emin: i32, emax: i32, overlap: bool) -> DD {
        let hi = rand_normal(rng, emin, emax);
        let ulp = hi.abs() * f64::EPSILON;
        let lo = if overlap {
            let mag = 0.5 * ulp * (0.85 + 0.3 * rng.unit());
            if rng.next_u64() & 1 == 1 {
                -mag
            } else {
                mag
            }
        } else {
            (rng.unit() - 0.5) * ulp
        };
        DD::new(hi, lo)
    }

    #[test]
    fn constants_match_ieee_units() {
        assert_eq!(U_F64.to_bits(), (f64::EPSILON / 2.0).to_bits());
        assert_eq!(U2_F64.to_bits(), (U_F64 * U_F64).to_bits());
        const { assert!(EPS_DW_ADD > 3.0 * U2_F64) };
        assert_eq!(EPS_DW_MUL_FMA.to_bits(), EPS_DW_MUL_DEKKER.to_bits());
    }

    #[test]
    fn two_sum_and_two_prod_are_exact_on_normal_domain() {
        let mut rng = Rng(0x51_u64);
        for _ in 0..2000 {
            let a = rand_normal(&mut rng, -200, 200);
            let b = rand_normal(&mut rng, -200, 200);
            let (s, e) = two_sum(a, b);
            let exact = Real::from_f64(a).add(&Real::from_f64(b));
            check_bound(pair(s, e), exact, 0.0, "two_sum");
            if a.abs() >= b.abs() {
                let (s, e) = quick_two_sum(a, b);
                check_bound(
                    pair(s, e),
                    Real::from_f64(a).add(&Real::from_f64(b)),
                    0.0,
                    "qts",
                );
            }
            let (p, err) = two_prod_dekker(a, b);
            if in_normal_domain(p) && (err == 0.0 || err.abs() >= f64::MIN_POSITIVE) {
                check_bound(
                    pair(p, err),
                    Real::from_f64(a).mul(&Real::from_f64(b)),
                    0.0,
                    "two_prod_dekker",
                );
            }
            let (p, err) = two_prod_fma(a, b);
            if in_normal_domain(p) && (err == 0.0 || err.abs() >= f64::MIN_POSITIVE) {
                check_bound(
                    pair(p, err),
                    Real::from_f64(a).mul(&Real::from_f64(b)),
                    0.0,
                    "two_prod_fma",
                );
            }
        }
    }

    #[test]
    fn jmp_accurate_add_example_matches_published_error() {
        // JMP 2017 eq. (2): relative error ≈ 2.25 u².
        let x = DD {
            hi: 9_007_199_254_740_991.0,
            lo: -9_007_199_254_740_991.0 / pow2i_f64(54),
        };
        let y = DD {
            hi: -9_007_199_254_740_987.0 / 2.0,
            lo: -9_007_199_254_740_991.0 / pow2i_f64(56),
        };
        let s = x.add(y);
        let exact = pair(x.hi, x.lo).add(&pair(y.hi, y.lo));
        let err = Real::rel_err(&pair(s.hi, s.lo), &exact);
        let u2 = U2_F64;
        assert!(
            (err / u2 - 2.25).abs() < 1e-12,
            "expected ~2.25 u², got {} u²",
            err / u2
        );
        check_bound(pair(s.hi, s.lo), exact, EPS_DW_ADD, "jmp add example");
    }

    #[test]
    fn jmp_mul_example_stays_inside_alg10_bound() {
        let x = DD {
            hi: 4_508_231_565_242_345.0,
            lo: -9_007_199_254_524_053.0 / pow2i_f64(54),
        };
        let y = DD {
            hi: 4_504_969_740_576_150.0,
            lo: -4_503_599_627_273_753.0 / pow2i_f64(53),
        };
        let p = x.mul(y);
        let exact = pair(x.hi, x.lo).mul(&pair(y.hi, y.lo));
        let err = Real::rel_err(&pair(p.hi, p.lo), &exact);
        assert!(
            err / U2_F64 > 4.9 && err / U2_F64 < 5.0,
            "published Alg. 10 example is ~4.99 u², got {}",
            err / U2_F64
        );
        check_bound(pair(p.hi, p.lo), exact, EPS_DW_MUL_FMA, "jmp mul example");
    }

    #[test]
    fn adversarial_primitives_respect_stated_bounds() {
        let mut rng = Rng(0xB01D_5EED);
        for i in 0..2500 {
            let overlap = i % 4 == 0;
            let mut x = rand_dd(&mut rng, -200, 200, overlap);
            let mut y = rand_dd(&mut rng, -200, 200, overlap);
            if i % 9 == 0 {
                y = DD::new(-x.hi, -x.lo);
            }
            if i % 11 == 0 {
                x = rand_dd(&mut rng, -900, -800, true);
                y = rand_dd(&mut rng, -50, 50, true);
            }
            if i % 13 == 0 {
                x = rand_dd(&mut rng, 800, 900, true);
                y = rand_dd(&mut rng, -50, 50, false);
            }

            let s = x.add(y);
            let exact = pair(x.hi, x.lo).add(&pair(y.hi, y.lo));
            if in_normal_domain(s.hi) && (exact.mant.is_zero() || in_normal_domain_real(&exact)) {
                check_bound(pair(s.hi, s.lo), exact.clone(), EPS_DW_ADD, "add");
            }
            let d = x.sub(y);
            let exact_d = pair(x.hi, x.lo).sub(&pair(y.hi, y.lo));
            if in_normal_domain(d.hi) && in_normal_domain_real(&exact_d) {
                check_bound(pair(d.hi, d.lo), exact_d, EPS_DW_ADD, "sub");
            }

            let yf = rand_normal(&mut rng, -200, 200);
            let s = x.add_f64(yf);
            let exact = pair(x.hi, x.lo).add(&Real::from_f64(yf));
            if in_normal_domain(s.hi) && in_normal_domain_real(&exact) {
                check_bound(pair(s.hi, s.lo), exact, EPS_DW_ADD_F64, "add_f64");
            }
            let s = x.sub_f64(yf);
            let exact = pair(x.hi, x.lo).sub(&Real::from_f64(yf));
            if in_normal_domain(s.hi) && in_normal_domain_real(&exact) {
                check_bound(pair(s.hi, s.lo), exact, EPS_DW_ADD_F64, "sub_f64");
            }

            let p = x.mul(y);
            let exact = pair(x.hi, x.lo).mul(&pair(y.hi, y.lo));
            if in_normal_domain(p.hi) && in_normal_domain(p.lo) && in_normal_domain_real(&exact) {
                check_bound(pair(p.hi, p.lo), exact, EPS_DW_MUL_FMA, "mul");
            }
            let p = x.mul_f64(yf);
            let exact = pair(x.hi, x.lo).mul(&Real::from_f64(yf));
            if in_normal_domain(p.hi) && in_normal_domain_real(&exact) {
                check_bound(pair(p.hi, p.lo), exact, EPS_DW_MUL_F64, "mul_f64");
            }

            if y.hi != 0.0 {
                let q = x.div(y);
                let exact_num = pair(x.hi, x.lo);
                let exact_den = pair(y.hi, y.lo);
                if in_normal_domain(q.hi) && !exact_den.mant.is_zero() {
                    // |q − x/y| / |x/y| = |q y − x| / |x|
                    let prod = pair(q.hi, q.lo).mul(&exact_den);
                    if !exact_num.mant.is_zero() {
                        check_bound(prod, exact_num, EPS_DW_DIV, "div");
                    }
                }
                let qc = x.div_compensated(y);
                if in_normal_domain(qc.hi) {
                    let prod = pair(qc.hi, qc.lo).mul(&pair(y.hi, y.lo));
                    if !pair(x.hi, x.lo).mant.is_zero() {
                        check_bound(
                            prod,
                            pair(x.hi, x.lo),
                            EPS_DW_DIV_COMPENSATED,
                            "div_compensated",
                        );
                    }
                }
            }
            if yf != 0.0 {
                let q = x.div_f64(yf);
                if in_normal_domain(q.hi) {
                    let prod = pair(q.hi, q.lo).mul(&Real::from_f64(yf));
                    if !pair(x.hi, x.lo).mant.is_zero() {
                        check_bound(prod, pair(x.hi, x.lo), EPS_DW_DIV_F64, "div_f64");
                    }
                }
            }

            if x.hi > 0.0 && in_normal_domain(x.hi) {
                let r = x.sqrt();
                if in_normal_domain(r.hi) {
                    let sq = pair(r.hi, r.lo).mul(&pair(r.hi, r.lo));
                    // |r² − x| / |x| ≈ 2 |r − sqrt(x)| / sqrt(x)
                    let err2 = Real::rel_err(&sq, &pair(x.hi, x.lo));
                    assert!(
                        err2 <= 2.0 * EPS_DW_SQRT * (1.0 + 16.0 * U_F64) + pow2i_f64(-140),
                        "sqrt residual {err2:e} exceeds 2 ε"
                    );
                }
            }

            if in_normal_domain(x.hi) {
                let t = x.to_f64();
                check_bound(Real::from_f64(t), pair(x.hi, x.lo), EPS_TO_F64, "to_f64");
            }
        }
    }

    fn in_normal_domain_real(x: &Real) -> bool {
        if x.mant.is_zero() {
            return true;
        }
        // |x| ≈ mant * 2^exp. Compare against 2^{-900} and 2^{900}.
        let bits = x.mant.bit_len() as i32;
        let top = x.exp + bits; // floor(log2(|x|)) + 1
        (-900..=901).contains(&top)
    }

    #[test]
    fn polyval_production_series_respect_working_bound() {
        let coeffs = crate::exp::factorial_reciprocals();
        let slice = coeffs.get(..=11).unwrap();
        let bound = eps_polyval_compensated(11);
        for &x in &[
            0.0, 0.00034, -0.00034, 0.0027, -0.0027, 0.35, -0.35, 0.1, -0.2,
        ] {
            let a = DD::polyval_compensated(slice, x);
            let b = DD::polyval_compensated_qts(slice, x);
            let exact = horner_real(slice, x);
            check_bound(pair(a.hi, a.lo), exact.clone(), bound, "polyval");
            check_bound(pair(b.hi, b.lo), exact, bound, "polyval_qts");
        }
    }

    fn horner_real(coeffs: &[DD], x: f64) -> Real {
        let mut acc = Real::zero();
        let xr = Real::from_f64(x);
        for c in coeffs.iter().rev() {
            acc = acc.mul(&xr).add(&pair(c.hi, c.lo));
        }
        acc
    }

    #[test]
    fn ziv_f64_accepts_safe_and_rejects_midpoint() {
        // Far from a midpoint: lo = 0, tiny bound.
        let r = ziv_round_f64(1.0, 0.0, EPS_DW_ADD);
        assert_eq!(r.map(f64::to_bits), Some(1.0f64.to_bits()));

        // Exact midpoint between 1 and next_up(1): must fall back.
        let next = f64::from_bits(1.0f64.to_bits() + 1);
        let mid_lo = 0.5 * f64::EPSILON; // 2^{-53}, exact midpoint offset from 1.0
        assert!(ziv_round_f64(1.0, mid_lo, 0.0).is_none());
        // A pair sitting on the midpoint with any positive slack also falls back.
        assert!(ziv_round_f64(1.0, mid_lo, EPS_DW_ADD).is_none());
        // Just inside the bin, with a bound smaller than the remaining gap.
        let inside = mid_lo * 0.25;
        let gap = mid_lo - inside;
        assert!(ziv_round_f64(1.0, inside, 0.0).is_some());
        let _ = (next, gap);

        // Near the power-of-two boundary, ulp changes; midpoint below 1.0
        // is at 1 − 2^{-54}.
        let below_mid = -pow2i_f64(-54);
        assert!(ziv_round_f64(1.0, below_mid, 0.0).is_none());
        assert!(ziv_round_f64(1.0, -pow2i_f64(-56), EPS_DW_ADD_F64).is_some());
    }

    #[test]
    fn ziv_f32_accepts_safe_and_rejects_midpoint() {
        let r = ziv_round_f32(1.0, 0.0, EPS_DW_ADD);
        assert_eq!(r.map(f32::to_bits), Some(1.0f32.to_bits()));

        let next = f32::from_bits(1.0f32.to_bits() + 1);
        let mid = (1.0 + f64::from(next)) / 2.0;
        // Pair equal to the f32 midpoint: must fall back.
        assert!(ziv_round_f32(mid, 0.0, 0.0).is_none());
        assert!(ziv_round_f32(mid, 0.0, EPS_DW_ADD).is_none());
        // Comfortably inside the bin of 1.0.
        assert!(ziv_round_f32(1.0, pow2i_f64(-40), EPS_DW_ADD).is_some());
    }

    #[test]
    fn ziv_f32_abs_covers_subnormal_zero_and_overflow() {
        // Subnormal f32: 2^{-140} is well inside its bin.
        let y = pow2i_f64(-140);
        let r = ziv_round_f32_abs(y, pow2i_f64(-160));
        assert_eq!(r.map(f32::to_bits), Some((y as f32).to_bits()));

        // Midpoint between 0 and the smallest subnormal must fall back.
        let mid0 = pow2i_f64(-150);
        assert!(ziv_round_f32_abs(mid0, 0.0).is_none());

        // Far below the underflow midpoint, the interval stays in +0.
        assert_eq!(
            ziv_round_f32_abs(pow2i_f64(-160), pow2i_f64(-170)).map(f32::to_bits),
            Some(0.0f32.to_bits())
        );

        // Overflow: comfortably above the DD::to_f32 overflow midpoint.
        let over = f64::from(f32::MAX) + pow2i_f64(104);
        assert_eq!(
            ziv_round_f32_abs(over, pow2i_f64(90)).map(f32::to_bits),
            Some(f32::INFINITY.to_bits())
        );
        // On the overflow midpoint itself: fall back.
        let mid_over = f64::from(f32::MAX) + pow2i_f64(103);
        assert!(ziv_round_f32_abs(mid_over, 0.0).is_none());
    }

    #[test]
    fn compose_helpers_are_monotone() {
        let a = EPS_DW_ADD;
        let b = EPS_DW_MUL_F64;
        let c = compose_rel_mul(a, b);
        assert!(c > a && c > b);
        assert_eq!(compose_rel_add(a, b).to_bits(), a.to_bits());
        assert!(eps_polyval_compensated(11) > eps_polyval_compensated(4));
    }
}
