//! Ziv-style quick paths for scalar `exp_f64` and `ln_f64`.
//!
//! Each function evaluates a short table-plus-polynomial approximation
//! and accepts the rounded `f64` only when a slack-aware test proves
//! that the existing double-double kernel would round to the same
//! bits. On rejection the caller runs the unchanged DD kernel.
//!
//! The Python mirror is intentionally not updated: the Cody–Waite
//! `sin`/`cos` fast path set the same precedent (bit-identical
//! outputs, fallback is the original algorithm).
//!
//! Fallback counters are compiled only for `cfg(test)` and the
//! `quick_stats` feature used by `bem-bench`. The release hot path
//! has no atomics.

use crate::bounds::{
    ziv_round_f64_ulp, ziv_round_f64_ulp_abs, EPS_DW_ADD, EPS_DW_ADD_F64, EPS_DW_DIV_F64,
    EPS_DW_MUL_F64, EPS_DW_MUL_FMA, U2_F64, U_F64,
};
use crate::dd::{inv_ln2_dd, ln2_dd, quick_two_sum, two_prod_select, two_sum, DD};
use crate::exp::{exp_dd_impl, factorial_reciprocals};
use std::sync::OnceLock;

/// `exp` table: 512 DD entries = 8 KiB, L1-resident. The production
/// kernel uses 16384 entries (256 KiB). `|r| ≤ ln2/1024 ≈ 6.8×10^{-4}`,
/// so `r²/2 < 2^{-21}` and the tail can be evaluated in f64.
pub(crate) const EXP_TABLE_LEN: usize = 512;
pub(crate) const EXP_LOG2_TABLE: i32 = 9;
/// `ln` table: 256 mid-bucket centres on `[1, 2)`.
pub(crate) const LN_TABLE_LEN: usize = 256;
pub(crate) const LN_LOG2_TABLE: i32 = 8;

/// Documented relative error of the current `exp_f64` DD kernel.
///
/// `exp.rs` states that degree-4 truncation on the `ln2/16384` grid
/// leaves a remainder `< ~3.5e-26 ≈ 2^{-84.7}` relative, and that
/// this term dominates the DD rounding of a few `u²`. The public
/// comment quotes `~2^{-85}`. The Ziv test uses the strictly larger
/// enclosure `2^{-80}` so the documented figure, table-construction
/// error (`~2^{-101}` per `turns_16384`), and reduction error are
/// covered. A bound that is too large only raises the fallback rate.
pub(crate) const EPS_DD_EXP: f64 = 1.0 / ((1u64 << 40) as f64) / ((1u64 << 40) as f64); // 2^{-80}

/// Conservative relative error of the current `ln_dd` kernel on the
/// normal finite domain, away from the tiny-result regime `|ln x| < 2^{-20}`.
///
/// After the 32nd-root table, `|z| ≤ ~0.011` and the atanh Horner
/// keeps 7–20 terms with a documented tail `< 6e-33` in `P`. The
/// subsequent DD multiply/add and `e·ln2` contribute a few `u²`.
/// `2^{-70}` is a wide enclosure of that budget (the `ln` comment
/// does not quote a tighter public figure). Tiny results use an
/// absolute test and otherwise fall back, because a relative bound
/// is the wrong model under cancellation in `e·ln2 + ln(m)`.
pub(crate) const EPS_DD_LN: f64 = 1.0 / ((1u64 << 35) as f64) / ((1u64 << 35) as f64); // 2^{-70}

/// Quick-path relative error for `exp`. Derivation (all lemmas from
/// [`crate::bounds`]):
///
/// 1. **Reduction.** `k = round(x · 512 / ln2)` with `inv_ln2.hi`.
///    A wrong `k` enlarges `|r|` and the `|r|` gate or the rounding
///    test rejects. `r = x − k · (ln2 / 512)` uses `DD::mul_f64`
///    (`3 u²`, [`EPS_DW_MUL_F64`]) and `DD::sub` (`3 u² + 13 u³`,
///    [`EPS_DW_ADD`]). After cancellation `|r| ≤ ln2/1024 ≈ 6.77e-4`,
///    the absolute reduction error is `≲ 2^{-90}` on `|x| < 709`.
/// 2. **Polynomial.** `1 + r.hi` is Fast2Sum (exact). The leftover,
///    `r.lo`, and the f64 tail are recovered with Knuth two-sum.
///    The tail `r²/2 + … + r^6/6!` is evaluated in f64. `|r²/2| ≲
///    2.3×10^{-7}` and a few ulps of that magnitude are `< 2^{-72}`
///    absolute. Taylor remainder `|r|^7/7! < 1.3×10^{-26}`.
///    Coefficients `1/n!` come from [`factorial_reciprocals`]. The
///    working Horner figure [`eps_polyval_compensated`] is *not*
///    claimed for this f64 tail; the tail error is the ulp argument
///    above.
/// 3. **Table.** Entries are `exp_dd` of `j · ln2/512`, so each
///    table value inherits `EPS_DD_EXP = 2^{-80}` relative, plus
///    `7 u²` ([`EPS_DW_MUL_FMA`]) from the final DWTimesDW1 product
///    (same sequence as `DD::mul`, without the overflow short-circuit
///    that this domain cannot hit).
/// 4. **Scale.** `scale_pow2` is exact on normal results.
///
/// Composition: table `2^{-80}` ⊕ tail `< 2^{-72}` ⊕ reduction
/// `< 2^{-80}` ⊕ DW ops `O(u²)` is `< 2^{-71}`. The constant below
/// is `2^{-68}`, a further safety factor of 8.
pub(crate) const EPS_QUICK_EXP: f64 = 1.0 / ((1u64 << 34) as f64) / ((1u64 << 34) as f64); // 2^{-68}

/// Absolute quick-path error for `ln`. Derivation:
///
/// 1. **Reduction.** Exponent extract is exact. Table index from the
///    leading mantissa bits. `z = m / c_i − 1` uses `mul_f64`
///    ([`EPS_DW_MUL_F64`]) and `sub_f64` ([`EPS_DW_ADD_F64`]).
/// 2. **Series.** With 256 mid-bucket centres, `|z| ≤ 1/512 ≈ 0.00195`.
///    The omitted `|z|^9/9` term is `< 4×10^{-26}`. `z − z²/2` is
///    double-word (`two_prod` + `mul_f64` + `sub`); the tail from
///    `z³/3` has magnitude `< 3×10^{-9}` and is evaluated in f64,
///    contributing a few ulps of that magnitude (`≲ 2^{-78}`).
/// 3. **Reconstruction.** Add table `ln(c_i)` (`EPS_DD_LN`) and
///    `e · ln2` (`mul_f64`). `2^{-64}` absolute covers that budget
///    on the normal domain.
///
/// A relative bound is the wrong model here: cancellation in
/// `e·ln2 + ln(m)` makes a relative slack cross midpoints even when
/// the bits already match. Tiny results `|ln x| < 2^{-20}` fall back.
pub(crate) const ABS_QUICK_LN: f64 = 1.0 / ((1u64 << 32) as f64) / ((1u64 << 32) as f64); // 2^{-64}

/// Kept as the relative figure named in the issue (`ε_quick`).
pub(crate) const EPS_QUICK_LN: f64 = ABS_QUICK_LN;

/// Slack used by the `exp` rounding test: `ε_quick + ε_DD`.
pub(crate) const EPS_ZIV_EXP: f64 = EPS_QUICK_EXP + EPS_DD_EXP;

/// Slack used by the `ln` rounding test: `ε_quick + ε_DD`.
pub(crate) const EPS_ZIV_LN: f64 = EPS_QUICK_LN + EPS_DD_LN;

/// `|ln x|` below this uses the DD path: relative Ziv tests are a
/// poor fit when the true result is close to zero.
pub(crate) const LN_TINY: f64 = 1.0 / 1_048_576.0; // 2^{-20}

/// Open interval on which the `exp` quick path may run.
///
/// Both this path and `exp_dd` form an unscaled double-word pair in
/// the normal range and then multiply each limb by `2^k`. That scale
/// is exact only when every nonzero scaled limb is still normal.
/// The low word is not bounded below by `ulp(hi)/2`. An unscaled
/// `|lo|` near `2^{-75}` occurs, so the older window `x > -708`,
/// which only kept `hi` normal, let `lo` become subnormal. The
/// lemmas in [`crate::bounds`] exclude underflow, and the relative
/// slack `|y| · 2^{-68}` is then smaller than the absolute scale
/// error (`≈ 2^{-1075}` against a slack near `2^{-1090}` just above
/// `-708`). `EPS_DD_EXP` has the same hole.
///
/// The window therefore uses a conservative floor
/// `|lo_unscaled| ≥ 2^{-90}`, stricter than the observed minimum,
/// and asks the scaled low word to stay at least `2^8` above
/// `2^{-1022}`. That requires `k ≥ -924`, or `x ≳ -640.5`. The
/// cutoff `x > -630` leaves about another `2^{15}` of magnitude.
/// At `x = -630`, `k = -909`, so a `2^{-90}` low word scales to
/// `2^{-999}`, well above the smallest normal.
///
/// The upper end `x < 709` keeps the result below `2^{1023}`:
/// `exp(709) ≈ 8.22×10^{307}` and `f64::MAX ≈ 1.80×10^{308}`, so
/// `hi + |lo|` stays finite. Binary64 overflow of `exp` begins near
/// `709.78`.
///
/// After scaling, a pair with a non-finite or nonzero-subnormal
/// limb is rejected. An accepted pair was scaled exactly, and
/// `EPS_DD_EXP` applies to the DD result on the same window.
/// Inputs outside the window run the unchanged DD kernel.
pub(crate) const EXP_QUICK_X_MIN: f64 = -630.0;
/// See [`EXP_QUICK_X_MIN`].
pub(crate) const EXP_QUICK_X_MAX: f64 = 709.0;

/// Ties-to-even rounding for `|y| < 2^51`.
///
/// The Cody–Waite helper `(y + 2^52) - 2^52` is only valid for
/// `y ≥ 0`: for negative `y` the sum sits in `[2^51, 2^52)` where
/// the ulp is `1/2`, so the magic add rounds to a half-integer and
/// the `as i64` cast truncates toward zero. The existing `exp_dd`
/// path absorbs a one-step `k` error with its adaptive series; the
/// quick path needs the correctly rounded integer. This helper does
/// not change any existing kernel.
#[inline(always)]
pub(crate) fn round_nearest_i64_signed(y: f64) -> i64 {
    const MAGIC: f64 = 4_503_599_627_370_496.0; // 2^52
    if y >= 0.0 {
        ((y + MAGIC) - MAGIC) as i64
    } else {
        ((y - MAGIC) + MAGIC) as i64
    }
}

#[cfg(any(test, feature = "quick_stats"))]
mod stats {
    use std::cell::Cell;

    thread_local! {
        static EXP_ATTEMPT: Cell<u64> = const { Cell::new(0) };
        static EXP_FALLBACK: Cell<u64> = const { Cell::new(0) };
        static LN_ATTEMPT: Cell<u64> = const { Cell::new(0) };
        static LN_FALLBACK: Cell<u64> = const { Cell::new(0) };
    }

    pub(crate) fn reset() {
        EXP_ATTEMPT.with(|c| c.set(0));
        EXP_FALLBACK.with(|c| c.set(0));
        LN_ATTEMPT.with(|c| c.set(0));
        LN_FALLBACK.with(|c| c.set(0));
    }

    pub(crate) fn exp_attempt() {
        EXP_ATTEMPT.with(|c| c.set(c.get() + 1));
    }
    pub(crate) fn exp_fallback() {
        EXP_FALLBACK.with(|c| c.set(c.get() + 1));
    }
    pub(crate) fn ln_attempt() {
        LN_ATTEMPT.with(|c| c.set(c.get() + 1));
    }
    pub(crate) fn ln_fallback() {
        LN_FALLBACK.with(|c| c.set(c.get() + 1));
    }

    pub(crate) fn snapshot() -> (u64, u64, u64, u64) {
        (
            EXP_ATTEMPT.with(Cell::get),
            EXP_FALLBACK.with(Cell::get),
            LN_ATTEMPT.with(Cell::get),
            LN_FALLBACK.with(Cell::get),
        )
    }
}

#[cfg(any(test, feature = "quick_stats"))]
pub(crate) use stats::{reset as reset_quick_stats, snapshot as quick_stats_snapshot};

#[inline(always)]
fn note_exp_attempt() {
    #[cfg(any(test, feature = "quick_stats"))]
    stats::exp_attempt();
}
#[inline(always)]
fn note_exp_fallback() {
    #[cfg(any(test, feature = "quick_stats"))]
    stats::exp_fallback();
}
#[inline(always)]
fn note_ln_attempt() {
    #[cfg(any(test, feature = "quick_stats"))]
    stats::ln_attempt();
}
#[inline(always)]
fn note_ln_fallback() {
    #[cfg(any(test, feature = "quick_stats"))]
    stats::ln_fallback();
}

pub(crate) struct ExpQuickTable {
    pub(crate) t: [DD; EXP_TABLE_LEN],
    #[cfg(test)]
    pub(crate) t_hi: [f64; EXP_TABLE_LEN],
    #[cfg(test)]
    pub(crate) t_lo: [f64; EXP_TABLE_LEN],
    pub(crate) c3: f64,
    pub(crate) c4: f64,
    pub(crate) c5: f64,
    pub(crate) c6: f64,
    pub(crate) inv_ln2_n: f64,
    pub(crate) ln2_n: DD,
}

/// `exp(j · ln2 / 512)` for `j = 0..511`, built from the existing
/// DD exponential so the table has no hand-typed decimals.
pub(crate) fn exp_quick_table() -> &'static ExpQuickTable {
    static TABLE: OnceLock<ExpQuickTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [DD::ONE; EXP_TABLE_LEN];
        let step = ln2_dd().mul_f64(1.0 / (EXP_TABLE_LEN as f64));
        for (j, slot) in t.iter_mut().enumerate() {
            if j == 0 {
                *slot = DD::ONE;
            } else {
                *slot = exp_dd_impl::<{ cfg!(target_feature = "fma") }>(step.mul_f64(j as f64));
            }
        }
        let coeffs = factorial_reciprocals();
        #[cfg(test)]
        let mut t_hi = [0.0f64; EXP_TABLE_LEN];
        #[cfg(test)]
        let mut t_lo = [0.0f64; EXP_TABLE_LEN];
        #[cfg(test)]
        for (j, slot) in t.iter().enumerate() {
            if let Some(dst) = t_hi.get_mut(j) {
                *dst = slot.hi;
            }
            if let Some(dst) = t_lo.get_mut(j) {
                *dst = slot.lo;
            }
        }
        ExpQuickTable {
            t,
            #[cfg(test)]
            t_hi,
            #[cfg(test)]
            t_lo,
            c3: coeffs.get(3).copied().unwrap_or(DD::ZERO).hi,
            c4: coeffs.get(4).copied().unwrap_or(DD::ZERO).hi,
            c5: coeffs.get(5).copied().unwrap_or(DD::ZERO).hi,
            c6: coeffs.get(6).copied().unwrap_or(DD::ZERO).hi,
            inv_ln2_n: inv_ln2_dd().hi * (EXP_TABLE_LEN as f64),
            // ln2/512 = ln2 * 2^{-9}: power-of-two scale is exact on both limbs.
            ln2_n: DD {
                hi: crate::dd::mul_pow2(ln2_dd().hi, -EXP_LOG2_TABLE),
                lo: crate::dd::mul_pow2(ln2_dd().lo, -EXP_LOG2_TABLE),
            },
        }
    })
}

pub(crate) struct LnQuickTable {
    pub(crate) inv: [DD; LN_TABLE_LEN],
    pub(crate) ln: [DD; LN_TABLE_LEN],
    #[cfg(test)]
    pub(crate) inv_hi: [f64; LN_TABLE_LEN],
    #[cfg(test)]
    pub(crate) inv_lo: [f64; LN_TABLE_LEN],
    #[cfg(test)]
    pub(crate) ln_hi: [f64; LN_TABLE_LEN],
    #[cfg(test)]
    pub(crate) ln_lo: [f64; LN_TABLE_LEN],
}

pub(crate) fn ln_quick_table() -> &'static LnQuickTable {
    static TABLE: OnceLock<LnQuickTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut inv = [DD::ONE; LN_TABLE_LEN];
        let mut ln = [DD::ZERO; LN_TABLE_LEN];
        for i in 0..LN_TABLE_LEN {
            // 1 + (2i+1)/512 is a dyadic with denominator 512, exact in f64.
            let c = 1.0 + ((2 * i + 1) as f64) / 512.0;
            if let Some(slot) = inv.get_mut(i) {
                *slot = DD::ONE.div_f64(c);
            }
            if let Some(slot) = ln.get_mut(i) {
                *slot =
                    crate::log_pow::ln_dd_impl::<{ cfg!(target_feature = "fma") }>(DD::from_f64(c));
            }
        }
        #[cfg(test)]
        let mut inv_hi = [0.0f64; LN_TABLE_LEN];
        #[cfg(test)]
        let mut inv_lo = [0.0f64; LN_TABLE_LEN];
        #[cfg(test)]
        let mut ln_hi = [0.0f64; LN_TABLE_LEN];
        #[cfg(test)]
        let mut ln_lo = [0.0f64; LN_TABLE_LEN];
        #[cfg(test)]
        for i in 0..LN_TABLE_LEN {
            if let Some(slot) = inv.get(i) {
                if let Some(dst) = inv_hi.get_mut(i) {
                    *dst = slot.hi;
                }
                if let Some(dst) = inv_lo.get_mut(i) {
                    *dst = slot.lo;
                }
            }
            if let Some(slot) = ln.get(i) {
                if let Some(dst) = ln_hi.get_mut(i) {
                    *dst = slot.hi;
                }
                if let Some(dst) = ln_lo.get_mut(i) {
                    *dst = slot.lo;
                }
            }
        }
        LnQuickTable {
            inv,
            ln,
            #[cfg(test)]
            inv_hi,
            #[cfg(test)]
            inv_lo,
            #[cfg(test)]
            ln_hi,
            #[cfg(test)]
            ln_lo,
        }
    })
}

/// Mixed-precision exponential on `|r| ≤ ln2/1024`.
///
/// `|r.hi| < 1`, so Fast2Sum(`1`, `r.hi`) is exact
/// ([`crate::bounds::EPS_TWO_SUM`] = 0). The leftover `e`, `r.lo`,
/// and the f64 tail are summed in f64 and recovered with Knuth
/// two-sum against the leading word. `|tail| ≲ 2.3×10^{-7}`, so
/// that f64 sum has absolute error `< 2^{-74}`. Every later term
/// has magnitude `|r²/2| ≲ 2.3×10^{-7}`, so an f64 evaluation of
/// `r²/2 + … + r^6/6!` has absolute error a few ulps of that
/// magnitude (`≲ 2^{-72}`). The omitted `r^7/7!` term is
/// `< 1.3×10^{-26}`. Coefficients `1/n!` come from the cached
/// table, themselves from [`factorial_reciprocals`]. The
/// `2^{-68}` enclosure below covers this reconstruction.
#[inline(always)]
pub(crate) fn exp_poly_at(r: DD, table: &ExpQuickTable) -> DD {
    let rh = r.hi;
    let s2 = rh * rh;
    let tail = s2 * (0.5 + rh * (table.c3 + rh * (table.c4 + rh * (table.c5 + rh * table.c6))));
    let (s, e) = quick_two_sum(1.0, rh);
    let (s, e) = two_sum(s, r.lo + tail + e);
    DD { hi: s, lo: e }
}

/// DWTimesDW1 without the overflow short-circuit. The quick-path
/// domain (`EXP_QUICK_X_MIN < x < EXP_QUICK_X_MAX`, table entries
/// in `[1, 2)`) keeps the unscaled product finite and normal, so
/// the proven `7 u²` bound still applies.
#[inline(always)]
pub(crate) fn mul_dd_at<const FMA: bool>(a: DD, b: DD) -> DD {
    let (p, e) = two_prod_select::<FMA>(a.hi, b.hi);
    let e = e + (a.hi * b.lo + a.lo * b.hi);
    let (hi, lo) = quick_two_sum(p, e);
    DD { hi, lo }
}

/// Exact `2^k` scale for `|k| ≤ 1022` on a finite normal pair.
/// The caller must reject the result if either scaled limb is
/// nonzero and subnormal: that multiply is not exact.
#[inline(always)]
pub(crate) fn scale_pow2_small(y: DD, k: i32) -> DD {
    let s = f64::from_bits(((k + 1023) as u64) << 52);
    DD {
        hi: y.hi * s,
        lo: y.lo * s,
    }
}

/// Positive-normal Ziv test for `exp`. Same open-bin condition as
/// [`ziv_round_f64_ulp`], specialised to the quick-path domain
/// (`y > 0`, finite, normal) so the hot path skips the general
/// finite/zero/subnormal exits.
#[inline(always)]
pub(crate) fn ziv_exp(hi: f64, lo: f64) -> Option<f64> {
    let y = hi + lo;
    if y < f64::MIN_POSITIVE || !y.is_finite() {
        return None;
    }
    let inflated = EPS_ZIV_EXP * (1.0 + 8.0 * U_F64) + 8.0 * U2_F64;
    let mag = hi.abs() + lo.abs();
    let abs_err = mag * inflated * (1.0 + 2.0 * inflated) + 32.0 * U2_F64 * y;
    let e = lo - (y - hi);
    let bits = y.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let ulp = if exp > 52 {
        f64::from_bits(((exp - 52) as u64) << 52)
    } else {
        crate::dd::mul_pow2(1.0, exp - 1023 - 52)
    };
    if bits & ((1u64 << 52) - 1) != 0 {
        if e.abs() + abs_err < 0.5 * ulp {
            return Some(y);
        }
        return None;
    }
    ziv_round_f64_ulp(hi, lo, EPS_ZIV_EXP)
}

/// Mixed-precision `ln(1+z)` on `|z| ≤ 0.002`.
///
/// `z²` is a `two_prod` of `z.hi` plus the cross term `2 z.hi z.lo`
/// (`two_prod` is exact on this domain). `z − z²/2` stays
/// double-word. The tail from `z³/3` has magnitude `< 3×10^{-9}`;
/// f64 evaluation of that tail through `z^8/8` is far below the
/// `2^{-64}` absolute budget. The omitted `z^9/9` term is
/// `< 4×10^{-26}`. Reciprocals `1/k` are computed at first use.
#[inline(always)]
pub(crate) fn ln1p_poly_at<const FMA: bool>(z: DD) -> DD {
    static RECIP: OnceLock<[f64; 9]> = OnceLock::new();
    let recip = RECIP.get_or_init(|| {
        let mut r = [0.0f64; 9];
        for (k, slot) in r.iter_mut().enumerate() {
            *slot = 1.0 / ((k + 1) as f64);
        }
        r
    });
    let r3 = recip.get(2).copied().unwrap_or(0.0);
    let r4 = recip.get(3).copied().unwrap_or(0.0);
    let r5 = recip.get(4).copied().unwrap_or(0.0);
    let r6 = recip.get(5).copied().unwrap_or(0.0);
    let r7 = recip.get(6).copied().unwrap_or(0.0);
    let r8 = recip.get(7).copied().unwrap_or(0.0);
    let zh = z.hi;
    let (z2h, z2e) = two_prod_select::<FMA>(zh, zh);
    let z2 = DD {
        hi: z2h,
        lo: z2e + (zh + zh) * z.lo,
    };
    // z³ (1/3 − z/4 + z²/5 − z³/6 + z^4/7 − z^5/8)
    let tail = z2h * zh * (r3 + zh * (-r4 + zh * (r5 + zh * (-r6 + zh * (r7 + zh * (-r8))))));
    z.sub(z2.mul_f64_at::<FMA>(0.5)).add_f64(tail)
}

/// Attempt the `exp` quick path. `None` means the caller must run
/// the unchanged DD kernel.
#[inline(always)]
pub(crate) fn try_exp_f64_at<const FMA: bool>(x: f64) -> Option<f64> {
    note_exp_attempt();
    // Outside [`EXP_QUICK_X_MIN`, `EXP_QUICK_X_MAX`] a scaled limb
    // can overflow, underflow, or become subnormal. Those regimes
    // are outside the DW bounds and the Ziv slack.
    if !(x > EXP_QUICK_X_MIN && x < EXP_QUICK_X_MAX) {
        note_exp_fallback();
        return None;
    }
    let table = exp_quick_table();
    // x * 512 is exact for |x| < 709.
    let k_total = round_nearest_i64_signed(x * table.inv_ln2_n);
    let j = (k_total as u64 & (EXP_TABLE_LEN as u64 - 1)) as usize;
    let k = k_total >> EXP_LOG2_TABLE;
    if !(-1022..=1022).contains(&(k as i32)) {
        note_exp_fallback();
        return None;
    }
    let r = DD::from_f64(x).sub(table.ln2_n.mul_f64_at::<FMA>(k_total as f64));
    if r.hi.abs() > 0.0007 {
        // k landed a step off; the polynomial bound assumed |r| ≤ ln2/1024.
        note_exp_fallback();
        return None;
    }
    let p = exp_poly_at(r, table);
    let t = table.t.get(j).copied().unwrap_or(DD::ONE);
    let y = scale_pow2_small(mul_dd_at::<FMA>(p, t), k as i32);
    // A subnormal low word means the scale rounded. Fall back
    // rather than apply a relative slack that assumes exact limbs.
    if !(y.hi.is_finite()
        && y.lo.is_finite()
        && y.hi >= f64::MIN_POSITIVE
        && (y.lo == 0.0 || y.lo.abs() >= f64::MIN_POSITIVE))
    {
        note_exp_fallback();
        return None;
    }
    match ziv_exp(y.hi, y.lo) {
        Some(v) => Some(v),
        None => {
            note_exp_fallback();
            None
        }
    }
}

/// Attempt the `ln` quick path. `None` means fall back to `ln_dd`.
#[inline(always)]
pub(crate) fn try_ln_f64_at<const FMA: bool>(x: f64) -> Option<f64> {
    note_ln_attempt();
    if !(x.is_finite() && x > 0.0) {
        note_ln_fallback();
        return None;
    }
    if x < f64::MIN_POSITIVE {
        // Subnormals are outside the DW domain.
        note_ln_fallback();
        return None;
    }
    let bits = x.to_bits();
    let field = ((bits >> 52) & 0x7ff) as i32;
    let mut e = field - 1023;
    let mut m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    if m >= 2.0 {
        // Impossible for a normal encoding, but keep the path total.
        note_ln_fallback();
        return None;
    }
    // Fold [1, 2) into [sqrt(1/2), sqrt(2)) so |ln m| is smaller and
    // the reconstruction `e·ln2 + ln(m)` has less cancellation.
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // After the fold, m ∈ [sqrt(1/2), 1) ∪ [1, sqrt(2)].
    // Map to a 256-bucket table on [0.5, 2) via the raw mantissa of m.
    let m_bits = m.to_bits();
    let m_field = ((m_bits >> 52) & 0x7ff) as i32;
    let m_norm = if m_field == 1022 {
        // m in [0.5, 1): scale to [1, 2) for indexing, record the extra -1.
        e -= 1;
        m * 2.0
    } else {
        m
    };
    if !(1.0..2.0).contains(&m_norm) {
        note_ln_fallback();
        return None;
    }
    let frac_bits = m_norm.to_bits() & ((1u64 << 52) - 1);
    let idx = (frac_bits >> (52 - LN_LOG2_TABLE as u32)) as usize;
    let table = ln_quick_table();
    let inv = table.inv.get(idx).copied().unwrap_or(DD::ONE);
    let ln_c = table.ln.get(idx).copied().unwrap_or(DD::ZERO);
    // z = m_norm / c − 1 = m_norm * inv(c) − 1
    let z = inv.mul_f64_at::<FMA>(m_norm).sub_f64(1.0);
    if z.hi.abs() > 0.002 {
        note_ln_fallback();
        return None;
    }
    let ln_m = ln_c.add(ln1p_poly_at::<FMA>(z));
    let y = ln_m.add(ln2_dd().mul_f64_at::<FMA>(e as f64));
    // `ln` does not scale a tiny pair. A normal input produces a
    // result in about `[-708.4, 709.8]`. The tiny gate below keeps
    // `|y| ≥ 2^{-20}`, and every intermediate (`m`, `z`, `ln(c)`,
    // `e·ln2`) stays normal. A nonzero subnormal limb would still
    // leave the DW domain, so reject it.
    if !(y.hi.is_finite()
        && y.lo.is_finite()
        && y.hi.abs() >= f64::MIN_POSITIVE
        && (y.lo == 0.0 || y.lo.abs() >= f64::MIN_POSITIVE))
    {
        note_ln_fallback();
        return None;
    }
    if y.hi.abs() < LN_TINY {
        note_ln_fallback();
        return None;
    }
    // Absolute slack: quick-path series/table error plus the DD
    // kernel's relative enclosure scaled by |y|. Using a pure
    // relative `ε_quick + ε_DD` of ~2^{-56} rejected ~18 % of
    // already-correct approximations because the slack crossed a
    // midpoint.
    let abs_dd = EPS_DD_LN * y.hi.abs() + ABS_QUICK_LN;
    match ziv_round_f64_ulp_abs(y.hi, y.lo, ABS_QUICK_LN + abs_dd) {
        Some(v) => Some(v),
        None => {
            note_ln_fallback();
            None
        }
    }
}

/// Runtime-FMA entry used by tests that inspect the quick result.
#[cfg(test)]
#[inline(always)]
pub(crate) fn try_exp_f64(x: f64) -> Option<f64> {
    crate::fma_dispatch::try_exp_f64(x)
}

/// One FMA dispatch: try the quick path, else the unchanged DD kernel.
#[inline(always)]
pub(crate) fn exp_f64_quick_or_dd(x: f64) -> f64 {
    crate::fma_dispatch::exp_f64_quick_or_dd(x)
}

/// Runtime-FMA entry used by `ln_f64`.
#[inline(always)]
pub(crate) fn try_ln_f64(x: f64) -> Option<f64> {
    crate::fma_dispatch::try_ln_f64(x)
}

/// Oracle: the pre-quick-path `exp_f64` (specials + DD `to_f64`).
#[cfg(test)]
pub(crate) fn exp_f64_dd_oracle(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    crate::exp::exp_dd(DD::from_f64(x)).to_f64()
}

/// Oracle: the pre-quick-path `ln_f64`.
#[cfg(test)]
pub(crate) fn ln_f64_dd_oracle(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 1.0 {
        return 0.0;
    }
    crate::log_pow::ln_dd(DD::from_f64(x)).to_f64()
}

// Keep the lemma names reachable so a later edit cannot drop the
// documented composition without a compile error.
const _: f64 = EPS_DW_ADD
    + EPS_DW_ADD_F64
    + EPS_DW_DIV_F64
    + EPS_DW_MUL_F64
    + EPS_DW_MUL_FMA
    + EPS_QUICK_LN
    + EPS_ZIV_LN
    + U_F64
    + U2_F64;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exp::exp_f64;
    use crate::log_pow::ln_f64;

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
    }

    fn bits_eq(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    #[test]
    fn ziv_ulp_is_conservative_vs_dw_test() {
        use crate::bounds::ziv_round_f64;
        let samples = [
            (1.0, 0.0, EPS_ZIV_EXP),
            (1.0, 1.0e-20, EPS_ZIV_EXP),
            (2.0, 0.0, EPS_ZIV_EXP),
            (0.5, 1.0e-18, EPS_ZIV_EXP),
            (-3.0, -1.0e-16, EPS_ZIV_EXP),
        ];
        for (hi, lo, eps) in samples {
            if let Some(y) = ziv_round_f64_ulp(hi, lo, eps) {
                let dw = ziv_round_f64(hi, lo, eps);
                assert_eq!(
                    dw.map(f64::to_bits),
                    Some(y.to_bits()),
                    "ulp test accepted a value the DW Ziv test rejects: hi={hi} lo={lo}"
                );
            }
        }
        // Exact midpoint must fall back.
        let mid_lo = 0.5 * f64::EPSILON;
        assert!(ziv_round_f64_ulp(1.0, mid_lo, 0.0).is_none());
        // Cheap ulp test must never accept a value the DW test rejects.
        let mut rng = Rng(0x21F);
        for _ in 0..20_000 {
            let hi = (rng.unit() * 20.0) - 10.0;
            if hi == 0.0 || !hi.is_finite() {
                continue;
            }
            let lo = (rng.unit() - 0.5) * f64::EPSILON * hi.abs();
            if let Some(y) = ziv_round_f64_ulp(hi, lo, EPS_ZIV_EXP) {
                let dw = ziv_round_f64(hi, lo, EPS_ZIV_EXP);
                assert_eq!(
                    dw.map(f64::to_bits),
                    Some(y.to_bits()),
                    "cheap Ziv accepted a DW reject: hi={hi} lo={lo}"
                );
            }
        }
    }

    #[test]
    fn exp_specials_match_oracle() {
        for x in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            1.0,
            -1.0,
            709.0,
            710.0,
            -745.0,
            -750.0,
            f64::MAX,
            f64::MIN_POSITIVE,
            1e-320,
        ] {
            assert!(
                bits_eq(exp_f64(x), exp_f64_dd_oracle(x)),
                "exp special {x:?}"
            );
        }
    }

    #[test]
    fn ln_specials_match_oracle() {
        for x in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            1.0,
            -1.0,
            2.0,
            f64::MAX,
            f64::MIN_POSITIVE,
            5e-324,
            1e-320,
        ] {
            assert!(bits_eq(ln_f64(x), ln_f64_dd_oracle(x)), "ln special {x:?}");
        }
    }

    fn check_exp_ln_grid(n: usize, seed: u64) {
        let mut rng = Rng(seed);
        let mut mismatches = 0usize;
        // Hard cases: near k·ln2, subnormals, binade edges, powers of two.
        let ln2 = std::f64::consts::LN_2;
        let mut hard_exp = Vec::new();
        for k in -40..=40 {
            let base = (k as f64) * ln2;
            hard_exp.push(base);
            hard_exp.push(f64::from_bits(base.to_bits().wrapping_add(1)));
            hard_exp.push(f64::from_bits(base.to_bits().wrapping_sub(1)));
        }
        for x in [
            -745.0, -708.5, -708.0, -658.5, -630.0, -629.0, -1e-20, 1e-20, 0.5, 1.0, 709.0, 709.7,
            710.0,
        ] {
            hard_exp.push(x);
        }
        for &x in &hard_exp {
            if !bits_eq(exp_f64(x), exp_f64_dd_oracle(x)) {
                mismatches += 1;
            }
        }
        let mut hard_ln = Vec::new();
        for e in -1074..=1023 {
            hard_ln.push(crate::dd::mul_pow2(1.0, e));
            hard_ln.push(crate::dd::mul_pow2(1.5, e.min(1022)));
        }
        for x in [
            1.0 + 1e-15,
            1.0 - 1e-15,
            1.0 + 1e-8,
            std::f64::consts::SQRT_2,
        ] {
            hard_ln.push(x);
        }
        for &x in &hard_ln {
            if x > 0.0 && !bits_eq(ln_f64(x), ln_f64_dd_oracle(x)) {
                mismatches += 1;
            }
        }
        for i in 0..n {
            // All finite binades, including subnormals, via raw bits.
            let bits = rng.next_u64();
            let x = f64::from_bits(bits);
            if !bits_eq(exp_f64(x), exp_f64_dd_oracle(x)) {
                mismatches += 1;
                if mismatches < 8 {
                    eprintln!("exp mismatch x={x:?} bits={bits:#x}");
                }
            }
            let xp = f64::from_bits(bits & 0x7fff_ffff_ffff_ffff); // +finite/inf/nan
            if xp > 0.0 && !bits_eq(ln_f64(xp), ln_f64_dd_oracle(xp)) {
                mismatches += 1;
                if mismatches < 8 {
                    eprintln!("ln mismatch x={xp:?}");
                }
            }
            // Dense samples in the hot range of the benches.
            let xe = rng.unit() * 60.0 - 30.0;
            if !bits_eq(exp_f64(xe), exp_f64_dd_oracle(xe)) {
                mismatches += 1;
            }
            let xl = crate::dd::mul_pow2(0.5 + rng.unit(), (rng.next_u64() % 80) as i32 - 40);
            if !bits_eq(ln_f64(xl), ln_f64_dd_oracle(xl)) {
                mismatches += 1;
            }
            let _ = i;
        }
        if mismatches != 0 {
            for i in 0..200 {
                let xe = (i as f64) * 0.3 - 30.0;
                let a = exp_f64(xe);
                let b = exp_f64_dd_oracle(xe);
                if !bits_eq(a, b) {
                    panic!(
                        "exp mismatch x={xe} new={a} old={b} quick={:?}",
                        try_exp_f64(xe)
                    );
                }
                let xl = 0.25 + (i as f64) * 0.05;
                let a = ln_f64(xl);
                let b = ln_f64_dd_oracle(xl);
                if !bits_eq(a, b) {
                    panic!(
                        "ln mismatch x={xl} new={a} old={b} quick={:?}",
                        try_ln_f64(xl)
                    );
                }
            }
        }
        assert_eq!(mismatches, 0, "old-vs-new mismatches: {mismatches}");
    }

    fn limb_normal_or_zero(v: f64) -> bool {
        v == 0.0 || (v.is_finite() && v.abs() >= f64::MIN_POSITIVE)
    }

    fn pair_in_normal_domain(hi: f64, lo: f64) -> bool {
        hi.is_finite() && lo.is_finite() && limb_normal_or_zero(hi) && limb_normal_or_zero(lo)
    }

    /// Unscaled-window reconstruction of the quick `exp` pair, using
    /// the production domain gates.
    fn quick_exp_pair(x: f64) -> Option<(f64, f64)> {
        if !(x > EXP_QUICK_X_MIN && x < EXP_QUICK_X_MAX) {
            return None;
        }
        let table = exp_quick_table();
        let k_total = round_nearest_i64_signed(x * table.inv_ln2_n);
        let j = (k_total as u64 & (EXP_TABLE_LEN as u64 - 1)) as usize;
        let k = k_total >> EXP_LOG2_TABLE;
        if !(-1022..=1022).contains(&(k as i32)) {
            return None;
        }
        let r = DD::from_f64(x).sub(table.ln2_n.mul_f64(k_total as f64));
        if r.hi.abs() > 0.0007 {
            return None;
        }
        let p = exp_poly_at(r, table);
        let t = table.t.get(j).copied().unwrap_or(DD::ONE);
        let y = scale_pow2_small(mul_dd_at::<false>(p, t), k as i32);
        Some((y.hi, y.lo))
    }

    /// Quick `ln` pair before the tiny-result gate and the Ziv test.
    fn quick_ln_pair(x: f64) -> Option<(f64, f64)> {
        if !(x.is_finite() && x >= f64::MIN_POSITIVE) {
            return None;
        }
        let bits = x.to_bits();
        let field = ((bits >> 52) & 0x7ff) as i32;
        let mut e = field - 1023;
        let mut m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
        if m > std::f64::consts::SQRT_2 {
            m *= 0.5;
            e += 1;
        }
        let m_bits = m.to_bits();
        let m_field = ((m_bits >> 52) & 0x7ff) as i32;
        let m_norm = if m_field == 1022 {
            e -= 1;
            m * 2.0
        } else {
            m
        };
        if !(1.0..2.0).contains(&m_norm) {
            return None;
        }
        let frac_bits = m_norm.to_bits() & ((1u64 << 52) - 1);
        let idx = (frac_bits >> (52 - LN_LOG2_TABLE as u32)) as usize;
        let table = ln_quick_table();
        let inv = table.inv.get(idx).copied().unwrap_or(DD::ONE);
        let ln_c = table.ln.get(idx).copied().unwrap_or(DD::ZERO);
        let z = inv.mul_f64(m_norm).sub_f64(1.0);
        if z.hi.abs() > 0.002 {
            return None;
        }
        let ln_m = ln_c.add(ln1p_poly_at::<false>(z));
        let y = ln_m.add(ln2_dd().mul_f64(e as f64));
        Some((y.hi, y.lo))
    }

    #[test]
    fn exp_quick_domain_keeps_double_word_limbs_normal() {
        // Just below the old window the low word was subnormal.
        // The quick path must refuse that input, and the DD oracle
        // must still match the public result.
        let below_old = -707.0;
        assert!(try_exp_f64(below_old).is_none());
        assert!(bits_eq(exp_f64(below_old), exp_f64_dd_oracle(below_old)));

        // The new cutoff itself stays on the DD kernel.
        assert!(try_exp_f64(EXP_QUICK_X_MIN).is_none());
        assert!(bits_eq(
            exp_f64(EXP_QUICK_X_MIN),
            exp_f64_dd_oracle(EXP_QUICK_X_MIN)
        ));

        // Immediately above the cutoff, both kernels keep normal
        // limbs with margin above the smallest normal.
        // Negative values increase when the bit pattern decreases.
        let mut x = EXP_QUICK_X_MIN;
        for _ in 0..4_096 {
            x = f64::from_bits(x.to_bits() - 1);
            let dd = crate::exp::exp_dd(DD::from_f64(x));
            assert!(
                pair_in_normal_domain(dd.hi, dd.lo),
                "DD exp limbs left the normal domain at x={x} hi={} lo={}",
                dd.hi,
                dd.lo
            );
            let (hi, lo) = quick_exp_pair(x).expect("quick pair inside the window");
            assert!(
                pair_in_normal_domain(hi, lo),
                "quick exp limbs left the normal domain at x={x} hi={hi} lo={lo}"
            );
            assert!(bits_eq(exp_f64(x), exp_f64_dd_oracle(x)));
            // A margin sample: the low word stays well above the
            // smallest normal, not merely barely normal.
            assert!(
                dd.lo == 0.0 || dd.lo.abs() > 16.0 * f64::MIN_POSITIVE,
                "DD low word lacks margin at x={x} lo={}",
                dd.lo
            );
            assert!(
                lo == 0.0 || lo.abs() > 16.0 * f64::MIN_POSITIVE,
                "quick low word lacks margin at x={x} lo={lo}"
            );
        }

        // Upper edge: the last quick inputs stay finite and normal.
        let top = f64::from_bits(EXP_QUICK_X_MAX.to_bits() - 1);
        let dd = crate::exp::exp_dd(DD::from_f64(top));
        assert!(pair_in_normal_domain(dd.hi, dd.lo));
        assert!((dd.hi + dd.lo).is_finite());
        let (hi, lo) = quick_exp_pair(top).expect("quick pair below 709");
        assert!(pair_in_normal_domain(hi, lo));
        assert!((hi + lo).is_finite());
        assert!(try_exp_f64(EXP_QUICK_X_MAX).is_none());
        assert!(bits_eq(exp_f64(top), exp_f64_dd_oracle(top)));
        assert!(bits_eq(
            exp_f64(EXP_QUICK_X_MAX),
            exp_f64_dd_oracle(EXP_QUICK_X_MAX)
        ));
    }

    #[test]
    fn ln_quick_domain_keeps_double_word_limbs_normal() {
        // Normal inputs, including the extremes and the binade edges.
        // Subnormals stay on the DD kernel. Tiny results fall back
        // before the Ziv test, and every accepted pair keeps normal
        // limbs.
        let mut samples = vec![
            f64::MIN_POSITIVE,
            f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1),
            f64::MAX,
            1.0 + f64::EPSILON,
            1.0 - f64::EPSILON / 2.0,
            2.0,
            0.5,
        ];
        for e in -1022..=1023 {
            let p = crate::dd::mul_pow2(1.0, e);
            samples.push(p);
            if p.is_finite() && p > f64::MIN_POSITIVE {
                samples.push(f64::from_bits(p.to_bits() - 1));
                samples.push(f64::from_bits(p.to_bits() + 1));
            }
        }
        let mut rng = Rng(0x11A_u64);
        for _ in 0..20_000 {
            let bits = rng.next_u64() & 0x7fff_ffff_ffff_ffff;
            samples.push(f64::from_bits(bits));
        }
        for x in samples {
            if !(x.is_finite() && x > 0.0) {
                continue;
            }
            if x < f64::MIN_POSITIVE {
                assert!(try_ln_f64(x).is_none());
                continue;
            }
            let dd = crate::log_pow::ln_dd(DD::from_f64(x));
            if let Some((hi, lo)) = quick_ln_pair(x) {
                if hi.abs() < LN_TINY {
                    assert!(try_ln_f64(x).is_none());
                    continue;
                }
                assert!(
                    pair_in_normal_domain(hi, lo),
                    "quick ln limbs left the normal domain at x={x:e} hi={hi:e} lo={lo:e}"
                );
                assert!(
                    pair_in_normal_domain(dd.hi, dd.lo),
                    "DD ln limbs left the normal domain at x={x:e} hi={:e} lo={:e}",
                    dd.hi,
                    dd.lo
                );
                assert!(bits_eq(ln_f64(x), ln_f64_dd_oracle(x)));
            }
        }
    }

    #[test]
    fn old_vs_new_ci() {
        check_exp_ln_grid(20_000, 0xC0FFEE_u64);
    }

    #[test]
    #[ignore]
    fn old_vs_new_long() {
        // 2e6 raw draws × 2 functions × extra dense samples ≫ CI count.
        check_exp_ln_grid(2_000_000, 0xBADC0FFEE_u64);
    }

    /// Local many-input comparison. Ignored in CI. Set
    /// `BEM_OLD_VS_NEW_N` to the per-function input count.
    #[test]
    #[ignore]
    fn old_vs_new_large() {
        let n: u64 = std::env::var("BEM_OLD_VS_NEW_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1_000_000_000);
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let chunk = n.div_ceil(threads as u64);
        let mismatches = std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|scope| {
            for t in 0..threads {
                let mismatches = &mismatches;
                scope.spawn(move || {
                    let start = (t as u64).saturating_mul(chunk);
                    let end = n.min(start.saturating_add(chunk));
                    let mut rng =
                        Rng(0x00DD_BA11_5EED_u64 ^ (t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut local = 0u64;
                    for i in start..end {
                        let bits = rng.next_u64();
                        let x = f64::from_bits(bits);
                        if !bits_eq(exp_f64(x), exp_f64_dd_oracle(x)) {
                            local += 1;
                        }
                        let xp = f64::from_bits(bits & 0x7fff_ffff_ffff_ffff);
                        if xp > 0.0 && !bits_eq(ln_f64(xp), ln_f64_dd_oracle(xp)) {
                            local += 1;
                        }
                        // Keep the new cutoff and the former underflow
                        // band in the sample, not only uniform bits.
                        if i % 1024 == 0 {
                            let edge = EXP_QUICK_X_MIN + rng.unit() * 4.0 - 2.0;
                            if !bits_eq(exp_f64(edge), exp_f64_dd_oracle(edge)) {
                                local += 1;
                            }
                            let tiny =
                                crate::dd::mul_pow2(1.0, -1022 + (rng.next_u64() % 8) as i32);
                            if !bits_eq(ln_f64(tiny), ln_f64_dd_oracle(tiny)) {
                                local += 1;
                            }
                        }
                    }
                    mismatches.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
                });
            }
        });
        let bad = mismatches.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!("old-vs-new large: {n} inputs per function, {threads} threads, mismatches={bad}");
        assert_eq!(bad, 0, "old-vs-new large mismatches: {bad}");
    }

    #[test]
    fn fallback_rate_is_modest_on_bench_domain() {
        reset_quick_stats();
        let mut rng = Rng(0xE1E1);
        let n = 8_192usize;
        for _ in 0..n {
            let x = rng.unit() * 60.0 - 30.0;
            let _ = exp_f64(x);
            let xl = crate::dd::mul_pow2(0.5 + rng.unit(), ((rng.next_u64() % 40) as i32) - 20);
            let _ = ln_f64(xl);
        }
        let (ea, ef, la, lf) = quick_stats_snapshot();
        assert!(ea >= n as u64);
        assert!(la >= n as u64);
        let exp_rate = ef as f64 / ea as f64;
        let ln_rate = lf as f64 / la as f64;
        assert!(
            exp_rate < 0.05,
            "exp fallback rate {exp_rate} too high ({ef}/{ea})"
        );
        assert!(
            ln_rate < 0.20,
            "ln fallback rate {ln_rate} too high ({lf}/{la})"
        );
    }
}
