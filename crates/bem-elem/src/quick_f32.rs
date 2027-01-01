//! Plain-f64 fast paths for scalar `exp_f32` and `ln_f32`.
//!
//! Each call evaluates a Cody–Waite reduction, a small L1-resident
//! table, and a short Horner polynomial in binary64. The result is
//! accepted only when [`crate::bounds::ziv_round_f32_abs`] proves that
//! the interval `[y − ε, y + ε]` lies in one binary32 rounding bin of
//! [`crate::dd::DD::to_f32`], the same midpoint method the DD kernels
//! already use. `ε` covers both this approximation and the documented
//! error of the current DD path, so an accepted value equals the
//! legacy `to_f32` result. Otherwise the unchanged DD kernel runs.
//!
//! FMA and non-FMA Horner routes share one conservative bound. Output
//! bits stay identical because both routes either pass the same Ziv
//! test against the DD oracle or fall back to that oracle.
//!
//! The Python mirror is intentionally not updated: the Cody–Waite
//! `sin`/`cos` fast path set the same precedent (bit-identical
//! outputs, fallback is the original algorithm).
//!
//! Fallback counters are compiled only for `cfg(test)` and the
//! `quick_stats` feature used by `bem-bench` and `bem exhaustive`.

use crate::bounds::{ziv_round_f32_abs, U_F64};
use crate::dd::{inv_ln2_dd, ln2_dd, mul_pow2, DD};
use crate::exp::exp_dd_impl;
use crate::quick::round_nearest_i64_signed;
use bem_core::{mul_add_fused_f64, mul_add_sep_f64};
use std::sync::OnceLock;

/// Production enable flags. Set from `bem-bench`: a path that is not
/// faster than the DD kernel stays off.
pub(crate) const EXP_F32_FAST: bool = true;
/// See [`EXP_F32_FAST`].
pub(crate) const LN_F32_FAST: bool = true;

/// 32-entry `exp` table, `|r| ≤ ln2/64`.
pub(crate) const EXP_F32_TABLE_LEN: usize = 32;
const EXP_F32_LOG2_TABLE: i32 = 5;
/// 32 mid-bucket centres on `[1, 2)`.
pub(crate) const LN_F32_TABLE_LEN: usize = 32;

/// Documented relative error of `exp_dd` (`quick::EPS_DD_EXP` = 2^{-80}).
const EPS_DD_EXP: f64 = 1.0 / ((1u64 << 40) as f64) / ((1u64 << 40) as f64);
/// Documented relative error of `ln_dd` (`quick::EPS_DD_LN` = 2^{-70}).
const EPS_DD_LN: f64 = 1.0 / ((1u64 << 35) as f64) / ((1u64 << 35) as f64);

/// Conservative relative error of the f32 `exp` fast path.
///
/// Derivation (f32 inputs promote exactly to binary64):
///
/// 1. **Cody–Waite split.** `ln2` is split at runtime from [`ln2_dd`]
///    by clearing the low 14 mantissa bits of `ln2.hi`. For
///    `|k_total| ≤ 8191` the product `k_total · LN2_HI` is exact.
///    `LN2_LO` is the binary64 rounding of `ln2 − LN2_HI`.
///    `|k_total| < 8192` on the accepted `exp` window `|x| < 160`.
/// 2. **Reduction.** `k = round(x · inv_ln2.hi)`. A wrong `k` enlarges
///    `|r|` and the `|r|` gate rejects. `r1 = x − k·LN2_HI` is exact
///    by Sterbenz when `|k·ln2|` is within a factor of two of `|x|`.
///    `k·LN2_LO` has magnitude `< 2^{-37}` and a half-ulp error
///    `< 2^{-90}`. The reconstructed `r` therefore has absolute error
///    `< 2^{-50}` from rounding, plus the `ln2` representation.
///    `|δr| < 2^{-50}` is a relative error `< 2^{-50}` in `exp`.
/// 3. **Polynomial.** `|r| ≤ ln2/64 + 2^{-20}` after the gate.
///    Degree-6 Taylor remainder `|r|^7/7! < 4×10^{-20}`. Horner in
///    binary64 (FMA or separate mul/add) contributes `< 16 u` relative
///    on this well-conditioned series, `< 2^{-49}`.
/// 4. **Table.** Entries are `exp_dd(j·ln2/32).to_f64()`, so each
///    inherits `EPS_DD_EXP` plus one binary64 rounding (`< u`).
/// 5. **Scale.** `2^k` is exact on normal binary64 results. Every
///    accepted finite `exp_f32` image, including subnormal binary32
///    values, is a normal binary64 number (`2^{-150}` is normal in
///    binary64). Overflow and underflow bins are decided by the Ziv
///    test, not by a scaled DD limb.
///
/// Composition is `< 2^{-47}`. The constant below is `2^{-44}`.
pub(crate) const EPS_EXP_F32_FAST: f64 = 1.0 / ((1u64 << 22) as f64) / ((1u64 << 22) as f64);

/// Conservative absolute error of the f32 `ln` fast path.
///
/// 1. **Exponent extract** of a positive finite f32 (promoted to
///    binary64, including f32 subnormals, which are normal binary64)
///    is exact. `|e| ≤ 149`.
/// 2. **Cody–Waite** `e·ln2 = e·LN2_HI + e·LN2_LO` with the same
///    8-bit split: `e·LN2_HI` is exact, `e·LN2_LO` has absolute error
///    `< 2^{-80}`.
/// 3. **Table.** 32 centres, `|z| ≤ 1/64`. `z = m·inv(c) − 1` has
///    absolute error a few ulps of `z` (`< 2^{-50}`).
/// 4. **Series.** Degree-8 `ln(1+z)` remainder `|z|^9/9 < 3×10^{-18}`.
///    Horner error `< 2^{-49}` absolute on `|z| < 0.02`.
/// 5. **Reconstruction** `e·ln2 + ln(c) + ln(1+z)` has absolute error
///    `< 2^{-46}` even under cancellation near `x = 1`, where
///    `|ln x| ≥ ~2^{-24}` for every f32 `x ≠ 1`. The f32 half-ulp at
///    that magnitude is `2^{-47}`, so a few hard inputs fall back;
///    the bound itself still holds.
///
/// `2^{-44}` absolute covers the budget. A relative figure is the
/// wrong model near `x = 1`.
pub(crate) const ABS_LN_F32_FAST: f64 = 1.0 / ((1u64 << 22) as f64) / ((1u64 << 22) as f64);

/// Slack used by the `exp_f32` Ziv test: fast-path relative error
/// converted later, plus the DD relative enclosure. Stored as the
/// relative sum; the caller scales by `|y|`.
pub(crate) const EPS_ZIV_EXP_F32: f64 = EPS_EXP_F32_FAST + EPS_DD_EXP;

/// Absolute slack for `ln_f32`: fast-path absolute error plus the DD
/// relative enclosure scaled by `|y|` at the call site.
pub(crate) const ABS_ZIV_LN_F32: f64 = ABS_LN_F32_FAST;

/// Open window on which the `exp` fast path may run. `|k|` for
/// `|x| < 160` is `< 231`, inside the 8-bit Cody–Waite exactness
/// range. Larger finite `|x|` saturates: every binary32 `x ≥ 128`
/// overflows binary32 `exp`, and every `x ≤ −128` underflows to
/// `+0` (the binary32 underflow threshold is near `−103.97`).
const EXP_F32_X_ABS_MAX: f32 = 160.0;
/// See [`EXP_F32_X_ABS_MAX`].
const EXP_F32_SAT_POS: f32 = 128.0;
/// See [`EXP_F32_X_ABS_MAX`].
const EXP_F32_SAT_NEG: f32 = -128.0;

/// `|r|` gate after reduction. `ln2/64 ≈ 0.01083`.
const EXP_F32_R_MAX: f64 = 0.0115;
/// `|z|` gate for the `ln` table.
const LN_F32_Z_MAX: f64 = 0.017;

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
pub(crate) use stats::{reset as reset_f32_stats, snapshot as f32_stats_snapshot};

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

/// Split `ln2` so `k · hi` is exact for integer `|k| ≤ 2^{bits}`.
/// Both limbs are derived from [`ln2_dd`]; no decimal digits are typed.
fn ln2_cody_waite(bits: u32) -> (f64, f64) {
    let ln2 = ln2_dd();
    let mask = !((1u64 << bits) - 1);
    let hi = f64::from_bits(ln2.hi.to_bits() & mask);
    let lo = ln2.sub(DD::from_f64(hi)).to_f64();
    (hi, lo)
}

struct ExpF32Table {
    t: [f64; EXP_F32_TABLE_LEN],
    inv_ln2_n: f64,
    ln2_hi_n: f64,
    ln2_lo_n: f64,
    c2: f64,
    c3: f64,
    c4: f64,
    c5: f64,
    c6: f64,
}

fn exp_f32_table() -> &'static ExpF32Table {
    static TABLE: OnceLock<ExpF32Table> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [1.0f64; EXP_F32_TABLE_LEN];
        let step = ln2_dd().mul_f64(1.0 / (EXP_F32_TABLE_LEN as f64));
        for (j, slot) in t.iter_mut().enumerate() {
            if j == 0 {
                *slot = 1.0;
            } else {
                *slot = exp_dd_impl::<{ cfg!(target_feature = "fma") }>(step.mul_f64(j as f64))
                    .to_f64();
            }
        }
        // |k_total| ≤ 160·32/ln2 < 8192 = 2^13, so a 14-bit chop keeps
        // k_total · ln2_hi exact.
        let (ln2_hi, ln2_lo) = ln2_cody_waite(14);
        // Scale the split by 1/32 = 2^{-5}: exact on both limbs.
        let ln2_hi_n = mul_pow2(ln2_hi, -EXP_F32_LOG2_TABLE);
        let ln2_lo_n = mul_pow2(ln2_lo, -EXP_F32_LOG2_TABLE);
        let recip = crate::exp::factorial_reciprocals();
        ExpF32Table {
            t,
            inv_ln2_n: inv_ln2_dd().hi * (EXP_F32_TABLE_LEN as f64),
            ln2_hi_n,
            ln2_lo_n,
            c2: recip.get(2).copied().unwrap_or(DD::ZERO).hi,
            c3: recip.get(3).copied().unwrap_or(DD::ZERO).hi,
            c4: recip.get(4).copied().unwrap_or(DD::ZERO).hi,
            c5: recip.get(5).copied().unwrap_or(DD::ZERO).hi,
            c6: recip.get(6).copied().unwrap_or(DD::ZERO).hi,
        }
    })
}

struct LnF32Table {
    inv: [f64; LN_F32_TABLE_LEN],
    ln: [f64; LN_F32_TABLE_LEN],
    ln2_hi: f64,
    ln2_lo: f64,
}

fn ln_f32_table() -> &'static LnF32Table {
    static TABLE: OnceLock<LnF32Table> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut inv = [1.0f64; LN_F32_TABLE_LEN];
        let mut ln = [0.0f64; LN_F32_TABLE_LEN];
        for i in 0..LN_F32_TABLE_LEN {
            // Mid-bucket centre: 1 + (2i+1)/64, exact in binary64.
            let c = 1.0 + ((2 * i + 1) as f64) / 64.0;
            if let Some(slot) = inv.get_mut(i) {
                *slot = DD::ONE.div_f64(c).to_f64();
            }
            if let Some(slot) = ln.get_mut(i) {
                *slot =
                    crate::log_pow::ln_dd_impl::<{ cfg!(target_feature = "fma") }>(DD::from_f64(c))
                        .to_f64();
            }
        }
        // |e| ≤ 149 for every finite binary32, so an 8-bit chop is enough.
        let (ln2_hi, ln2_lo) = ln2_cody_waite(8);
        LnF32Table {
            inv,
            ln,
            ln2_hi,
            ln2_lo,
        }
    })
}

#[inline(always)]
fn horner_f64<const FMA: bool>(x: f64, coeffs_high_to_low: &[f64]) -> f64 {
    let mut p = 0.0;
    for &c in coeffs_high_to_low {
        p = if FMA {
            mul_add_fused_f64(x, p, c)
        } else {
            mul_add_sep_f64(x, p, c)
        };
    }
    p
}

/// `2^k` for `|k| ≤ 150`. Exact on finite normal binary64.
#[inline(always)]
fn scale_pow2_i32(y: f64, k: i32) -> f64 {
    mul_pow2(y, k)
}

/// Attempt the `exp_f32` fast path. `None` means run the DD kernel.
#[inline(always)]
pub(crate) fn try_exp_f32_at<const FMA: bool>(x: f32) -> Option<f32> {
    if !EXP_F32_FAST {
        return None;
    }
    note_exp_attempt();
    if !x.is_finite() {
        note_exp_fallback();
        return None;
    }
    if x >= EXP_F32_SAT_POS {
        return Some(f32::INFINITY);
    }
    if x <= EXP_F32_SAT_NEG {
        return Some(0.0);
    }
    if x.abs() >= EXP_F32_X_ABS_MAX {
        note_exp_fallback();
        return None;
    }
    let xd = f64::from(x);
    let table = exp_f32_table();
    // 32/ln2 · x. |x| < 128, so the product is finite.
    let k_total = round_nearest_i64_signed(xd * table.inv_ln2_n);
    if k_total.abs() > 8191 {
        note_exp_fallback();
        return None;
    }
    let j = (k_total as u64 & (EXP_F32_TABLE_LEN as u64 - 1)) as usize;
    let k = (k_total >> EXP_F32_LOG2_TABLE) as i32;
    // Cody–Waite: k_total · (ln2/32) = k_total·ln2_hi_n + k_total·ln2_lo_n.
    let kf = k_total as f64;
    let r = (xd - kf * table.ln2_hi_n) - kf * table.ln2_lo_n;
    if r.abs() > EXP_F32_R_MAX {
        note_exp_fallback();
        return None;
    }
    // exp(r) = 1 + r + r²/2 + … + r^6/6!
    let tail = horner_f64::<FMA>(r, &[table.c6, table.c5, table.c4, table.c3, table.c2]);
    let poly = 1.0 + r + (r * r) * tail;
    let t = table.t.get(j).copied().unwrap_or(1.0);
    let y = scale_pow2_i32(poly * t, k);
    if !y.is_finite() {
        note_exp_fallback();
        return None;
    }
    // Relative slack → absolute, plus a few ulps of y. Include the
    // DD enclosure so an accepted rounding matches `exp_dd.to_f32`.
    // Unscaled polynomial ulps scale with `y`; do not add an
    // unscaled `u` term, which would swamp subnormal binary32 results.
    let abs_err =
        y.abs() * EPS_ZIV_EXP_F32 * (1.0 + 2.0 * EPS_ZIV_EXP_F32) + 32.0 * U_F64 * y.abs();
    match ziv_round_f32_abs(y, abs_err) {
        Some(v) => Some(v),
        None => {
            note_exp_fallback();
            None
        }
    }
}

/// Attempt the `ln_f32` fast path. `None` means run the DD kernel.
#[inline(always)]
pub(crate) fn try_ln_f32_at<const FMA: bool>(x: f32) -> Option<f32> {
    if !LN_F32_FAST {
        return None;
    }
    note_ln_attempt();
    if !(x.is_finite() && x > 0.0) {
        note_ln_fallback();
        return None;
    }
    // Every positive f32, including subnormals, is a normal binary64.
    let xd = f64::from(x);
    if xd < f64::MIN_POSITIVE {
        note_ln_fallback();
        return None;
    }
    let bits = xd.to_bits();
    let field = ((bits >> 52) & 0x7ff) as i32;
    let mut e = field - 1023;
    let mut m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    if m >= 2.0 {
        note_ln_fallback();
        return None;
    }
    // Fold [1, 2) into [√½, √2) to keep |ln m| smaller.
    // SQRT_2 is a bit pattern, not a libm call: use the hardware sqrt of 2.
    let sqrt2 = 2.0f64.sqrt();
    if m > sqrt2 {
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
        note_ln_fallback();
        return None;
    }
    if e.abs() > 255 {
        note_ln_fallback();
        return None;
    }
    let frac_bits = m_norm.to_bits() & ((1u64 << 52) - 1);
    let idx = (frac_bits >> (52 - 5)) as usize; // 32 buckets
    let table = ln_f32_table();
    let inv = table.inv.get(idx).copied().unwrap_or(1.0);
    let ln_c = table.ln.get(idx).copied().unwrap_or(0.0);
    let z = m_norm * inv - 1.0;
    if z.abs() > LN_F32_Z_MAX {
        note_ln_fallback();
        return None;
    }
    // ln(1+z) = z + z² (−1/2 + z (1/3 + z (−1/4 + z/5 − z²/6 + z³/7 − z⁴/8)))
    // through the z^8 term. Reciprocals are IEEE divisions of 1 by k.
    let tail = horner_f64::<FMA>(
        z,
        &[
            -1.0 / 8.0,
            1.0 / 7.0,
            -1.0 / 6.0,
            1.0 / 5.0,
            -1.0 / 4.0,
            1.0 / 3.0,
        ],
    );
    let ln1pz = z + (z * z) * (-0.5 + z * tail);
    let ef = e as f64;
    let y = (ef * table.ln2_hi + ln_c) + (ln1pz + ef * table.ln2_lo);
    if !y.is_finite() {
        note_ln_fallback();
        return None;
    }
    let abs_dd = EPS_DD_LN * y.abs();
    let abs_err = ABS_ZIV_LN_F32 + abs_dd + 16.0 * U_F64 * (y.abs() + 1.0);
    match ziv_round_f32_abs(y, abs_err) {
        Some(v) => Some(v),
        None => {
            note_ln_fallback();
            None
        }
    }
}

/// Runtime-FMA entry used by `exp_f32`.
#[inline(always)]
pub(crate) fn try_exp_f32(x: f32) -> Option<f32> {
    crate::fma_dispatch::try_exp_f32(x)
}

/// Runtime-FMA entry used by `ln_f32`.
#[inline(always)]
pub(crate) fn try_ln_f32(x: f32) -> Option<f32> {
    crate::fma_dispatch::try_ln_f32(x)
}

/// Legacy `exp_f32`: specials plus the unchanged DD kernel and `to_f32`.
pub fn exp_f32_legacy(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    crate::exp::exp_dd(DD::from_f64(f64::from(x))).to_f32()
}

/// Legacy `ln_f32`: specials plus the unchanged DD kernel and `to_f32`.
pub fn ln_f32_legacy(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    if x == 1.0 {
        return 0.0;
    }
    crate::log_pow::ln_dd(DD::from_f64(f64::from(x))).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits_eq(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    #[test]
    fn exp_f32_fast_matches_legacy_grid() {
        let mut xs: Vec<f32> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            88.0,
            88.7,
            89.0,
            -87.0,
            -103.0,
            -104.0,
            -110.0,
            1e-30,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
        ];
        for i in -200..=200 {
            xs.push(i as f32 * 0.37);
        }
        for x in xs {
            let got = crate::exp::exp_f32(x);
            let oracle = exp_f32_legacy(x);
            assert!(
                bits_eq(got, oracle),
                "exp_f32({x}) got={:08x} legacy={:08x}",
                got.to_bits(),
                oracle.to_bits()
            );
        }
    }

    #[test]
    fn ln_f32_fast_matches_legacy_grid() {
        let mut xs: Vec<f32> = vec![
            1.0,
            0.5,
            2.0,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::MAX,
            1.0 + f32::EPSILON,
            1.0 - f32::EPSILON / 2.0,
        ];
        for i in 1..=200 {
            xs.push(i as f32 * 0.13);
            xs.push((i as f32 * 0.13).recip());
        }
        for x in xs {
            let got = crate::log_pow::ln_f32(x);
            let oracle = ln_f32_legacy(x);
            assert!(
                bits_eq(got, oracle),
                "ln_f32({x}) got={:08x} legacy={:08x}",
                got.to_bits(),
                oracle.to_bits()
            );
        }
    }

    #[test]
    fn f32_fast_vs_legacy_random_bits() {
        let mut state = 0xC0FFEE_u64;
        for _ in 0..50_000 {
            state = state.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            let bits = (state >> 32) as u32;
            let x = f32::from_bits(bits);
            assert!(
                bits_eq(crate::exp::exp_f32(x), exp_f32_legacy(x)),
                "exp bits={bits:08x}"
            );
            assert!(
                bits_eq(crate::log_pow::ln_f32(x), ln_f32_legacy(x)),
                "ln bits={bits:08x}"
            );
        }
    }

    #[test]
    fn f32_fast_fallback_rate_on_stride() {
        crate::reset_quick_stats();
        let stride = 65_537u32;
        let mut bits = 0u32;
        loop {
            let x = f32::from_bits(bits);
            let _ = crate::exp::exp_f32(x);
            let _ = crate::log_pow::ln_f32(x);
            match bits.checked_add(stride) {
                Some(n) => bits = n,
                None => break,
            }
        }
        let (ea, ef, la, lf) = crate::f32_stats_snapshot();
        let exp_rate = if ea == 0 { 1.0 } else { ef as f64 / ea as f64 };
        let ln_rate = if la == 0 { 1.0 } else { lf as f64 / la as f64 };
        eprintln!("f32 fallback stride={stride}: exp {ef}/{ea} ({exp_rate:.6}), ln {lf}/{la} ({ln_rate:.6})");
        assert!(ea > 0 && la > 0);
        // A broken bound pushes the rate toward tens of percent.
        assert!(exp_rate < 0.05, "exp fallback {exp_rate}");
        assert!(ln_rate < 0.20, "ln fallback {ln_rate}");
    }

    #[test]
    fn exp_f32_saturation_matches_legacy() {
        for bits in 0..0x0100_0000u32 {
            // Sample exponents with |x| >= 128 by stepping the high bits.
            let b = bits.wrapping_mul(257);
            let x = f32::from_bits(b);
            if x.is_finite() && x.abs() >= 128.0 {
                assert!(
                    bits_eq(crate::exp::exp_f32(x), exp_f32_legacy(x)),
                    "sat x={x} bits={b:08x}"
                );
            }
        }
        for x in [
            128.0f32,
            -128.0,
            89.0,
            -104.0,
            88.75,
            -103.5,
            f32::MAX,
            -f32::MAX,
        ] {
            assert!(
                bits_eq(crate::exp::exp_f32(x), exp_f32_legacy(x)),
                "edge {x}"
            );
        }
    }
}
