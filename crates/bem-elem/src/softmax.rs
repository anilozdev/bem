//! Deterministic `logsumexp`, `softmax`, and `log_softmax` over slices.
//!
//! # Accumulation
//!
//! The maximum is an exact index-order fold (`v > m`, so the first
//! strict maximum wins, including the sign of a zero maximum). Shifted
//! exponentials are double-doubles: an input equal to the max
//! contributes exact `1`, and every other finite input contributes
//! `exp(x_i - m)` with the difference formed by an error-free
//! transformation. Those values are summed with the `bem-core`
//! reduction topology — 64-element leaves, four lanes
//! `(l0 + l1) + (l2 + l3)`, adjacent-pair binary tree — but the lane
//! operation is double-double addition, not an f64 `sum_f64`. The
//! multiply-by-one of the scalar reduction is the identity on a
//! normalised pair, so it is not applied.
//!
//! `logsumexp` is that maximum plus `ln` of the double-double sum.
//! When the sum is the exact pair `(1, 0)`, `ln` is skipped and the
//! maximum is returned unchanged (`ln 1 = 0`). `softmax` divides each
//! shifted exponential by the same sum. `log_softmax` subtracts the
//! double-double log-sum-exp from each input. Each f64 result is one
//! [`DD::to_f64`](crate::dd::DD::to_f64) of that pair (`hi + lo`).
//!
//! # f32
//!
//! An f32 NaN payload is preserved: the first NaN in index order is
//! the log-sum-exp result and is written into every softmax /
//! log-softmax output. Otherwise each input is promoted with
//! `f64::from`, the f64 kernel runs, and each result is cast once with
//! `as f32`. A NaN manufactured by this kernel (not propagated) is the
//! fixed quiet payload below, because an f64-to-f32 NaN cast is not a
//! stable bit pattern.
//!
//! # Specials (f64; f32 follows by the cast above)
//!
//! | Input | `logsumexp` | `softmax` | `log_softmax` |
//! |---|---|---|---|
//! | empty | `-∞` | no stores | no stores |
//! | any NaN | first NaN payload | that payload in every output | that payload in every output |
//! | any `+∞` (no NaN) | `+∞` | `1/k` on each `+∞`, `+0` elsewhere (`k` = count) | `-∞` on finite inputs, canonical NaN on non-finite |
//! | all `-∞` | `-∞` | canonical NaN | canonical NaN |
//!
//! NaN wins over `+∞`. Canonical NaNs are quiet payloads
//! `0x7ff8000000000000` (f64) and `0x7fc00000` (f32). A lone `-0` has
//! log-sum-exp `+0` (`-0 + ln 1`) and log-softmax `+0`. `out` may alias
//! the input: every read finishes before the first store. A length
//! mismatch panics.
//!
//! Output bits depend only on the logical values, so alignment inside
//! a larger buffer and the leaf boundaries (63, 64, 65, …) do not
//! change them.

use crate::dd::DD;
use crate::exp::exp_dd;
use crate::log_pow::ln_dd;

/// Leaf size. This is `bem_core`'s `LEAF_BLOCK`; that constant is not
/// re-exported, and the accumulator here is a double-double rather than
/// `sum_f64`.
const LEAF_BLOCK: usize = 64;

/// Quiet NaN this kernel manufactures (inf − inf, all `-∞` softmax).
const QNAN_F64: f64 = f64::from_bits(0x7ff8_0000_0000_0000);
const QNAN_F32: f32 = f32::from_bits(0x7fc0_0000);

enum Prepared {
    Empty,
    Nan(f64),
    /// One or more `+∞` and no NaN. `count` is the number of `+∞`.
    PosInf {
        count: usize,
    },
    /// Every element is `-∞`.
    NegInf,
    Finite {
        exps: Vec<DD>,
        sum: DD,
        lse: DD,
    },
}

fn shifted_exp(v: f64, m: f64) -> DD {
    // `==` treats `+0` and `-0` as the same maximum. `exp(0) = 1`.
    if v == m {
        return DD::ONE;
    }
    if !v.is_finite() {
        return DD::ZERO;
    }
    exp_dd(DD::from_f64(v).sub_f64(m))
}

fn leaf_sum(values: &[DD]) -> DD {
    let mut lanes = [DD::ZERO; 4];
    for (i, v) in values.iter().enumerate() {
        let lane = i % 4;
        lanes[lane] = lanes[lane].add(*v);
    }
    lanes[0].add(lanes[1]).add(lanes[2].add(lanes[3]))
}

fn sum_dd(values: &[DD]) -> DD {
    if values.is_empty() {
        return DD::ZERO;
    }
    let mut partials = Vec::with_capacity(values.len().div_ceil(LEAF_BLOCK));
    for leaf in values.chunks(LEAF_BLOCK) {
        partials.push(leaf_sum(leaf));
    }
    while partials.len() > 1 {
        let mut next = Vec::with_capacity(partials.len() / 2 + 1);
        let mut i = 0;
        while i + 1 < partials.len() {
            next.push(partials[i].add(partials[i + 1]));
            i += 2;
        }
        if i < partials.len() {
            next.push(partials[i]);
        }
        partials = next;
    }
    partials[0]
}

fn prepare(x: &[f64]) -> Prepared {
    if x.is_empty() {
        return Prepared::Empty;
    }
    let mut nan = None;
    let mut inf_count = 0usize;
    let mut m = f64::NEG_INFINITY;
    for &v in x {
        if v.is_nan() {
            if nan.is_none() {
                nan = Some(v);
            }
        } else if v.is_infinite() && v.is_sign_positive() {
            inf_count += 1;
        } else if v > m {
            m = v;
        }
    }
    if let Some(payload) = nan {
        return Prepared::Nan(payload);
    }
    if inf_count > 0 {
        return Prepared::PosInf { count: inf_count };
    }
    if m.is_infinite() {
        return Prepared::NegInf;
    }
    let exps: Vec<DD> = x.iter().copied().map(|v| shifted_exp(v, m)).collect();
    let sum = sum_dd(&exps);
    // Exact identity: ln(1) = 0. Skipping ln avoids a residual that
    // would move a single finite element off its own bits. `-0 + (+0)`
    // is `+0`, so a zero maximum does not keep a minus sign.
    let lse = if sum.hi == 1.0 && sum.lo == 0.0 {
        if m == 0.0 {
            DD::ZERO
        } else {
            DD::from_f64(m)
        }
    } else {
        DD::from_f64(m).add(ln_dd(sum))
    };
    Prepared::Finite { exps, sum, lse }
}

fn cast_f32(v: f64) -> f32 {
    if v.is_nan() {
        QNAN_F32
    } else {
        v as f32
    }
}

/// `m + ln(sum(exp(x_i - m)))` with the specials in the module docs.
pub fn logsumexp_f64(x: &[f64]) -> f64 {
    match prepare(x) {
        Prepared::Empty | Prepared::NegInf => f64::NEG_INFINITY,
        Prepared::Nan(payload) => payload,
        Prepared::PosInf { .. } => f64::INFINITY,
        Prepared::Finite { lse, .. } => lse.to_f64(),
    }
}

/// f32 [`logsumexp_f64`] after one promotion, one cast. See the module docs.
pub fn logsumexp_f32(x: &[f32]) -> f32 {
    if let Some(payload) = x.iter().copied().find(|v| v.is_nan()) {
        return payload;
    }
    let promoted: Vec<f64> = x.iter().copied().map(f64::from).collect();
    cast_f32(logsumexp_f64(&promoted))
}

fn write_softmax(x: &[f64], out: &mut [f64], prepared: Prepared) {
    match prepared {
        Prepared::Empty => {}
        Prepared::Nan(payload) => out.fill(payload),
        Prepared::NegInf => out.fill(QNAN_F64),
        Prepared::PosInf { count } => {
            let share = 1.0 / (count as f64);
            for (slot, &v) in out.iter_mut().zip(x.iter()) {
                *slot = if v.is_infinite() && v.is_sign_positive() {
                    share
                } else {
                    0.0
                };
            }
        }
        Prepared::Finite { exps, sum, .. } => {
            for (slot, e) in out.iter_mut().zip(exps.iter()) {
                *slot = e.div(sum).to_f64();
            }
        }
    }
}

fn write_log_softmax(x: &[f64], out: &mut [f64], prepared: Prepared) {
    match prepared {
        Prepared::Empty => {}
        Prepared::Nan(payload) => out.fill(payload),
        Prepared::NegInf => out.fill(QNAN_F64),
        Prepared::PosInf { .. } => {
            for (slot, &v) in out.iter_mut().zip(x.iter()) {
                *slot = if v.is_finite() {
                    f64::NEG_INFINITY
                } else {
                    QNAN_F64
                };
            }
        }
        Prepared::Finite { lse, .. } => {
            for (slot, &v) in out.iter_mut().zip(x.iter()) {
                *slot = DD::from_f64(v).sub(lse).to_f64();
            }
        }
    }
}

/// `exp(x_i - m) / sum`. See the module docs for specials.
///
/// # Panics
/// Panics if `x` and `out` have different lengths.
pub fn softmax_f64(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len(), "softmax_f64 length mismatch");
    // Copy first so `out` may alias `x`.
    let owned = x.to_vec();
    let prepared = prepare(&owned);
    write_softmax(&owned, out, prepared);
}

/// f32 [`softmax_f64`]. See the module docs.
///
/// # Panics
/// Panics if `x` and `out` have different lengths.
pub fn softmax_f32(x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), out.len(), "softmax_f32 length mismatch");
    if let Some(payload) = x.iter().copied().find(|v| v.is_nan()) {
        out.fill(payload);
        return;
    }
    let promoted: Vec<f64> = x.iter().copied().map(f64::from).collect();
    let mut tmp = vec![0.0; promoted.len()];
    softmax_f64(&promoted, &mut tmp);
    for (slot, v) in out.iter_mut().zip(tmp) {
        *slot = cast_f32(v);
    }
}

/// `x_i - logsumexp(x)` in double-double, one rounding. See the module docs.
///
/// # Panics
/// Panics if `x` and `out` have different lengths.
pub fn log_softmax_f64(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len(), "log_softmax_f64 length mismatch");
    let owned = x.to_vec();
    let prepared = prepare(&owned);
    write_log_softmax(&owned, out, prepared);
}

/// f32 [`log_softmax_f64`]. See the module docs.
///
/// # Panics
/// Panics if `x` and `out` have different lengths.
pub fn log_softmax_f32(x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), out.len(), "log_softmax_f32 length mismatch");
    if let Some(payload) = x.iter().copied().find(|v| v.is_nan()) {
        out.fill(payload);
        return;
    }
    let promoted: Vec<f64> = x.iter().copied().map(f64::from).collect();
    let mut tmp = vec![0.0; promoted.len()];
    log_softmax_f64(&promoted, &mut tmp);
    for (slot, v) in out.iter_mut().zip(tmp) {
        *slot = cast_f32(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bem_core::{sum_f64, ReductionMode};

    fn bits(x: f64) -> u64 {
        x.to_bits()
    }

    #[test]
    fn empty_and_singleton() {
        assert_eq!(bits(logsumexp_f64(&[])), bits(f64::NEG_INFINITY));
        assert_eq!(logsumexp_f32(&[]).to_bits(), f32::NEG_INFINITY.to_bits());
        let mut none_f = [];
        softmax_f64(&[], &mut none_f);
        log_softmax_f64(&[], &mut none_f);

        for x in [0.0, 1.0, -2.5, 1e300, -1e300, f64::from_bits(1), f64::MAX] {
            assert_eq!(bits(logsumexp_f64(&[x])), bits(x), "{x}");
            let mut sm = [0.0];
            let mut ls = [0.0];
            softmax_f64(&[x], &mut sm);
            log_softmax_f64(&[x], &mut ls);
            assert_eq!(bits(sm[0]), bits(1.0));
            assert_eq!(bits(ls[0]), bits(0.0));
        }
        // -0 + ln(1) = +0, and log_softmax of that lone -0 is +0.
        assert_eq!(bits(logsumexp_f64(&[-0.0])), bits(0.0));
        let mut ls = [0.0];
        log_softmax_f64(&[-0.0], &mut ls);
        assert_eq!(bits(ls[0]), bits(0.0));
        let mut sm = [0.0];
        softmax_f64(&[-0.0], &mut sm);
        assert_eq!(bits(sm[0]), bits(1.0));
    }

    #[test]
    fn nan_payload_beats_infinity() {
        let payload = f64::from_bits(0x7ff8_0000_0000_1234);
        let x = [
            f64::INFINITY,
            payload,
            1.0,
            f64::from_bits(0x7ff0_0000_0000_0099),
        ];
        assert_eq!(bits(logsumexp_f64(&x)), payload.to_bits());
        let mut sm = [0.0; 4];
        let mut ls = [0.0; 4];
        softmax_f64(&x, &mut sm);
        log_softmax_f64(&x, &mut ls);
        assert!(sm.iter().all(|v| v.to_bits() == payload.to_bits()));
        assert!(ls.iter().all(|v| v.to_bits() == payload.to_bits()));

        let p32 = f32::from_bits(0x7f80_1234);
        let y = [1.0f32, f32::INFINITY, p32];
        assert_eq!(logsumexp_f32(&y).to_bits(), p32.to_bits());
        let mut o = [0.0f32; 3];
        softmax_f32(&y, &mut o);
        assert!(o.iter().all(|v| v.to_bits() == p32.to_bits()));
        log_softmax_f32(&y, &mut o);
        assert!(o.iter().all(|v| v.to_bits() == p32.to_bits()));
    }

    #[test]
    fn positive_infinity_and_all_negative_infinity() {
        let x = [1.0, f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY];
        assert_eq!(bits(logsumexp_f64(&x)), bits(f64::INFINITY));
        let mut sm = [0.0; 4];
        softmax_f64(&x, &mut sm);
        assert_eq!(bits(sm[0]), bits(0.0));
        assert_eq!(bits(sm[1]), bits(0.5));
        assert_eq!(bits(sm[2]), bits(0.0));
        assert_eq!(bits(sm[3]), bits(0.5));
        let mut ls = [0.0; 4];
        log_softmax_f64(&x, &mut ls);
        assert_eq!(bits(ls[0]), bits(f64::NEG_INFINITY));
        assert_eq!(ls[1].to_bits(), QNAN_F64.to_bits());
        assert_eq!(ls[2].to_bits(), QNAN_F64.to_bits());
        assert_eq!(ls[3].to_bits(), QNAN_F64.to_bits());

        let neg = [f64::NEG_INFINITY; 3];
        assert_eq!(bits(logsumexp_f64(&neg)), bits(f64::NEG_INFINITY));
        let mut sm = [0.0; 3];
        let mut ls = [0.0; 3];
        softmax_f64(&neg, &mut sm);
        log_softmax_f64(&neg, &mut ls);
        assert!(sm.iter().all(|v| v.to_bits() == QNAN_F64.to_bits()));
        assert!(ls.iter().all(|v| v.to_bits() == QNAN_F64.to_bits()));

        let y = [f32::INFINITY, -3.0f32];
        let mut o = [0.0f32; 2];
        softmax_f32(&y, &mut o);
        assert_eq!(o[0].to_bits(), 1.0f32.to_bits());
        assert_eq!(o[1].to_bits(), 0.0f32.to_bits());
        log_softmax_f32(&y, &mut o);
        assert_eq!(o[0].to_bits(), QNAN_F32.to_bits());
        assert_eq!(o[1].to_bits(), f32::NEG_INFINITY.to_bits());
    }

    #[test]
    fn equal_inputs_and_large_cancellation() {
        let mut sm = [0.0; 4];
        softmax_f64(&[1.0, 1.0, 1.0, 1.0], &mut sm);
        assert!(sm.iter().all(|v| v.to_bits() == 0.25f64.to_bits()));
        let total = sum_f64(&sm, ReductionMode::StrictSep);
        assert_eq!(bits(total), bits(1.0));

        assert_eq!(
            bits(logsumexp_f64(&[0.0, 0.0])),
            crate::log_pow::ln_f64(2.0).to_bits()
        );
        let mut half = [0.0; 2];
        softmax_f64(&[1e300, 1e300], &mut half);
        assert_eq!(bits(half[0]), bits(0.5));
        assert_eq!(bits(half[1]), bits(0.5));

        let mut zeros = [0.0; 2];
        softmax_f64(&[0.0, -0.0], &mut zeros);
        assert_eq!(bits(zeros[0]), bits(0.5));
        assert_eq!(bits(zeros[1]), bits(0.5));

        let sub = f64::from_bits(1);
        let mut pair = [0.0; 2];
        softmax_f64(&[sub, sub], &mut pair);
        assert_eq!(bits(pair[0]), bits(0.5));
    }

    #[test]
    fn f32_is_one_cast_of_f64() {
        let x = [0.5f32, -1.25, 3.25, f32::from_bits(1), -0.0, 40.0];
        let promoted: Vec<f64> = x.iter().copied().map(f64::from).collect();
        assert_eq!(
            logsumexp_f32(&x).to_bits(),
            (logsumexp_f64(&promoted) as f32).to_bits()
        );
        let mut a = [0.0f32; 6];
        let mut b = vec![0.0; 6];
        softmax_f32(&x, &mut a);
        softmax_f64(&promoted, &mut b);
        log_softmax_f32(&x, &mut a);
        // softmax was overwritten; recompute both for log_softmax.
        softmax_f32(&x, &mut a);
        for (got, via) in a.iter().zip(b.iter()) {
            assert_eq!(got.to_bits(), (*via as f32).to_bits());
        }
        let mut a = [0.0f32; 6];
        let mut b = vec![0.0; 6];
        log_softmax_f32(&x, &mut a);
        log_softmax_f64(&promoted, &mut b);
        for (got, via) in a.iter().zip(b.iter()) {
            assert_eq!(got.to_bits(), (*via as f32).to_bits());
        }
    }

    #[test]
    fn alignment_and_leaf_boundaries() {
        let lengths = [1usize, 3, 4, 63, 64, 65, 256, 257, 4097];
        for &n in &lengths {
            let values: Vec<f64> = (0..n)
                .map(|i| {
                    if i % 19 == 0 {
                        f64::from_bits(1 + (i as u64 % 50))
                    } else {
                        (i as f64) * 0.17 - 4.0
                    }
                })
                .collect();
            let base = logsumexp_f64(&values);
            let mut base_sm = vec![0.0; n];
            let mut base_ls = vec![0.0; n];
            softmax_f64(&values, &mut base_sm);
            log_softmax_f64(&values, &mut base_ls);
            let finite = values.iter().all(|v| v.is_finite());
            if finite {
                let mass = sum_f64(&base_sm, ReductionMode::StrictSep);
                let err = (mass - 1.0).abs();
                assert!(
                    err < (n as f64) * f64::EPSILON * 4.0,
                    "n={n} softmax mass {mass} err {err}"
                );
            }
            for offset in 0..8 {
                let mut big = vec![42.0; n + offset + 5];
                big[offset..offset + n].copy_from_slice(&values);
                let window = &big[offset..offset + n];
                assert_eq!(
                    bits(logsumexp_f64(window)),
                    bits(base),
                    "n={n} off={offset}"
                );
                let mut sm = vec![7.0; n + 4];
                let mut ls = vec![7.0; n + 4];
                softmax_f64(window, &mut sm[2..2 + n]);
                log_softmax_f64(window, &mut ls[3..3 + n]);
                for i in 0..n {
                    assert_eq!(sm[2 + i].to_bits(), base_sm[i].to_bits(), "sm n={n} i={i}");
                    assert_eq!(ls[3 + i].to_bits(), base_ls[i].to_bits(), "ls n={n} i={i}");
                }
            }
            let values32: Vec<f32> = values.iter().map(|v| *v as f32).collect();
            let base32 = logsumexp_f32(&values32);
            for offset in 0..4 {
                let mut big = vec![3.0f32; n + offset];
                big[offset..].copy_from_slice(&values32);
                assert_eq!(
                    logsumexp_f32(&big[offset..]).to_bits(),
                    base32.to_bits(),
                    "f32 n={n} off={offset}"
                );
            }
        }
    }

    #[test]
    fn dd_tree_matches_f64_sum_on_exact_dyadics() {
        for n in [0usize, 1, 3, 4, 63, 64, 65, 130, 257] {
            let vals: Vec<f64> = (0..n).map(|i| (i % 5) as f64 * 0.5).collect();
            let dd: Vec<DD> = vals.iter().copied().map(DD::from_f64).collect();
            assert_eq!(
                sum_dd(&dd).to_f64().to_bits(),
                sum_f64(&vals, ReductionMode::StrictSep).to_bits(),
                "n={n}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "softmax_f64 length mismatch")]
    fn softmax_rejects_length_mismatch() {
        let mut out = [0.0; 2];
        softmax_f64(&[1.0], &mut out);
    }

    #[test]
    #[should_panic(expected = "log_softmax_f32 length mismatch")]
    fn log_softmax_f32_rejects_length_mismatch() {
        let mut out = [0.0f32; 1];
        log_softmax_f32(&[1.0, 2.0], &mut out);
    }
}
