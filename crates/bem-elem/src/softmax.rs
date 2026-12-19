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
use std::cell::RefCell;

/// Leaf size. This is `bem_core`'s `LEAF_BLOCK`; that constant is not
/// re-exported, and the accumulator here is a double-double rather than
/// `sum_f64`.
const LEAF_BLOCK: usize = 64;

/// Quiet NaN this kernel manufactures (inf − inf, all `-∞` softmax).
const QNAN_F64: f64 = f64::from_bits(0x7ff8_0000_0000_0000);
const QNAN_F32: f32 = f32::from_bits(0x7fc0_0000);

enum Scan {
    Empty,
    Nan(f64),
    /// One or more `+∞` and no NaN. `count` is the number of `+∞`.
    PosInf {
        count: usize,
    },
    /// Every element is `-∞`.
    NegInf,
    Finite {
        max: f64,
    },
}

/// `v == m` → exact `1`; non-finite → `0`; otherwise `exp(v - m)` in DD.
#[inline]
pub(crate) fn shifted_exp(v: f64, m: f64) -> DD {
    // `==` treats `+0` and `-0` as the same maximum. `exp(0) = 1`.
    if v == m {
        return DD::ONE;
    }
    if !v.is_finite() {
        return DD::ZERO;
    }
    exp_dd(DD::from_f64(v).sub_f64(m))
}

thread_local! {
    static EXPS: RefCell<Vec<DD>> = const { RefCell::new(Vec::new()) };
    static PARTIALS: RefCell<Vec<DD>> = const { RefCell::new(Vec::new()) };
}

fn scan_f64(x: &[f64]) -> Scan {
    if x.is_empty() {
        return Scan::Empty;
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
        return Scan::Nan(payload);
    }
    if inf_count > 0 {
        return Scan::PosInf { count: inf_count };
    }
    if m.is_infinite() {
        return Scan::NegInf;
    }
    Scan::Finite { max: m }
}

fn fill_shifted_exps_f64(x: &[f64], m: f64, out: &mut [DD]) {
    debug_assert_eq!(x.len(), out.len());
    // Four-wide `exp_dd` matching scalar reduction, series, turn table,
    // and `mul_pow2` scale, including the runtime FMA/Dekker product.
    // Softmax keeps the DD pair. The AVX-512 `exp8_dd512` core is
    // bit-identical after `to_f64`, but its `lo` limb can differ, so
    // every tier uses this exact batch (AVX-512 still selects FMA).
    let (in_full, in_rem) = x.as_chunks::<4>();
    let (out_full, out_rem) = out.as_chunks_mut::<4>();
    for (inp, outp) in in_full.iter().zip(out_full.iter_mut()) {
        let args = [
            shifted_arg(inp.first().copied().unwrap_or(0.0), m),
            shifted_arg(inp.get(1).copied().unwrap_or(0.0), m),
            shifted_arg(inp.get(2).copied().unwrap_or(0.0), m),
            shifted_arg(inp.get(3).copied().unwrap_or(0.0), m),
        ];
        crate::batch_exp::exp_dd_batch(&args, outp);
        // Specials overwrite the batch exp, matching scalar `shifted_exp`.
        for lane in 0..4 {
            let v = inp.get(lane).copied().unwrap_or(0.0);
            if let Some(slot) = outp.get_mut(lane) {
                if v == m || !v.is_finite() {
                    *slot = shifted_exp(v, m);
                }
            }
        }
    }
    for (v, slot) in in_rem.iter().zip(out_rem.iter_mut()) {
        *slot = shifted_exp(*v, m);
    }
}

fn shifted_arg(v: f64, m: f64) -> DD {
    if v == m || !v.is_finite() {
        DD::ZERO
    } else {
        DD::from_f64(v).sub_f64(m)
    }
}

fn leaf_sum(values: &[DD]) -> DD {
    let mut lanes = [DD::ZERO; 4];
    for (i, v) in values.iter().enumerate() {
        let lane = i % 4;
        lanes[lane] = lanes[lane].add(*v);
    }
    lanes[0].add(lanes[1]).add(lanes[2].add(lanes[3]))
}

fn combine_partials(partials: &mut [DD]) -> DD {
    let mut len = partials.len();
    if len == 0 {
        return DD::ZERO;
    }
    while len > 1 {
        let mut write = 0usize;
        let mut read = 0usize;
        while read < len {
            let value = if read + 1 < len {
                let a = partials.get(read).copied().unwrap_or(DD::ZERO);
                let b = partials.get(read + 1).copied().unwrap_or(DD::ZERO);
                read += 2;
                a.add(b)
            } else {
                let v = partials.get(read).copied().unwrap_or(DD::ZERO);
                read += 1;
                v
            };
            if let Some(slot) = partials.get_mut(write) {
                *slot = value;
            }
            write += 1;
        }
        len = write;
    }
    partials.first().copied().unwrap_or(DD::ZERO)
}

fn sum_dd(values: &[DD]) -> DD {
    if values.is_empty() {
        return DD::ZERO;
    }
    PARTIALS.with(|cell| {
        let mut partials = cell.borrow_mut();
        partials.clear();
        for leaf in values.chunks(LEAF_BLOCK) {
            partials.push(leaf_sum(leaf));
        }
        combine_partials(&mut partials)
    })
}

fn lse_from_sum(m: f64, sum: DD) -> DD {
    // Exact identity: ln(1) = 0. Skipping ln avoids a residual that
    // would move a single finite element off its own bits. `-0 + (+0)`
    // is `+0`, so a zero maximum does not keep a minus sign.
    if sum.hi == 1.0 && sum.lo == 0.0 {
        if m == 0.0 {
            DD::ZERO
        } else {
            DD::from_f64(m)
        }
    } else {
        DD::from_f64(m).add(ln_dd(sum))
    }
}

fn with_exps<R>(n: usize, f: impl FnOnce(&mut [DD]) -> R) -> R {
    EXPS.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < n {
            buf.resize(n, DD::ZERO);
        }
        match buf.get_mut(..n) {
            Some(slice) => f(slice),
            None => {
                buf.resize(n, DD::ZERO);
                f(buf.as_mut_slice())
            }
        }
    })
}

fn finite_sum_and_lse_f64(x: &[f64], m: f64) -> (DD, DD) {
    with_exps(x.len(), |exps| {
        fill_shifted_exps_f64(x, m, exps);
        let sum = sum_dd(exps);
        (sum, lse_from_sum(m, sum))
    })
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
    match scan_f64(x) {
        Scan::Empty | Scan::NegInf => f64::NEG_INFINITY,
        Scan::Nan(payload) => payload,
        Scan::PosInf { .. } => f64::INFINITY,
        Scan::Finite { max } => finite_sum_and_lse_f64(x, max).1.to_f64(),
    }
}

fn scan_f32_as_f64(x: &[f32]) -> Scan {
    if x.is_empty() {
        return Scan::Empty;
    }
    let mut nan = None;
    let mut inf_count = 0usize;
    let mut m = f64::NEG_INFINITY;
    for &v32 in x {
        let v = f64::from(v32);
        if v32.is_nan() {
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
        return Scan::Nan(payload);
    }
    if inf_count > 0 {
        return Scan::PosInf { count: inf_count };
    }
    if m.is_infinite() {
        return Scan::NegInf;
    }
    Scan::Finite { max: m }
}

fn fill_shifted_exps_f32(x: &[f32], m: f64, out: &mut [DD]) {
    debug_assert_eq!(x.len(), out.len());
    // Promote into a stack tile so the f64 batch kernel can run
    // without a heap `promoted` buffer.
    let mut tile = [0.0f64; 64];
    let mut i = 0usize;
    while i < x.len() {
        let n = (x.len() - i).min(64);
        for k in 0..n {
            if let (Some(src), Some(dst)) = (x.get(i + k), tile.get_mut(k)) {
                *dst = f64::from(*src);
            }
        }
        if let (Some(xin), Some(out_tile)) = (tile.get(..n), out.get_mut(i..i + n)) {
            fill_shifted_exps_f64(xin, m, out_tile);
        }
        i += n;
    }
}

fn finite_sum_and_lse_f32(x: &[f32], m: f64) -> (DD, DD) {
    with_exps(x.len(), |exps| {
        fill_shifted_exps_f32(x, m, exps);
        let sum = sum_dd(exps);
        (sum, lse_from_sum(m, sum))
    })
}

/// f32 [`logsumexp_f64`] after one promotion, one cast. See the module docs.
pub fn logsumexp_f32(x: &[f32]) -> f32 {
    if let Some(payload) = x.iter().copied().find(|v| v.is_nan()) {
        return payload;
    }
    match scan_f32_as_f64(x) {
        Scan::Empty | Scan::NegInf => f32::NEG_INFINITY,
        Scan::Nan(_) => QNAN_F32,
        Scan::PosInf { .. } => f32::INFINITY,
        Scan::Finite { max } => cast_f32(finite_sum_and_lse_f32(x, max).1.to_f64()),
    }
}

fn write_softmax_f64(x: &[f64], out: &mut [f64]) {
    match scan_f64(x) {
        Scan::Empty => {}
        Scan::Nan(payload) => out.fill(payload),
        Scan::NegInf => out.fill(QNAN_F64),
        Scan::PosInf { count } => {
            let share = 1.0 / (count as f64);
            // Snapshot the `+∞` mask first so `out` may alias `x`.
            let mut infs = [false; 64];
            let mut i = 0usize;
            while i < x.len() {
                let n = (x.len() - i).min(64);
                for k in 0..n {
                    if let (Some(&v), Some(slot)) = (x.get(i + k), infs.get_mut(k)) {
                        *slot = v.is_infinite() && v.is_sign_positive();
                    }
                }
                for k in 0..n {
                    if let (Some(slot), Some(&is_inf)) = (out.get_mut(i + k), infs.get(k)) {
                        *slot = if is_inf { share } else { 0.0 };
                    }
                }
                i += n;
            }
        }
        Scan::Finite { max } => {
            with_exps(x.len(), |exps| {
                fill_shifted_exps_f64(x, max, exps);
                let sum = sum_dd(exps);
                for (slot, e) in out.iter_mut().zip(exps.iter()) {
                    *slot = e.div(sum).to_f64();
                }
            });
        }
    }
}

fn write_log_softmax_f64(x: &[f64], out: &mut [f64]) {
    match scan_f64(x) {
        Scan::Empty => {}
        Scan::Nan(payload) => out.fill(payload),
        Scan::NegInf => out.fill(QNAN_F64),
        Scan::PosInf { .. } => {
            let mut finite = [false; 64];
            let mut i = 0usize;
            while i < x.len() {
                let n = (x.len() - i).min(64);
                for k in 0..n {
                    if let (Some(&v), Some(slot)) = (x.get(i + k), finite.get_mut(k)) {
                        *slot = v.is_finite();
                    }
                }
                for k in 0..n {
                    if let (Some(slot), Some(&is_fin)) = (out.get_mut(i + k), finite.get(k)) {
                        *slot = if is_fin { f64::NEG_INFINITY } else { QNAN_F64 };
                    }
                }
                i += n;
            }
        }
        Scan::Finite { max } => {
            let lse = finite_sum_and_lse_f64(x, max).1;
            // All reads of `x` for the sum finished above. Copy the
            // inputs, then store, so `out` may alias `x`.
            let mut tile = [0.0f64; 64];
            let mut i = 0usize;
            while i < x.len() {
                let n = (x.len() - i).min(64);
                for k in 0..n {
                    if let (Some(&v), Some(dst)) = (x.get(i + k), tile.get_mut(k)) {
                        *dst = v;
                    }
                }
                for k in 0..n {
                    if let (Some(slot), Some(&v)) = (out.get_mut(i + k), tile.get(k)) {
                        *slot = DD::from_f64(v).sub(lse).to_f64();
                    }
                }
                i += n;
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
    write_softmax_f64(x, out);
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
    match scan_f32_as_f64(x) {
        Scan::Empty => {}
        Scan::Nan(_) => out.fill(QNAN_F32),
        Scan::NegInf => out.fill(QNAN_F32),
        Scan::PosInf { count } => {
            let share = cast_f32(1.0 / (count as f64));
            // Snapshot the `+∞` mask first so `out` may alias `x`.
            let mut infs = [false; 64];
            let mut i = 0usize;
            while i < x.len() {
                let n = (x.len() - i).min(64);
                for k in 0..n {
                    if let (Some(&v), Some(slot)) = (x.get(i + k), infs.get_mut(k)) {
                        *slot = v.is_infinite() && v.is_sign_positive();
                    }
                }
                for k in 0..n {
                    if let (Some(slot), Some(&is_inf)) = (out.get_mut(i + k), infs.get(k)) {
                        *slot = if is_inf { share } else { 0.0 };
                    }
                }
                i += n;
            }
        }
        Scan::Finite { max } => {
            with_exps(x.len(), |exps| {
                fill_shifted_exps_f32(x, max, exps);
                let sum = sum_dd(exps);
                for (slot, e) in out.iter_mut().zip(exps.iter()) {
                    *slot = cast_f32(e.div(sum).to_f64());
                }
            });
        }
    }
}

/// `x_i - logsumexp(x)` in double-double, one rounding. See the module docs.
///
/// # Panics
/// Panics if `x` and `out` have different lengths.
pub fn log_softmax_f64(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len(), "log_softmax_f64 length mismatch");
    write_log_softmax_f64(x, out);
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
    match scan_f32_as_f64(x) {
        Scan::Empty => {}
        Scan::Nan(_) => out.fill(QNAN_F32),
        Scan::NegInf => out.fill(QNAN_F32),
        Scan::PosInf { .. } => {
            let mut finite = [false; 64];
            let mut i = 0usize;
            while i < x.len() {
                let n = (x.len() - i).min(64);
                for k in 0..n {
                    if let (Some(&v), Some(slot)) = (x.get(i + k), finite.get_mut(k)) {
                        *slot = v.is_finite();
                    }
                }
                for k in 0..n {
                    if let (Some(slot), Some(&is_fin)) = (out.get_mut(i + k), finite.get(k)) {
                        *slot = if is_fin { f32::NEG_INFINITY } else { QNAN_F32 };
                    }
                }
                i += n;
            }
        }
        Scan::Finite { max } => {
            let lse = finite_sum_and_lse_f32(x, max).1;
            // All reads of `x` for the sum finished above. Copy the
            // inputs, then store, so `out` may alias `x`.
            let mut tile = [0.0f32; 64];
            let mut i = 0usize;
            while i < x.len() {
                let n = (x.len() - i).min(64);
                for k in 0..n {
                    if let (Some(&v), Some(dst)) = (x.get(i + k), tile.get_mut(k)) {
                        *dst = v;
                    }
                }
                for k in 0..n {
                    if let (Some(slot), Some(&v)) = (out.get_mut(i + k), tile.get(k)) {
                        *slot = cast_f32(DD::from_f64(f64::from(v)).sub(lse).to_f64());
                    }
                }
                i += n;
            }
        }
    }
}

/// Original scalar `prepare` kept as the bit-identity oracle.
#[cfg(test)]
mod oracle {
    use super::*;

    pub(super) enum Prepared {
        Empty,
        Nan(f64),
        PosInf { count: usize },
        NegInf,
        Finite { exps: Vec<DD>, sum: DD, lse: DD },
    }

    fn sum_dd_alloc(values: &[DD]) -> DD {
        if values.is_empty() {
            return DD::ZERO;
        }
        let mut partials: Vec<DD> = values.chunks(LEAF_BLOCK).map(leaf_sum).collect();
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

    pub(super) fn prepare(x: &[f64]) -> Prepared {
        match scan_f64(x) {
            Scan::Empty => Prepared::Empty,
            Scan::Nan(payload) => Prepared::Nan(payload),
            Scan::PosInf { count } => Prepared::PosInf { count },
            Scan::NegInf => Prepared::NegInf,
            Scan::Finite { max } => {
                let exps: Vec<DD> = x.iter().copied().map(|v| shifted_exp(v, max)).collect();
                let sum = sum_dd_alloc(&exps);
                Prepared::Finite {
                    exps,
                    sum,
                    lse: lse_from_sum(max, sum),
                }
            }
        }
    }

    pub(super) fn logsumexp_f64(x: &[f64]) -> f64 {
        match prepare(x) {
            Prepared::Empty | Prepared::NegInf => f64::NEG_INFINITY,
            Prepared::Nan(payload) => payload,
            Prepared::PosInf { .. } => f64::INFINITY,
            Prepared::Finite { lse, .. } => lse.to_f64(),
        }
    }

    pub(super) fn softmax_f64(x: &[f64], out: &mut [f64]) {
        match prepare(x) {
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

    pub(super) fn log_softmax_f64(x: &[f64], out: &mut [f64]) {
        match prepare(x) {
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

    fn assert_same_f64(got: f64, want: f64, ctx: &str) {
        if got.is_nan() && want.is_nan() {
            assert_eq!(got.to_bits(), want.to_bits(), "{ctx}");
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "{ctx}: {got} vs {want}");
        }
    }

    fn check_against_oracle(x: &[f64], tag: &str) {
        let n = x.len();
        assert_same_f64(
            logsumexp_f64(x),
            oracle::logsumexp_f64(x),
            &format!("{tag} logsumexp n={n}"),
        );
        let mut got_sm = vec![0.0; n];
        let mut want_sm = vec![0.0; n];
        let mut got_ls = vec![0.0; n];
        let mut want_ls = vec![0.0; n];
        softmax_f64(x, &mut got_sm);
        oracle::softmax_f64(x, &mut want_sm);
        log_softmax_f64(x, &mut got_ls);
        oracle::log_softmax_f64(x, &mut want_ls);
        for i in 0..n {
            assert_eq!(
                got_sm[i].to_bits(),
                want_sm[i].to_bits(),
                "{tag} softmax n={n} i={i}"
            );
            assert_eq!(
                got_ls[i].to_bits(),
                want_ls[i].to_bits(),
                "{tag} log_softmax n={n} i={i}"
            );
        }
        let x32: Vec<f32> = x.iter().map(|v| *v as f32).collect();
        let promoted: Vec<f64> = x32.iter().copied().map(f64::from).collect();
        assert_eq!(
            logsumexp_f32(&x32).to_bits(),
            (oracle::logsumexp_f64(&promoted) as f32).to_bits(),
            "{tag} logsumexp_f32 n={n}"
        );
        let mut got32 = vec![0.0f32; n];
        let mut want64 = vec![0.0; n];
        softmax_f32(&x32, &mut got32);
        oracle::softmax_f64(&promoted, &mut want64);
        for i in 0..n {
            let want = if want64[i].is_nan() {
                QNAN_F32
            } else {
                want64[i] as f32
            };
            assert_eq!(
                got32[i].to_bits(),
                want.to_bits(),
                "{tag} softmax_f32 n={n} i={i}"
            );
        }
        log_softmax_f32(&x32, &mut got32);
        oracle::log_softmax_f64(&promoted, &mut want64);
        for i in 0..n {
            let want = if want64[i].is_nan() {
                QNAN_F32
            } else {
                want64[i] as f32
            };
            assert_eq!(
                got32[i].to_bits(),
                want.to_bits(),
                "{tag} log_softmax_f32 n={n} i={i}"
            );
        }
    }

    #[test]
    fn batched_matches_scalar_oracle_lengths_0_to_300() {
        for n in 0..=300 {
            let values: Vec<f64> = (0..n)
                .map(|i| {
                    if i % 17 == 0 {
                        f64::from_bits(1 + (i as u64 % 40))
                    } else {
                        (i as f64) * 0.13 - 3.5
                    }
                })
                .collect();
            check_against_oracle(&values, "ramp");
        }
    }

    #[test]
    fn batched_matches_scalar_oracle_specials_and_spreads() {
        let payload = f64::from_bits(0x7ff8_0000_0000_1234);
        let cases: [&[f64]; 12] = [
            &[],
            &[0.0, -0.0],
            &[-0.0],
            &[payload, 1.0, f64::INFINITY],
            &[f64::INFINITY, 1.0, f64::NEG_INFINITY, f64::INFINITY],
            &[f64::NEG_INFINITY; 5],
            &[1.0, 1.0, 1.0, 1.0],
            &[0.0, -800.0, -745.0, -708.0, -1.0],
            &[1000.0, 0.0, -1000.0],
            &[f64::MAX, f64::MAX, -f64::MAX],
            &[f64::from_bits(1), f64::from_bits(2), 0.0],
            &[f64::MIN_POSITIVE, -f64::MIN_POSITIVE, 0.0, -0.0],
        ];
        for (i, case) in cases.iter().enumerate() {
            check_against_oracle(case, &format!("special{i}"));
        }
        for n in [63usize, 64, 65, 127, 128, 129] {
            let mut spread = vec![0.0; n];
            if let Some(first) = spread.first_mut() {
                *first = 0.0;
            }
            for (i, slot) in spread.iter_mut().enumerate().skip(1) {
                *slot = -720.0 - (i as f64) * 0.5;
            }
            check_against_oracle(&spread, "underflow");
        }
    }

    #[test]
    fn shifted_exp_batch_matches_scalar_pairs() {
        for n in 0..=300 {
            let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.07 - 4.0).collect();
            if x.is_empty() {
                continue;
            }
            let m = x
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });
            let mut got = vec![DD::ZERO; n];
            fill_shifted_exps_f64(&x, m, &mut got);
            for (i, (&v, e)) in x.iter().zip(got.iter()).enumerate() {
                let want = shifted_exp(v, m);
                assert_eq!(e.hi.to_bits(), want.hi.to_bits(), "hi n={n} i={i}");
                assert_eq!(e.lo.to_bits(), want.lo.to_bits(), "lo n={n} i={i}");
            }
        }
        let mut under = vec![0.0; 80];
        for (i, slot) in under.iter_mut().enumerate().skip(1) {
            *slot = -700.0 - (i as f64);
        }
        let mut got = vec![DD::ZERO; under.len()];
        fill_shifted_exps_f64(&under, 0.0, &mut got);
        for (i, (&v, e)) in under.iter().zip(got.iter()).enumerate() {
            let want = shifted_exp(v, 0.0);
            assert_eq!(e.hi.to_bits(), want.hi.to_bits(), "under hi i={i}");
            assert_eq!(e.lo.to_bits(), want.lo.to_bits(), "under lo i={i}");
        }
    }

    #[test]
    fn disjoint_outputs_match_for_long_tiles() {
        // In-place aliasing is covered by the FFI test
        // `softmax_ffi_null_empty_and_alias`. This checks `n = 70`
        // (`+∞` tiles longer than 64) against a second output buffer.
        let mut finite: Vec<f64> = (0..70).map(|i| (i as f64) * 0.11 - 2.0).collect();
        finite[3] = -0.0;
        let mut infs = vec![1.0f64; 70];
        infs[0] = f64::INFINITY;
        infs[64] = f64::INFINITY;
        infs[10] = f64::NEG_INFINITY;
        for x in [&finite, &infs] {
            let n = x.len();
            let mut sm_sep = vec![0.0; n];
            let mut ls_sep = vec![0.0; n];
            softmax_f64(x, &mut sm_sep);
            log_softmax_f64(x, &mut ls_sep);
            let mut sm_alias = x.clone();
            let mut ls_alias = x.clone();
            softmax_f64(x, &mut sm_alias);
            log_softmax_f64(x, &mut ls_alias);
            for i in 0..n {
                assert_eq!(sm_alias[i].to_bits(), sm_sep[i].to_bits(), "sm i={i}");
                assert_eq!(ls_alias[i].to_bits(), ls_sep[i].to_bits(), "ls i={i}");
            }
            let x32: Vec<f32> = x.iter().map(|v| *v as f32).collect();
            let mut sm32 = vec![0.0f32; n];
            let mut ls32 = vec![0.0f32; n];
            softmax_f32(&x32, &mut sm32);
            log_softmax_f32(&x32, &mut ls32);
            let mut sm32_copy = x32.clone();
            let mut ls32_copy = x32.clone();
            softmax_f32(&x32, &mut sm32_copy);
            log_softmax_f32(&x32, &mut ls32_copy);
            for i in 0..n {
                assert_eq!(sm32_copy[i].to_bits(), sm32[i].to_bits(), "sm32 i={i}");
                assert_eq!(ls32_copy[i].to_bits(), ls32[i].to_bits(), "ls32 i={i}");
            }
        }
    }
}
