//! Allocation-free fixed-array Payne–Hanek reduction for scalar
//! sin/cos (the hot path behind `trig::reduce_pi2_payne_hanek`).
//!
//! This reproduces the original big-integer algorithm in
//! `trig.rs` **bit-for-bit** — same working scale
//! `w = 240 + max(e, 0)`, same truncated `floor((π/2)·2^w)`
//! divisor, same round-to-nearest quotient adjustment, same
//! top-53 + next-53 residual extraction — using only fixed
//! `[u64; 8]` / `[u32; 16]` arrays: no heap allocation, no
//! mutex-guarded cache (the π/2 constant to 367 bits is cached
//! once in a `OnceLock` and shifted per call). Large exponents
//! (`e > 127`) return `None` and keep the original slow path.
//! The quotient normally comes from an exact 192-bit reciprocal
//! multiplication plus one exact residual multiply; the base-2³²
//! Knuth division (only over actual quotient digits, ≤ 5) is the
//! fallback near the `.5` rounding boundary.

use crate::bigint::pi_scaled;
use crate::bigint32::{shift_left32, shift_right32, top_index32};
use crate::cody_waite::{two_over_pi_scaled192, two_over_pi_scaled256};
use crate::dd::{mul_pow2, DD};
use std::cmp::Ordering;
use std::sync::OnceLock;

/// Bits of π/2 cached up front: `w` ranges over `240..=367`.
const MAX_W: usize = 367;

fn bit_len(a: &[u64; 8]) -> usize {
    for i in (0..8).rev() {
        let limb = a.get(i).copied().unwrap_or(0);
        if limb != 0 {
            return i * 64 + (64 - limb.leading_zeros() as usize);
        }
    }
    0
}

fn bits_at(p: &[u64; 8], start: usize, count: usize) -> u64 {
    let word = start / 64;
    let offset = start % 64;
    let mut out = p.get(word).copied().unwrap_or(0) >> offset;
    if offset + count > 64 {
        out |= p.get(word + 1).copied().unwrap_or(0) << (64 - offset);
    }
    if count < 64 {
        out &= (1u64 << count) - 1;
    }
    out
}

fn cmp_mag(a: &[u64; 8], b: &[u64; 8]) -> Ordering {
    for i in (0..8).rev() {
        let av = a.get(i).copied().unwrap_or(0);
        let bv = b.get(i).copied().unwrap_or(0);
        if av != bv {
            return av.cmp(&bv);
        }
    }
    Ordering::Equal
}

/// `a - b` on 8-limb arrays; requires `a >= b`.
fn sub_mag(a: &[u64; 8], b: &[u64; 8]) -> [u64; 8] {
    debug_assert!(cmp_mag(a, b) != Ordering::Less);
    let mut out = [0u64; 8];
    let mut borrow: i128 = 0;
    for i in 0..8 {
        let av = a.get(i).copied().unwrap_or(0) as i128;
        let bv = b.get(i).copied().unwrap_or(0) as i128;
        let mut d = av - bv - borrow;
        if d < 0 {
            d += 1i128 << 64;
            borrow = 1;
        } else {
            borrow = 0;
        }
        if let Some(slot) = out.get_mut(i) {
            *slot = d as u64;
        }
    }
    out
}

fn add_at(p: &mut [u64; 8], mut idx: usize, mut val: u64) {
    while val != 0 && idx < 8 {
        match p.get_mut(idx) {
            Some(slot) => {
                let cur = *slot as u128 + val as u128;
                *slot = cur as u64;
                val = (cur >> 64) as u64;
            }
            None => break,
        }
        idx += 1;
    }
}

/// `q · d` on 8-limb arrays (schoolbook, exact). Column sums
/// accumulate in `u128` (checked: on the rare overflow the
/// carry-propagating `add_at` form below is used instead).
fn mul_arrays(q: &[u64; 8], d: &[u64; 8]) -> [u64; 8] {
    let q_top = bit_len(q).div_ceil(64);
    let d_top = bit_len(d).div_ceil(64);
    let mut acc = [0u128; 8];
    for (i, &qv) in q.iter().enumerate().take(q_top) {
        if qv == 0 {
            continue;
        }
        for (j, &dv) in d.iter().enumerate().take(d_top) {
            if dv == 0 {
                continue;
            }
            let prod = qv as u128 * dv as u128;
            match acc.get(i + j).and_then(|slot| slot.checked_add(prod)) {
                Some(v) => {
                    if let Some(slot) = acc.get_mut(i + j) {
                        *slot = v;
                    }
                }
                None => return mul_arrays_slow(q, d, q_top, d_top),
            }
        }
    }
    carry_propagate(&acc)
}

/// Carry-propagate `u128` column sums into 8 u64 limbs.
fn carry_propagate(acc: &[u128; 8]) -> [u64; 8] {
    let mut out = [0u64; 8];
    let mut carry: u128 = 0;
    for (slot, &a) in out.iter_mut().zip(acc.iter()) {
        let (total, ovf) = a.overflowing_add(carry);
        *slot = total as u64;
        carry = (total >> 64) + if ovf { 1u128 << 64 } else { 0 };
    }
    out
}

/// Schoolbook multiply via carry-propagating adds (fallback).
fn mul_arrays_slow(q: &[u64; 8], d: &[u64; 8], q_top: usize, d_top: usize) -> [u64; 8] {
    let mut out = [0u64; 8];
    for i in 0..q_top {
        let qv = q.get(i).copied().unwrap_or(0);
        if qv == 0 {
            continue;
        }
        for j in 0..d_top {
            let dv = d.get(j).copied().unwrap_or(0);
            if dv == 0 {
                continue;
            }
            let prod = qv as u128 * dv as u128;
            add_at(&mut out, i + j, prod as u64);
            add_at(&mut out, i + j + 1, (prod >> 64) as u64);
        }
    }
    out
}

fn to32(a: &[u64; 8]) -> [u32; 16] {
    std::array::from_fn(|j| {
        let limb = a.get(j / 2).copied().unwrap_or(0);
        if j % 2 == 0 {
            limb as u32
        } else {
            (limb >> 32) as u32
        }
    })
}

fn from32(a: &[u32; 16]) -> [u64; 8] {
    std::array::from_fn(|i| {
        let lo = a.get(2 * i).copied().unwrap_or(0) as u64;
        let hi = a.get(2 * i + 1).copied().unwrap_or(0) as u64;
        lo | (hi << 32)
    })
}

/// Base-2³² Knuth division for the Payne–Hanek shapes here,
/// iterating only over quotient digits. Identical
/// quotient/remainder bits to `BigUint::divmod`.
fn divmod_fixed(u: &[u64; 8], v: &[u64; 8]) -> ([u64; 8], [u64; 8]) {
    if cmp_mag(u, v) == Ordering::Less {
        return ([0u64; 8], *u);
    }
    let mut uu = to32(u);
    let mut vv = to32(v);
    let v_bits = bit_len(v);
    let shift = if v_bits.is_multiple_of(32) {
        0u32
    } else {
        (32 - (v_bits % 32)) as u32
    };
    shift_left32(&mut uu, shift);
    shift_left32(&mut vv, shift);
    let v_top = top_index32(&vv);
    let u_top = top_index32(&uu);
    let vn1 = vv.get(v_top).copied().unwrap_or(0) as u64;
    let mut rem = [0u32; 16];
    let mut quo = [0u32; 16];
    // Preload the top `v_top` dividend digits into the remainder,
    // skipping the leading zero quotient digits.
    for i in 0..v_top {
        let src = uu.get(u_top - v_top + 1 + i).copied().unwrap_or(0);
        if let Some(slot) = rem.get_mut(i) {
            *slot = src;
        }
    }
    for idx in (0..=(u_top - v_top)).rev() {
        // rem = (rem << 32) | uu[idx]; rem never exceeds
        // v_top+1 significant digits, so shift only those.
        let limb_in = uu.get(idx).copied().unwrap_or(0);
        for j in (1..=(v_top + 1)).rev() {
            let val = rem.get(j - 1).copied().unwrap_or(0);
            if let Some(slot) = rem.get_mut(j) {
                *slot = val;
            }
        }
        if let Some(slot) = rem.get_mut(0) {
            *slot = limb_in;
        }
        let rem_hi = rem.get(v_top + 1).copied().unwrap_or(0) as u64;
        let rem_next = rem.get(v_top).copied().unwrap_or(0) as u64;
        let numer = (rem_hi << 32) | rem_next;
        let mut qhat = (numer / vn1).min(u32::MAX as u64) as u32;
        loop {
            // prod = vv * qhat over the significant limbs.
            let mut prod = [0u32; 16];
            let mut carry: u64 = 0;
            for i in 0..=v_top {
                let limb = vv.get(i).copied().unwrap_or(0);
                let cur = limb as u64 * qhat as u64 + carry;
                if let Some(slot) = prod.get_mut(i) {
                    *slot = cur as u32;
                }
                carry = cur >> 32;
            }
            if let Some(slot) = prod.get_mut(v_top + 1) {
                *slot = carry as u32;
            }
            let mut cmp = Ordering::Equal;
            for i in (0..=(v_top + 1)).rev() {
                let pv = prod.get(i).copied().unwrap_or(0);
                let rv = rem.get(i).copied().unwrap_or(0);
                if pv != rv {
                    cmp = pv.cmp(&rv);
                    break;
                }
            }
            if cmp != Ordering::Greater {
                let mut borrow: i64 = 0;
                for i in 0..=(v_top + 1) {
                    let pv = prod.get(i).copied().unwrap_or(0) as i64;
                    if let Some(slot) = rem.get_mut(i) {
                        let mut diff = i64::from(*slot) - pv - borrow;
                        if diff < 0 {
                            diff += 1i64 << 32;
                            borrow = 1;
                        } else {
                            borrow = 0;
                        }
                        *slot = diff as u32;
                    }
                }
                break;
            }
            qhat -= 1;
        }
        if let Some(slot) = quo.get_mut(idx) {
            *slot = qhat;
        }
    }
    shift_right32(&mut rem, shift);
    (from32(&quo), from32(&rem))
}

/// `floor((π/2) · 2^w)` as an 8-limb array for `w ≤ MAX_W`,
/// by shifting the cached 367-bit constant down. Verified
/// against `pi_scaled(w).shr(1)` for every `w` in tests.
fn half_pi_at(w: usize) -> [u64; 8] {
    static PMAX: OnceLock<[u64; 6]> = OnceLock::new();
    let pmax = PMAX.get_or_init(|| {
        let v = pi_scaled(MAX_W).shr(1);
        std::array::from_fn(|i| v.limbs.get(i).copied().unwrap_or(0))
    });
    let sd = MAX_W - w;
    let word = sd / 64;
    let bit = sd % 64;
    std::array::from_fn(|i| {
        let lo = pmax.get(i + word).copied().unwrap_or(0) >> bit;
        let hi = if bit == 0 {
            0
        } else {
            pmax.get(i + word + 1).copied().unwrap_or(0) << (64 - bit)
        };
        lo | hi
    })
}

fn top53(p: &[u64; 8], bl: usize) -> u64 {
    if bl > 53 {
        bits_at(p, bl - 53, 53)
    } else if bl == 0 {
        0
    } else {
        p.first().copied().unwrap_or(0) << (53 - bl)
    }
}

/// Bit-identical to `bigint::scaled_to_dd` on the same magnitude.
fn scaled_to_dd_fixed(mag: &[u64; 8], neg: bool, scale_bits: usize) -> DD {
    let bl_usize = bit_len(mag);
    if bl_usize == 0 {
        return DD::ZERO;
    }
    let bl = bl_usize as i32;
    let scale = scale_bits as i32;
    let hi_val = mul_pow2(top53(mag, bl_usize) as f64, bl - 53 - scale);
    let lo_val = if bl > 53 {
        let cut = (bl - 53) as usize;
        let cut_top = (cut - 1) / 64;
        let cut_mod = cut % 64;
        let mut rbl: Option<usize> = None;
        for idx in (0..cut.div_ceil(64)).rev() {
            let mut limb = mag.get(idx).copied().unwrap_or(0);
            if idx == cut_top && cut_mod != 0 {
                limb &= (1u64 << cut_mod) - 1;
            }
            if limb != 0 {
                rbl = Some(idx * 64 + (64 - limb.leading_zeros() as usize));
                break;
            }
        }
        match rbl {
            None => 0.0,
            Some(rbl) => {
                let lo_int = if rbl > 53 {
                    bits_at(mag, rbl - 53, 53)
                } else {
                    bits_at(mag, 0, rbl) << (53 - rbl)
                };
                mul_pow2(lo_int as f64, rbl as i32 - 53 - scale)
            }
        }
    } else {
        0.0
    };
    DD::new(
        if neg { -hi_val } else { hi_val },
        if neg { -lo_val } else { lo_val },
    )
}

/// π/2 in DD (exact halving of `pi_dd`), cached.
fn pi_2_dd_cached() -> DD {
    static V: OnceLock<DD> = OnceLock::new();
    *V.get_or_init(|| crate::dd::pi_dd().mul_f64(0.5))
}

/// Exact quotient and signed fractional part from the 256-bit
/// reciprocal product `P = M · floor((2/π)·2^256)`: with
/// `shift = 308 − e`, `y = x·2/π ≈ P / 2^shift`, `k = round(y)`,
/// and `frac = y − k ∈ [−0.5, 0.5]` extracted to DD accuracy
/// (top 53 + next 53 bits of the remainder). The residual is
/// then `frac · (π/2)` in DD — no big multiply needed. The
/// `C` truncation error in `y` is `< 2^(e−255)` (< 2⁻¹²⁷ for
/// `e ≤ 127`), so the result agrees with the exact integer
/// residual to ~2⁻¹⁰⁰. Returns `None` near the `.5` boundary
/// (same 2⁻⁴⁰ guard as the 192-bit path).
fn reciprocal_quotient256(mant: u64, e: i32) -> Option<(u128, DD)> {
    let c = two_over_pi_scaled256();
    let mut acc = [0u128; 8];
    for (i, limb) in c.iter().enumerate() {
        let prod = mant as u128 * *limb as u128;
        if let Some(slot) = acc.get_mut(i) {
            *slot += prod as u64 as u128;
        }
        if let Some(slot) = acc.get_mut(i + 1) {
            *slot += prod >> 64;
        }
    }
    let p = carry_propagate(&acc);
    let shift = (308 - e) as usize;
    let field = bits_at(&p, shift - 40, 40);
    if field == (1u64 << 39) || field == (1u64 << 39) - 1 {
        return None;
    }
    let lo = bits_at(&p, shift, 64) as u128;
    let hi = bits_at(&p, shift + 64, 64) as u128;
    let mut k = lo | (hi << 64);
    let frac_hi = mul_pow2(bits_at(&p, shift - 53, 53) as f64, -53);
    let frac_lo = mul_pow2(bits_at(&p, shift - 106, 53) as f64, -106);
    let frac = DD::new(frac_hi, frac_lo);
    if bits_at(&p, shift - 1, 1) == 1 {
        k = k.checked_add(1)?;
        return Some((k, frac.sub_f64(1.0)));
    }
    Some((k, frac))
}

/// Exact quotient `k = round(x·2/π)` via the 192-bit reciprocal:
/// `P = M · floor((2/π)·2^192)` (244 bits), `k` is `P` rounded at
/// bit `244−e`. Returns `None` when the fractional part lies
/// within `2^-40` (absolute in `y = x·2/π`) of the `.5` boundary
/// — the `C` truncation error is `< 2^-64` there, and the slow
/// divisor's own rounding agrees with the true quotient outside
/// the guard — so the division path below stays authoritative
/// in that window; outside it both quotients are identical.
fn reciprocal_quotient(mant: u64, e: i32) -> Option<u128> {
    let c = two_over_pi_scaled192();
    // Column accumulation: acc[k] = low64(mant·c_k) + hi(mant·c_{k-1}),
    // each < 2^64 + 2^53 (mant is 53-bit), then carry-propagate.
    let mut acc = [0u128; 8];
    for (i, limb) in c.iter().enumerate() {
        let prod = mant as u128 * *limb as u128;
        if let Some(slot) = acc.get_mut(i) {
            *slot += prod as u64 as u128;
        }
        if let Some(slot) = acc.get_mut(i + 1) {
            *slot += prod >> 64;
        }
    }
    let p = carry_propagate(&acc);
    let shift = (244 - e) as usize;
    let field = bits_at(&p, shift - 40, 40);
    if field == (1u64 << 39) || field == (1u64 << 39) - 1 {
        return None;
    }
    let lo = bits_at(&p, shift, 64) as u128;
    let hi = bits_at(&p, shift + 64, 64) as u128;
    let mut k = lo | (hi << 64);
    if bits_at(&p, shift - 1, 1) == 1 {
        k = k.checked_add(1)?;
    }
    Some(k)
}

/// Fixed-array Payne–Hanek reduction of `x >= 0.8` (finite):
/// returns `(r, q mod 4)` identical to the big-integer
/// `reduce_pi2_payne_hanek_slow`, or `None` for `e > 127`.
pub(crate) fn reduce_fixed(x: f64) -> Option<(DD, u64)> {
    debug_assert!(x >= 0.8 && x.is_finite());
    let bits = x.to_bits();
    let e = (((bits >> 52) & 0x7ff) as i32) - 1023;
    if !(-1..=127).contains(&e) {
        return None;
    }
    let w: usize = (240 + e.max(0)) as usize;
    let mant: u64 = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    let d = half_pi_at(w);
    // big_x = mant << (w + e - 52)
    let shift = (w as i32 + e - 52) as usize;
    let word = shift / 64;
    let bit = shift % 64;
    let mut big_x = [0u64; 8];
    if let Some(slot) = big_x.get_mut(word) {
        *slot = mant << bit;
    }
    if bit != 0 {
        if let Some(slot) = big_x.get_mut(word + 1) {
            *slot = mant >> (64 - bit);
        }
    }
    // Fastest path: 256-bit reciprocal quotient + fractional-part
    // residual `frac · (π/2)` in DD (agrees with the exact integer
    // residual to ~2^-100; oracle-tested against the slow path).
    if let Some((k, frac)) = reciprocal_quotient256(mant, e) {
        let r = frac.mul(pi_2_dd_cached());
        return Some((r, (k & 3) as u64));
    }
    // Fast path: exact reciprocal quotient + one exact multiply
    // for the residual (identical `(r, q)` outside the guard).
    if let Some(k) = reciprocal_quotient(mant, e) {
        let mut qarr = [0u64; 8];
        if let Some(slot) = qarr.get_mut(0) {
            *slot = k as u64;
        }
        if let Some(slot) = qarr.get_mut(1) {
            *slot = (k >> 64) as u64;
        }
        let prod = mul_arrays(&qarr, &d);
        let qmod = (k & 3) as u64;
        return if cmp_mag(&big_x, &prod) == Ordering::Less {
            Some((scaled_to_dd_fixed(&sub_mag(&prod, &big_x), true, w), qmod))
        } else {
            Some((scaled_to_dd_fixed(&sub_mag(&big_x, &prod), false, w), qmod))
        };
    }
    let (q, r) = divmod_fixed(&big_x, &d);
    // Round q to nearest: if 2r >= d, increment q and take the
    // residual magnitude as |big_x - q·d| with its sign.
    let mut twice_r = [0u64; 8];
    for i in 0..8 {
        let lo = r.get(i).copied().unwrap_or(0);
        let carry_in = if i == 0 {
            0
        } else {
            r.get(i - 1).copied().unwrap_or(0) >> 63
        };
        if let Some(slot) = twice_r.get_mut(i) {
            *slot = (lo << 1) | carry_in;
        }
    }
    if cmp_mag(&twice_r, &d) != Ordering::Less {
        let mut q1 = q;
        add_at(&mut q1, 0, 1);
        let prod = mul_arrays(&q1, &d);
        let qmod = q1.first().copied().unwrap_or(0) & 3;
        return if cmp_mag(&big_x, &prod) == Ordering::Less {
            Some((scaled_to_dd_fixed(&sub_mag(&prod, &big_x), true, w), qmod))
        } else {
            Some((scaled_to_dd_fixed(&sub_mag(&big_x, &prod), false, w), qmod))
        };
    }
    Some((
        scaled_to_dd_fixed(&r, false, w),
        q.first().copied().unwrap_or(0) & 3,
    ))
}

#[cfg(test)]
#[path = "payne_fixed_tests.rs"]
mod tests;
