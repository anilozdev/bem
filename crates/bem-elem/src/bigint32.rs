//! Base-2^32 Knuth-style division for operands up to 384 bits.
//!
//! The divisor is normalized (top 32-bit limb ≥ 2^31); each quotient
//! digit is estimated with one hardware u64 division from the top
//! two remainder limbs (error ≤ 2 after normalization), corrected
//! by exact multi-limb compare/subtract, and subtracted exactly.
//! Produces identical quotient/remainder bits to the bitwise
//! `divmod_slow` oracle in `bigint.rs` (verified by test), at a
//! fraction of the operation count: ~13 digit steps instead of
//! ~340 bit steps. Fixed `[u32; 16]` arrays — no allocation.

use crate::bigint::BigUint;
use std::cmp::Ordering;

fn to_array32(b: &BigUint) -> [u32; 16] {
    let mut a = [0u32; 16];
    for (i, limb) in b.limbs.iter().enumerate() {
        if let Some(slot) = a.get_mut(2 * i) {
            *slot = (*limb & 0xFFFF_FFFF) as u32;
        }
        if let Some(slot) = a.get_mut(2 * i + 1) {
            *slot = (limb >> 32) as u32;
        }
    }
    a
}

fn from_array32(a: &[u32; 16]) -> BigUint {
    let mut limbs: Vec<u64> = Vec::with_capacity(8);
    for pair in a.as_chunks::<2>().0.iter() {
        let mut it = pair.iter();
        let lo = it.next().copied().unwrap_or(0) as u64;
        let hi = it.next().copied().unwrap_or(0) as u64;
        limbs.push(lo | (hi << 32));
    }
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
    BigUint { limbs }
}

pub(crate) fn top_index32(a: &[u32; 16]) -> usize {
    let mut idx = 15usize;
    loop {
        if a.get(idx).copied().unwrap_or(0) != 0 || idx == 0 {
            return idx;
        }
        idx -= 1;
    }
}

pub(crate) fn shift_left32(a: &mut [u32; 16], shift: u32) {
    if shift == 0 {
        return;
    }
    let mut out = [0u32; 16];
    for idx in 0..16 {
        let mut v = 0u32;
        if let Some(src) = a.get(idx) {
            v |= src << shift;
        }
        if idx > 0 {
            if let Some(src) = a.get(idx - 1) {
                v |= src >> (32 - shift);
            }
        }
        if let Some(slot) = out.get_mut(idx) {
            *slot = v;
        }
    }
    a.iter_mut().zip(out.iter()).for_each(|(s, v)| *s = *v);
}

pub(crate) fn shift_right32(a: &mut [u32; 16], shift: u32) {
    if shift == 0 {
        return;
    }
    let mut out = [0u32; 16];
    for idx in 0..16 {
        let mut v = 0u32;
        if let Some(src) = a.get(idx) {
            v |= src >> shift;
        }
        if let Some(src) = a.get(idx + 1) {
            v |= src << (32 - shift);
        }
        if let Some(slot) = out.get_mut(idx) {
            *slot = v;
        }
    }
    a.iter_mut().zip(out.iter()).for_each(|(s, v)| *s = *v);
}

impl BigUint {
    /// Base-2^32 division for dividends of at most 448 bits and
    /// divisors of at most 384 bits (post-normalization fits 512).
    /// Caller guarantees `self >= d > 0` and the bit bounds.
    pub(crate) fn divmod_base32(&self, d: &BigUint) -> (BigUint, BigUint) {
        debug_assert!(!d.is_zero() && self.bit_len() <= 512 && d.bit_len() <= 384);
        if self.bit_len() <= 64 {
            let uv = self.limbs.first().copied().unwrap_or(0);
            let dv = d.limbs.first().copied().unwrap_or(0);
            return (BigUint::from_u64(uv / dv), BigUint::from_u64(uv % dv));
        }
        let mut u = to_array32(self);
        let mut v = to_array32(d);
        let v_bits = d.bit_len();
        let shift = if v_bits.is_multiple_of(32) {
            0
        } else {
            (32 - (v_bits % 32)) as u32
        };
        shift_left32(&mut u, shift);
        shift_left32(&mut v, shift);
        let v_top = top_index32(&v);
        let u_top = top_index32(&u);
        let vn1 = v.get(v_top).copied().unwrap_or(0) as u64;
        let mut rem = [0u32; 16];
        let mut quo = [0u32; 16];
        for idx in (0..=u_top).rev() {
            // rem = (rem << 32) | u[idx]
            let limb_in = u.get(idx).copied().unwrap_or(0);
            for j in (0..16).rev() {
                let val = if j == 0 {
                    limb_in
                } else {
                    rem.get(j - 1).copied().unwrap_or(0)
                };
                if let Some(slot) = rem.get_mut(j) {
                    *slot = val;
                }
            }
            let rem_hi = rem.get(v_top + 1).copied().unwrap_or(0) as u64;
            let rem_next = rem.get(v_top).copied().unwrap_or(0) as u64;
            let numer = (rem_hi << 32) | rem_next;
            let mut qhat = (numer / vn1).min(u32::MAX as u64) as u32;
            loop {
                // prod = v * qhat (exact, u64 carries)
                let mut prod = [0u32; 16];
                let mut carry: u64 = 0;
                for (i, limb) in v.iter().enumerate() {
                    let cur = u64::from(*limb) * u64::from(qhat) + carry;
                    if let Some(slot) = prod.get_mut(i) {
                        *slot = cur as u32;
                    }
                    carry = cur >> 32;
                }
                let mut cmp = Ordering::Equal;
                for i in (0..16).rev() {
                    let pv = prod.get(i).copied().unwrap_or(0);
                    let rv = rem.get(i).copied().unwrap_or(0);
                    if pv != rv {
                        cmp = pv.cmp(&rv);
                        break;
                    }
                }
                if cmp != Ordering::Greater {
                    let mut borrow: i64 = 0;
                    for i in 0..16 {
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
        (from_array32(&quo), from_array32(&rem))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn from_limbs(limbs: &[u64]) -> BigUint {
        let mut b = BigUint {
            limbs: limbs.to_vec(),
        };
        b.trim();
        b
    }

    fn rand_limbs(state: &mut u64, n: usize) -> Vec<u64> {
        (0..n)
            .map(|_| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                *state
            })
            .collect()
    }

    #[test]
    fn base32_matches_slow_on_random_operands() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for case in 0..800u32 {
            let dl = 1 + (case as usize % 4); // 1..=4 limbs (<=256 bits)
            let ul = dl + (case as usize % 3); // <=6 limbs (384 bits)
            let d = from_limbs(&rand_limbs(&mut state, dl));
            if d.is_zero() {
                continue;
            }
            let u = from_limbs(&rand_limbs(&mut state, ul));
            if u.cmp_mag(&d) == Ordering::Less {
                continue;
            }
            let (q1, r1) = u.divmod_base32(&d);
            let (q2, r2) = u.divmod_slow(&d);
            assert_eq!(
                (q1, r1),
                (q2, r2),
                "case {case} u={:?} d={:?}",
                u.limbs,
                d.limbs
            );
        }
    }

    #[test]
    fn base32_matches_slow_on_payne_shaped_operands() {
        // Operands exactly as reduce_pi2_payne_hanek constructs them:
        // dividend = mantissa << (w + e - 52), divisor = pi_scaled(w)>>1.
        for &xbits in &[
            0x4629_3E59_398A_08CEu64, // ~1e30 (golden failure case)
            0x40EF_C000_0000_0000,
            0x3FF0_0000_0000_0000,
        ] {
            let x = f64::from_bits(xbits);
            let bits = x.to_bits();
            let e = (((bits >> 52) & 0x7ff) as i32) - 1023;
            let w: usize = (240 + e.max(0)) as usize;
            let mantissa: u64 = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
            let shift = (w as i32 + e - 52) as usize;
            let u = BigUint::from_u64(mantissa).shl(shift);
            let d = crate::bigint::pi_scaled(w).shr(1);
            let (q1, r1) = u.divmod_base32(&d);
            let (q2, r2) = u.divmod_slow(&d);
            assert_eq!((q1, r1), (q2, r2), "xbits={xbits:016x} e={e} w={w}");
        }
        // f32-origin case from the golden failure (promoted to f64).
        let x = f64::from(f32::from_bits(0x7149_F2CA));
        let bits = x.to_bits();
        let e = (((bits >> 52) & 0x7ff) as i32) - 1023;
        let w: usize = (240 + e.max(0)) as usize;
        let mantissa: u64 = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
        let shift = (w as i32 + e - 52) as usize;
        let u = BigUint::from_u64(mantissa).shl(shift);
        let d = crate::bigint::pi_scaled(w).shr(1);
        let (q1, r1) = u.divmod_base32(&d);
        let (q2, r2) = u.divmod_slow(&d);
        assert_eq!((q1, r1), (q2, r2), "f32-origin e={e} w={w}");
    }

    #[test]
    fn base32_edge_cases() {
        let cases: &[(u64, u64)] = &[
            (100, 7),
            (u64::MAX, 1),
            (u64::MAX, u64::MAX),
            (1 << 63, (1 << 63) - 1),
            (0xFFFF_FFFF_FFFF_FFFF, 0x8000_0000_0000_0000),
        ];
        for &(uv, dv) in cases.iter() {
            let u = BigUint::from_u64(uv);
            let d = BigUint::from_u64(dv);
            let (q1, r1) = u.divmod_base32(&d);
            let (q2, r2) = u.divmod_slow(&d);
            assert_eq!((q1, r1), (q2, r2), "u={uv} d={dv}");
        }
    }
}
