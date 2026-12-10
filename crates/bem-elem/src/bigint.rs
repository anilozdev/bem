//! Minimal big-unsigned arithmetic, used only for Payne–Hanek-style
//! argument reduction of sin/cos (see `trig.rs`) and for computing π to
//! an arbitrary number of bits via Machin's formula. Duplicated by the
//! Python reference with Python's built-in integers where needed.

use crate::dd::{mul_pow2, DD};
use std::cmp::Ordering;

/// Little-endian limbs, trimmed (zero == empty vec).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BigUint {
    pub(crate) limbs: Vec<u64>,
}

impl BigUint {
    pub fn zero() -> BigUint {
        BigUint { limbs: Vec::new() }
    }

    pub fn one() -> BigUint {
        BigUint::from_u64(1)
    }

    pub fn from_u64(v: u64) -> BigUint {
        if v == 0 {
            BigUint::zero()
        } else {
            BigUint { limbs: vec![v] }
        }
    }

    pub(crate) fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    pub fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
        }
    }

    pub fn get_bit(&self, i: usize) -> bool {
        let limb = i / 64;
        if limb >= self.limbs.len() {
            false
        } else {
            (self.limbs[limb] >> (i % 64)) & 1 == 1
        }
    }

    fn set_bit(&mut self, i: usize) {
        let limb = i / 64;
        if limb >= self.limbs.len() {
            self.limbs.resize(limb + 1, 0);
        }
        self.limbs[limb] |= 1u64 << (i % 64);
    }

    /// Low 64 bits.
    pub fn low_u64(&self) -> u64 {
        self.limbs.first().copied().unwrap_or(0)
    }

    pub fn shl(&self, bits: usize) -> BigUint {
        if self.is_zero() {
            return BigUint::zero();
        }
        let limb_shift = bits / 64;
        let bit_shift = bits % 64;
        let mut limbs = vec![0u64; limb_shift];
        if bit_shift == 0 {
            limbs.extend_from_slice(&self.limbs);
        } else {
            let mut carry = 0u64;
            for &l in &self.limbs {
                limbs.push((l << bit_shift) | carry);
                carry = l >> (64 - bit_shift);
            }
            if carry != 0 {
                limbs.push(carry);
            }
        }
        let mut r = BigUint { limbs };
        r.trim();
        r
    }

    pub fn shr(&self, bits: usize) -> BigUint {
        let limb_shift = bits / 64;
        if limb_shift >= self.limbs.len() {
            return BigUint::zero();
        }
        let bit_shift = bits % 64;
        let mut limbs = Vec::with_capacity(self.limbs.len() - limb_shift);
        for i in limb_shift..self.limbs.len() {
            let mut v = self.limbs[i] >> bit_shift;
            if bit_shift != 0 && i + 1 < self.limbs.len() {
                v |= self.limbs[i + 1] << (64 - bit_shift);
            }
            limbs.push(v);
        }
        let mut r = BigUint { limbs };
        r.trim();
        r
    }

    pub fn add(&self, o: &BigUint) -> BigUint {
        let n = self.limbs.len().max(o.limbs.len());
        let mut limbs = Vec::with_capacity(n + 1);
        let mut carry: u128 = 0;
        for i in 0..n {
            let a = self.limbs.get(i).copied().unwrap_or(0) as u128;
            let b = o.limbs.get(i).copied().unwrap_or(0) as u128;
            let s = a + b + carry;
            limbs.push(s as u64);
            carry = s >> 64;
        }
        if carry != 0 {
            limbs.push(carry as u64);
        }
        let mut r = BigUint { limbs };
        r.trim();
        r
    }

    /// `self - o`; requires `self >= o`.
    pub fn sub(&self, o: &BigUint) -> BigUint {
        assert!(self.cmp_mag(o) != Ordering::Less, "BigUint::sub underflow");
        let mut limbs = Vec::with_capacity(self.limbs.len());
        let mut borrow: i128 = 0;
        for (i, &limb) in self.limbs.iter().enumerate() {
            let a = limb as i128;
            let b = o.limbs.get(i).copied().unwrap_or(0) as i128;
            let mut d = a - b - borrow;
            if d < 0 {
                d += 1i128 << 64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            limbs.push(d as u64);
        }
        let mut r = BigUint { limbs };
        r.trim();
        r
    }

    pub fn mul(&self, o: &BigUint) -> BigUint {
        if self.is_zero() || o.is_zero() {
            return BigUint::zero();
        }
        let mut limbs = vec![0u64; self.limbs.len() + o.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry: u128 = 0;
            for (j, &b) in o.limbs.iter().enumerate() {
                let cur = limbs[i + j] as u128 + a as u128 * b as u128 + carry;
                limbs[i + j] = cur as u64;
                carry = cur >> 64;
            }
            let mut idx = i + o.limbs.len();
            while carry != 0 {
                let cur = limbs[idx] as u128 + carry;
                limbs[idx] = cur as u64;
                carry = cur >> 64;
                idx += 1;
            }
        }
        let mut r = BigUint { limbs };
        r.trim();
        r
    }

    pub fn mul_small(&self, m: u64) -> BigUint {
        if m == 0 || self.is_zero() {
            return BigUint::zero();
        }
        let mut limbs = Vec::with_capacity(self.limbs.len() + 1);
        let mut carry: u128 = 0;
        for &l in &self.limbs {
            let cur = l as u128 * m as u128 + carry;
            limbs.push(cur as u64);
            carry = cur >> 64;
        }
        if carry != 0 {
            limbs.push(carry as u64);
        }
        BigUint { limbs }
    }

    pub fn divmod_small(&self, d: u32) -> (BigUint, u32) {
        assert!(d != 0);
        let mut limbs = vec![0u64; self.limbs.len()];
        let mut rem: u128 = 0;
        for i in (0..self.limbs.len()).rev() {
            let cur = (rem << 64) | self.limbs[i] as u128;
            limbs[i] = (cur / d as u128) as u64;
            rem = cur % d as u128;
        }
        let mut q = BigUint { limbs };
        q.trim();
        (q, rem as u32)
    }

    pub fn cmp_mag(&self, o: &BigUint) -> Ordering {
        match self.limbs.len().cmp(&o.limbs.len()) {
            Ordering::Equal => {
                for i in (0..self.limbs.len()).rev() {
                    match self.limbs[i].cmp(&o.limbs[i]) {
                        Ordering::Equal => continue,
                        ord => return ord,
                    }
                }
                Ordering::Equal
            }
            ord => ord,
        }
    }

    /// In-place `self -= o` (requires `self >= o`); same limb arithmetic
    /// as `sub` but without allocating a fresh vector.
    fn sub_assign(&mut self, o: &BigUint) {
        let mut borrow: i128 = 0;
        for (idx, limb) in self.limbs.iter_mut().enumerate() {
            let sub = o.limbs.get(idx).copied().unwrap_or(0) as i128;
            let mut diff = *limb as i128 - sub - borrow;
            if diff < 0 {
                diff += 1i128 << 64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            *limb = diff as u64;
        }
        self.trim();
    }

    /// Bitwise long division. Sizes here are at most a few thousand bits,
    /// so this simple algorithm is comfortably fast enough. The running
    /// remainder is shifted and reduced **in place** (same limb-level
    /// operations, same quotient/remainder bits — just no per-bit heap
    /// allocation, which dominated Payne–Hanek reduction cost).
    /// Division dispatch: base-2^32 Knuth division for operands up
    /// to 384 bits (every f32-origin Payne–Hanek reduction),
    /// bitwise long division otherwise. Identical results either way.
    pub fn divmod(&self, d: &BigUint) -> (BigUint, BigUint) {
        assert!(!d.is_zero(), "division by zero");
        if self.cmp_mag(d) == Ordering::Less {
            return (BigUint::zero(), self.clone());
        }
        let shift = (32 - (d.bit_len() % 32)) % 32;
        if d.bit_len() <= 384 && self.bit_len() + shift <= 512 {
            return self.divmod_base32(d);
        }
        self.divmod_slow(d)
    }

    pub(crate) fn divmod_slow(&self, d: &BigUint) -> (BigUint, BigUint) {
        assert!(!d.is_zero(), "division by zero");
        if self.cmp_mag(d) == Ordering::Less {
            return (BigUint::zero(), self.clone());
        }
        let mut q = BigUint::zero();
        let mut r = BigUint::zero();
        // Process every dividend bit from the top down.
        for i in (0..self.bit_len()).rev() {
            // r = (r << 1) | bit_i(self), in place.
            let mut carry: u64 = if self.get_bit(i) { 1 } else { 0 };
            for limb in r.limbs.iter_mut() {
                let next_carry = *limb >> 63;
                *limb = (*limb << 1) | carry;
                carry = next_carry;
            }
            if carry != 0 {
                r.limbs.push(carry);
            }
            if r.cmp_mag(d) != Ordering::Less {
                r.sub_assign(d);
                q.set_bit(i);
            }
        }
        (q, r)
    }
}

#[derive(Clone)]
struct SignedBig {
    neg: bool,
    mag: BigUint,
}

impl SignedBig {
    fn add_term(&mut self, mag: BigUint, neg: bool) {
        if self.mag.is_zero() {
            self.neg = neg;
            self.mag = mag;
            return;
        }
        if self.neg == neg {
            self.mag = self.mag.add(&mag);
        } else {
            match self.mag.cmp_mag(&mag) {
                Ordering::Greater | Ordering::Equal => {
                    self.mag = self.mag.sub(&mag);
                }
                Ordering::Less => {
                    self.mag = mag.sub(&self.mag);
                    self.neg = neg;
                }
            }
        }
    }
}

/// `atan(1/n) * 2^bits` as a positive magnitude (truncated).
fn atan_inv_scaled(n: u32, bits: usize) -> BigUint {
    let scale = BigUint::one().shl(bits);
    // term_k = (1/n)^(2k+1) * 2^bits, computed by successive small divisions.
    let mut term = scale.divmod_small(n).0;
    let mut sum = SignedBig {
        neg: false,
        mag: term.clone(),
    };
    let n2 = n * n;
    for k in 1..100_000u32 {
        term = term.divmod_small(n2).0;
        if term.is_zero() {
            break;
        }
        let contrib = term.divmod_small(2 * k + 1).0;
        if contrib.is_zero() {
            break;
        }
        // k odd -> subtract, k even -> add.
        sum.add_term(contrib, k % 2 == 1);
    }
    assert!(!sum.neg, "atan series went negative");
    sum.mag
}

/// `floor(pi * 2^bits)` via Machin's formula with guard bits.
pub fn pi_scaled(bits: usize) -> BigUint {
    let guard = 64;
    let a = atan_inv_scaled(5, bits + guard).mul_small(16);
    let b = atan_inv_scaled(239, bits + guard).mul_small(4);
    assert!(a.cmp_mag(&b) == Ordering::Greater);
    a.sub(&b).shr(guard)
}

/// Extract `count` (<= 53) bits of `v` starting at `start`, without
/// allocating (limb reads via `.get()` only).
fn bits_at(v: &BigUint, start: usize, count: usize) -> u64 {
    let limb_idx = start / 64;
    let offset = start % 64;
    let lo = v.limbs.get(limb_idx).copied().unwrap_or(0);
    let mut out = lo >> offset;
    if offset + count > 64 {
        let hi = v.limbs.get(limb_idx + 1).copied().unwrap_or(0);
        out |= hi << (64 - offset);
    }
    if count < 64 {
        out &= (1u64 << count) - 1;
    }
    out
}

/// Top 53 bits of `v` as a normalised integer `T` in `[2^52, 2^53)`,
/// with `v ~ T * 2^(bit_len(v) - 53)` (exact when `bit_len(v) <= 53`
/// up to the left-shift used for normalisation).
fn top53(v: &BigUint) -> u64 {
    let bl = v.bit_len();
    if bl > 53 {
        bits_at(v, bl - 53, 53)
    } else if bl == 0 {
        0
    } else {
        v.low_u64() << (53 - bl)
    }
}

/// Convert `sign * mag * 2^(-scale_bits)` to a double-double by taking
/// the top 53 + next 53 bits, extracted directly from the limbs (no
/// shifted/subtracted temporary big integers). The value is assumed
/// `<= ~pi` in magnitude (argument-reduction residuals), so the f64
/// reconstruction is normal. Bit-identical to the previous
/// shift/subtract formulation: same top-53 and next-53 chunks.
pub fn scaled_to_dd(mag: &BigUint, neg: bool, scale_bits: usize) -> DD {
    if mag.is_zero() {
        return DD::ZERO;
    }
    // Value = T * 2^(bl - 53 - scale_bits), where T is the top-53 integer.
    let bl = mag.bit_len() as i32;
    let scale = scale_bits as i32;
    let hi_val = mul_pow2(top53(mag) as f64, bl - 53 - scale);
    // Remainder below the captured top bits (zero when bl <= 53):
    // its bit length is the highest set bit below position bl-53.
    let lo_val = if bl > 53 {
        let cut = (bl - 53) as usize;
        let mut rbl: Option<usize> = None;
        for idx in (0..cut.div_ceil(64)).rev() {
            let mut limb = mag.limbs.get(idx).copied().unwrap_or(0);
            if idx == (cut - 1) / 64 && !cut.is_multiple_of(64) {
                limb &= (1u64 << (cut % 64)) - 1;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_arithmetic() {
        let a = BigUint::one().shl(100).add(&BigUint::from_u64(12345));
        let b = BigUint::one().shl(64).sub(&BigUint::one());
        let (q, r) = a.divmod(&b);
        assert_eq!(q.mul(&b).add(&r), a);
        assert_eq!(r.cmp_mag(&b), Ordering::Less);
        let (q2, rem2) = a.divmod_small(1_000_000);
        assert_eq!(
            q2.mul_small(1_000_000).add(&BigUint::from_u64(rem2 as u64)),
            a
        );
    }

    #[test]
    fn pi_bits_match_known_hex() {
        // pi*2^256 converted to DD must round to f64 pi, and the hex
        // digits of pi (3.243f6a8885a308d313198a2e03707344a409e69...) must
        // appear in the scaled integer.
        let p = pi_scaled(256);
        let v = scaled_to_dd(&p, false, 256);
        assert_eq!(v.to_f64().to_bits(), std::f64::consts::PI.to_bits());
        // floor(pi * 2^52) = 0x3243f6a8885a30 (first 14 hex digits of pi).
        let window = p.shr(256 - 52).low_u64();
        assert_eq!(window, 0x0032_43f6_a888_5a30_u64);
    }

    #[test]
    fn scaled_to_dd_roundtrip() {
        // 0.3 * 2^200 scaled: 0.3 * 2^64 is 0x4CCCCCCCCCCCCCD (approx).
        let mag = BigUint::from_u64(0x4CCC_CCCC_CCCC_CCCC).shl(136);
        let v = scaled_to_dd(&mag, false, 200);
        assert!((v.to_f64() - 0.3).abs() < 1e-16, "got {}", v.to_f64());
    }
}
