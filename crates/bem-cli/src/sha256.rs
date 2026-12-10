//! Minimal SHA-256 (FIPS 180-4) over `std` only.
//!
//! The round constants and initial state are *derived* at runtime by
//! exact integer arithmetic — each K entry is the low 32 bits of
//! `floor(cbrt(p) · 2^32)` for the first 64 primes, and each H entry the low
//! 32 bits of `floor(sqrt(p_i) · 2^32)` for the first 8 — so no
//! hand-typed magic tables can diverge from the specification.
//! Verified against the standard test vectors in this module's tests.

use std::sync::OnceLock;

fn isqrt(n: u128) -> u128 {
    let mut lo: u128 = 0;
    let mut hi: u128 = 1 << 36;
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if mid * mid <= n {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn icbrt(n: u128) -> u128 {
    let mut lo: u128 = 0;
    let mut hi: u128 = 1 << 36;
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if mid * mid * mid <= n {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn first_primes(count: usize) -> Vec<u32> {
    let mut primes: Vec<u32> = Vec::with_capacity(count);
    let mut candidate: u32 = 2;
    while primes.len() < count {
        let is_prime = (2..candidate).all(|d| !candidate.is_multiple_of(d));
        if is_prime {
            primes.push(candidate);
        }
        candidate += 1;
    }
    primes
}

fn initial_state() -> &'static [u32; 8] {
    static H: OnceLock<[u32; 8]> = OnceLock::new();
    H.get_or_init(|| {
        let mut state = [0u32; 8];
        for (slot, p) in state.iter_mut().zip(first_primes(8).iter()) {
            *slot = (isqrt(u128::from(*p) << 64) & 0xFFFF_FFFF) as u32;
        }
        state
    })
}

fn round_constants() -> &'static [u32] {
    static K: OnceLock<Vec<u32>> = OnceLock::new();
    K.get_or_init(|| {
        first_primes(64)
            .iter()
            .map(|p| (icbrt(u128::from(*p) << 96) & 0xFFFF_FFFF) as u32)
            .collect()
    })
}

/// Streaming SHA-256 hasher.
pub(crate) struct Sha256 {
    state: [u32; 8],
    buffer: Vec<u8>,
    total_len: u64,
}

impl Sha256 {
    pub(crate) fn new() -> Sha256 {
        Sha256 {
            state: *initial_state(),
            buffer: Vec::with_capacity(64),
            total_len: 0,
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if !self.buffer.is_empty() {
            let take = (64 - self.buffer.len()).min(data.len());
            let (fill, rest) = data.split_at(take);
            self.buffer.extend_from_slice(fill);
            data = rest;
            if self.buffer.len() == 64 {
                let block = std::mem::take(&mut self.buffer);
                process_block(&mut self.state, &block);
            }
        }
        let (blocks, remainder) = data.as_chunks::<64>();
        for block in blocks.iter() {
            process_block(&mut self.state, block);
        }
        self.buffer.extend_from_slice(remainder);
    }

    pub(crate) fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buffer.len() != 56 {
            // Buffer holds <64 bytes here; update() flushes full blocks,
            // after which filling resumes toward 56 in the next block.
            self.update(&[0]);
        }
        let len_bytes = bit_len.to_be_bytes();
        self.update(&len_bytes);
        debug_assert!(self.buffer.is_empty());
        self.state
            .iter()
            .flat_map(|w| w.to_be_bytes())
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}

fn process_block(state: &mut [u32; 8], block: &[u8]) {
    let mut w: Vec<u32> = Vec::with_capacity(64);
    for chunk in block.as_chunks::<4>().0.iter() {
        w.push(chunk.iter().fold(0u32, |acc, b| (acc << 8) | u32::from(*b)));
    }
    let ks = round_constants();
    for i in 16..64 {
        let w15 = w.get(i - 15).copied().unwrap_or(0);
        let w2 = w.get(i - 2).copied().unwrap_or(0);
        let w16 = w.get(i - 16).copied().unwrap_or(0);
        let w7 = w.get(i - 7).copied().unwrap_or(0);
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        w.push(w16.wrapping_add(s0).wrapping_add(w7).wrapping_add(s1));
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(ks.get(i).copied().unwrap_or(0))
            .wrapping_add(w.get(i).copied().unwrap_or(0));
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    let updated = [a, b, c, d, e, f, g, h];
    for (slot, value) in state.iter_mut().zip(updated.iter()) {
        *slot = slot.wrapping_add(*value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        h.finalize_hex()
    }

    #[test]
    fn empty_and_abc_vectors() {
        assert_eq!(
            digest(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            digest(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn multi_block_vector() {
        // FIPS 180-4 example: 56-byte message (padding boundary case).
        assert_eq!(
            digest(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // One million 'a' characters (long multi-block stream).
        let mut h = Sha256::new();
        let chunk = [b'a'; 1000];
        for _ in 0..1000 {
            h.update(&chunk);
        }
        assert_eq!(
            h.finalize_hex(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn incremental_updates_match_whole() {
        let data: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        let whole = digest(&data);
        let mut h = Sha256::new();
        for piece in data.chunks(7) {
            h.update(piece);
        }
        assert_eq!(h.finalize_hex(), whole);
    }

    #[test]
    fn derived_constants_match_spec_prefix() {
        // H0 = frac(sqrt(2))·2^32 low word, K0 = frac(cbrt(2))·2^32.
        assert_eq!(initial_state().first(), Some(&0x6A09E667));
        assert_eq!(round_constants().first(), Some(&0x428A2F98));
        assert_eq!(round_constants().len(), 64);
        assert_eq!(
            *initial_state(),
            [
                0x6A09_E667,
                0xBB67_AE85,
                0x3C6E_F372,
                0xA54F_F53A,
                0x510E_527F,
                0x9B05_688C,
                0x1F83_D9AB,
                0x5BE0_CD19,
            ]
        );
        let ks = round_constants();
        assert_eq!(ks.get(1), Some(&0x7137_4491));
        assert_eq!(ks.get(2), Some(&0xB5C0_FBCF));
        assert_eq!(ks.get(3), Some(&0xE9B5_DBA5));
        assert_eq!(ks.get(15), Some(&0xC19B_F174));
        assert_eq!(ks.get(63), Some(&0xC671_78F2));
    }
}
