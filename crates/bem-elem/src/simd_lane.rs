//! Shared 2-/4-lane batch kernels for AVX2+FMA and NEON.
//!
//! Each lane executes the same IEEE-754 operation sequence as the
//! AVX-512 batch kernels (and therefore as the scalar path after
//! `to_f64`). AVX-512-only operations are expressed with portable
//! equivalents: magic-number ties-to-even rounding, `mul_pow2` for
//! power-of-two scaling, and scalar table loads.
//!
//! Crate root is `#![deny(unsafe_code)]`; this module is allowed
//! because the lane trait methods are SIMD loads/stores.

#![allow(unsafe_code)]

use crate::cody_waite::{
    pi2_limbs, pi2_limbs26, two_over_pi_dd, two_over_pi_scaled192, FAST_PATH_MAX, GUARD_R_HI,
    R_HI_MAX,
};
use crate::dd::{inv_ln2_dd, ln2_dd, mul_pow2, DD};
use crate::erf::{erf_factor, erf_pos_coeffs, erf_pos_deriv_coeffs};
use crate::exp::{exp_f64, factorial_reciprocals, ln2_16384_dd, turns_16384};
use crate::log_pow::{ln_f64, odd_deriv_coeffs, odd_reciprocals};
use crate::trig::{cos_f64, erf_f64, sin_f64};
use crate::trig_series::{cos_coeffs, cos_deriv_coeffs, sin_coeffs, sin_deriv_coeffs, trig_deg};

const SQRT2: f64 = std::f64::consts::SQRT_2;
const MAGIC: f64 = 4_503_599_627_370_496.0; // 2^52

/// Packed f64 lanes. `WIDTH` is 4 (AVX2) or 2 (NEON). Extracted
/// arrays are length 4; lanes `WIDTH..4` are unused.
pub(crate) trait SimdF64: Copy {
    const WIDTH: usize;

    unsafe fn splat(x: f64) -> Self;
    unsafe fn loadu(ptr: *const f64) -> Self;
    unsafe fn storeu(self, ptr: *mut f64);
    unsafe fn add(self, o: Self) -> Self;
    unsafe fn sub(self, o: Self) -> Self;
    unsafe fn mul(self, o: Self) -> Self;
    unsafe fn div(self, o: Self) -> Self;
    /// `self * b + c` with one rounding (hardware FMA).
    unsafe fn fmadd(self, b: Self, c: Self) -> Self;
    unsafe fn abs(self) -> Self;
    unsafe fn neg(self) -> Self;
    unsafe fn bits(self) -> [u64; 4];
    unsafe fn from_bits(bits: [u64; 4]) -> Self;
    unsafe fn extract(self) -> [f64; 4];
}

#[inline(always)]
unsafe fn zero<L: SimdF64>() -> L {
    L::splat(0.0)
}

#[inline(always)]
unsafe fn two_sum<L: SimdF64>(a: L, b: L) -> (L, L) {
    let s = a.add(b);
    let bb = s.sub(a);
    let e = a.sub(s.sub(bb)).add(b.sub(bb));
    (s, e)
}

#[inline(always)]
unsafe fn quick_two_sum<L: SimdF64>(a: L, b: L) -> (L, L) {
    let s = a.add(b);
    let e = b.sub(s.sub(a));
    (s, e)
}

#[inline(always)]
unsafe fn two_prod_fma<L: SimdF64>(a: L, b: L) -> (L, L) {
    let p = a.mul(b);
    // e = fl(a*b - p) via FMA, matching scalar mul_add(a, b, -p).
    let e = a.fmadd(b, zero::<L>().sub(p));
    (p, e)
}

/// Dekker split, matching `dd::two_prod_dekker` on the bounded
/// domain these kernels reach (no split-overflow prescale).
#[inline(always)]
unsafe fn two_prod_dekker<L: SimdF64>(a: L, b: L) -> (L, L) {
    const SPLITTER: f64 = 134_217_729.0;
    let p = a.mul(b);
    let split = |x: L| -> (L, L) {
        let c = L::splat(SPLITTER).mul(x);
        let hi = c.sub(c.sub(x));
        (hi, x.sub(hi))
    };
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let e = ah
        .mul(bh)
        .sub(p)
        .add(ah.mul(bl))
        .add(al.mul(bh))
        .add(al.mul(bl));
    (p, e)
}

#[inline(always)]
unsafe fn two_prod<L: SimdF64, const FMA: bool>(a: L, b: L) -> (L, L) {
    if FMA {
        two_prod_fma(a, b)
    } else {
        two_prod_dekker(a, b)
    }
}

#[inline(always)]
unsafe fn dd_add<L: SimdF64>(a_hi: L, a_lo: L, b_hi: L, b_lo: L) -> (L, L) {
    let (s, e0) = two_sum(a_hi, b_hi);
    let (t, e2) = two_sum(a_lo, b_lo);
    let e1 = e0.add(t);
    let (s, e1) = quick_two_sum(s, e1);
    let e = e1.add(e2);
    quick_two_sum(s, e)
}

#[inline(always)]
unsafe fn dd_mul_f64<L: SimdF64, const FMA: bool>(hi: L, lo: L, b: L) -> (L, L) {
    let (p, e0) = two_prod::<L, FMA>(hi, b);
    let e = e0.add(lo.mul(b));
    quick_two_sum(p, e)
}

#[inline(always)]
unsafe fn dd_mul<L: SimdF64, const FMA: bool>(a_hi: L, a_lo: L, b_hi: L, b_lo: L) -> (L, L) {
    let (p, e0) = two_prod::<L, FMA>(a_hi, b_hi);
    let cross = a_hi.mul(b_lo).add(a_lo.mul(b_hi));
    let e = e0.add(cross);
    quick_two_sum(p, e)
}

#[inline(always)]
unsafe fn dd_add_f64<L: SimdF64>(hi: L, lo: L, b: L) -> (L, L) {
    let (s, e0) = two_sum(hi, b);
    let e = e0.add(lo);
    quick_two_sum(s, e)
}

#[inline(always)]
unsafe fn round_nearest<L: SimdF64>(y: L) -> L {
    let mag = L::splat(MAGIC);
    y.add(mag).sub(mag)
}

#[inline(always)]
unsafe fn round_nearest_i64_lanes<L: SimdF64>(y: L) -> [i64; 4] {
    let r = round_nearest(y).extract();
    [
        r.first().copied().unwrap_or(0.0) as i64,
        r.get(1).copied().unwrap_or(0.0) as i64,
        r.get(2).copied().unwrap_or(0.0) as i64,
        r.get(3).copied().unwrap_or(0.0) as i64,
    ]
}

#[inline(always)]
unsafe fn i64_lanes_to_f64<L: SimdF64>(k: [i64; 4]) -> L {
    L::from_bits([
        (k.first().copied().unwrap_or(0) as f64).to_bits(),
        (k.get(1).copied().unwrap_or(0) as f64).to_bits(),
        (k.get(2).copied().unwrap_or(0) as f64).to_bits(),
        (k.get(3).copied().unwrap_or(0) as f64).to_bits(),
    ])
}

#[inline(always)]
unsafe fn polyval_compensated<L: SimdF64, const FMA: bool>(coeffs: &[DD], x: L) -> (L, L) {
    let top = coeffs.last().copied().unwrap_or(DD::ONE);
    let mut p = L::splat(top.hi);
    let mut e = L::splat(top.lo);
    for coeff in coeffs.iter().rev().skip(1) {
        let (prod, pi) = two_prod::<L, FMA>(p, x);
        let (s, sg) = two_sum(prod, L::splat(coeff.hi));
        e = e.mul(x).add(pi);
        e = e.add(sg).add(L::splat(coeff.lo));
        p = s;
    }
    quick_two_sum(p, e)
}

#[inline(always)]
unsafe fn polyval_compensated_qts<L: SimdF64, const FMA: bool>(coeffs: &[DD], x: L) -> (L, L) {
    let top = coeffs.last().copied().unwrap_or(DD::ONE);
    let mut p = L::splat(top.hi);
    let mut e = L::splat(top.lo);
    for coeff in coeffs.iter().rev().skip(1) {
        let (prod, pi) = two_prod::<L, FMA>(p, x);
        let (s, sg) = quick_two_sum(L::splat(coeff.hi), prod);
        e = e.mul(x).add(pi);
        e = e.add(sg).add(L::splat(coeff.lo));
        p = s;
    }
    // Scalar `DD::new` re-normalises with quick_two_sum.
    quick_two_sum(p, e)
}

#[inline(always)]
unsafe fn polyval_f64<L: SimdF64>(coeffs: &[DD], x: L) -> L {
    let top = coeffs.last().copied().unwrap_or(DD::ONE);
    let mut p = L::splat(top.hi);
    for coeff in coeffs.iter().rev().skip(1) {
        p = p.mul(x).add(L::splat(coeff.hi));
    }
    p
}

#[inline(always)]
unsafe fn div_compensated<L: SimdF64, const FMA: bool>(
    a_hi: L,
    a_lo: L,
    b_hi: L,
    b_lo: L,
) -> (L, L) {
    let q1 = a_hi.div(b_hi);
    let (p, e) = two_prod::<L, FMA>(q1, b_hi);
    let (s, es) = two_sum(a_hi, zero::<L>().sub(p));
    let r_lo = a_lo.sub(e).sub(q1.mul(b_lo)).add(es);
    let (r_hi, _r_lo) = quick_two_sum(s, r_lo);
    let q2 = r_hi.div(b_hi);
    quick_two_sum(q1, q2)
}

/// Packed DD `exp` mirroring the AVX-512 `exp8_dd512` sequence.
/// `FMA` selects the same `two_prod` form as the scalar path on this
/// ISA: hardware FMA on x86 AVX2, Dekker on aarch64.
#[inline(always)]
unsafe fn exp_dd_packed<L: SimdF64, const FMA: bool>(
    x_hi: L,
    x_lo: L,
    ln2_16384: DD,
    inv16384_hi: f64,
    turns: &[DD; 16384],
    coeffs: &[DD],
) -> (L, L) {
    let kv = round_nearest_i64_lanes(x_hi.mul(L::splat(inv16384_hi)));
    let kf = i64_lanes_to_f64::<L>(kv);
    let (prod_hi, prod_lo) =
        dd_mul_f64::<L, FMA>(L::splat(ln2_16384.hi), L::splat(ln2_16384.lo), kf);
    let (r_hi, r_lo) = dd_add(x_hi, x_lo, prod_hi.neg(), prod_lo.neg());
    let top = coeffs.get(4).copied().unwrap_or(DD::ONE);
    let mut p = L::splat(top.hi);
    let mut e = L::splat(top.lo);
    for coeff in coeffs.get(..4).unwrap_or(&[]).iter().rev() {
        let (prod, pi) = two_prod::<L, FMA>(p, r_hi);
        let (s, sg) = two_sum(prod, L::splat(coeff.hi));
        e = e.mul(r_hi).add(pi);
        e = e.add(sg).add(L::splat(coeff.lo));
        p = s;
    }
    let (v_hi, v_lo) = quick_two_sum(p, e);
    let (c_hi, c_lo) = dd_mul_f64::<L, FMA>(v_hi, v_lo, r_lo);
    let (v_hi, v_lo) = dd_add(v_hi, v_lo, c_hi, c_lo);
    let mut turn_hi = [0.0f64; 4];
    let mut turn_lo = [0.0f64; 4];
    let mut q = [0i32; 4];
    for lane in 0..L::WIDTH {
        let k = kv.get(lane).copied().unwrap_or(0);
        let idx = (k & 16383) as usize;
        let turn = turns.get(idx).copied().unwrap_or(DD::ONE);
        if let Some(slot) = turn_hi.get_mut(lane) {
            *slot = turn.hi;
        }
        if let Some(slot) = turn_lo.get_mut(lane) {
            *slot = turn.lo;
        }
        if let Some(slot) = q.get_mut(lane) {
            *slot = (k >> 14) as i32;
        }
    }
    let (v_hi, v_lo) = dd_mul::<L, FMA>(
        v_hi,
        v_lo,
        L::loadu(turn_hi.as_ptr()),
        L::loadu(turn_lo.as_ptr()),
    );
    let mut scaled_hi = v_hi.extract();
    let mut scaled_lo = v_lo.extract();
    for lane in 0..L::WIDTH {
        let qi = q.get(lane).copied().unwrap_or(0);
        if let Some(slot) = scaled_hi.get_mut(lane) {
            *slot = mul_pow2(*slot, qi);
        }
        if let Some(slot) = scaled_lo.get_mut(lane) {
            *slot = mul_pow2(*slot, qi);
        }
    }
    (L::loadu(scaled_hi.as_ptr()), L::loadu(scaled_lo.as_ptr()))
}

#[inline(always)]
pub(crate) unsafe fn exp_f64_batch<L: SimdF64, const FMA: bool>(inputs: &[f64], out: &mut [f64]) {
    let ln2_16384 = ln2_16384_dd();
    let inv16384_hi = inv_ln2_dd().hi * 16384.0;
    let turns = turns_16384();
    let coeffs = factorial_reciprocals();
    let w = L::WIDTH;
    let mut i = 0usize;
    while i + w <= inputs.len() {
        let inp = inputs.get(i..i + w).unwrap_or(&[]);
        let xv = L::loadu(inp.as_ptr());
        let (scaled_hi, scaled_lo) =
            exp_dd_packed::<L, FMA>(xv, zero::<L>(), ln2_16384, inv16384_hi, turns, coeffs);
        let y = scaled_hi.add(scaled_lo);
        if let Some(outp) = out.get_mut(i..i + w) {
            y.storeu(outp.as_mut_ptr());
            for lane in 0..w {
                let x = inp.get(lane).copied().unwrap_or(0.0);
                let got = outp.get(lane).copied().unwrap_or(0.0);
                let bad = !x.is_finite()
                    || x < -700.0
                    || x > 700.0
                    || !got.is_finite()
                    || got == 0.0
                    || got.is_subnormal();
                if bad {
                    if let Some(slot) = outp.get_mut(lane) {
                        *slot = exp_f64(x);
                    }
                }
            }
        }
        i += w;
    }
    for (x, o) in inputs.iter().zip(out.iter_mut()).skip(i) {
        *o = exp_f64(*x);
    }
}

#[inline(always)]
pub(crate) unsafe fn ln_f64_batch<L: SimdF64, const FMA: bool>(inputs: &[f64], out: &mut [f64]) {
    let ln2 = ln2_dd();
    let two_over_ln2 = 2.0 / ln2.hi;
    let table = crate::log_pow::ln_table();
    let coeffs = odd_reciprocals();
    let derivs = odd_deriv_coeffs();
    let w = L::WIDTH;
    let mut i = 0usize;
    while i + w <= inputs.len() {
        let inp = inputs.get(i..i + w).unwrap_or(&[]);
        let xv = L::loadu(inp.as_ptr());
        let bits = xv.bits();
        let mut e_arr = [0i32; 4];
        let mut f_hi_arr = [0.0f64; 4];
        let mut m_hi_arr = [0.0f64; 4];
        for lane in 0..w {
            let b = bits.get(lane).copied().unwrap_or(0);
            let field = ((b >> 52) & 0x7ff) as i32;
            let e_raw = field - 1023;
            let m_bits = (b & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52);
            let f_hi = f64::from_bits(m_bits);
            let mut m_hi = f_hi;
            let mut e = e_raw;
            if m_hi > SQRT2 {
                m_hi *= 0.5;
                e += 1;
            }
            if let Some(slot) = e_arr.get_mut(lane) {
                *slot = e;
            }
            if let Some(slot) = f_hi_arr.get_mut(lane) {
                *slot = f_hi;
            }
            if let Some(slot) = m_hi_arr.get_mut(lane) {
                *slot = m_hi;
            }
        }
        let f_hi = L::loadu(f_hi_arr.as_ptr());
        let m_hi = L::loadu(m_hi_arr.as_ptr());
        let m_lo = zero::<L>();
        let frac = f_hi.sub(L::splat(1.0));
        let t = frac.div(f_hi.add(L::splat(1.0)));
        let t2 = t.mul(t);
        let poly = L::splat(1.0).add(t2.mul(
            L::splat(1.0 / 3.0).add(t2.mul(L::splat(1.0 / 5.0).add(t2.mul(L::splat(1.0 / 7.0))))),
        ));
        let lg = t.mul(poly).mul(L::splat(two_over_ln2));
        let m_bits = m_hi.bits();
        let mut e_adj_arr = [0.0f64; 4];
        for lane in 0..w {
            let b = m_bits.get(lane).copied().unwrap_or(0);
            let e_adj = (((b >> 52) & 0x7ff) as i32 - 1023) as f64;
            if let Some(slot) = e_adj_arr.get_mut(lane) {
                *slot = e_adj;
            }
        }
        let scaled = L::loadu(e_adj_arr.as_ptr())
            .add(lg)
            .mul(L::splat(32.0))
            .add(L::splat(16.0));
        let idxv = round_nearest_i64_lanes(scaled);
        let mut ln1_hi = [0.0f64; 4];
        let mut ln1_lo = [0.0f64; 4];
        let mut m1_hi = [0.0f64; 4];
        let mut m1_lo = [0.0f64; 4];
        for lane in 0..w {
            let idx = idxv.get(lane).copied().unwrap_or(16).clamp(0, 32) as usize;
            if let Some(slot) = ln1_hi.get_mut(lane) {
                *slot = table.ln_hi.get(idx).copied().unwrap_or(0.0);
            }
            if let Some(slot) = ln1_lo.get_mut(lane) {
                *slot = table.ln_lo.get(idx).copied().unwrap_or(0.0);
            }
            if let Some(slot) = m1_hi.get_mut(lane) {
                *slot = table.m1_hi.get(idx).copied().unwrap_or(1.0);
            }
            if let Some(slot) = m1_lo.get_mut(lane) {
                *slot = table.m1_lo.get(idx).copied().unwrap_or(0.0);
            }
        }
        let ln1_hi_v = L::loadu(ln1_hi.as_ptr());
        let ln1_lo_v = L::loadu(ln1_lo.as_ptr());
        let m1_hi_v = L::loadu(m1_hi.as_ptr());
        let m1_lo_v = L::loadu(m1_lo.as_ptr());
        let (mm_hi, mm_lo) = dd_add(m_hi, m_lo, m1_hi_v.neg(), m1_lo_v.neg());
        let (mp_hi, mp_lo) = dd_add(m_hi, m_lo, m1_hi_v, m1_lo_v);
        let (z_hi, z_lo) = div_compensated::<L, FMA>(mm_hi, mm_lo, mp_hi, mp_lo);
        let (w_hi, w_lo) = dd_mul::<L, FMA>(z_hi, z_lo, z_hi, z_lo);
        let (p_hi, p_lo) = polyval_compensated::<L, FMA>(coeffs.get(..8).unwrap_or(&[]), w_hi);
        let dp = polyval_f64::<L>(derivs.get(..7).unwrap_or(&[]), w_hi);
        let (c_hi, c_lo) = dd_mul_f64::<L, FMA>(dp, zero::<L>(), w_lo);
        let (p2_hi, p2_lo) = dd_add(p_hi, p_lo, c_hi, c_lo);
        let (t_hi, t_lo) = dd_mul::<L, FMA>(p2_hi, p2_lo, z_hi, z_lo);
        let (lm_hi, lm_lo) = dd_mul_f64::<L, FMA>(t_hi, t_lo, L::splat(2.0));
        let mut e_f_arr = [0.0f64; 4];
        for lane in 0..w {
            if let Some(slot) = e_f_arr.get_mut(lane) {
                *slot = e_arr.get(lane).copied().unwrap_or(0) as f64;
            }
        }
        let e_f = L::loadu(e_f_arr.as_ptr());
        let (e_hi, e_lo) = dd_mul_f64::<L, FMA>(L::splat(ln2.hi), L::splat(ln2.lo), e_f);
        let (s_hi, s_lo) = dd_add(lm_hi, lm_lo, ln1_hi_v, ln1_lo_v);
        let (r_hi, r_lo) = dd_add(s_hi, s_lo, e_hi, e_lo);
        let y = r_hi.add(r_lo);
        if let Some(outp) = out.get_mut(i..i + w) {
            y.storeu(outp.as_mut_ptr());
            for lane in 0..w {
                let x = inp.get(lane).copied().unwrap_or(0.0);
                let got = outp.get(lane).copied().unwrap_or(0.0);
                let exp_zero = ((x.to_bits() >> 52) & 0x7ff) == 0;
                let bad = !x.is_finite() || x <= 0.0 || exp_zero || !got.is_finite();
                if bad {
                    if let Some(slot) = outp.get_mut(lane) {
                        *slot = ln_f64(x);
                    }
                }
            }
        }
        i += w;
    }
    for (x, o) in inputs.iter().zip(out.iter_mut()).skip(i) {
        *o = ln_f64(*x);
    }
}

#[inline(always)]
pub(crate) unsafe fn erf_f64_batch<L: SimdF64, const FMA: bool>(inputs: &[f64], out: &mut [f64]) {
    let coeffs = erf_pos_coeffs();
    let derivs = erf_pos_deriv_coeffs();
    let factor = erf_factor();
    let ln2_16384 = ln2_16384_dd();
    let inv16384_hi = inv_ln2_dd().hi * 16384.0;
    let turns = turns_16384();
    let exp_coeffs = factorial_reciprocals();
    let w = L::WIDTH;
    let mut i = 0usize;
    while i + w <= inputs.len() {
        let inp = inputs.get(i..i + w).unwrap_or(&[]);
        let max_ax = inp.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let deg = if max_ax > 4.5 {
            130
        } else if max_ax > 4.0 {
            96
        } else if max_ax > 3.0 {
            85
        } else if max_ax > 2.0 {
            65
        } else if max_ax > 1.0 {
            47
        } else {
            30
        };
        let xv = L::loadu(inp.as_ptr());
        let z0 = zero::<L>();
        let (z_hi, z_lo) = dd_mul::<L, FMA>(xv, z0, xv, z0);
        let (p_hi, p_lo) = polyval_compensated::<L, FMA>(coeffs.get(..=deg).unwrap_or(&[]), z_hi);
        let dp = polyval_f64::<L>(derivs.get(..deg).unwrap_or(&[]), z_hi);
        let (c_hi, c_lo) = dd_mul_f64::<L, FMA>(dp, z0, z_lo);
        let (p2_hi, p2_lo) = dd_add(p_hi, p_lo, c_hi, c_lo);
        let (t_hi, t_lo) = dd_mul::<L, FMA>(p2_hi, p2_lo, xv, z0);
        let (t_hi, t_lo) = dd_mul::<L, FMA>(t_hi, t_lo, L::splat(factor.hi), L::splat(factor.lo));
        let (e_hi, e_lo) = exp_dd_packed::<L, FMA>(
            z_hi.neg(),
            z_lo.neg(),
            ln2_16384,
            inv16384_hi,
            turns,
            exp_coeffs,
        );
        let (r_hi, r_lo) = dd_mul::<L, FMA>(t_hi, t_lo, e_hi, e_lo);
        let y = r_hi.add(r_lo);
        if let Some(outp) = out.get_mut(i..i + w) {
            y.storeu(outp.as_mut_ptr());
            for lane in 0..w {
                let x = inp.get(lane).copied().unwrap_or(0.0);
                let got = outp.get(lane).copied().unwrap_or(0.0);
                let bad = x == 0.0 || !x.is_finite() || x.abs() > 6.0 || !got.is_finite();
                if bad {
                    if let Some(slot) = outp.get_mut(lane) {
                        *slot = erf_f64(x);
                    }
                }
            }
        }
        i += w;
    }
    for (x, o) in inputs.iter().zip(out.iter_mut()).skip(i) {
        *o = erf_f64(*x);
    }
}

/// Exact quotient `k = round(|x| · 2/π)` for one large lane.
#[inline(always)]
fn large_quotient(x_abs: f64) -> Option<(u128, i32)> {
    const CHUNK_BITS: u32 = 26;
    const MAX_E: i32 = 127;
    const MIN_E: i32 = 20;
    let _ = CHUNK_BITS;
    let bits = x_abs.to_bits();
    let e = (((bits >> 52) & 0x7ff) as i32) - 1023;
    if !(MIN_E..=MAX_E).contains(&e) {
        return None;
    }
    let mant: u64 = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    let c = two_over_pi_scaled192();
    let mut p = [0u64; 4];
    let add_at = |p: &mut [u64; 4], mut idx: usize, mut val: u64| {
        while val != 0 && idx < 4 {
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
    };
    for (i, limb) in c.iter().enumerate() {
        let prod = mant as u128 * *limb as u128;
        add_at(&mut p, i, prod as u64);
        add_at(&mut p, i + 1, (prod >> 64) as u64);
    }
    let bits_at = |p: &[u64; 4], start: usize, count: usize| -> u64 {
        let word = start / 64;
        let offset = start % 64;
        let lo = p.get(word).copied().unwrap_or(0) >> offset;
        let mut out = lo;
        if offset + count > 64 {
            let hi = p.get(word + 1).copied().unwrap_or(0);
            out |= hi << (64 - offset);
        }
        if count < 64 {
            out &= (1u64 << count) - 1;
        }
        out
    };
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
    Some((k, e))
}

#[inline(always)]
unsafe fn large_reduce<L: SimdF64>(x_abs: L, inp: &[f64]) -> (L, L, [i64; 4], [bool; 4]) {
    const CHUNK_BITS: u32 = 26;
    const MIN_E: i32 = 20;
    let w = L::WIDTH;
    let mut chunks = [[0.0f64; 4]; 5];
    let mut qmod = [0i64; 4];
    let mut ok = [false; 4];
    let mut max_e: i32 = MIN_E;
    for lane in 0..w {
        let x = inp.get(lane).copied().unwrap_or(0.0).abs();
        if let Some((k, e)) = large_quotient(x) {
            max_e = max_e.max(e);
            if let Some(slot) = ok.get_mut(lane) {
                *slot = true;
            }
            if let Some(slot) = qmod.get_mut(lane) {
                *slot = (k & 3) as i64;
            }
            for j in 0..5usize {
                let chunk = ((k >> (CHUNK_BITS * j as u32)) & 0x03FF_FFFF) as f64;
                let scaled = mul_pow2(chunk, (CHUNK_BITS * j as u32) as i32);
                if let Some(col) = chunks.get_mut(j) {
                    if let Some(slot) = col.get_mut(lane) {
                        *slot = scaled;
                    }
                }
            }
        }
    }
    if !ok.iter().take(w).any(|v| *v) {
        return (x_abs, zero::<L>(), qmod, ok);
    }
    let nchunk = (((max_e + 2) as usize).div_ceil(CHUNK_BITS as usize)).clamp(1, 5);
    let nlimb = (((max_e + 131) as usize).div_ceil(CHUNK_BITS as usize)).clamp(1, 10);
    let limbs = pi2_limbs26();
    let mut kvec = [zero::<L>(); 5];
    for (slot, col) in kvec.iter_mut().zip(chunks.iter()) {
        *slot = L::loadu(col.as_ptr());
    }
    let mut acc = x_abs;
    let mut ehi = zero::<L>();
    let mut elo = zero::<L>();
    for d in (-(nlimb as i32 - 1)..=(nchunk as i32 - 1)).rev() {
        for i in 0..nlimb {
            let j = i as i32 + d;
            if !(0..nchunk as i32).contains(&j) {
                continue;
            }
            let kc = match kvec.get(j as usize) {
                Some(v) => *v,
                None => continue,
            };
            let limb = limbs.get(i).copied().unwrap_or(0.0);
            let prod = kc.mul(L::splat(limb));
            let (s, sigma) = two_sum(acc, prod.neg());
            acc = s;
            let (e2, sig2) = two_sum(ehi, sigma);
            ehi = e2;
            elo = elo.add(sig2);
        }
    }
    let (r_hi, r_lo) = dd_add_f64(acc, zero::<L>(), ehi);
    let (r_hi, r_lo) = dd_add_f64(r_hi, r_lo, elo);
    (r_hi, r_lo, qmod, ok)
}

#[inline(always)]
unsafe fn cody_waite_reduce<L: SimdF64>(xv: L) -> (L, L, [i64; 4], L) {
    let yv = xv.mul(L::splat(two_over_pi_dd().hi));
    let kv = round_nearest_i64_lanes(yv);
    let kf = i64_lanes_to_f64::<L>(kv);
    let frac = yv.sub(kf);
    let mut acc = xv;
    let mut ehi = zero::<L>();
    let mut elo = zero::<L>();
    for limb in pi2_limbs().iter() {
        let prod = kf.mul(L::splat(*limb));
        let (s, sigma) = two_sum(acc, prod.neg());
        acc = s;
        let (e2, sig2) = two_sum(ehi, sigma);
        ehi = e2;
        elo = elo.add(sig2);
    }
    let (r1_hi, r1_lo) = dd_add_f64(acc, zero::<L>(), ehi);
    let (r_hi, r_lo) = dd_add_f64(r1_hi, r1_lo, elo);
    (r_hi, r_lo, kv, frac)
}

#[inline(always)]
unsafe fn batch_p<L: SimdF64, const FMA: bool>(
    z_hi: L,
    z_lo: L,
    coeffs: &[DD],
    derivs: &[DD],
) -> (L, L) {
    let (p_hi, p_lo) = polyval_compensated::<L, FMA>(coeffs, z_hi);
    let dp_terms = derivs.get(..derivs.len().min(8)).unwrap_or(&[]);
    let dp = polyval_f64::<L>(dp_terms, z_hi);
    let (c_hi, c_lo) = dd_mul_f64::<L, FMA>(dp, zero::<L>(), z_lo);
    dd_add(p_hi, p_lo, c_hi, c_lo)
}

#[inline(always)]
pub(crate) unsafe fn trig_f64_batch<L: SimdF64, const FMA: bool>(
    inputs: &[f64],
    out: &mut [f64],
    is_sin: bool,
) {
    let w = L::WIDTH;
    let mut i = 0usize;
    while i + w <= inputs.len() {
        let inp = inputs.get(i..i + w).unwrap_or(&[]);
        let xv = L::loadu(inp.as_ptr());
        let x_abs = xv.abs();
        let mut need_large = [false; 4];
        let mut any_large = false;
        let mut any_cw = false;
        for lane in 0..w {
            let x = inp.get(lane).copied().unwrap_or(0.0);
            let large = x.is_finite() && x.abs() > FAST_PATH_MAX;
            if large {
                any_large = true;
            } else if x.is_finite() {
                any_cw = true;
            }
            if let Some(slot) = need_large.get_mut(lane) {
                *slot = large;
            }
        }
        let mut r_hi_arr = [0.0f64; 4];
        let mut r_lo_arr = [0.0f64; 4];
        let mut k_arr = [0i64; 4];
        let mut frac_arr = [0.0f64; 4];
        if any_cw {
            let (cw_hi, cw_lo, cw_kv, cw_frac) = cody_waite_reduce::<L>(x_abs);
            r_hi_arr = cw_hi.extract();
            r_lo_arr = cw_lo.extract();
            k_arr = cw_kv;
            frac_arr = cw_frac.extract();
        }
        let mut large_ok = [false; 4];
        if any_large {
            let (lr_hi, lr_lo, lq, lok) = large_reduce::<L>(x_abs, inp);
            let lr_hi_arr = lr_hi.extract();
            let lr_lo_arr = lr_lo.extract();
            for lane in 0..w {
                let take = need_large.get(lane).copied().unwrap_or(false)
                    && lok.get(lane).copied().unwrap_or(false);
                if take {
                    if let Some(slot) = r_hi_arr.get_mut(lane) {
                        *slot = lr_hi_arr.get(lane).copied().unwrap_or(0.0);
                    }
                    if let Some(slot) = r_lo_arr.get_mut(lane) {
                        *slot = lr_lo_arr.get(lane).copied().unwrap_or(0.0);
                    }
                    if let Some(slot) = k_arr.get_mut(lane) {
                        *slot = lq.get(lane).copied().unwrap_or(0);
                    }
                    if let Some(slot) = large_ok.get_mut(lane) {
                        *slot = true;
                    }
                }
            }
        }
        let r_hi = L::loadu(r_hi_arr.as_ptr());
        let r_lo = L::loadu(r_lo_arr.as_ptr());
        let max_ar = r_hi_arr
            .iter()
            .take(w)
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        let deg = trig_deg(max_ar);
        let (z_hi0, z_lo0) = dd_mul::<L, FMA>(r_hi, r_lo, r_hi, r_lo);
        let z_hi = z_hi0.neg();
        let z_lo = z_lo0.neg();
        let (ps_hi, ps_lo) = batch_p::<L, FMA>(
            z_hi,
            z_lo,
            sin_coeffs().get(..=deg).unwrap_or(&[]),
            sin_deriv_coeffs().get(..deg).unwrap_or(&[]),
        );
        let (pc_hi, pc_lo) = batch_p::<L, FMA>(
            z_hi,
            z_lo,
            cos_coeffs().get(..=deg).unwrap_or(&[]),
            cos_deriv_coeffs().get(..deg).unwrap_or(&[]),
        );
        let (s_hi, s_lo) = dd_mul::<L, FMA>(ps_hi, ps_lo, r_hi, r_lo);
        let mut res_hi_arr = [0.0f64; 4];
        let mut res_lo_arr = [0.0f64; 4];
        let s_hi_a = s_hi.extract();
        let s_lo_a = s_lo.extract();
        let pc_hi_a = pc_hi.extract();
        let pc_lo_a = pc_lo.extract();
        let x_arr = xv.extract();
        for lane in 0..w {
            let q = (k_arr.get(lane).copied().unwrap_or(0) & 3) as i32;
            let (mut rh, mut rl) = if is_sin {
                match q {
                    1 => (
                        pc_hi_a.get(lane).copied().unwrap_or(0.0),
                        pc_lo_a.get(lane).copied().unwrap_or(0.0),
                    ),
                    2 => (
                        -s_hi_a.get(lane).copied().unwrap_or(0.0),
                        -s_lo_a.get(lane).copied().unwrap_or(0.0),
                    ),
                    3 => (
                        -pc_hi_a.get(lane).copied().unwrap_or(0.0),
                        -pc_lo_a.get(lane).copied().unwrap_or(0.0),
                    ),
                    _ => (
                        s_hi_a.get(lane).copied().unwrap_or(0.0),
                        s_lo_a.get(lane).copied().unwrap_or(0.0),
                    ),
                }
            } else {
                match q {
                    1 => (
                        -s_hi_a.get(lane).copied().unwrap_or(0.0),
                        -s_lo_a.get(lane).copied().unwrap_or(0.0),
                    ),
                    2 => (
                        -pc_hi_a.get(lane).copied().unwrap_or(0.0),
                        -pc_lo_a.get(lane).copied().unwrap_or(0.0),
                    ),
                    3 => (
                        s_hi_a.get(lane).copied().unwrap_or(0.0),
                        s_lo_a.get(lane).copied().unwrap_or(0.0),
                    ),
                    _ => (
                        pc_hi_a.get(lane).copied().unwrap_or(0.0),
                        pc_lo_a.get(lane).copied().unwrap_or(0.0),
                    ),
                }
            };
            if is_sin {
                let x = x_arr.get(lane).copied().unwrap_or(0.0);
                if x.is_sign_negative() {
                    rh = -rh;
                    rl = -rl;
                }
            }
            if let Some(slot) = res_hi_arr.get_mut(lane) {
                *slot = rh;
            }
            if let Some(slot) = res_lo_arr.get_mut(lane) {
                *slot = rl;
            }
        }
        let y = L::loadu(res_hi_arr.as_ptr()).add(L::loadu(res_lo_arr.as_ptr()));
        if let Some(outp) = out.get_mut(i..i + w) {
            y.storeu(outp.as_mut_ptr());
            for lane in 0..w {
                let x = inp.get(lane).copied().unwrap_or(0.0);
                let r_hi_lane = r_hi_arr.get(lane).copied().unwrap_or(0.0);
                let k_lane = k_arr.get(lane).copied().unwrap_or(0);
                let is_large = x.is_finite() && x.abs() > FAST_PATH_MAX;
                let lok = large_ok.get(lane).copied().unwrap_or(false);
                let frac_lane = frac_arr.get(lane).copied().unwrap_or(0.0);
                let bad = !x.is_finite()
                    || (is_large && (!lok || r_hi_lane.abs() > R_HI_MAX))
                    || (!is_large
                        && (frac_lane.abs() > 0.49999999
                            || (k_lane != 0 && r_hi_lane.abs() < GUARD_R_HI)
                            || r_hi_lane.abs() > R_HI_MAX));
                if bad {
                    if let Some(slot) = outp.get_mut(lane) {
                        *slot = if is_sin { sin_f64(x) } else { cos_f64(x) };
                    }
                }
            }
        }
        i += w;
    }
    for (x, o) in inputs.iter().zip(out.iter_mut()).skip(i) {
        *o = if is_sin { sin_f64(*x) } else { cos_f64(*x) };
    }
}

/// Scalar-matching DD `exp` used by softmax. Follows `exp_dd_impl`
/// (two-multiply `k`, `exp_series` with QTS Horner, turn table,
/// `scale_pow2`) so both `hi` and `lo` match the scalar pair.
#[inline(always)]
fn exp_series_deg(ar: f64) -> usize {
    if ar <= 2.11e-5 {
        4
    } else if ar <= 8.46e-5 {
        7
    } else if ar <= 0.000338 {
        8
    } else if ar <= 0.00135 {
        9
    } else if ar <= 0.00271 {
        10
    } else if ar <= 0.00541 {
        11
    } else if ar <= 0.0217 {
        13
    } else if ar <= 0.0434 {
        15
    } else if ar <= 0.0866 {
        17
    } else if ar <= 0.1733 {
        20
    } else {
        23
    }
}

#[inline(always)]
unsafe fn exp_series_packed<L: SimdF64, const FMA: bool>(r_hi: L, r_lo: L) -> (L, L) {
    let coeffs = factorial_reciprocals();
    // Scalar `exp_series_at` picks the degree from |r.hi|. Extra
    // Horner steps change the DD `lo` limb, so a mixed-degree chunk
    // falls back to the scalar series per lane.
    let rh = r_hi.extract();
    let rl = r_lo.extract();
    let deg = exp_series_deg(rh.first().copied().unwrap_or(0.0).abs());
    let mut uniform = true;
    for lane in 1..L::WIDTH {
        let d = exp_series_deg(rh.get(lane).copied().unwrap_or(0.0).abs());
        if d != deg {
            uniform = false;
            break;
        }
    }
    if !uniform {
        let mut hi = [0.0f64; 4];
        let mut lo = [0.0f64; 4];
        for lane in 0..L::WIDTH {
            let r = DD {
                hi: rh.get(lane).copied().unwrap_or(0.0),
                lo: rl.get(lane).copied().unwrap_or(0.0),
            };
            let y = crate::exp::exp_series_at::<FMA>(r);
            if let Some(slot) = hi.get_mut(lane) {
                *slot = y.hi;
            }
            if let Some(slot) = lo.get_mut(lane) {
                *slot = y.lo;
            }
        }
        return (L::loadu(hi.as_ptr()), L::loadu(lo.as_ptr()));
    }
    let (p_hi, p_lo) = polyval_compensated_qts::<L, FMA>(coeffs.get(..=deg).unwrap_or(&[]), r_hi);
    let (c_hi, c_lo) = dd_mul_f64::<L, FMA>(p_hi, p_lo, r_lo);
    dd_add(p_hi, p_lo, c_hi, c_lo)
}

#[inline(always)]
pub(crate) unsafe fn exp_dd_batch<L: SimdF64, const FMA: bool>(args: &[DD], out: &mut [DD]) {
    let ln2_16384 = ln2_16384_dd();
    let inv_hi = inv_ln2_dd().hi;
    let turns = turns_16384();
    let w = L::WIDTH;
    let mut i = 0usize;
    while i + w <= args.len() {
        let mut special = [false; 4];
        let mut x_hi = [0.0f64; 4];
        let mut x_lo = [0.0f64; 4];
        for lane in 0..w {
            let x = args.get(i + lane).copied().unwrap_or(DD::ZERO);
            if let Some(slot) = x_hi.get_mut(lane) {
                *slot = x.hi;
            }
            if let Some(slot) = x_lo.get_mut(lane) {
                *slot = x.lo;
            }
            if x.hi.is_nan() || x.hi > 710.0 || x.hi < -750.0 {
                if let Some(slot) = special.get_mut(lane) {
                    *slot = true;
                }
            }
        }
        let xv_hi = L::loadu(x_hi.as_ptr());
        let xv_lo = L::loadu(x_lo.as_ptr());
        // Scalar: k = round(x.hi * inv_hi * 16384.0) — two multiplies.
        let kv = round_nearest_i64_lanes(xv_hi.mul(L::splat(inv_hi)).mul(L::splat(16384.0)));
        let kf = i64_lanes_to_f64::<L>(kv);
        let (prod_hi, prod_lo) =
            dd_mul_f64::<L, FMA>(L::splat(ln2_16384.hi), L::splat(ln2_16384.lo), kf);
        // Scalar `x.sub(prod)` = `x.add(prod.neg())`.
        let (r_hi, r_lo) = dd_add(xv_hi, xv_lo, prod_hi.neg(), prod_lo.neg());
        let (s_hi, s_lo) = exp_series_packed::<L, FMA>(r_hi, r_lo);
        let mut turn_hi = [0.0f64; 4];
        let mut turn_lo = [0.0f64; 4];
        let mut q = [0i32; 4];
        for lane in 0..w {
            let k = kv.get(lane).copied().unwrap_or(0) as i32;
            let turn = turns
                .get(k.rem_euclid(16384) as usize)
                .copied()
                .unwrap_or(DD::ONE);
            if let Some(slot) = turn_hi.get_mut(lane) {
                *slot = turn.hi;
            }
            if let Some(slot) = turn_lo.get_mut(lane) {
                *slot = turn.lo;
            }
            if let Some(slot) = q.get_mut(lane) {
                *slot = k.div_euclid(16384);
            }
        }
        let (y_hi, y_lo) = dd_mul::<L, FMA>(
            s_hi,
            s_lo,
            L::loadu(turn_hi.as_ptr()),
            L::loadu(turn_lo.as_ptr()),
        );
        let mut hi_arr = y_hi.extract();
        let mut lo_arr = y_lo.extract();
        for lane in 0..w {
            let qi = q.get(lane).copied().unwrap_or(0);
            if let Some(slot) = hi_arr.get_mut(lane) {
                *slot = mul_pow2(*slot, qi);
            }
            if let Some(slot) = lo_arr.get_mut(lane) {
                *slot = mul_pow2(*slot, qi);
            }
            let y = if special.get(lane).copied().unwrap_or(false) {
                crate::exp::exp_dd(args.get(i + lane).copied().unwrap_or(DD::ZERO))
            } else {
                DD {
                    hi: hi_arr.get(lane).copied().unwrap_or(0.0),
                    lo: lo_arr.get(lane).copied().unwrap_or(0.0),
                }
            };
            if let Some(slot) = out.get_mut(i + lane) {
                *slot = y;
            }
        }
        i += w;
    }
    for (x, o) in args.iter().zip(out.iter_mut()).skip(i) {
        *o = crate::exp::exp_dd(*x);
    }
}

#[cfg(test)]
#[inline(always)]
unsafe fn round_nearest_i64_signed_lane(y: f64) -> i64 {
    crate::quick::round_nearest_i64_signed(y)
}

/// Packed Ziv quick path for AVX2 / NEON batch `exp`.
/// Production AVX2 / NEON `exp` stays on the DD kernel; tests call this
/// image to check bits against the DD oracle.
#[cfg(test)]
#[inline(always)]
pub(crate) unsafe fn exp_f64_batch_quick<L: SimdF64, const FMA: bool>(
    inputs: &[f64],
    out: &mut [f64],
) {
    let table = crate::quick::exp_quick_table();
    let w = L::WIDTH;
    let mut i = 0usize;
    while i + w <= inputs.len() {
        let inp = inputs.get(i..i + w).unwrap_or(&[]);
        let mut k_total = [0i64; 4];
        let mut k_shift = [0i32; 4];
        let mut j_idx = [0usize; 4];
        for lane in 0..w {
            let x = inp.get(lane).copied().unwrap_or(0.0);
            let kt = round_nearest_i64_signed_lane(x * table.inv_ln2_n);
            if let Some(slot) = k_total.get_mut(lane) {
                *slot = kt;
            }
            if let Some(slot) = k_shift.get_mut(lane) {
                *slot = (kt >> crate::quick::EXP_LOG2_TABLE) as i32;
            }
            if let Some(slot) = j_idx.get_mut(lane) {
                *slot = (kt as u64 & (crate::quick::EXP_TABLE_LEN as u64 - 1)) as usize;
            }
        }
        let xv = L::loadu(inp.as_ptr());
        let kf = {
            let mut kf_arr = [0.0f64; 4];
            for lane in 0..w {
                if let Some(slot) = kf_arr.get_mut(lane) {
                    *slot = k_total.get(lane).copied().unwrap_or(0) as f64;
                }
            }
            L::loadu(kf_arr.as_ptr())
        };
        let (prod_hi, prod_lo) =
            dd_mul_f64::<L, FMA>(L::splat(table.ln2_n.hi), L::splat(table.ln2_n.lo), kf);
        let (r_hi, r_lo) = dd_add(xv, zero::<L>(), prod_hi.neg(), prod_lo.neg());
        let rh = r_hi;
        let s2 = rh.mul(rh);
        let h = L::splat(table.c3).add(rh.mul(
            L::splat(table.c4).add(rh.mul(L::splat(table.c5).add(rh.mul(L::splat(table.c6))))),
        ));
        let tail = s2.mul(L::splat(0.5).add(rh.mul(h)));
        let (s, e) = quick_two_sum(L::splat(1.0), rh);
        let (p_hi, p_lo) = two_sum(s, r_lo.add(tail).add(e));
        let mut t_hi = [0.0f64; 4];
        let mut t_lo = [0.0f64; 4];
        for lane in 0..w {
            let j = j_idx.get(lane).copied().unwrap_or(0);
            if let Some(slot) = t_hi.get_mut(lane) {
                *slot = table.t_hi.get(j).copied().unwrap_or(1.0);
            }
            if let Some(slot) = t_lo.get_mut(lane) {
                *slot = table.t_lo.get(j).copied().unwrap_or(0.0);
            }
        }
        let (y_hi, y_lo) =
            dd_mul::<L, FMA>(p_hi, p_lo, L::loadu(t_hi.as_ptr()), L::loadu(t_lo.as_ptr()));
        let mut hi_arr = y_hi.extract();
        let mut lo_arr = y_lo.extract();
        let r_arr = r_hi.extract();
        if let Some(outp) = out.get_mut(i..i + w) {
            for lane in 0..w {
                let x = inp.get(lane).copied().unwrap_or(0.0);
                let k = k_shift.get(lane).copied().unwrap_or(0);
                let scale = if (-1022..=1022).contains(&k) {
                    f64::from_bits(((k + 1023) as u64) << 52)
                } else {
                    f64::NAN
                };
                let h = hi_arr.get(lane).copied().unwrap_or(0.0) * scale;
                let l = lo_arr.get(lane).copied().unwrap_or(0.0) * scale;
                if let Some(slot) = hi_arr.get_mut(lane) {
                    *slot = h;
                }
                if let Some(slot) = lo_arr.get_mut(lane) {
                    *slot = l;
                }
                let r = r_arr.get(lane).copied().unwrap_or(1.0);
                let limbs_ok = h.is_finite()
                    && l.is_finite()
                    && h >= f64::MIN_POSITIVE
                    && (l == 0.0 || l.abs() >= f64::MIN_POSITIVE);
                let ziv = if x > crate::quick::EXP_QUICK_X_MIN
                    && x < crate::quick::EXP_QUICK_X_MAX
                    && (-1022..=1022).contains(&k)
                    && r.abs() <= 0.0007
                    && limbs_ok
                {
                    crate::quick::ziv_exp(h, l)
                } else {
                    None
                };
                if let Some(slot) = outp.get_mut(lane) {
                    *slot = ziv.unwrap_or_else(|| crate::quick_batch::exp_dd_lane(x));
                }
            }
        }
        i += w;
    }
    for (x, o) in inputs.iter().zip(out.iter_mut()).skip(i) {
        *o = crate::quick_batch::exp_dd_lane(*x);
    }
}

/// Packed Ziv quick path for AVX2 / NEON batch `ln`.
/// Production AVX2 / NEON `ln` stay on the DD kernel; tests call this
/// image to check bits against the DD oracle.
#[cfg(test)]
#[inline(always)]
pub(crate) unsafe fn ln_f64_batch_quick<L: SimdF64, const FMA: bool>(
    inputs: &[f64],
    out: &mut [f64],
) {
    let table = crate::quick::ln_quick_table();
    let ln2 = ln2_dd();
    let w = L::WIDTH;
    let mut recip = [0.0f64; 9];
    for (k, slot) in recip.iter_mut().enumerate() {
        *slot = 1.0 / ((k + 1) as f64);
    }
    let mut i = 0usize;
    while i + w <= inputs.len() {
        let inp = inputs.get(i..i + w).unwrap_or(&[]);
        let mut e_arr = [0.0f64; 4];
        let mut m_arr = [1.0f64; 4];
        let mut inv_hi = [1.0f64; 4];
        let mut inv_lo = [0.0f64; 4];
        let mut ln_hi = [0.0f64; 4];
        let mut ln_lo = [0.0f64; 4];
        let mut ok = [false; 4];
        for lane in 0..w {
            let x = inp.get(lane).copied().unwrap_or(0.0);
            if !(x.is_finite() && x >= f64::MIN_POSITIVE) {
                continue;
            }
            let bits = x.to_bits();
            let field = ((bits >> 52) & 0x7ff) as i32;
            let mut e = field - 1023;
            let mut m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
            if m > SQRT2 {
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
                continue;
            }
            let frac_bits = m_norm.to_bits() & ((1u64 << 52) - 1);
            let idx = (frac_bits >> (52 - crate::quick::LN_LOG2_TABLE as u32)) as usize;
            if let Some(slot) = e_arr.get_mut(lane) {
                *slot = e as f64;
            }
            if let Some(slot) = m_arr.get_mut(lane) {
                *slot = m_norm;
            }
            if let Some(slot) = inv_hi.get_mut(lane) {
                *slot = table.inv_hi.get(idx).copied().unwrap_or(1.0);
            }
            if let Some(slot) = inv_lo.get_mut(lane) {
                *slot = table.inv_lo.get(idx).copied().unwrap_or(0.0);
            }
            if let Some(slot) = ln_hi.get_mut(lane) {
                *slot = table.ln_hi.get(idx).copied().unwrap_or(0.0);
            }
            if let Some(slot) = ln_lo.get_mut(lane) {
                *slot = table.ln_lo.get(idx).copied().unwrap_or(0.0);
            }
            if let Some(slot) = ok.get_mut(lane) {
                *slot = true;
            }
        }
        let mv = L::loadu(m_arr.as_ptr());
        let (z_hi0, z_lo0) =
            dd_mul_f64::<L, FMA>(L::loadu(inv_hi.as_ptr()), L::loadu(inv_lo.as_ptr()), mv);
        let (z_hi, z_lo) = dd_add_f64(z_hi0, z_lo0, L::splat(-1.0));
        let (z2h, z2e) = two_prod::<L, FMA>(z_hi, z_hi);
        let z2_lo = z2e.add(z_hi.add(z_hi).mul(z_lo));
        let (half_hi, half_lo) = dd_mul_f64::<L, FMA>(z2h, z2_lo, L::splat(0.5));
        let (lead_hi, lead_lo) = dd_add(z_hi, z_lo, half_hi.neg(), half_lo.neg());
        let zh = z_hi;
        let r3 = L::splat(recip.get(2).copied().unwrap_or(0.0));
        let r4 = L::splat(-(recip.get(3).copied().unwrap_or(0.0)));
        let r5 = L::splat(recip.get(4).copied().unwrap_or(0.0));
        let r6 = L::splat(-(recip.get(5).copied().unwrap_or(0.0)));
        let r7 = L::splat(recip.get(6).copied().unwrap_or(0.0));
        let r8 = L::splat(-(recip.get(7).copied().unwrap_or(0.0)));
        let tail_poly =
            r3.add(zh.mul(r4.add(zh.mul(r5.add(zh.mul(r6.add(zh.mul(r7.add(zh.mul(r8))))))))));
        let tail = z2h.mul(zh).mul(tail_poly);
        let (s, e0) = two_sum(lead_hi, tail);
        let (ln1p_hi, ln1p_lo) = quick_two_sum(s, e0.add(lead_lo));
        let (ln_m_hi, ln_m_lo) = dd_add(
            L::loadu(ln_hi.as_ptr()),
            L::loadu(ln_lo.as_ptr()),
            ln1p_hi,
            ln1p_lo,
        );
        let (e_hi, e_lo) =
            dd_mul_f64::<L, FMA>(L::splat(ln2.hi), L::splat(ln2.lo), L::loadu(e_arr.as_ptr()));
        let (y_hi, y_lo) = dd_add(ln_m_hi, ln_m_lo, e_hi, e_lo);
        let hi_arr = y_hi.extract();
        let lo_arr = y_lo.extract();
        let z_arr = z_hi.extract();
        if let Some(outp) = out.get_mut(i..i + w) {
            let mut any_fail = false;
            let mut rejected = [false; 4];
            for lane in 0..w {
                let h = hi_arr.get(lane).copied().unwrap_or(0.0);
                let l = lo_arr.get(lane).copied().unwrap_or(0.0);
                let z = z_arr.get(lane).copied().unwrap_or(1.0);
                let limbs_ok = h.is_finite()
                    && l.is_finite()
                    && h.abs() >= f64::MIN_POSITIVE
                    && (l == 0.0 || l.abs() >= f64::MIN_POSITIVE);
                let abs_dd = crate::quick::EPS_DD_LN * h.abs() + crate::quick::ABS_QUICK_LN;
                let ziv = if ok.get(lane).copied().unwrap_or(false)
                    && z.abs() <= 0.002
                    && limbs_ok
                    && h.abs() >= crate::quick::LN_TINY
                {
                    crate::bounds::ziv_round_f64_ulp_abs(h, l, crate::quick::ABS_QUICK_LN + abs_dd)
                } else {
                    None
                };
                if ziv.is_none() {
                    any_fail = true;
                }
                if let Some(slot) = outp.get_mut(lane) {
                    *slot = ziv.unwrap_or(0.0);
                }
                if let Some(slot) = rejected.get_mut(lane) {
                    *slot = ziv.is_none();
                }
            }
            if any_fail {
                let mut tmp = [0.0f64; 4];
                if let Some(dst) = tmp.get_mut(..w) {
                    ln_f64_batch::<L, FMA>(inp, dst);
                }
                for lane in 0..w {
                    if rejected.get(lane).copied().unwrap_or(false) {
                        if let Some(slot) = outp.get_mut(lane) {
                            *slot = tmp.get(lane).copied().unwrap_or_else(|| {
                                crate::quick_batch::ln_dd_lane(
                                    inp.get(lane).copied().unwrap_or(0.0),
                                )
                            });
                        }
                    }
                }
            }
        }
        i += w;
    }
    for (x, o) in inputs.iter().zip(out.iter_mut()).skip(i) {
        *o = crate::quick_batch::ln_dd_lane(*x);
    }
}
