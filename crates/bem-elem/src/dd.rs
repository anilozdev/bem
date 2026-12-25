//! Double-double (~106-bit significand) arithmetic.
//!
//! Every operation is a fixed sequence of IEEE-754 binary64 operations
//! (error-free transformations: Knuth two-sum, Dekker splitting product).
//! The sequences never use FMA contraction, so results are bit-identical
//! on every platform and optimisation level — and can be mirrored exactly
//! by the pure-Python reference in `python/bem_py/reference.py`, which
//! performs the same operations in the same order.
//!
//! Relative-error bounds for the primitives below are collected in
//! [`crate::bounds`] and in `ARCHITECTURE.md` (section “Double-word
//! error bounds”). They follow M. Joldes, J.-M. Muller, V. Popescu,
//! *Tight and Rigorous Error Bounds for Basic Building Blocks of
//! Double-Word Arithmetic*, ACM TOMS 2017, with `u = 2^{-53}`.
//! Those theorems assume normalized double-word inputs, no overflow
//! and no underflow. Saturation paths in this file (`±inf` products,
//! signed zeros) and subnormal regimes are **outside** the claimed
//! domain. FMA versus Dekker `two_prod` does not change which JMP
//! algorithm `mul` / `mul_f64` implement: the cross terms stay
//! separately rounded.

use std::cmp::Ordering;
use std::sync::OnceLock;

/// A double-double number: `hi + lo`, with `|lo| <= ulp(hi)/2` when both
/// are normal.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DD {
    pub hi: f64,
    pub lo: f64,
}

const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1

#[inline(always)]
fn split(a: f64) -> (f64, f64) {
    let c = SPLITTER * a;
    let hi = c - (c - a);
    (hi, a - hi)
}

/// Knuth's two-sum (JMP Algorithm 2): `(s, e)` with `s = fl(a + b)`,
/// `e` the exact error.
///
/// Error-free on overflow-free inputs: `s + e = a + b`. Relative error
/// of the pair is 0. No magnitude precondition. Overflow of `a + b`
/// produces a non-finite `s` and is outside the DW theorems.
#[inline]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Quick two-sum (Dekker Fast2Sum, JMP Algorithm 1), valid when `|a| >= |b|`.
///
/// Error-free: `s + e = a + b` exactly, provided the addition does not
/// overflow. Relative error of the pair is 0 on that domain. Subnormals
/// are allowed by the algorithm itself, but the DW theorems that call
/// Fast2Sum assume a normal, overflow-free regime.
#[inline]
pub(crate) fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

/// Dekker's splitting product: `(p, e)` with `p = fl(a * b)`, `e` exact.
///
/// When the compilation target has a hardware FMA, `e` is computed with
/// a single fused multiply-add instead of Dekker splitting. Both forms
/// are error-free transformations of the same exact product on the
/// domain their callers actually reach (bounded series/reduction
/// operands), so the resulting `(p, e)` pair — and therefore every DD
/// result built on it — is bit-identical either way there; only the
/// speed differs. JMP treats both as interchangeable `2Prod` and the
/// published DW multiply/divide bounds do not depend on which form is
/// used, provided the pair is exact. Remaining divergences, pinned
/// down by the parity stress suite in `dd_parity_tests.rs`:
///
/// * Split overflow with finite product is handled by prescaling
///   (see `two_prod_dekker`), so the error term stays exact there
///   too. For overflow products (`p = ±inf`) the error terms differ
///   (`NaN` vs `∓inf`) but `DD::mul` maps infinite products to
///   `(±inf, 0)` before the error term is used.
/// * Subnormal error terms: when `p` or the exact error is
///   subnormal, the Dekker error term can differ from the FMA form
///   by at most one subnormal ulp (5e-324), including a possible
///   ±0 sign difference on a zero error term. Neither regime is
///   reachable from production callers' bounded ranges with
///   operands that keep the product normal.
///
/// Proven status: error-free (`p + e = a b`) when the product is
/// normal and the error term does not underflow (Nievergelt 2003;
/// JMP Algorithm 3). Relative error of the pair is 0 on that domain.
/// FMA form. The Dekker form is [`two_prod_dekker`].
#[inline(always)]
pub(crate) fn two_prod_fma(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

/// Dekker splitting form of `two_prod` (see the domain note there).
/// When the unscaled split would overflow (`|a|` or `|b|` above
/// ~2^997) but the product is finite, the overflowing operand is
/// prescaled by 2^-28 (exact), split there, and the error term is
/// rescaled by 2^28 per scaled operand — identical significands,
/// so the Dekker identities carry over and the result matches the
/// FMA form (up to the documented subnormal error-term ulp).
///
/// Proven status: error-free on the same normal, overflow-free
/// product domain as [`two_prod_fma`], including the prescaled
/// split for `|a|` or `|b|` above ~2^997. Relative error of the
/// pair is 0 there. Subnormal error terms are excluded from the
/// JMP DW theorems.
#[inline(always)]
pub(crate) fn two_prod_dekker(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    if p.is_finite() && ((SPLITTER * a).is_infinite() || (SPLITTER * b).is_infinite()) {
        let (a_s, na) = if (SPLITTER * a).is_infinite() {
            (mul_pow2(a, -28), 28)
        } else {
            (a, 0)
        };
        let (b_s, nb) = if (SPLITTER * b).is_infinite() {
            (mul_pow2(b, -28), 28)
        } else {
            (b, 0)
        };
        let ps = a_s * b_s;
        let (ah, al) = split(a_s);
        let (bh, bl) = split(b_s);
        let e_s = ((ah * bh - ps) + ah * bl + al * bh) + al * bl;
        return (p, mul_pow2(e_s, na + nb));
    }
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, e)
}

/// `FMA = true` selects the fused error term. The monomorphization is
/// compiled into a `#[target_feature(enable = "fma")]` caller (or a
/// crate already built with FMA) so `mul_add` is a hardware instruction.
/// `FMA = false` is Dekker splitting. Callers that omit the const use
/// the crate's compile-time default, which is what cached tables use,
/// so table bits stay on the v0.3.0 algorithm for that build profile.
#[inline(always)]
pub(crate) fn two_prod_select<const FMA: bool>(a: f64, b: f64) -> (f64, f64) {
    if FMA {
        two_prod_fma(a, b)
    } else {
        two_prod_dekker(a, b)
    }
}

/// Compile-time product. Hot kernels call [`two_prod_select`] with an
/// explicit const so a `#[target_feature]` wrapper can inline hardware
/// FMA. This entry stays on the build profile's algorithm (Dekker unless
/// the crate was compiled with `fma`).
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    two_prod_select::<{ cfg!(target_feature = "fma") }>(a, b)
}

/// Multiply a finite `f64` by `2^k` in chunks, so intermediate results do
/// not overflow/underflow when the final result is representable.
pub(crate) fn mul_pow2(mut x: f64, mut k: i32) -> f64 {
    while k > 0 {
        let step = k.min(500);
        x *= f64::from_bits(((step + 1023) as u64) << 52);
        k -= step;
    }
    while k < 0 {
        let step = k.max(-500);
        x *= f64::from_bits(((step + 1023) as u64) << 52);
        k -= step;
    }
    x
}

impl DD {
    pub const ZERO: DD = DD { hi: 0.0, lo: 0.0 };
    pub const ONE: DD = DD { hi: 1.0, lo: 0.0 };

    #[inline]
    pub fn new(hi: f64, lo: f64) -> DD {
        let (hi, lo) = quick_two_sum(hi, lo);
        DD { hi, lo }
    }

    #[inline]
    pub fn from_f64(x: f64) -> DD {
        DD { hi: x, lo: 0.0 }
    }

    #[inline]
    pub fn is_zero(self) -> bool {
        self.hi == 0.0
    }

    #[inline]
    pub fn neg(self) -> DD {
        DD {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    #[inline]
    pub fn abs(self) -> DD {
        if self.hi < 0.0 {
            self.neg()
        } else {
            self
        }
    }

    /// Total order on normalised double-doubles (lexicographic on
    /// `(hi, lo)` is consistent with the real order for normalised pairs).
    #[inline]
    pub fn cmp_dd(self, other: DD) -> Ordering {
        match self.hi.partial_cmp(&other.hi) {
            Some(Ordering::Equal) => self.lo.partial_cmp(&other.lo).unwrap_or(Ordering::Equal),
            Some(o) => o,
            None => Ordering::Equal,
        }
    }

    /// Accurate DW+DW addition: JMP Algorithm 6 (AccurateDWPlusDW).
    ///
    /// Sequence: `2Sum(hi, o.hi)`, `2Sum(lo, o.lo)`, add the high
    /// error to the low sum, Fast2Sum, add the remaining low error,
    /// Fast2Sum. This is **not** the sloppy Algorithm 5.
    ///
    /// Proven relative error (Theorem 3.1, `p ≥ 6`):
    /// `3 u² / (1 − 4u) < 3 u² + 13 u³` with `u = 2^{-53}`
    /// (`≈ 3.70 × 10^{-32}`). The previously published `2 u²` bound
    /// is incorrect. Domain: normalized inputs, finite normal
    /// intermediates, no overflow/underflow. The `±inf` / NaN
    /// short-circuit at the top of this function is outside that
    /// domain. FMA is unused.
    #[inline]
    pub fn add(self, o: DD) -> DD {
        if self.hi.is_infinite() || o.hi.is_infinite() {
            if self.hi.is_infinite() && o.hi.is_infinite() && self.hi != o.hi {
                return DD {
                    hi: f64::NAN,
                    lo: 0.0,
                };
            }
            let hi = if self.hi.is_infinite() { self.hi } else { o.hi };
            return DD { hi, lo: 0.0 };
        }
        let (s, e) = two_sum(self.hi, o.hi);
        let (t, e2) = two_sum(self.lo, o.lo);
        let e = e + t;
        let (s, e) = quick_two_sum(s, e);
        let e = e + e2;
        let (hi, lo) = quick_two_sum(s, e);
        DD { hi, lo }
    }

    /// DW+FP addition: JMP Algorithm 4 (DWPlusFP).
    ///
    /// Sequence: `2Sum(hi, b)`, add `lo`, Fast2Sum. Proven relative
    /// error (Theorem 2.2): `2 u²` (`≈ 2.47 × 10^{-32}`),
    /// asymptotically optimal. Domain: normalized DW input, finite
    /// normal intermediates. The `±inf` short-circuit is excluded.
    /// FMA is unused.
    #[inline]
    pub fn add_f64(self, b: f64) -> DD {
        if self.hi.is_infinite() || b.is_infinite() {
            if self.hi.is_infinite() && b.is_infinite() && self.hi != b {
                return DD {
                    hi: f64::NAN,
                    lo: 0.0,
                };
            }
            let hi = if self.hi.is_infinite() { self.hi } else { b };
            return DD { hi, lo: 0.0 };
        }
        let (s, e) = two_sum(self.hi, b);
        let e = e + self.lo;
        let (hi, lo) = quick_two_sum(s, e);
        DD { hi, lo }
    }

    /// DW+DW subtraction: `add(o.neg())`. Same proven bound as
    /// [`DD::add`] (JMP Algorithm 6 / Theorem 3.1): `3 u² + 13 u³`.
    /// Sign changes are exact, so the domain is that of `add`.
    #[inline]
    pub fn sub(self, o: DD) -> DD {
        self.add(o.neg())
    }

    /// DW−FP subtraction: `add_f64(-b)`. Same proven bound as
    /// [`DD::add_f64`] (JMP Algorithm 4 / Theorem 2.2): `2 u²`.
    #[inline]
    pub fn sub_f64(self, b: f64) -> DD {
        self.add_f64(-b)
    }

    /// DW×DW multiplication: JMP Algorithm 10 (DWTimesDW1).
    ///
    /// Sequence: `2Prod(hi, o.hi)`, then
    /// `e + (hi * o.lo + lo * o.hi)`, Fast2Sum. The cross terms are
    /// separately rounded multiplies, so this is Algorithm 10 on
    /// **both** Dekker and FMA `two_prod` tiers — not Algorithm 11
    /// (one FMA cross term) and not Algorithm 12 (includes `lo*lo`).
    ///
    /// Proven relative error (Theorem 5.1): `7 u² / (1+u)² < 7 u²`
    /// (`≈ 8.63 × 10^{-32}`). Muller–Rideau, ACM TOMS 2022, give
    /// `5 u²` under ties-to-even; the 2017 constant is the one
    /// recorded for quick paths. Domain: normalized inputs, finite
    /// normal product. An overflowed product returns `(±inf, 0)`
    /// and is excluded. Dekker vs FMA: same algorithm, same bound,
    /// bit-identical on the production domain (see [`two_prod_fma`]).
    #[inline(always)]
    pub fn mul(self, o: DD) -> DD {
        self.mul_at::<{ cfg!(target_feature = "fma") }>(o)
    }

    #[inline(always)]
    pub fn mul_at<const FMA: bool>(self, o: DD) -> DD {
        let (p, e) = two_prod_select::<FMA>(self.hi, o.hi);
        if p.is_infinite() {
            // Overflowed product: (inf, 0) so to_f64 yields ±inf
            // instead of NaN from inf + (lo = inf/NaN).
            return DD { hi: p, lo: 0.0 };
        }
        let e = e + (self.hi * o.lo + self.lo * o.hi);
        let (hi, lo) = quick_two_sum(p, e);
        DD { hi, lo }
    }

    /// DW×FP multiplication: JMP Algorithm 8 (DWTimesFP2).
    ///
    /// Sequence: `2Prod(hi, b)`, `e + lo * b`, Fast2Sum. The last
    /// cross term is a rounded multiply followed by an add, not the
    /// FMA form of Algorithm 9, even when `two_prod` uses FMA.
    ///
    /// Proven relative error (Theorem 4.2): `3 u²`
    /// (`≈ 3.70 × 10^{-32}`). Domain: normalized DW, finite normal
    /// product. Overflow returns `(±inf, 0)` and is excluded.
    /// Dekker vs FMA `two_prod`: interchangeable `2Prod`, same bound.
    #[inline(always)]
    pub fn mul_f64(self, b: f64) -> DD {
        self.mul_f64_at::<{ cfg!(target_feature = "fma") }>(b)
    }

    #[inline(always)]
    pub fn mul_f64_at<const FMA: bool>(self, b: f64) -> DD {
        let (p, e) = two_prod_select::<FMA>(self.hi, b);
        if p.is_infinite() {
            return DD { hi: p, lo: 0.0 };
        }
        let e = e + self.lo * b;
        let (hi, lo) = quick_two_sum(p, e);
        DD { hi, lo }
    }

    /// Three-round DW÷DW division (Bailey–Hida–Li / QD `accurate_div`).
    ///
    /// Sequence: `q1 = hi / o.hi`; residual `self − o * q1` by full
    /// DD multiply-subtract; `q2` from the residual; second residual;
    /// `q3`; then `Fast2Sum(q1, q2)` and `Fast2Sum(s, e + q3)`.
    ///
    /// This is **not** JMP Algorithm 15 (DW÷FP), **not** Algorithm
    /// 16/17 (two-round DW÷DW, proven `15 u² + 56 u³`), and **not**
    /// Algorithm 18 (FMA Newton reciprocal). No JMP theorem is
    /// claimed for this exact three-round sequence. Quick paths use
    /// the conservative working bound `8 u²` in [`crate::bounds::EPS_DW_DIV`].
    /// Domain: normalized inputs, nonzero finite normal divisor,
    /// finite normal quotients. FMA only affects the `two_prod`
    /// inside `mul_f64`.
    #[inline(always)]
    pub fn div(self, o: DD) -> DD {
        self.div_at::<{ cfg!(target_feature = "fma") }>(o)
    }

    #[inline(always)]
    pub fn div_at<const FMA: bool>(self, o: DD) -> DD {
        let q1 = self.hi / o.hi;
        let r = self.sub(o.mul_f64_at::<FMA>(q1));
        let q2 = r.hi / o.hi;
        let r = r.sub(o.mul_f64_at::<FMA>(q2));
        let q3 = r.hi / o.hi;
        let (s, e) = quick_two_sum(q1, q2);
        let (hi, lo) = quick_two_sum(s, e + q3);
        DD { hi, lo }
    }

    /// Three-round DW÷FP division, the scalar-divisor analogue of
    /// [`DD::div`]. Not JMP Algorithm 13/14/15 (those are two-round
    /// DWDivFP with proven bounds `3.5 u²` / `3.5 u²` / `3 u²`).
    /// Working bound for quick paths: `4 u²`
    /// ([`crate::bounds::EPS_DW_DIV_F64`]). Domain: normalized DW,
    /// nonzero finite normal divisor.
    #[inline(always)]
    pub fn div_f64(self, b: f64) -> DD {
        self.div_f64_at::<{ cfg!(target_feature = "fma") }>(b)
    }

    #[inline(always)]
    pub fn div_f64_at<const FMA: bool>(self, b: f64) -> DD {
        let q1 = self.hi / b;
        let r = self.sub(DD::from_f64(b).mul_f64_at::<FMA>(q1));
        let q2 = r.hi / b;
        let r = r.sub(DD::from_f64(b).mul_f64_at::<FMA>(q2));
        let q3 = r.hi / b;
        let (s, e) = quick_two_sum(q1, q2);
        let (hi, lo) = quick_two_sum(s, e + q3);
        DD { hi, lo }
    }

    /// Compensated (error-tracked) Horner evaluation of a polynomial
    /// with DD coefficients at a scalar `x` (Graillat–Langlois–Maridet
    /// "accurate Horner"): each step splits the product with
    /// `two_prod` and the sum with `two_sum`, accumulating every local
    /// rounding error into a single f64 error word `e`. The result is
    /// accurate to ~2^-100 relative — DD-class accuracy at roughly
    /// half the operation count of DD multiply-add steps.
    ///
    /// This is **not** an ARITH 2026 FASTFMA_DW kernel (Jeannerod–
    /// Joldeş–Louvet–Muller): each step is `2Prod` + `2Sum` plus a
    /// rounded error-word update, not the FMA Horner of that paper.
    /// FASTFMA_DW under `|c_h| ≥ 2 |a_h b_h|` and overlap `1/2` has
    /// proven relative error `11 u² / (1 − 6u − u²)`; that bound
    /// applies only if a future quick path adopts that algorithm.
    /// Working bound on well-conditioned degree-`n` inputs:
    /// [`crate::bounds::eps_polyval_compensated`]. Ill-conditioned
    /// evaluation needs the condition-number factor. Domain:
    /// finite normal Horner intermediates.
    /// This entry uses the compile-time product; dispatched kernels
    /// call [`DD::polyval_compensated_at`].
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn polyval_compensated(coeffs: &[DD], x: f64) -> DD {
        DD::polyval_compensated_at::<{ cfg!(target_feature = "fma") }>(coeffs, x)
    }

    #[inline(always)]
    pub(crate) fn polyval_compensated_at<const FMA: bool>(coeffs: &[DD], x: f64) -> DD {
        let top = coeffs.last().copied().unwrap_or(DD::ONE);
        let mut p = top.hi;
        let mut e = top.lo;
        for coeff in coeffs.iter().rev().skip(1) {
            let (prod, pi_err) = two_prod_select::<FMA>(p, x);
            let (sum, sigma) = two_sum(prod, coeff.hi);
            e = e * x + pi_err;
            e = e + sigma + coeff.lo;
            p = sum;
        }
        DD::new(p, e)
    }

    /// Compensated Horner with quick two-sum, for series whose
    /// coefficient magnitudes provably dominate the running
    /// product at every step (`|coeff.hi| > |p·x|`). Holds for
    /// the exp (`|r| ≤ 0.35`), sin/cos (`|z| ≤ 0.62`) and
    /// ln-atanh (`w ≤ 0.03`) ranges by the Horner tail bound
    /// `|p| ≤ c_next·(1/(1-|x|·ratio))` against the next
    /// coefficient ratio. Quick two-sum then returns the
    /// identical exact `(sum, sigma)` as Knuth two-sum at
    /// 3 flops instead of 6, with no branch.
    /// Same algorithm family and working bound as
    /// [`DD::polyval_compensated`]; Fast2Sum is exact under the
    /// stated magnitude precondition. Not FASTFMA_DW.
    /// This entry uses the compile-time product; dispatched kernels
    /// call [`DD::polyval_compensated_qts_at`].
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn polyval_compensated_qts(coeffs: &[DD], x: f64) -> DD {
        DD::polyval_compensated_qts_at::<{ cfg!(target_feature = "fma") }>(coeffs, x)
    }

    #[inline(always)]
    pub(crate) fn polyval_compensated_qts_at<const FMA: bool>(coeffs: &[DD], x: f64) -> DD {
        let top = coeffs.last().copied().unwrap_or(DD::ONE);
        let mut p = top.hi;
        let mut e = top.lo;
        for coeff in coeffs.iter().rev().skip(1) {
            let (prod, pi_err) = two_prod_select::<FMA>(p, x);
            let (sum, sigma) = quick_two_sum(coeff.hi, prod);
            e = e * x + pi_err;
            e = e + sigma + coeff.lo;
            p = sum;
        }
        DD::new(p, e)
    }

    /// Two-round DD division: `q1` from the leading words, residual
    /// `self - o*q1` assembled from the `two_prod`/`two_sum` error
    /// terms, then `q2` from the residual. Used for `ln`'s
    /// `(m-1)/(m+1)` quotient.
    ///
    /// Not JMP Algorithm 17: the residual uses `2Prod(q1, o.hi)`
    /// plus a rounded `q1 * o.lo`, not DWTimesFP1, and the second
    /// correction is `Fast2Sum(q1, q2)` without a third term.
    /// Working bound `16 u²` ([`crate::bounds::EPS_DW_DIV_COMPENSATED`]).
    /// Domain: normalized inputs, nonzero finite normal divisor.
    /// Compile-time two-round division. The dispatched kernels call
    /// [`DD::div_compensated_at`].
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn div_compensated(self, o: DD) -> DD {
        self.div_compensated_at::<{ cfg!(target_feature = "fma") }>(o)
    }

    #[inline(always)]
    pub(crate) fn div_compensated_at<const FMA: bool>(self, o: DD) -> DD {
        let q1 = self.hi / o.hi;
        let (p, e) = two_prod_select::<FMA>(q1, o.hi);
        let (s, es) = two_sum(self.hi, -p);
        let r_lo = ((self.lo - e) - q1 * o.lo) + es;
        let r = DD::new(s, r_lo);
        let q2 = r.hi / o.hi;
        DD::new(q1, q2)
    }

    /// Multiply by `2^k` (exact unless the result under/overflows f64).
    pub fn scale_pow2(self, k: i32) -> DD {
        DD {
            hi: mul_pow2(self.hi, k),
            lo: mul_pow2(self.lo, k),
        }
    }

    /// Correctly-rounded `f64` conversion: `hi + lo` is the exact real
    /// value of the pair, so a single f64 addition rounds it correctly.
    ///
    /// Relative error versus the **pair** is at most `u/(1+u) < u`.
    /// This does **not** correctly round the true real result of a
    /// preceding DW operation: if that result lies within the DW
    /// error bound of an `f64` midpoint, `hi+lo` may round the wrong
    /// way. Graillat, Muller, Ogita, arXiv:2611.30415 (2026), give
    /// high-level algorithms (CR-DWPlusDW) for the correctly rounded
    /// sum of two DW numbers; this function is ordinary IEEE
    /// addition of one pair. Signed-zero and overflowed-product
    /// short-circuits are outside the relative-error claim.
    #[inline]
    pub fn to_f64(self) -> f64 {
        if self.hi == 0.0 {
            return self.hi; // preserve signed zero
        }
        if self.hi.is_infinite() {
            // Overflowed DD product (hi = ±inf, lo = ∓inf/NaN):
            // the correctly rounded value is ±inf with hi's sign,
            // not NaN from hi + lo.
            return self.hi;
        }
        self.hi + self.lo
    }

    /// Correctly-rounded `f32` conversion of the pair's exact value.
    ///
    /// The naive `(hi + lo) as f32` can misround by double rounding when
    /// the value lies within half an f64 ulp of an f32 midpoint. Instead:
    /// take the f64-rounded candidate (within 1 f32 ulp of the truth),
    /// then compare the exact pair against the two midpoints adjacent to
    /// the candidate and step to a neighbour / break the tie to even.
    ///
    /// The conversion is correctly rounded with respect to the
    /// **pair's** exact real value (relative error ≤ `2^{-24}` versus
    /// that pair). A preceding DW operation's true real result is
    /// correctly rounded to binary32 only when the pair's proven
    /// error bound cannot reach an `f32` midpoint — the Ziv test in
    /// [`crate::bounds::ziv_round_f32`].
    pub fn to_f32(self) -> f32 {
        if self.hi.is_nan() {
            return f32::NAN;
        }
        if self.hi.is_infinite() {
            return self.hi as f32;
        }
        if self.lo.is_nan() {
            return f32::NAN;
        }
        if self.hi == 0.0 {
            return self.hi as f32; // preserve signed zero
        }
        let approx = (self.hi + self.lo) as f32;
        if approx.is_infinite() {
            // Overflow boundary: midpoint between f32::MAX and 2^128.
            let boundary = f64::from(f32::MAX) + mul_pow2(1.0, 103);
            let mag = self.abs();
            let over = mag.cmp_dd(DD::from_f64(boundary)) != Ordering::Less;
            return if over {
                if self.hi < 0.0 {
                    f32::NEG_INFINITY
                } else {
                    f32::INFINITY
                }
            } else if self.hi < 0.0 {
                -f32::MAX
            } else {
                f32::MAX
            };
        }
        // Step down if the pair is at/below the lower midpoint.
        let prev = next_down_f32(approx);
        if let Some(mid_lo) = midpoint_f32(prev, approx) {
            match self.cmp_dd(DD::from_f64(mid_lo)) {
                Ordering::Less => return prev,
                Ordering::Equal => {
                    if approx.to_bits() & 1 == 0 {
                        return approx;
                    }
                    return prev;
                }
                Ordering::Greater => {}
            }
        }
        // Step up if the pair is at/above the upper midpoint.
        let next = next_up_f32(approx);
        if let Some(mid_hi) = midpoint_f32(approx, next) {
            match self.cmp_dd(DD::from_f64(mid_hi)) {
                Ordering::Greater => return next,
                Ordering::Equal => {
                    if approx.to_bits() & 1 == 0 {
                        return approx;
                    }
                    return next;
                }
                Ordering::Less => {}
            }
        }
        approx
    }

    /// Newton iteration for `sqrt(a)` in double-double.
    ///
    /// Four steps of `x ← (x + a/x)/2` from `sqrt(hi)`. Not a JMP
    /// building block. Working relative bound `8 u²`
    /// ([`crate::bounds::EPS_DW_SQRT`]) on positive normalized
    /// inputs whose Newton intermediates stay finite and normal.
    /// Zero, negative, and non-finite arguments are outside that
    /// claim (`sqrt(0)` returns `(0, 0)`).
    pub fn sqrt(self) -> DD {
        if self.is_zero() {
            return DD::ZERO;
        }
        let mut x = DD::from_f64(self.hi.sqrt());
        for _ in 0..4 {
            // x_{n+1} = (x_n + a / x_n) / 2 (Newton for sqrt).
            x = x.add(self.div(x)).div_f64(2.0);
        }
        x
    }
}

/// Midpoint of two adjacent f32 values, exact in f64 (their sum needs at
/// most 25 significand bits). `None` if either side is infinite.
fn midpoint_f32(lo: f32, hi: f32) -> Option<f64> {
    if !lo.is_finite() || !hi.is_finite() {
        // Overflow-side midpoint only matters toward +inf from f32::MAX
        // (handled by the caller via the infinity branch) and -inf from
        // -f32::MAX, whose midpoint is -(MAX + 2^103).
        if lo == f32::MAX && hi == f32::INFINITY {
            return Some(f64::from(f32::MAX) + mul_pow2(1.0, 103));
        }
        if lo == f32::NEG_INFINITY && hi == -f32::MAX {
            return Some(-(f64::from(f32::MAX) + mul_pow2(1.0, 103)));
        }
        return None;
    }
    Some((f64::from(lo) + f64::from(hi)) / 2.0)
}

fn next_up_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            0.0
        } else {
            f32::from_bits(1)
        };
    }
    let b = x.to_bits();
    if x > 0.0 {
        f32::from_bits(b + 1)
    } else {
        f32::from_bits(b - 1)
    }
}

fn next_down_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            f32::from_bits(0x8000_0001)
        } else {
            -0.0
        };
    }
    let b = x.to_bits();
    if x > 0.0 {
        f32::from_bits(b - 1)
    } else {
        f32::from_bits(b + 1)
    }
}

// ---------------------------------------------------------------------
// Constants, computed at runtime in double-double from their series so
// no hand-typed decimal digits can be wrong beyond f64 precision.
// ---------------------------------------------------------------------

fn atanh_series(z: DD) -> DD {
    // atanh(z) = z + z^3/3 + z^5/5 + ...
    let z2 = z.mul(z);
    let mut term = z;
    let mut sum = z;
    for k in 1..200 {
        term = term.mul(z2);
        let contrib = term.div_f64((2 * k + 1) as f64);
        sum = sum.add(contrib);
        if contrib.hi.abs() < 1e-38 {
            break;
        }
    }
    sum
}

fn atan_series(z: DD) -> DD {
    // atan(z) = z - z^3/3 + z^5/5 - ...
    let z2 = z.mul(z);
    let mut term = z;
    let mut sum = z;
    for k in 1..300 {
        term = term.mul(z2);
        let contrib = term.div_f64((2 * k + 1) as f64);
        sum = if k % 2 == 1 {
            sum.sub(contrib)
        } else {
            sum.add(contrib)
        };
        if contrib.hi.abs() < 1e-38 {
            break;
        }
    }
    sum
}

/// ln(2) = 2 * atanh(1/3).
pub(crate) fn ln2_dd() -> DD {
    static V: OnceLock<DD> = OnceLock::new();
    *V.get_or_init(|| atanh_series(DD::ONE.div_f64(3.0)).mul_f64(2.0))
}

/// pi via Machin's formula: pi = 16*atan(1/5) - 4*atan(1/239).
pub(crate) fn pi_dd() -> DD {
    static V: OnceLock<DD> = OnceLock::new();
    *V.get_or_init(|| {
        let a = atan_series(DD::ONE.div_f64(5.0)).mul_f64(16.0);
        let b = atan_series(DD::ONE.div_f64(239.0)).mul_f64(4.0);
        a.sub(b)
    })
}

pub(crate) fn inv_ln2_dd() -> DD {
    static V: OnceLock<DD> = OnceLock::new();
    *V.get_or_init(|| DD::ONE.div(ln2_dd()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_f64() {
        assert_eq!(
            ln2_dd().to_f64().to_bits(),
            std::f64::consts::LN_2.to_bits()
        );
        assert_eq!(pi_dd().to_f64().to_bits(), std::f64::consts::PI.to_bits());
    }

    #[test]
    fn constants_match_known_lo_parts() {
        // ln2 = 0.69314718055994530941723212145817656807550013436025...
        // pi  = 3.14159265358979323846264338327950288419716939937510...
        let ln2 = ln2_dd();
        assert_eq!(ln2.hi.to_bits(), std::f64::consts::LN_2.to_bits());
        assert_eq!(ln2.to_f64().to_bits(), std::f64::consts::LN_2.to_bits());
        let pi = pi_dd();
        assert!((pi.hi - std::f64::consts::PI).abs() == 0.0);
        assert!(pi.lo > 1.0e-16 && pi.lo < 1.3e-16, "pi lo = {}", pi.lo);
        assert!(ln2.lo > 1.0e-17 && ln2.lo < 4.0e-17, "ln2 lo = {}", ln2.lo);
    }

    #[test]
    fn dd_arithmetic_exact_products() {
        // (1 + 2^-30) * (1 + 2^-30) = 1 + 2^-29 + 2^-60 exactly in DD.
        let a = DD::new(1.0 + mul_pow2(1.0, -30), 0.0);
        let p = a.mul(a);
        let expected_hi = 1.0 + mul_pow2(1.0, -29);
        assert_eq!(p.hi, expected_hi);
        assert!((p.lo - mul_pow2(1.0, -60)).abs() < 1e-33);
    }

    #[test]
    fn to_f32_rounding() {
        assert_eq!(DD::from_f64(0.1).to_f32().to_bits(), 0.1f32.to_bits());
        // Exact midpoint between 1.0 and next f32 must tie to even (1.0).
        let mid = (1.0f64 + f64::from(next_up_f32(1.0))) / 2.0;
        assert_eq!(DD::from_f64(mid).to_f32().to_bits(), 1.0f32.to_bits());
        // Midpoint plus a DD lo nudge above the tie must round up.
        let above = DD::new(mid, mul_pow2(1.0, -40));
        assert_eq!(above.to_f32().to_bits(), next_up_f32(1.0).to_bits());
        // Maximum finite / overflow boundary.
        assert_eq!(DD::from_f64(3.5e38).to_f32(), f32::INFINITY);
        assert_eq!(DD::from_f64(f64::from(f32::MAX)).to_f32(), f32::MAX);
        assert_eq!(DD::from_f64(-0.0).to_f32().to_bits(), (-0.0f32).to_bits());
        // Subnormal f32 result: 1e-42 * ... smallest subnormal is ~1.4e-45.
        assert_ne!(DD::from_f64(1e-42).to_f32().to_bits(), 0);
    }

    #[test]
    fn qts_matches_compensated_on_series_ranges() {
        // Quick-two-sum Horner must agree bit-for-bit with the
        // Knuth two-sum form on the ranges its callers use.
        let exp_coeffs = crate::exp::factorial_reciprocals();
        for &x in &[0.00034f64, -0.00034, 0.0027, -0.0027, 0.35, -0.35] {
            let a = DD::polyval_compensated(exp_coeffs.get(..=11).unwrap_or(&[]), x);
            let b = DD::polyval_compensated_qts(exp_coeffs.get(..=11).unwrap_or(&[]), x);
            assert_eq!(
                (a.hi.to_bits(), a.lo.to_bits()),
                (b.hi.to_bits(), b.lo.to_bits()),
                "exp series x={x}"
            );
        }
        for &x in &[-0.617f64, -0.25, 0.1, 0.617] {
            let a = DD::polyval_compensated(
                crate::trig_series::sin_coeffs().get(..=14).unwrap_or(&[]),
                x,
            );
            let b = DD::polyval_compensated_qts(
                crate::trig_series::sin_coeffs().get(..=14).unwrap_or(&[]),
                x,
            );
            assert_eq!(
                (a.hi.to_bits(), a.lo.to_bits()),
                (b.hi.to_bits(), b.lo.to_bits()),
                "sin series x={x}"
            );
            let a = DD::polyval_compensated(
                crate::log_pow::odd_reciprocals().get(..22).unwrap_or(&[]),
                x.abs() * 0.05,
            );
            let b = DD::polyval_compensated_qts(
                crate::log_pow::odd_reciprocals().get(..22).unwrap_or(&[]),
                x.abs() * 0.05,
            );
            assert_eq!(
                (a.hi.to_bits(), a.lo.to_bits()),
                (b.hi.to_bits(), b.lo.to_bits()),
                "ln series x={x}"
            );
        }
    }

    #[test]
    fn dd_sqrt_test() {
        let two = DD::from_f64(2.0);
        let r = two.sqrt();
        assert_eq!(r.to_f64().to_bits(), std::f64::consts::SQRT_2.to_bits());
        let back = r.mul(r);
        assert!((back.hi - 2.0).abs() < 1e-30);
    }
}
