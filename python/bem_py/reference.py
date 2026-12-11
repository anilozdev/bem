"""Pure-Python reference implementation mirroring the Rust kernels.

The double-double arithmetic below performs *exactly the same sequence
of IEEE-754 binary64 operations* as `crates/bem-elem/src/dd.rs` (same
error-free transformations, same series orders, same break conditions),
and the reduction topology mirrors `crates/bem-core/src/reduce.rs`
(64-element leaves, 4 lanes, adjacent-pair tree; sin/cos reduction uses
Python big integers with the same scales as `bigint.rs`/`trig.rs`).

Python floats are binary64 with round-to-nearest, and each operation
here rounds once — so finished ``*_f32``/``*_f64`` results are expected
to be bit-identical to the Rust implementation. This module is a test
oracle only; production code paths call the Rust library.
"""

from __future__ import annotations

import math
import struct
from fractions import Fraction

# ---------------------------------------------------------------- DD


def _split(a):
    c = 134217729.0 * a
    hi = c - (c - a)
    return hi, a - hi


def _two_sum(a, b):
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _quick_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


def _two_prod(a, b):
    p = a * b
    if math.isfinite(p) and (math.isinf(134217729.0 * a) or math.isinf(134217729.0 * b)):
        # Scaled Dekker split for huge operands (mirrors dd.rs):
        # prescale overflowing operands by 2^-28, rescale error.
        na = 28 if math.isinf(134217729.0 * a) else 0
        nb = 28 if math.isinf(134217729.0 * b) else 0
        a_s = _mul_pow2(a, -na)
        b_s = _mul_pow2(b, -nb)
        ps = a_s * b_s
        ah, al = _split(a_s)
        bh, bl = _split(b_s)
        e_s = ((ah * bh - ps) + ah * bl + al * bh) + al * bl
        return p, _mul_pow2(e_s, na + nb)
    ah, al = _split(a)
    bh, bl = _split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _mul_pow2(x, k):
    while k > 0:
        step = min(k, 500)
        x *= math.ldexp(1.0, step)
        k -= step
    while k < 0:
        step = max(k, -500)
        x *= math.ldexp(1.0, step)
        k -= step
    return x


class DD:
    __slots__ = ("hi", "lo")

    def __init__(self, hi, lo=0.0):
        self.hi, self.lo = hi, lo

    @staticmethod
    def new(hi, lo):
        hi, lo = _quick_two_sum(hi, lo)
        return DD(hi, lo)

    @staticmethod
    def from_f64(x):
        return DD(x, 0.0)

    def neg(self):
        return DD(-self.hi, -self.lo)

    def abs(self):
        return self.neg() if self.hi < 0 else self

    def add(self, o):
        if math.isinf(self.hi) or math.isinf(o.hi):
            if math.isinf(self.hi) and math.isinf(o.hi) and self.hi != o.hi:
                return DD(float("nan"), 0.0)
            hi = self.hi if math.isinf(self.hi) else o.hi
            return DD(hi, 0.0)
        s, e = _two_sum(self.hi, o.hi)
        t, e2 = _two_sum(self.lo, o.lo)
        e = e + t
        s, e = _quick_two_sum(s, e)
        e = e + e2
        hi, lo = _quick_two_sum(s, e)
        return DD(hi, lo)

    def add_f64(self, b):
        if math.isinf(self.hi) or math.isinf(b):
            if math.isinf(self.hi) and math.isinf(b) and self.hi != b:
                return DD(float("nan"), 0.0)
            hi = self.hi if math.isinf(self.hi) else b
            return DD(hi, 0.0)
        s, e = _two_sum(self.hi, b)
        e = e + self.lo
        hi, lo = _quick_two_sum(s, e)
        return DD(hi, lo)

    def sub(self, o):
        return self.add(o.neg())

    def sub_f64(self, b):
        return self.add_f64(-b)

    def mul(self, o):
        p, e = _two_prod(self.hi, o.hi)
        if math.isinf(p):
            return DD(p, 0.0)
        e = e + (self.hi * o.lo + self.lo * o.hi)
        hi, lo = _quick_two_sum(p, e)
        return DD(hi, lo)

    def mul_f64(self, b):
        p, e = _two_prod(self.hi, b)
        if math.isinf(p):
            return DD(p, 0.0)
        e = e + self.lo * b
        hi, lo = _quick_two_sum(p, e)
        return DD(hi, lo)

    def div(self, o):
        q1 = self.hi / o.hi
        r = self.sub(o.mul_f64(q1))
        q2 = r.hi / o.hi
        r = r.sub(o.mul_f64(q2))
        q3 = r.hi / o.hi
        s, e = _quick_two_sum(q1, q2)
        hi, lo = _quick_two_sum(s, e + q3)
        return DD(hi, lo)

    def div_f64(self, b):
        q1 = self.hi / b
        r = self.sub(DD.from_f64(b).mul_f64(q1))
        q2 = r.hi / b
        r = r.sub(DD.from_f64(b).mul_f64(q2))
        q3 = r.hi / b
        s, e = _quick_two_sum(q1, q2)
        hi, lo = _quick_two_sum(s, e + q3)
        return DD(hi, lo)

    def scale_pow2(self, k):
        return DD(_mul_pow2(self.hi, k), _mul_pow2(self.lo, k))

    def is_zero(self):
        return self.hi == 0.0

    def sqrt(self):
        if self.is_zero():
            return DD(0.0, 0.0)
        x = DD.from_f64(math.sqrt(self.hi))
        for _ in range(4):
            x = x.add(self.div(x)).div_f64(2.0)
        return x

    def to_f64(self):
        if self.hi == 0.0:
            return self.hi
        if math.isinf(self.hi):
            return self.hi
        return self.hi + self.lo

    def cmp(self, o):
        if self.hi < o.hi:
            return -1
        if self.hi > o.hi:
            return 1
        if self.lo < o.lo:
            return -1
        if self.lo > o.lo:
            return 1
        return 0

    def to_f32(self):
        """Mirror of Rust DD::to_f32 (midpoint/step-to-neighbour method)."""
        if math.isnan(self.hi):
            return float("nan")
        if math.isinf(self.hi):
            return math.copysign(math.inf, self.hi)
        if math.isnan(self.lo):
            return float("nan")
        if self.hi == 0.0:
            return _f32(self.hi)  # signed zero
        approx = _f32(self.hi + self.lo)
        if math.isinf(approx):
            boundary = _f32_max_as_f64() + math.ldexp(1.0, 103)
            mag = self.abs()
            over = mag.cmp(DD.from_f64(boundary)) >= 0
            if over:
                return math.copysign(math.inf, self.hi)
            return math.copysign(_f32_max_as_f64(), self.hi)
        prev = _next_down_f32(approx)
        mid_lo = _midpoint_f32(prev, approx)
        if mid_lo is not None:
            c = self.cmp(DD.from_f64(mid_lo))
            if c < 0:
                return prev
            if c == 0:
                return approx if (_f32_bits(approx) & 1) == 0 else prev
        nxt = _next_up_f32(approx)
        mid_hi = _midpoint_f32(approx, nxt)
        if mid_hi is not None:
            c = self.cmp(DD.from_f64(mid_hi))
            if c > 0:
                return nxt
            if c == 0:
                return approx if (_f32_bits(approx) & 1) == 0 else nxt
        return approx


def _f32(x):
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _f32_from_bits(b):
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def _f32_max_as_f64():
    return _f32_from_bits(0x7F7FFFFF)


def _next_up_f32(x):
    if math.isnan(x):
        return x
    if x == 0.0:
        return _f32_from_bits(0x80000000) if math.copysign(1.0, x) < 0 else _f32_from_bits(1)
    b = _f32_bits(x)
    return _f32_from_bits(b + 1) if x > 0 else _f32_from_bits(b - 1)


def _next_down_f32(x):
    if math.isnan(x):
        return x
    if x == 0.0:
        return _f32_from_bits(0x80000001) if math.copysign(1.0, x) > 0 else _f32_from_bits(0x80000000)
    b = _f32_bits(x)
    return _f32_from_bits(b - 1) if x > 0 else _f32_from_bits(b + 1)


def _midpoint_f32(lo, hi):
    if not (math.isfinite(lo) and math.isfinite(hi)):
        if _f32_bits(lo) == 0x7F7FFFFF and math.isinf(hi):
            return _f32_max_as_f64() + math.ldexp(1.0, 103)
        if math.isinf(lo) and lo < 0 and _f32_bits(hi) == 0xFF7FFFFF:
            return -(_f32_max_as_f64() + math.ldexp(1.0, 103))
        return None
    return (lo + hi) / 2.0


# ---------------------------------------------------------------- constants


def _atanh_series(z):
    z2 = z.mul(z)
    term = z
    total = z
    for k in range(1, 200):
        term = term.mul(z2)
        contrib = term.div_f64(float(2 * k + 1))
        total = total.add(contrib)
        if abs(contrib.hi) < 1e-38:
            break
    return total


def _atan_series(z):
    z2 = z.mul(z)
    term = z
    total = z
    for k in range(1, 300):
        term = term.mul(z2)
        contrib = term.div_f64(float(2 * k + 1))
        total = total.sub(contrib) if k % 2 == 1 else total.add(contrib)
        if abs(contrib.hi) < 1e-38:
            break
    return total


_LN2 = None
_PI = None


def ln2_dd():
    global _LN2
    if _LN2 is None:
        _LN2 = _atanh_series(DD.from_f64(1.0).div_f64(3.0)).mul_f64(2.0)
    return _LN2


def pi_dd():
    global _PI
    if _PI is None:
        a = _atan_series(DD.from_f64(1.0).div_f64(5.0)).mul_f64(16.0)
        b = _atan_series(DD.from_f64(1.0).div_f64(239.0)).mul_f64(4.0)
        _PI = a.sub(b)
    return _PI


def _inv_ln2_dd():
    return DD.from_f64(1.0).div(ln2_dd())


# ---------------------------------------------------------------- exp family


def _exp_series(r):
    term = DD.from_f64(1.0)
    total = DD.from_f64(1.0)
    for n in range(1, 120):
        term = term.mul(r).div_f64(float(n))
        total = total.add(term)
        if abs(term.hi) < 1e-38:
            break
    return total


_TURNS16384 = None


def _turns_16384():
    global _TURNS16384
    if _TURNS16384 is None:
        c1 = _exp_series(ln2_dd().mul_f64(0.00006103515625))
        powers = [c1]
        for _ in range(13):
            powers.append(powers[-1].mul(powers[-1]))
        table = [DD.from_f64(1.0)] * 16384
        for j in range(1, 16384):
            bit = (j & -j).bit_length() - 1
            table[j] = table[j ^ (1 << bit)].mul(powers[bit])
        _TURNS16384 = table
    return _TURNS16384


def exp_dd(x):
    if math.isnan(x.hi):
        return x
    if x.hi > 710.0:
        return DD(math.inf, 0.0)
    if x.hi < -750.0:
        return DD(0.0, 0.0)
    inv = _inv_ln2_dd()
    # Reduction modulo ln2/16384, mirroring exp.rs: k16384 = round(x*16384/ln2),
    # r = x - k16384*(ln2/16384), 16384th-turn restored from the table.
    k16384 = int(round(x.hi * inv.hi * 16384.0))
    # Python round() is banker's; exact .5 cases do not occur for the
    # irrational multiplier in practice, and r stays tiny either way.
    r = x.sub(ln2_dd().mul_f64(0.00006103515625).mul_f64(float(k16384)))
    return _exp_series(r).mul(_turns_16384()[k16384 % 16384]).scale_pow2(k16384 // 16384)


def expm1_dd(x):
    if math.isnan(x.hi):
        return x
    if x.hi > 710.0:
        return DD(math.inf, 0.0)
    if x.hi < -750.0:
        return DD.from_f64(-1.0)
    if abs(x.hi) < 0.5:
        term = x
        total = x
        for n in range(2, 200):
            term = term.mul(x).div_f64(float(n))
            total = total.add(term)
            if abs(term.hi) < 1e-38:
                break
        return total
    return exp_dd(x).sub_f64(1.0)


def exp2_dd(x):
    if math.isnan(x.hi):
        return x
    if x.hi > 4096.0:
        return DD(math.inf, 0.0)
    if x.hi < -4096.0:
        return DD(0.0, 0.0)
    k = math.floor(x.hi)
    frac = x.sub_f64(float(k))
    return exp_dd(frac.mul(ln2_dd())).scale_pow2(int(k))


# ---------------------------------------------------------------- log family


def ln_dd(x):
    d = x
    adj = 0
    while ((struct.unpack("<Q", struct.pack("<d", d.hi))[0] >> 52) & 0x7FF) == 0 and d.hi != 0.0:
        d = d.scale_pow2(52)
        adj += 52
        if adj > 1200:
            break
    bits = struct.unpack("<Q", struct.pack("<d", d.hi))[0]
    field = (bits >> 52) & 0x7FF
    e_raw = field - 1023
    m_hi = struct.unpack("<d", struct.pack("<Q", (bits & ((1 << 52) - 1)) | (1023 << 52)))[0]
    m = DD.new(m_hi, _mul_pow2(d.lo, -e_raw))
    e = e_raw - adj
    if m.hi > 1.4142135623730951:
        m = m.scale_pow2(-1)
        e += 1
    z = m.sub_f64(1.0).div(m.add_f64(1.0))
    return _atanh_series(z).mul_f64(2.0).add(ln2_dd().mul_f64(float(e)))


def log2_dd(x):
    return ln_dd(x).div(ln2_dd())


# ---------------------------------------------------------------- trig (big-int reduction)


def _atan_inv_scaled(n, bits):
    scale = 1 << bits
    term = scale // n
    total = term
    total_neg = False
    k = 1
    while True:
        term //= n * n
        if term == 0:
            break
        contrib = term // (2 * k + 1)
        if contrib == 0:
            break
        if k % 2 == 1:
            total -= contrib
        else:
            total += contrib
        k += 1
    assert total >= 0
    return total


_PI_SCALED_CACHE = {}


def pi_scaled(bits):
    if bits in _PI_SCALED_CACHE:
        return _PI_SCALED_CACHE[bits]
    guard = 64
    a = _atan_inv_scaled(5, bits + guard) * 16
    b = _atan_inv_scaled(239, bits + guard) * 4
    v = (a - b) >> guard
    _PI_SCALED_CACHE[bits] = v
    return v


def _top53(v):
    bl = v.bit_length()
    if bl > 53:
        return v >> (bl - 53)
    if bl == 0:
        return 0
    return v << (53 - bl)


def _scaled_to_dd(mag, neg, scale_bits):
    if mag == 0:
        return DD(0.0, 0.0)
    bl = mag.bit_length()
    hi_val = _mul_pow2(float(_top53(mag)), bl - 53 - scale_bits)
    lo_val = 0.0
    if bl > 53:
        captured = _top53(mag) << (bl - 53)
        rem = mag - captured
        if rem:
            rbl = rem.bit_length()
            lo_val = _mul_pow2(float(_top53(rem)), rbl - 53 - scale_bits)
    return DD.new(-hi_val if neg else hi_val, -lo_val if neg else lo_val)


def reduce_pi2(x):
    """Mirror of Rust trig::reduce_pi2 for x >= 0 finite."""
    if x < 0.8:
        return DD.from_f64(x), 0
    bits = struct.unpack("<Q", struct.pack("<d", x))[0]
    e = ((bits >> 52) & 0x7FF) - 1023
    mantissa = (bits & ((1 << 52) - 1)) | (1 << 52)
    w = 240 + max(e, 0)
    shift = w + e - 52
    big_x = mantissa << shift
    half_pi = pi_scaled(w) >> 1
    q, r = divmod(big_x, half_pi)
    if 2 * r >= half_pi:
        q += 1
        prod = q * half_pi
        if big_x < prod:
            return _scaled_to_dd(prod - big_x, True, w), q & 3
        return _scaled_to_dd(big_x - prod, False, w), q & 3
    return _scaled_to_dd(r, False, w), q & 3


def _sin_series(r):
    r2 = r.mul(r).neg()
    term = r
    total = r
    for n in range(1, 100):
        denom = float((2 * n) * (2 * n + 1))
        term = term.mul(r2).div_f64(denom)
        total = total.add(term)
        if abs(term.hi) < 1e-38:
            break
    return total


def _cos_series(r):
    r2 = r.mul(r).neg()
    term = DD.from_f64(1.0)
    total = DD.from_f64(1.0)
    for n in range(1, 100):
        denom = float((2 * n - 1) * (2 * n))
        term = term.mul(r2).div_f64(denom)
        total = total.add(term)
        if abs(term.hi) < 1e-38:
            break
    return total


def sin_dd(x):
    sign = math.copysign(1.0, x) < 0
    r, q = reduce_pi2(abs(x))
    s = _sin_series(r)
    c = _cos_series(r)
    v = (s, c, s.neg(), c.neg())[q]
    return v.neg() if sign else v


def cos_dd(x):
    r, q = reduce_pi2(abs(x))
    s = _sin_series(r)
    c = _cos_series(r)
    return (c, s.neg(), c.neg(), s)[q]


def tanh_dd(x):
    if x.hi > 20.0:
        return DD.from_f64(1.0)
    if x.hi < -20.0:
        return DD.from_f64(-1.0)
    if abs(x.hi) < 0.5:
        e = expm1_dd(x.mul_f64(2.0))
        return e.div(e.add_f64(2.0))
    e = exp_dd(x.mul_f64(2.0))
    return e.sub_f64(1.0).div(e.add_f64(1.0))


def erf_dd(x):
    if x.hi > 6.0:
        return DD.from_f64(1.0)
    if x.hi < -6.0:
        return DD.from_f64(-1.0)
    x2 = x.mul(x).neg()
    term = x
    total = x
    for n in range(1, 400):
        term = (
            term.mul(x2)
            .mul_f64(float(2 * n - 1))
            .div_f64(float(n))
            .div_f64(float(2 * n + 1))
        )
        total = total.add(term)
        if abs(term.hi) < 1e-38:
            break
    factor = DD.from_f64(2.0).div(pi_dd().sqrt())
    return total.mul(factor)


# ---------------------------------------------------------------- scalar wrappers


def _wrap_unary(x, fn_dd, to_f32=False, specials=None):
    xf = float(x)
    if specials is not None:
        r = specials(xf)
        if r is not None:
            return r
    result = fn_dd(DD.from_f64(xf))
    return result.to_f32() if to_f32 else result.to_f64()


def _nan_or_inf(x, inf_result):
    if math.isnan(x):
        return x
    if math.isinf(x):
        return inf_result(x)
    return None


def exp_f64(x):
    r = _nan_or_inf(float(x), lambda v: math.inf if v > 0 else 0.0)
    return r if r is not None else exp_dd(DD.from_f64(float(x))).to_f64()


def exp_f32(x):
    xf = _f32(float(x))
    r = _nan_or_inf(xf, lambda v: math.inf if v > 0 else 0.0)
    return r if r is not None else exp_dd(DD.from_f64(xf)).to_f32()


def expm1_f64(x):
    xf = float(x)
    if xf == 0.0:
        return xf  # preserve signed zero: expm1(-0) = -0
    r = _nan_or_inf(xf, lambda v: math.inf if v > 0 else -1.0)
    return r if r is not None else expm1_dd(DD.from_f64(xf)).to_f64()


def expm1_f32(x):
    xf = _f32(float(x))
    if xf == 0.0:
        return xf  # preserve signed zero: expm1(-0) = -0
    r = _nan_or_inf(xf, lambda v: math.inf if v > 0 else -1.0)
    return r if r is not None else expm1_dd(DD.from_f64(xf)).to_f32()


def exp2_f64(x):
    r = _nan_or_inf(float(x), lambda v: math.inf if v > 0 else 0.0)
    return r if r is not None else exp2_dd(DD.from_f64(float(x))).to_f64()


def exp2_f32(x):
    xf = _f32(float(x))
    r = _nan_or_inf(xf, lambda v: math.inf if v > 0 else 0.0)
    return r if r is not None else exp2_dd(DD.from_f64(xf)).to_f32()


def ln_f64(x):
    xf = float(x)
    if math.isnan(xf) or xf < 0:
        return float("nan")
    if xf == 0.0:
        return -math.inf
    if math.isinf(xf):
        return math.inf
    if xf == 1.0:
        return 0.0
    return ln_dd(DD.from_f64(xf)).to_f64()


def ln_f32(x):
    xf = _f32(float(x))
    if math.isnan(xf) or xf < 0:
        return float("nan")
    if xf == 0.0:
        return -math.inf
    if math.isinf(xf):
        return math.inf
    if xf == 1.0:
        return 0.0
    return ln_dd(DD.from_f64(xf)).to_f32()


def log2_f64(x):
    xf = float(x)
    if math.isnan(xf) or xf < 0:
        return float("nan")
    if xf == 0.0:
        return -math.inf
    if math.isinf(xf):
        return math.inf
    return log2_dd(DD.from_f64(xf)).to_f64()


def log2_f32(x):
    xf = _f32(float(x))
    if math.isnan(xf) or xf < 0:
        return float("nan")
    if xf == 0.0:
        return -math.inf
    if math.isinf(xf):
        return math.inf
    return log2_dd(DD.from_f64(xf)).to_f32()


def sin_f64(x):
    xf = float(x)
    if math.isnan(xf):
        return xf
    if math.isinf(xf):
        return float("nan")
    if xf == 0.0:
        return xf
    return sin_dd(xf).to_f64()


def sin_f32(x):
    xf = _f32(float(x))
    if math.isnan(xf):
        return xf
    if math.isinf(xf):
        return float("nan")
    if xf == 0.0:
        return xf
    return sin_dd(xf).to_f32()


def cos_f64(x):
    xf = float(x)
    if math.isnan(xf):
        return xf
    if math.isinf(xf):
        return float("nan")
    return cos_dd(xf).to_f64()


def cos_f32(x):
    xf = _f32(float(x))
    if math.isnan(xf):
        return xf
    if math.isinf(xf):
        return float("nan")
    return cos_dd(xf).to_f32()


def tanh_f64(x):
    xf = float(x)
    if math.isnan(xf):
        return xf
    if math.isinf(xf):
        return 1.0 if xf > 0 else -1.0
    if xf == 0.0:
        return xf
    return tanh_dd(DD.from_f64(xf)).to_f64()


def tanh_f32(x):
    xf = _f32(float(x))
    if math.isnan(xf):
        return xf
    if math.isinf(xf):
        return 1.0 if xf > 0 else -1.0
    if xf == 0.0:
        return xf
    return tanh_dd(DD.from_f64(xf)).to_f32()


def erf_f64(x):
    xf = float(x)
    if math.isnan(xf):
        return xf
    if math.isinf(xf):
        return 1.0 if xf > 0 else -1.0
    if xf == 0.0:
        return xf
    return erf_dd(DD.from_f64(xf)).to_f64()


def erf_f32(x):
    xf = _f32(float(x))
    if math.isnan(xf):
        return xf
    if math.isinf(xf):
        return 1.0 if xf > 0 else -1.0
    if xf == 0.0:
        return xf
    return erf_dd(DD.from_f64(xf)).to_f32()


def _is_odd_integer(y):
    if not (math.isfinite(y) and y == math.trunc(y)):
        return False
    a = abs(y)
    if a >= 4503599627370496.0:
        return False
    return int(a) & 1 == 1


def _pow_int_dd(base, exp):
    if exp == 0:
        return DD.from_f64(1.0)
    neg = exp < 0
    n = abs(exp)
    result = DD.from_f64(1.0)
    b = base
    while n > 0:
        if n & 1:
            result = result.mul(b)
        n >>= 1
        if n > 0:
            b = b.mul(b)
    if neg:
        if math.isinf(result.hi):
            return DD(-0.0 if result.hi < 0 else 0.0, 0.0)
        if result.hi == 0.0:
            return DD(-math.inf if math.copysign(1.0, result.hi) < 0 else math.inf, 0.0)
        return DD.from_f64(1.0).div(result)
    return result


def _pow_dd(x, y):
    if math.isfinite(y) and y == math.trunc(y) and abs(y) <= 10000.0:
        return _pow_int_dd(DD.from_f64(x), int(y))
    mag = exp_dd(ln_dd(DD.from_f64(abs(x))).mul(DD.from_f64(y)))
    return mag.neg() if (x < 0 and _is_odd_integer(y)) else mag


def _pow_special(x, y):
    if y == 0.0:
        return DD.from_f64(1.0)
    if x == 1.0:
        return DD.from_f64(1.0)
    if math.isnan(x) or math.isnan(y):
        return DD(float("nan"), 0.0)
    if x == 0.0:
        odd = math.copysign(1.0, x) < 0 and _is_odd_integer(y)
        if y > 0:
            return DD(-0.0 if odd else 0.0, 0.0)
        return DD(-math.inf if odd else math.inf, 0.0)
    if x < 0 and not (math.isfinite(y) and y == math.trunc(y)):
        return DD(float("nan"), 0.0)
    return None


def pow_f64(x, y):
    xf, yf = float(x), float(y)
    special = _pow_special(xf, yf)
    if special is not None:
        return special.to_f64()
    return _pow_dd(xf, yf).to_f64()


def pow_f32(x, y):
    xf, yf = _f32(float(x)), _f32(float(y))
    special = _pow_special(xf, yf)
    if special is not None:
        return special.to_f32()
    return _pow_dd(xf, yf).to_f32()


# ---------------------------------------------------------------- log1p and activations
#
# Branch structure, thresholds, series length, and continued-fraction
# depth match crates/bem-elem/src/activate.rs. f32 is one cast of the
# f64 result (the double-rounding route the golden generator and the
# exhaustive sweep both compare against).

_LOG1P_SERIES_MAX = 0.0625
_LOG1P_SERIES_TERMS = 20
_SIGMOID_ONE = 40.0
_SIGMOID_ZERO = -750.0
_SOFTPLUS_LINEAR = 40.0
_GELU_LINEAR = 10.0
_GELU_FLUSH = -50.0
_GELU_ERF_Z = 4.0
_ROUND_MAGIC = 4503599627370496.0  # 2^52, ties-to-even, |y| < 2^51

_INV_SQRT2 = None
_SQRT_PI = None
_SQRT_2PI = None


def _inv_sqrt2():
    global _INV_SQRT2
    if _INV_SQRT2 is None:
        _INV_SQRT2 = DD.from_f64(2.0).sqrt().scale_pow2(-1)
    return _INV_SQRT2


def _sqrt_pi():
    global _SQRT_PI
    if _SQRT_PI is None:
        _SQRT_PI = pi_dd().sqrt()
    return _SQRT_PI


def _sqrt_2pi():
    global _SQRT_2PI
    if _SQRT_2PI is None:
        _SQRT_2PI = pi_dd().mul_f64(2.0).sqrt()
    return _SQRT_2PI


def _nan_dd():
    return DD(float("nan"), 0.0)


def _neg_zero_dd():
    return DD(-0.0, 0.0)


def _round_nearest_i64(y):
    """Mirror of cody_waite::round_nearest_i64 (magic 2^52, trunc toward 0)."""
    return int((y + _ROUND_MAGIC) - _ROUND_MAGIC)


def _round_ties_even_nonneg(x):
    """Nearest integer, ties to even, for a non-negative value below 2^53."""
    f = math.floor(x)
    diff = x - f
    if diff > 0.5:
        return float(f + 1)
    if diff < 0.5:
        return float(f)
    if f & 1 == 0:
        return float(f)
    return float(f + 1)


def log1p_dd(x):
    if math.isnan(x.hi):
        return _nan_dd()
    if x.hi == 0.0 and x.lo == 0.0:
        return x
    if math.isinf(x.hi):
        return x if x.hi > 0 else _nan_dd()
    if x.hi < -1.0 or (x.hi == -1.0 and x.lo < 0.0):
        return _nan_dd()
    if x.hi == -1.0 and x.lo == 0.0:
        return DD(float("-inf"), 0.0)
    if abs(x.hi) < _LOG1P_SERIES_MAX:
        term = x
        total = x
        neg = x.neg()
        for k in range(2, _LOG1P_SERIES_TERMS + 1):
            coef = (k - 1) / k
            term = term.mul(neg).mul_f64(coef)
            total = total.add(term)
        return total
    s = DD.from_f64(1.0).add(x)
    if math.isinf(s.hi):
        return DD(float("inf"), 0.0)
    if s.hi == 0.0 and s.lo == 0.0:
        return DD(float("-inf"), 0.0)
    if s.hi < 0.0:
        return _nan_dd()
    return ln_dd(s)


def sigmoid_dd(x):
    if math.isnan(x.hi):
        return _nan_dd()
    if x.hi >= _SIGMOID_ONE:
        return DD.from_f64(1.0)
    if x.hi <= _SIGMOID_ZERO:
        return DD.from_f64(0.0)
    if x.hi >= 0.0:
        e = exp_dd(x.neg())
        return DD.from_f64(1.0).div(DD.from_f64(1.0).add(e))
    e = exp_dd(x)
    return e.div(DD.from_f64(1.0).add(e))


def softplus_dd(x):
    if math.isnan(x.hi):
        return _nan_dd()
    if x.hi >= _SOFTPLUS_LINEAR:
        return x
    if x.hi > 0.0:
        return x.add(log1p_dd(exp_dd(x.neg())))
    return log1p_dd(exp_dd(x))


def log_sigmoid_dd(x):
    return softplus_dd(x.neg()).neg()


def silu_dd(x):
    if math.isnan(x.hi):
        return _nan_dd()
    if x.hi == 0.0 and x.lo == 0.0:
        return x
    if x.hi >= _SIGMOID_ONE:
        return x
    if x.hi <= _SIGMOID_ZERO:
        return _neg_zero_dd()
    return x.mul(sigmoid_dd(x))


def _erfc_depth(z_hi):
    if z_hi >= 12.0:
        return 24
    if z_hi >= 8.0:
        return 28
    if z_hi >= 6.0:
        return 50
    return 80


def _erfc_cf_denom(z):
    n = _erfc_depth(z.hi)
    f = z
    for m in range(n, 0, -1):
        f = z.add(DD.from_f64(m * 0.5).div(f))
    return f


def _erfc_moderate(z):
    e = exp_dd(z.mul(z).neg())
    return e.div(_sqrt_pi().mul(_erfc_cf_denom(z)))


def _gelu_negative_tail(z):
    y = z.mul(z).neg()
    k = _round_nearest_i64(y.hi / ln2_dd().hi)
    r = y.sub(ln2_dd().mul_f64(float(k)))
    er = exp_dd(r)
    f = _erfc_cf_denom(z)
    mag = z.mul(er).div(_sqrt_2pi().mul(f))
    if k >= -1022:
        return mag.scale_pow2(k).to_f64()
    shift = k + 1074
    scaled = mag.scale_pow2(shift).to_f64()
    n = _round_ties_even_nonneg(scaled)
    return DD.from_f64(n).scale_pow2(-1074).to_f64()


def gelu_dd(x):
    if math.isnan(x.hi):
        return _nan_dd()
    if x.hi >= _GELU_LINEAR:
        return x
    if x.hi <= _GELU_FLUSH:
        return _neg_zero_dd()
    if x.hi == 0.0 and x.lo == 0.0:
        return x
    z = x.mul(_inv_sqrt2())
    if abs(z.hi) <= _GELU_ERF_Z:
        return x.mul_f64(0.5).mul(DD.from_f64(1.0).add(erf_dd(z)))
    if z.hi > 0.0:
        c = _erfc_moderate(z)
        return x.sub(x.mul_f64(0.5).mul(c))
    return DD.from_f64(-_gelu_negative_tail(z.neg()))


def _f64_of(x, kernel):
    xf = float(x)
    if math.isnan(xf):
        return xf
    return kernel(DD.from_f64(xf)).to_f64()


def _f32_of(x, kernel_f64):
    xf = _f32(float(x))
    if math.isnan(xf):
        return xf
    return _f32(kernel_f64(xf))


def log1p_f64(x):
    return _f64_of(x, log1p_dd)


def log1p_f32(x):
    return _f32_of(x, log1p_f64)


def sigmoid_f64(x):
    return _f64_of(x, sigmoid_dd)


def sigmoid_f32(x):
    return _f32_of(x, sigmoid_f64)


def log_sigmoid_f64(x):
    return _f64_of(x, log_sigmoid_dd)


def log_sigmoid_f32(x):
    return _f32_of(x, log_sigmoid_f64)


def softplus_f64(x):
    return _f64_of(x, softplus_dd)


def softplus_f32(x):
    return _f32_of(x, softplus_f64)


def silu_f64(x):
    return _f64_of(x, silu_dd)


def silu_f32(x):
    return _f32_of(x, silu_f64)


def gelu_f64(x):
    return _f64_of(x, gelu_dd)


def gelu_f32(x):
    return _f32_of(x, gelu_f64)


# ---------------------------------------------------------------- bem-core mirror


LEAF_BLOCK = 64


def _r32(x):
    return _f32(x)


def mul_add_sep_f32(a, b, c):
    return _r32(_r32(a * b) + c)


def mul_add_fused_f32(a, b, c):
    exact = Fraction(_f32(a)) * Fraction(_f32(b)) + Fraction(_f32(c))
    return _r32(float(exact))


def _leaf(get_pair, leaf_len, mode):
    lanes = [0.0, 0.0, 0.0, 0.0]
    for i in range(leaf_len):
        a, b = get_pair(i)
        acc = lanes[i % 4]
        if mode == "sep":
            lanes[i % 4] = _r32(_r32(a * b) + acc)
        else:
            lanes[i % 4] = mul_add_fused_f32(a, b, acc)
    return _r32(_r32(lanes[0] + lanes[1]) + _r32(lanes[2] + lanes[3]))


def _combine(partials):
    if not partials:
        return 0.0
    while len(partials) > 1:
        nxt = []
        i = 0
        while i + 1 < len(partials):
            nxt.append(_r32(partials[i] + partials[i + 1]))
            i += 2
        if i < len(partials):
            nxt.append(partials[i])
        partials = nxt
    return partials[0]


def _reduce_pairs(pairs, mode):
    partials = []
    start = 0
    n = len(pairs)
    while start < n:
        leaf_len = min(LEAF_BLOCK, n - start)
        base = start
        partials.append(_leaf(lambda i, b=base: pairs[b + i], leaf_len, mode))
        start += leaf_len
    return _combine(partials)


def dot_f32(a, b, mode="sep"):
    av = [_f32(float(v)) for v in a]
    bv = [_f32(float(v)) for v in b]
    if len(av) != len(bv):
        raise ValueError("dot_f32 length mismatch")
    return _reduce_pairs(list(zip(av, bv)), mode)


def sum_f32(values, mode="sep"):
    av = [_f32(float(v)) for v in values]
    return _reduce_pairs([(v, 1.0) for v in av], mode)


def deterministic_layer(weights, inputs, bias=0.0):
    acc = dot_f32(weights, inputs, "sep")
    return tanh_f32(_r32(acc + _f32(float(bias))))


def to_bits_f32(x):
    return _f32_bits(_f32(float(x)))


# ---------------------------------------------------------------- slice reductions
#
# logsumexp / softmax / log_softmax. The sum of shifted exponentials uses
# the same 64-leaf, 4-lane, adjacent-pair tree as bem-core, with
# double-double addition (not an f64 sum). f32 is one cast of the f64
# result, except that an f32 NaN payload is preserved and a NaN this
# kernel manufactures uses the fixed quiet payloads below.


_QNAN_F64 = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000000))[0]
_QNAN_F32 = struct.unpack("<f", struct.pack("<I", 0x7FC00000))[0]


def _shifted_exp(v, m):
    # `==` treats +0 and -0 as one maximum. exp(0) = 1.
    if v == m:
        return DD.from_f64(1.0)
    if not math.isfinite(v):
        return DD.from_f64(0.0)
    return exp_dd(DD.from_f64(v).sub_f64(m))


def _leaf_sum_dd(values):
    lanes = [DD.from_f64(0.0) for _ in range(4)]
    for i, v in enumerate(values):
        lanes[i % 4] = lanes[i % 4].add(v)
    return lanes[0].add(lanes[1]).add(lanes[2].add(lanes[3]))


def _sum_dd(values):
    if not values:
        return DD.from_f64(0.0)
    partials = []
    start = 0
    n = len(values)
    while start < n:
        partials.append(_leaf_sum_dd(values[start : start + LEAF_BLOCK]))
        start += LEAF_BLOCK
    while len(partials) > 1:
        nxt = []
        i = 0
        while i + 1 < len(partials):
            nxt.append(partials[i].add(partials[i + 1]))
            i += 2
        if i < len(partials):
            nxt.append(partials[i])
        partials = nxt
    return partials[0]


def _prepare_slice(xs):
    """Return ('empty'|'nan'|'posinf'|'neginf'|'finite', payload)."""
    if not xs:
        return ("empty", None)
    nan = None
    inf_count = 0
    m = float("-inf")
    for v in xs:
        if math.isnan(v):
            if nan is None:
                nan = v
        elif math.isinf(v) and v > 0.0:
            inf_count += 1
        elif v > m:
            m = v
    if nan is not None:
        return ("nan", nan)
    if inf_count:
        return ("posinf", inf_count)
    if math.isinf(m):
        return ("neginf", None)
    exps = [_shifted_exp(v, m) for v in xs]
    total = _sum_dd(exps)
    # ln(1) = 0. A zero maximum plus that +0 is +0.
    if total.hi == 1.0 and total.lo == 0.0:
        lse = DD.from_f64(0.0) if m == 0.0 else DD.from_f64(m)
    else:
        lse = DD.from_f64(m).add(ln_dd(total))
    return ("finite", (exps, total, lse))


def _cast_f32_result(v):
    if math.isnan(v):
        return _QNAN_F32
    return _f32(v)


def logsumexp_f64(values):
    """`m + ln(sum(exp(x_i - m)))`. Empty and all `-inf` are `-inf`."""
    xs = [float(v) for v in values]
    kind, payload = _prepare_slice(xs)
    if kind == "empty" or kind == "neginf":
        return float("-inf")
    if kind == "nan":
        return payload
    if kind == "posinf":
        return float("inf")
    _exps, _total, lse = payload
    return lse.to_f64()


def logsumexp_f32(values):
    """f32 logsumexp: one promotion, one cast. Preserves an f32 NaN payload."""
    xs = [_f32(float(v)) for v in values]
    for v in xs:
        if math.isnan(v):
            return v
    return _cast_f32_result(logsumexp_f64(xs))


def _softmax_f64_into(xs):
    kind, payload = _prepare_slice(xs)
    n = len(xs)
    if kind == "empty":
        return []
    if kind == "nan":
        return [payload] * n
    if kind == "neginf":
        return [_QNAN_F64] * n
    if kind == "posinf":
        share = 1.0 / float(payload)
        return [share if math.isinf(v) and v > 0.0 else 0.0 for v in xs]
    exps, total, _lse = payload
    return [e.div(total).to_f64() for e in exps]


def _log_softmax_f64_into(xs):
    kind, payload = _prepare_slice(xs)
    n = len(xs)
    if kind == "empty":
        return []
    if kind == "nan":
        return [payload] * n
    if kind == "neginf":
        return [_QNAN_F64] * n
    if kind == "posinf":
        return [float("-inf") if math.isfinite(v) else _QNAN_F64 for v in xs]
    _exps, _total, lse = payload
    return [DD.from_f64(v).sub(lse).to_f64() for v in xs]


def softmax_f64(values):
    """Stable softmax. `+inf` positions share `1/k`; all `-inf` is NaN."""
    return _softmax_f64_into([float(v) for v in values])


def log_softmax_f64(values):
    """`x_i - logsumexp(x)` in double-double, one rounding."""
    return _log_softmax_f64_into([float(v) for v in values])


def softmax_f32(values):
    """f32 softmax: one cast of the f64 kernel, f32 NaN payload preserved."""
    xs = [_f32(float(v)) for v in values]
    for v in xs:
        if math.isnan(v):
            return [v] * len(xs)
    return [_cast_f32_result(v) for v in _softmax_f64_into(xs)]


def log_softmax_f32(values):
    """f32 log-softmax: one cast of the f64 kernel, f32 NaN payload preserved."""
    xs = [_f32(float(v)) for v in values]
    for v in xs:
        if math.isnan(v):
            return [v] * len(xs)
    return [_cast_f32_result(v) for v in _log_softmax_f64_into(xs)]
