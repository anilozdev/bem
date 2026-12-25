#!/usr/bin/env python3
"""Adversarial mpmath check of double-word primitive error bounds.

Replays the Dekker sequences mirrored in `python/bem_py/reference.py`
and, for `div_compensated` / compensated Horner, the exact `dd.rs`
operation order. Measured relative errors must stay inside the bounds
documented in `ARCHITECTURE.md`. This script is a verification aid; it
does not change kernel bits.

    PYTHONPATH=python python tests/differential/dd_error_bounds.py
"""

from __future__ import annotations

import math
import random
import sys

from mpmath import mp, mpf, sqrt as mpsqrt

mp.prec = 240

from bem_py.reference import DD, _quick_two_sum, _two_prod, _two_sum

U = mpf(2) ** -53
U2 = U * U
EPS = {
    "add": 3 * U2 + 13 * U2 * U,
    "add_f64": 2 * U2,
    "mul": 7 * U2,
    "mul_f64": 3 * U2,
    "div": 8 * U2,
    "div_f64": 4 * U2,
    "div_compensated": 16 * U2,
    "sqrt": 8 * U2,
    "polyval": (4 + 2 * 11) * U2,
}

MIN_N = mpf(2) ** -900
MAX_N = mpf(2) ** 900


def dw(x: DD) -> mpf:
    return mpf(x.hi) + mpf(x.lo)


def rel(approx: mpf, exact: mpf) -> mpf:
    return abs(approx - exact) / abs(exact)


def in_domain(*vals: float) -> bool:
    for v in vals:
        if not math.isfinite(v) or v == 0.0:
            return False
        av = abs(v)
        if av < float(MIN_N) or av > float(MAX_N):
            return False
    return True


def div_compensated(x: DD, o: DD) -> DD:
    q1 = x.hi / o.hi
    p, e = _two_prod(q1, o.hi)
    s, es = _two_sum(x.hi, -p)
    r_lo = ((x.lo - e) - q1 * o.lo) + es
    r = DD.new(s, r_lo)
    q2 = r.hi / o.hi
    return DD.new(q1, q2)


def polyval(coeffs: list[DD], x: float, qts: bool) -> DD:
    top = coeffs[-1]
    p = top.hi
    e = top.lo
    for coeff in reversed(coeffs[:-1]):
        prod, pi_err = _two_prod(p, x)
        if qts:
            s, sigma = _quick_two_sum(coeff.hi, prod)
        else:
            s, sigma = _two_sum(prod, coeff.hi)
        e = e * x + pi_err
        e = e + sigma + coeff.lo
        p = s
    return DD.new(p, e)


def horner_exact(coeffs: list[DD], x: float) -> mpf:
    acc = mpf(0)
    xx = mpf(x)
    for c in reversed(coeffs):
        acc = acc * xx + dw(c)
    return acc


def main() -> int:
    rng = random.Random(0xDDB0_0D5)
    worst = {k: mpf(0) for k in EPS}
    failures: list[str] = []

    def consider(name: str, err: mpf) -> None:
        if err > worst[name]:
            worst[name] = err
        if err > EPS[name] * (1 + 16 * U):
            failures.append(f"{name}: {float(err):.6e} > {float(EPS[name]):.6e}")

    # JMP 2017 AccurateDWPlusDW example, relative error ≈ 2.25 u².
    x = DD(9007199254740991.0, -9007199254740991.0 / 2**54)
    y = DD(-9007199254740987.0 / 2.0, -9007199254740991.0 / 2**56)
    consider("add", rel(dw(x.add(y)), dw(x) + dw(y)))

    def rand_f(emin: int, emax: int) -> float:
        e = rng.randint(emin, emax)
        m = rng.uniform(0.5, 1.0)
        if rng.random() < 0.5:
            m = -m
        return math.ldexp(m, e)

    def rand_dd(emin: int, emax: int, overlap: bool) -> DD:
        hi = rand_f(emin, emax)
        ulp = math.ulp(hi)
        if overlap:
            lo = math.copysign(0.5 * ulp * rng.uniform(0.85, 1.15), hi)
        else:
            lo = (rng.random() - 0.5) * ulp
        return DD.new(hi, lo)

    for i in range(4000):
        overlap = i % 4 == 0
        x = rand_dd(-200, 200, overlap)
        y = rand_dd(-200, 200, overlap)
        if i % 9 == 0:
            y = DD.new(-x.hi, -x.lo)
        if i % 11 == 0:
            x = rand_dd(-900, -800, True)
            y = rand_dd(-40, 40, True)
        if i % 13 == 0:
            x = rand_dd(800, 900, True)
            y = rand_dd(-40, 40, False)

        s = x.add(y)
        exact = dw(x) + dw(y)
        if exact != 0 and in_domain(s.hi) and MIN_N <= abs(exact) <= MAX_N:
            consider("add", rel(dw(s), exact))

        yf = rand_f(-200, 200)
        s = x.add_f64(yf)
        exact = dw(x) + mpf(yf)
        if exact != 0 and in_domain(s.hi) and MIN_N <= abs(exact) <= MAX_N:
            consider("add_f64", rel(dw(s), exact))

        p = x.mul(y)
        exact = dw(x) * dw(y)
        if exact != 0 and in_domain(p.hi, p.lo) and MIN_N <= abs(exact) <= MAX_N:
            consider("mul", rel(dw(p), exact))

        p = x.mul_f64(yf)
        exact = dw(x) * mpf(yf)
        if exact != 0 and in_domain(p.hi) and MIN_N <= abs(exact) <= MAX_N:
            consider("mul_f64", rel(dw(p), exact))

        if y.hi != 0.0:
            q = x.div(y)
            exact = dw(x) / dw(y)
            if exact != 0 and in_domain(q.hi) and MIN_N <= abs(exact) <= MAX_N:
                consider("div", rel(dw(q), exact))
            qc = div_compensated(x, y)
            if exact != 0 and in_domain(qc.hi) and MIN_N <= abs(exact) <= MAX_N:
                consider("div_compensated", rel(dw(qc), exact))

        if yf != 0.0:
            q = x.div_f64(yf)
            exact = dw(x) / mpf(yf)
            if exact != 0 and in_domain(q.hi) and MIN_N <= abs(exact) <= MAX_N:
                consider("div_f64", rel(dw(q), exact))

        if x.hi > 0.0 and in_domain(x.hi):
            r = x.sqrt()
            if in_domain(r.hi):
                consider("sqrt", rel(dw(r), mpsqrt(dw(x))))

    coeffs = [DD.from_f64(1.0)]
    c = DD.from_f64(1.0)
    for n in range(1, 12):
        c = c.div_f64(float(n))
        coeffs.append(c)
    for xv in (0.0, 0.00034, -0.00034, 0.35, -0.35, 0.1, -0.2):
        exact = horner_exact(coeffs, xv)
        if exact == 0:
            continue
        consider("polyval", rel(dw(polyval(coeffs, xv, False)), exact))
        consider("polyval", rel(dw(polyval(coeffs, xv, True)), exact))

    print("worst relative error / bound:")
    for name, err in worst.items():
        print(
            f"  {name:18s} {float(err):.6e}  bound {float(EPS[name]):.6e}  "
            f"ratio {float(err / EPS[name]):.4f}"
        )
    if failures:
        print("FAILURES:")
        for line in failures:
            print(" ", line)
        return 1
    print("all measured errors are within the stated bounds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
