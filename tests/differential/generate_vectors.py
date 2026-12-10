"""Regenerate the golden vectors in tests/vectors/ using mpmath.

Expected values are computed at 80 decimal digits and rounded once to
f32/f64. Requires mpmath (a *development/test* dependency only; the
Rust core has zero dependencies). Run from the repo root:

    python tests/differential/generate_vectors.py
"""

import math
import random
import struct
import sys
from pathlib import Path

import mpmath

mpmath.mp.dps = 80

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "tests" / "vectors"

F32_FUNCS = [
    "exp", "exp2", "expm1", "ln", "log2", "sin", "cos", "tanh", "erf", "sqrt",
]
F64_FUNCS = F32_FUNCS[:]


def mp_fn(name, mpf_x):
    fn = {
        "exp": mpmath.exp,
        "exp2": lambda v: mpmath.exp(v * mpmath.log(2)),
        "expm1": mpmath.expm1,
        "ln": mpmath.log,
        "log2": lambda v: mpmath.log(v, 2),
        "sin": mpmath.sin,
        "cos": mpmath.cos,
        "tanh": mpmath.tanh,
        "erf": mpmath.erf,
        "sqrt": mpmath.sqrt,
    }[name]
    return fn(mpf_x)


def f32_bits(x):
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0xFF800000 if x < 0 else 0x7F800000


def f64_bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def f32_from_decimal(s):
    bits = f32_bits(float(s))
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def domain_values(rng, name, widen=1.0):
    """Interesting finite inputs per function (as Python floats)."""
    base = [
        0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.25, 1.5,
        3.141592653589793, -3.141592653589793, 1e-8, -1e-8, 1e8, -1e8,
        88.0, -88.0, 89.0, 100.0, -100.0, 709.0, -709.0, 710.0,
        1e30, -1e30, 1e-30, -1e-30, 0.1, 0.9999999999999999,
    ]
    if name in ("ln", "log2", "sqrt"):
        vals = [v for v in base if v > 0] + [5e-324, 1e-300, 1e300, 4.0, 0.0625]
        return [v for v in vals if math.isfinite(v)]
    if name == "exp":
        return [v for v in base if -800 < v < 800]
    if name == "erf":
        return [v for v in base if abs(v) <= 10] + [3.0, -3.0, 5.5]
    if name in ("sin", "cos"):
        return [v for v in base if abs(v) < 1e32] + [1e6, -1e6, 1e12, 123456.789]
    return base


def gen_f32(rng):
    lines = ["# f32 unary vectors: <fn> <input_bits_hex8> <expected_bits_hex8>"]
    for name in F32_FUNCS:
        values = set()
        for v in domain_values(rng, name):
            fv = f32_from_decimal(v) if not math.isinf(v) else v
            if math.isfinite(fv):
                values.add(f32_bits(fv))
        # Random finite bit patterns in a moderate range per function.
        tries = 0
        added = 0
        while added < 24 and tries < 400:
            tries += 1
            bits = rng.getrandbits(32)
            fv = struct.unpack("<f", struct.pack("<I", bits))[0]
            if not math.isfinite(fv):
                continue
            if name in ("ln", "log2", "sqrt") and fv <= 0:
                continue
            if name == "exp" and not (-100 < fv < 90):
                continue
            if name == "exp2" and not (-150 < fv < 129):
                continue
            values.add(bits)
            added += 1
        # Specials: infinities (expected inf/nan per IEEE; nan excluded --
        # NaN payloads are checked with isnan assertions in Rust tests).
        # Negative zero is excluded: mpmath loses its sign, and signed-zero
        # behaviour is covered by Rust unit tests instead.
        values.discard(0x80000000)
        for v in sorted(values):
            fv = struct.unpack("<f", struct.pack("<I", v))[0]
            try:
                exact = mp_fn(name, mpmath.mpf(fv))
            except Exception:
                continue
            expected = f32_bits(float(exact))
            if math.isnan(float(exact)):
                continue
            lines.append(f"{name} {v:08x} {expected:08x}")
        for special in (math.inf, -math.inf):
            try:
                exact = mp_fn(name, mpmath.mpf(special))
                if math.isnan(float(exact)):
                    continue
                expected = f32_bits(float(exact))
                lines.append(f"{name} {f32_bits(special):08x} {expected:08x}")
            except Exception:
                continue
    return "\n".join(lines) + "\n"


def gen_f64(rng):
    lines = ["# f64 unary vectors: <fn> <input_bits_hex16> <expected_bits_hex16>"]
    for name in F64_FUNCS:
        values = set()
        for v in domain_values(rng, name):
            if math.isfinite(v):
                values.add(f64_bits(v))
        tries = 0
        added = 0
        while added < 24 and tries < 400:
            tries += 1
            bits = rng.getrandbits(64)
            fv = struct.unpack("<d", struct.pack("<Q", bits))[0]
            if not math.isfinite(fv):
                continue
            if name in ("ln", "log2", "sqrt") and fv <= 0:
                continue
            if name == "exp" and not (-745 < fv < 710):
                continue
            if name == "exp2" and not (-1100 < fv < 1025):
                continue
            values.add(bits)
            added += 1
        values.discard(0x8000000000000000)
        for v in sorted(values):
            fv = struct.unpack("<d", struct.pack("<Q", v))[0]
            try:
                exact = mp_fn(name, mpmath.mpf(fv))
                if math.isnan(float(exact)):
                    continue
                expected = f64_bits(float(exact))
                lines.append(f"{name}_f64 {v:016x} {expected:016x}")
            except Exception:
                continue
    return "\n".join(lines) + "\n"


def main():
    rng = random.Random(20261210)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "f32_vectors.txt").write_text(gen_f32(rng))
    (OUT_DIR / "f64_vectors.txt").write_text(gen_f64(rng))
    print(f"wrote {OUT_DIR / 'f32_vectors.txt'}")
    print(f"wrote {OUT_DIR / 'f64_vectors.txt'}")


if __name__ == "__main__":
    sys.exit(main())
