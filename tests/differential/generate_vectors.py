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
# Generated from a private RNG after the historical functions, so the
# existing vector lines (and the f32→f64 RNG handoff) stay byte-identical.
ACTIVATION_FUNCS = [
    "log1p", "sigmoid", "log_sigmoid", "softplus", "silu", "gelu",
]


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
        "log1p": mpmath.log1p,
        "sigmoid": _mp_sigmoid,
        "log_sigmoid": _mp_log_sigmoid,
        "softplus": _mp_softplus,
        "silu": _mp_silu,
        "gelu": _mp_gelu,
    }[name]
    return fn(mpf_x)


def _mp_sigmoid(v):
    # Split so neither side overflows the working precision.
    if v >= 0:
        return 1 / (1 + mpmath.exp(-v))
    e = mpmath.exp(v)
    return e / (1 + e)


def _mp_softplus(v):
    if v > 0:
        return v + mpmath.log1p(mpmath.exp(-v))
    return mpmath.log1p(mpmath.exp(v))


def _mp_log_sigmoid(v):
    return -_mp_softplus(-v)


def _mp_silu(v):
    return v * _mp_sigmoid(v)


def _mp_gelu(v):
    # erfc, not 1+erf: at dps=80, erf saturates to -1 long before gelu
    # flushes to zero, and the product would be a spurious 0.
    z = v / mpmath.sqrt(2)
    half = mpmath.mpf("0.5")
    if v >= 0:
        return v - half * v * mpmath.erfc(z)
    return half * v * mpmath.erfc(-z)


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
    if name == "log1p":
        return [v for v in base if v > -1.0] + [
            -1.0, -0.999999, -0.5, math.nextafter(-1.0, 0.0),
            2.0 ** -52, -(2.0 ** -52), 2.0 ** -53, -(2.0 ** -53),
            0.0625, -0.0625, 1e-20, -1e-20,
        ]
    if name == "sigmoid":
        return [v for v in base if abs(v) < 800] + [40.0, -40.0, 37.0, -37.5, -745.0, -749.0]
    if name == "softplus":
        return [v for v in base if -800 < v < 800] + [40.0, 33.0, 34.0, -36.8256627260498]
    if name == "log_sigmoid":
        return [v for v in base if abs(v) < 80] + [40.0, -40.0, 0.0]
    if name == "silu":
        return [v for v in base if abs(v) < 700] + [40.0, -40.0, 37.0]
    if name == "gelu":
        return [v for v in base if abs(v) <= 40] + [
            10.0, -10.0, 8.5, -8.5, 4.0, -4.0, 5.656854249492381, -5.656854249492381,
            -38.0, -37.6, -37.0, -36.0, 0.1, -0.1,
        ]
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
    # Private RNG: must not draw from `rng` (gen_f64 continues that stream).
    _append_f32_activations(lines, random.Random(0xA71AF320))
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
    _append_f64_activations(lines, random.Random(0xA71AF640))
    return "\n".join(lines) + "\n"


def _keep_activation_sample(name, fv):
    if name == "log1p" and fv <= -1.0:
        return False
    if name == "sigmoid" and not (-800 < fv < 800):
        return False
    if name == "softplus" and not (-800 < fv < 800):
        return False
    if name == "log_sigmoid" and not (-80 < fv < 80):
        return False
    if name == "silu" and not (-700 < fv < 700):
        return False
    if name == "gelu" and not (-40 < fv < 20):
        return False
    return True


def _append_f32_activations(lines, rng):
    for name in ACTIVATION_FUNCS:
        values = set()
        for v in domain_values(rng, name):
            fv = f32_from_decimal(v) if not math.isinf(v) else v
            if math.isfinite(fv):
                values.add(f32_bits(fv))
        tries = 0
        added = 0
        while added < 24 and tries < 400:
            tries += 1
            bits = rng.getrandbits(32)
            fv = struct.unpack("<f", struct.pack("<I", bits))[0]
            if not math.isfinite(fv) or not _keep_activation_sample(name, fv):
                continue
            values.add(bits)
            added += 1
        values.discard(0x80000000)
        for v in sorted(values):
            fv = struct.unpack("<f", struct.pack("<I", v))[0]
            try:
                exact = mp_fn(name, mpmath.mpf(fv))
            except Exception:
                continue
            if math.isnan(float(exact)):
                continue
            expected = f32_bits(float(exact))
            lines.append(f"{name} {v:08x} {expected:08x}")
        for special in (math.inf, -math.inf):
            try:
                exact = mp_fn(name, mpmath.mpf(special))
                if math.isnan(float(exact)):
                    continue
                # log_sigmoid(+inf) = -softplus(-inf) = -(+0) = -0.
                # mpmath's unary minus of 0 does not keep that sign.
                if name == "log_sigmoid" and special > 0 and float(exact) == 0.0:
                    expected = f32_bits(-0.0)
                else:
                    expected = f32_bits(float(exact))
                lines.append(f"{name} {f32_bits(special):08x} {expected:08x}")
            except Exception:
                continue


def _append_f64_activations(lines, rng):
    for name in ACTIVATION_FUNCS:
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
            if not math.isfinite(fv) or not _keep_activation_sample(name, fv):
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


def _mp_logsumexp(xs):
    mvs = [mpmath.mpf(x) for x in xs]
    m = max(mvs)
    total = mpmath.mpf(0)
    for v in mvs:
        total += mpmath.exp(v - m)
    return m + mpmath.log(total)


def _mp_softmax(xs):
    mvs = [mpmath.mpf(x) for x in xs]
    m = max(mvs)
    exps = [mpmath.exp(v - m) for v in mvs]
    total = sum(exps)
    return [e / total for e in exps]


def _mp_log_softmax(xs):
    lse = _mp_logsumexp(xs)
    return [mpmath.mpf(x) - lse for x in xs]


def _slice_cases():
    """Fixed finite arrays. A private RNG, not the unary vector stream."""
    rng = random.Random(0x50F7)
    seq = lambda n: [0.01 * (i - n / 2.0) for i in range(n)]
    cases = [
        [0.0],
        [1.0],
        [-2.5],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [1.0, 2.0, 3.0],
        [-1.0, 0.0, 1.0],
        # Spreads stay inside ~140 nats. At 80 decimal digits,
        # exp(x - max) for |x - max| ~ 700 underflows out of the
        # working precision, so the oracle would not be the
        # correctly rounded f64 value.
        [100.0, 0.0, -40.0],
        [88.0, 89.0, 88.5],
        [1e-20, 2e-20, -1e-20, 0.0],
        [math.ldexp(1.0, -1074), 1.0],
        [40.0, 0.0, -20.0],
        [-30.0, -28.0, 1.0],
        [0.5, 0.5, 0.5, 0.5],
        [0.1 * i for i in range(8)],
        [((i % 5) - 2) * 0.3 for i in range(17)],
        seq(63),
        seq(64),
        seq(65),
        [rng.uniform(-3.0, 3.0) for _ in range(12)],
    ]
    return cases


def _fmt_slice_line(name, inputs, outputs, width):
    def hx(v):
        if width == 8:
            return f"{f32_bits(v):08x}"
        return f"{f64_bits(v):016x}"
    inn = " ".join(hx(v) for v in inputs)
    out = " ".join(hx(float(v)) for v in outputs)
    return f"{name} {len(inputs)} {inn} {out}"


def gen_softmax_f64():
    lines = [
        "# f64 slice vectors: <fn> <n> <n input hex16> <outputs hex16>",
        "# logsumexp has one output; softmax and log_softmax have n.",
        "# Expected bits are mpmath at 80 digits, rounded once to f64.",
    ]
    for xs in _slice_cases():
        lines.append(_fmt_slice_line("logsumexp", xs, [_mp_logsumexp(xs)], 16))
        lines.append(_fmt_slice_line("softmax", xs, _mp_softmax(xs), 16))
        lines.append(_fmt_slice_line("log_softmax", xs, _mp_log_softmax(xs), 16))
    return "\n".join(lines) + "\n"


def gen_softmax_f32():
    lines = [
        "# f32 slice vectors: <fn> <n> <n input hex8> <outputs hex8>",
        "# logsumexp has one output; softmax and log_softmax have n.",
        "# Inputs are f32. Expected bits round the 80-digit value to",
        "# f64 and then to f32 (one cast of the f64 result).",
    ]
    for raw in _slice_cases():
        xs = [struct.unpack("<f", struct.pack("<f", v))[0] for v in raw]
        lines.append(_fmt_slice_line("logsumexp", xs, [_mp_logsumexp(xs)], 8))
        lines.append(_fmt_slice_line("softmax", xs, _mp_softmax(xs), 8))
        lines.append(_fmt_slice_line("log_softmax", xs, _mp_log_softmax(xs), 8))
    return "\n".join(lines) + "\n"


def main():
    rng = random.Random(20261210)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "f32_vectors.txt").write_text(gen_f32(rng))
    (OUT_DIR / "f64_vectors.txt").write_text(gen_f64(rng))
    # Separate files: the unary vector lines stay byte-identical.
    (OUT_DIR / "softmax_f64.txt").write_text(gen_softmax_f64())
    (OUT_DIR / "softmax_f32.txt").write_text(gen_softmax_f32())
    print(f"wrote {OUT_DIR / 'f32_vectors.txt'}")
    print(f"wrote {OUT_DIR / 'f64_vectors.txt'}")
    print(f"wrote {OUT_DIR / 'softmax_f64.txt'}")
    print(f"wrote {OUT_DIR / 'softmax_f32.txt'}")


if __name__ == "__main__":
    sys.exit(main())
