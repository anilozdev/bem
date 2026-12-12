"""Cross-language differential test: Rust kernel (via ctypes) vs the
pure-Python mirror in `bem_py.reference`.

Seeds are fixed. f32 results must match bit-for-bit (max ULP = 0);
f64 results likewise (the mirror performs the identical DD operation
sequence). Exits non-zero on any mismatch.

Run from the repo root (after `cargo build --release -p bem-ffi`):

    python tests/differential/run_differential.py
"""

import math
import random
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import bem_py  # noqa: E402
import bem_py.reference as ref  # noqa: E402

FAILURES = []
COUNTS = {}


def check(name, got_bits, want_bits, detail=""):
    COUNTS[name] = COUNTS.get(name, 0) + 1
    if got_bits != want_bits:
        FAILURES.append(f"{name}: got {got_bits:x} want {want_bits:x} {detail}")


def f32b(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f64b(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def loguniform(rng, lo_exp, hi_exp):
    return math.ldexp(1.0 + rng.random(), rng.randint(lo_exp, hi_exp)) * rng.choice([1.0, -1.0])


def run_unary():
    rng = random.Random(42)
    cases_f32 = {
        "exp": lambda r: r.uniform(-90, 88),
        "exp2": lambda r: r.uniform(-140, 127),
        "expm1": lambda r: r.uniform(-50, 50),
        "ln": lambda r: abs(loguniform(r, -100, 100)),
        "log2": lambda r: abs(loguniform(r, -100, 100)),
        "sin": lambda r: rng.choice([r.uniform(-100, 100), loguniform(r, 0, 60), r.uniform(-1, 1)]),
        "cos": lambda r: rng.choice([r.uniform(-100, 100), loguniform(r, 0, 60), r.uniform(-1, 1)]),
        "tanh": lambda r: r.uniform(-25, 25),
        "erf": lambda r: r.uniform(-6, 6),
    }
    n = 140
    for name, gen in cases_f32.items():
        rust = getattr(bem_py, f"{name}_f32")
        pure = getattr(ref, f"{name}_f32")
        for _ in range(n):
            v = gen(rng)
            fv = struct.unpack("<f", struct.pack("<f", v))[0]
            check(f"f32.{name}", bem_py.to_bits_f32(rust(fv)), ref.to_bits_f32(pure(fv)), f"x={fv!r}")
    # f64 spot checks (mirror is slower; fewer samples).
    cases_f64 = {
        "exp": lambda r: r.uniform(-700, 700),
        "ln": lambda r: abs(loguniform(r, -300, 300)),
        "sin": lambda r: rng.choice([r.uniform(-1000, 1000), loguniform(r, 0, 100)]),
        "cos": lambda r: rng.choice([r.uniform(-1000, 1000), loguniform(r, 0, 100)]),
        "tanh": lambda r: r.uniform(-20, 20),
        "erf": lambda r: r.uniform(-6, 6),
    }
    for name, gen in cases_f64.items():
        rust = getattr(bem_py, f"{name}_f64")
        pure = getattr(ref, f"{name}_f64")
        for _ in range(35):
            v = gen(rng)
            check(f"f64.{name}", f64b(rust(v)), f64b(pure(v)), f"x={v!r}")
    # pow: positive bases, negative bases with integer exponents.
    for _ in range(120):
        x = abs(loguniform(rng, -20, 20))
        y = rng.uniform(-15, 15)
        fx = struct.unpack("<f", struct.pack("<f", x))[0]
        fy = struct.unpack("<f", struct.pack("<f", y))[0]
        check("f32.pow", bem_py.to_bits_f32(bem_py.pow_f32(fx, fy)),
              ref.to_bits_f32(ref.pow_f32(fx, fy)), f"x={fx!r} y={fy!r}")
        check("f64.pow", f64b(bem_py.pow_f64(x, y)), f64b(ref.pow_f64(x, y)), f"x={x!r} y={y!r}")
    for _ in range(40):
        x = -abs(loguniform(rng, -5, 5))
        y = float(rng.randint(-8, 8))
        fx = struct.unpack("<f", struct.pack("<f", x))[0]
        check("f32.pow-negint", bem_py.to_bits_f32(bem_py.pow_f32(fx, y)),
              ref.to_bits_f32(ref.pow_f32(fx, y)), f"x={fx!r} y={y!r}")
    # Activations use their own seed so the samples above stay put.
    rng_act = random.Random(0xA710)
    cases_act_f32 = {
        "log1p": lambda r: r.uniform(-0.999, 30),
        "sigmoid": lambda r: r.uniform(-80, 80),
        "log_sigmoid": lambda r: r.uniform(-80, 80),
        "softplus": lambda r: r.uniform(-80, 80),
        "silu": lambda r: r.uniform(-80, 80),
        "gelu": lambda r: r.uniform(-40, 20),
    }
    for name, gen in cases_act_f32.items():
        rust = getattr(bem_py, f"{name}_f32")
        pure = getattr(ref, f"{name}_f32")
        for _ in range(140):
            v = gen(rng_act)
            fv = struct.unpack("<f", struct.pack("<f", v))[0]
            check(f"f32.{name}", bem_py.to_bits_f32(rust(fv)), ref.to_bits_f32(pure(fv)), f"x={fv!r}")
    cases_act_f64 = {
        "log1p": lambda r: r.uniform(-0.999, 30),
        "sigmoid": lambda r: r.uniform(-80, 80),
        "log_sigmoid": lambda r: r.uniform(-80, 80),
        "softplus": lambda r: r.uniform(-80, 80),
        "silu": lambda r: r.uniform(-80, 80),
        "gelu": lambda r: r.uniform(-40, 12),
    }
    for name, gen in cases_act_f64.items():
        rust = getattr(bem_py, f"{name}_f64")
        pure = getattr(ref, f"{name}_f64")
        for _ in range(35):
            v = gen(rng_act)
            check(f"f64.{name}", f64b(rust(v)), f64b(pure(v)), f"x={v!r}")
    # Fixed hard points: series/ln boundary, saturation, subnormal gelu tail.
    hard = {
        "log1p": [-0.999, -0.5, -2.0 ** -52, 2.0 ** -52, 0.0625, -0.0625, 1e-20, 10.0, 1e6],
        "sigmoid": [-80.0, -40.0, -1.0, 0.0, 1.0, 37.0, 40.0, 80.0],
        "log_sigmoid": [-40.0, -1.0, 0.0, 1.0, 40.0],
        "softplus": [-40.0, -36.8256627260498, 0.0, 1.0, 33.0, 40.0],
        "silu": [-40.0, -1.0, 0.0, 1.0, 40.0],
        "gelu": [-40.0, -38.0, -10.0, -5.7, -4.0, 0.0, 4.0, 5.7, 8.5, 10.0],
    }
    for name, values in hard.items():
        rust32 = getattr(bem_py, f"{name}_f32")
        pure32 = getattr(ref, f"{name}_f32")
        rust64 = getattr(bem_py, f"{name}_f64")
        pure64 = getattr(ref, f"{name}_f64")
        for v in values:
            fv = struct.unpack("<f", struct.pack("<f", v))[0]
            check(f"f32.{name}.hard", bem_py.to_bits_f32(rust32(fv)), ref.to_bits_f32(pure32(fv)), f"x={fv!r}")
            check(f"f64.{name}.hard", f64b(rust64(v)), f64b(pure64(v)), f"x={v!r}")


def run_dot_and_layer():
    rng = random.Random(1234)
    lengths = [0, 1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 255, 256, 1000, 4097]
    for n in lengths:
        for trial in range(3):
            span = (1e-30, 1e30) if trial == 2 else (-4.0, 4.0)
            if trial == 2:
                a = [loguniform(rng, -30, 30) for _ in range(n)]
                b = [loguniform(rng, -30, 30) for _ in range(n)]
            else:
                a = [rng.uniform(*span) for _ in range(n)]
                b = [rng.uniform(*span) for _ in range(n)]
            for mode in ("sep", "fma"):
                check(f"dot.{mode}", bem_py.to_bits_f32(bem_py.dot_f32(a, b, mode)),
                      ref.to_bits_f32(ref.dot_f32(a, b, mode)), f"n={n}")
            bias = rng.uniform(-1, 1)
            fbias = struct.unpack("<f", struct.pack("<f", bias))[0]
            # Keep the layer out of tanh saturation for a meaningful check.
            a_small = [v * 1e-3 for v in a]
            b_small = [v for v in b[:n]]
            check("layer", bem_py.to_bits_f32(bem_py.deterministic_layer(a_small, b_small, fbias)),
                  ref.to_bits_f32(ref.deterministic_layer(a_small, b_small, fbias)), f"n={n}")


def _pack_f32(v):
    """Round to f32. Magnitudes past the f32 range become signed inf."""
    if math.isnan(v):
        return struct.unpack("<f", struct.pack("<f", v))[0]
    if math.isinf(v) or abs(v) > 3.4028234663852886e38:
        return math.copysign(float("inf"), v)
    return struct.unpack("<f", struct.pack("<f", v))[0]


def _bits_f32_seq(seq):
    return [bem_py.to_bits_f32(v) for v in seq]


def _bits_f64_seq(seq):
    return [f64b(float(v)) for v in seq]


def run_softmax():
    """Rust slice kernels vs the pure-Python mirror. Own seed."""
    rng = random.Random(0x50F7)
    lengths = [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 63, 64, 65]
    for n in lengths:
        trials = 1 if n >= 63 else 3
        for trial in range(trials):
            if trial == 2:
                xs = [loguniform(rng, -20, 8) for _ in range(n)]
            else:
                xs = [rng.uniform(-6.0, 6.0) for _ in range(n)]
            f32s = [struct.unpack("<f", struct.pack("<f", v))[0] for v in xs]
            check(
                "f64.logsumexp",
                f64b(bem_py.logsumexp_f64(xs)),
                f64b(ref.logsumexp_f64(xs)),
                f"n={n}",
            )
            check(
                "f32.logsumexp",
                bem_py.to_bits_f32(bem_py.logsumexp_f32(f32s)),
                ref.to_bits_f32(ref.logsumexp_f32(f32s)),
                f"n={n}",
            )
            for name in ("softmax", "log_softmax"):
                rust64 = getattr(bem_py, f"{name}_f64")(xs)
                pure64 = getattr(ref, f"{name}_f64")(xs)
                for i, (g, w) in enumerate(zip(_bits_f64_seq(rust64), _bits_f64_seq(pure64))):
                    check(f"f64.{name}", g, w, f"n={n} i={i}")
                rust32 = getattr(bem_py, f"{name}_f32")(f32s)
                pure32 = getattr(ref, f"{name}_f32")(f32s)
                for i, (g, w) in enumerate(zip(_bits_f32_seq(rust32), _bits_f32_seq(pure32))):
                    check(f"f32.{name}", g, w, f"n={n} i={i}")
    # Specials the mirror must reproduce bit-for-bit.
    specials = [
        [],
        [float("inf"), 1.0, float("-inf"), float("inf")],
        [float("-inf"), float("-inf")],
        [float("nan"), 1.0, float("inf")],
        [0.0, -0.0],
        [-0.0],
        [1e300, 1e300],
        [math.ldexp(1.0, -1074), math.ldexp(1.0, -1074)],
    ]
    for xs in specials:
        check(
            "f64.logsumexp.special",
            f64b(bem_py.logsumexp_f64(xs)),
            f64b(ref.logsumexp_f64(xs)),
            f"x={xs!r}",
        )
        for name in ("softmax", "log_softmax"):
            rust64 = getattr(bem_py, f"{name}_f64")(xs)
            pure64 = getattr(ref, f"{name}_f64")(xs)
            for i, (g, w) in enumerate(zip(_bits_f64_seq(rust64), _bits_f64_seq(pure64))):
                check(f"f64.{name}.special", g, w, f"i={i} x={xs!r}")
        f32s = [_pack_f32(v) for v in xs]
        check(
            "f32.logsumexp.special",
            bem_py.to_bits_f32(bem_py.logsumexp_f32(f32s)),
            ref.to_bits_f32(ref.logsumexp_f32(f32s)),
            f"x={f32s!r}",
        )


def run_numpy_torch():
    try:
        import numpy as np
    except Exception:
        print("numpy not available; skipping interop checks")
        return
    rng = np.random.default_rng(7)
    w = rng.standard_normal(4096, dtype=np.float32)
    x = rng.standard_normal(4096, dtype=np.float32)
    got = bem_py.deterministic_layer(w, x, 0.125)
    want = bem_py.deterministic_layer(w.tolist(), x.tolist(), 0.125)
    check("numpy.layer", bem_py.to_bits_f32(got), bem_py.to_bits_f32(want))
    logits = rng.standard_normal(64).astype(np.float32)
    sm = bem_py.softmax_f32(logits)
    sm_list = bem_py.softmax_f32(logits.tolist())
    for i, (a, b) in enumerate(zip(sm, sm_list)):
        check("numpy.softmax", bem_py.to_bits_f32(a), bem_py.to_bits_f32(b), f"i={i}")
    # Write into a caller-owned buffer (zero-copy out).
    dest = np.empty_like(logits)
    returned = bem_py.softmax_f32(logits, out=dest)
    assert returned is dest
    for i, (a, b) in enumerate(zip(dest, sm)):
        check("numpy.softmax.out", bem_py.to_bits_f32(a), bem_py.to_bits_f32(b), f"i={i}")
    # Shadow mode: a pure-Python layer verified against Rust.
    @bem_py.shadow_check
    def py_layer(weights, inputs, bias=0.0):
        return ref.deterministic_layer(weights, inputs, bias)

    out = py_layer(w.tolist()[:128], x.tolist()[:128], bias=0.25)
    check("shadow", bem_py.to_bits_f32(out),
          bem_py.to_bits_f32(bem_py.deterministic_layer(w[:128], x[:128], 0.25)))
    try:
        import torch

        wt = torch.from_numpy(w.copy())
        xt = torch.from_numpy(x.copy())
        got_t = bem_py.deterministic_layer(wt, xt, 0.125)
        check("torch.layer", bem_py.to_bits_f32(got_t), bem_py.to_bits_f32(want))
    except Exception as exc:  # torch optional
        print(f"torch interop skipped: {exc}")


def main():
    run_unary()
    run_dot_and_layer()
    run_softmax()
    run_numpy_torch()
    total = sum(COUNTS.values())
    for name in sorted(COUNTS):
        print(f"  {name}: {COUNTS[name]} checks")
    print(f"total checks: {total}")
    if FAILURES:
        print(f"FAILURES ({len(FAILURES)}):")
        for f in FAILURES[:20]:
            print(" ", f)
        return 1
    print("PASS: max ULP = 0 across all differential checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
