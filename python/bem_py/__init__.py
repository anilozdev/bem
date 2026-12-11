"""Python bridge for BitExact-Math (`bem_py`, layer 3).

Loads the Rust `bem` shared library (cdylib) via `ctypes` and passes
raw buffer pointers from NumPy arrays / PyTorch tensors / `array('f')`
with **zero copies**. The library is located via, in order:

1. the `BEM_LIB` environment variable,
2. the bundled library inside the installed package
   (`bem_py/_libs/` — present in wheels built by
   `scripts/build_wheel.py`),
3. `<repo>/target/release/` then `<repo>/target/debug/`
   (local development builds),
4. the package directory itself, then the system loader path.
"""

from __future__ import annotations

import ctypes
import os
import struct
from array import array as _array
from pathlib import Path

__all__ = [
    "abi_version",
    "deterministic_layer",
    "dot_f32",
    "dot_f64",
    "sum_f32",
    "sum_f64",
    "mul_add_sep_f32",
    "mul_add_fused_f32",
    "exp_f32",
    "exp_f64",
    "exp2_f32",
    "exp2_f64",
    "expm1_f32",
    "expm1_f64",
    "ln_f32",
    "ln_f64",
    "log2_f32",
    "log2_f64",
    "sin_f32",
    "sin_f64",
    "cos_f32",
    "cos_f64",
    "tanh_f32",
    "tanh_f64",
    "erf_f32",
    "erf_f64",
    "log1p_f32",
    "log1p_f64",
    "sigmoid_f32",
    "sigmoid_f64",
    "log_sigmoid_f32",
    "log_sigmoid_f64",
    "softplus_f32",
    "softplus_f64",
    "silu_f32",
    "silu_f64",
    "gelu_f32",
    "gelu_f64",
    "logsumexp_f32",
    "logsumexp_f64",
    "softmax_f32",
    "softmax_f64",
    "log_softmax_f32",
    "log_softmax_f64",
    "sqrt_f32",
    "sqrt_f64",
    "pow_f32",
    "pow_f64",
    "to_bits_f32",
    "to_bits_f64",
    "from_bits_f32",
    "from_bits_f64",
    "rust_reference_bits",
    "ulp_distance_f32",
    "shadow_check",
    "load_library",
]

_LIB_NAME = {"win32": "bem.dll", "darwin": "libbem.dylib"}.get(__import__("sys").platform, "libbem.so")


def _candidate_paths():
    env = os.environ.get("BEM_LIB")
    if env:
        yield Path(env)
    root = Path(__file__).resolve().parents[2]
    name = _LIB_NAME
    yield Path(__file__).resolve().parent / "_libs" / name
    yield root / "target" / "release" / name
    yield root / "target" / "debug" / name
    yield Path(__file__).resolve().parent / name
    yield Path(name)


def load_library(path=None):
    """Load (and cache) the bem shared library, returning the CDLL."""
    global _LIB
    if _LIB is not None and path is None:
        return _LIB
    if path is None:
        for cand in _candidate_paths():
            if cand.exists():
                path = str(cand)
                break
        else:
            raise FileNotFoundError(
                "bem shared library not found; build it with "
                "`cargo build -p bem-ffi --release` or set BEM_LIB"
            )
    lib = ctypes.CDLL(str(path))
    _declare_signatures(lib)
    _LIB = lib
    return lib


_LIB = None


def _declare_signatures(lib):
    f32 = ctypes.c_float
    f64 = ctypes.c_double
    u32 = ctypes.c_uint32
    usz = ctypes.c_size_t
    pf32 = ctypes.POINTER(f32)
    pf64 = ctypes.POINTER(f64)
    lib.bem_abi_version.restype = u32
    lib.bem_dot_f32.restype = f32
    lib.bem_dot_f32.argtypes = [pf32, pf32, usz, u32]
    lib.bem_dot_f64.restype = f64
    lib.bem_dot_f64.argtypes = [pf64, pf64, usz, u32]
    lib.bem_sum_f32.restype = f32
    lib.bem_sum_f32.argtypes = [pf32, usz, u32]
    lib.bem_sum_f64.restype = f64
    lib.bem_sum_f64.argtypes = [pf64, usz, u32]
    lib.bem_deterministic_layer_f32.restype = f32
    lib.bem_deterministic_layer_f32.argtypes = [pf32, pf32, usz, f32]
    lib.bem_mul_add_sep_f32.restype = f32
    lib.bem_mul_add_sep_f32.argtypes = [f32, f32, f32]
    lib.bem_mul_add_fused_f32.restype = f32
    lib.bem_mul_add_fused_f32.argtypes = [f32, f32, f32]
    for name in (
        "exp", "exp2", "expm1", "ln", "log2", "sin", "cos", "tanh", "erf", "sqrt",
        "log1p", "sigmoid", "log_sigmoid", "softplus", "silu", "gelu",
    ):
        for typ, suffix in ((f32, "f32"), (f64, "f64")):
            fn = getattr(lib, f"bem_{name}_{suffix}")
            fn.restype = typ
            fn.argtypes = [typ]
    for typ, suffix in ((f32, "f32"), (f64, "f64")):
        fn = getattr(lib, f"bem_pow_{suffix}")
        fn.restype = typ
        fn.argtypes = [typ, typ]
    _erf_buf = getattr(lib, "bem_erf_f64_buf")
    _erf_buf.restype = None
    _erf_buf.argtypes = [ctypes.POINTER(f64), usz]
    i32 = ctypes.c_int32
    for name in ("logsumexp",):
        for typ, suffix in ((f32, "f32"), (f64, "f64")):
            fn = getattr(lib, f"bem_{name}_{suffix}")
            fn.restype = typ
            fn.argtypes = [ctypes.POINTER(typ), usz]
    for name in ("softmax", "log_softmax"):
        for typ, suffix in ((f32, "f32"), (f64, "f64")):
            fn = getattr(lib, f"bem_{name}_{suffix}")
            fn.restype = i32
            fn.argtypes = [ctypes.POINTER(typ), ctypes.POINTER(typ), usz]
    for name in ("exp", "tanh", "sin", "cos", "ln"):
        for typ, suffix in ((f32, "f32"), (f64, "f64")):
            fn = getattr(lib, f"bem_{name}_{suffix}_buf")
            fn.restype = None
            fn.argtypes = [ctypes.POINTER(typ), usz]


def _lib():
    return _LIB if _LIB is not None else load_library()


def abi_version():
    return _lib().bem_abi_version()


def to_bits_f32(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def from_bits_f32(bits):
    return struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]


def to_bits_f64(x):
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def from_bits_f64(bits):
    return struct.unpack("<d", struct.pack("<Q", int(bits) & 0xFFFFFFFFFFFFFFFF))[0]


def ulp_distance_f32(a, b):
    """ULP distance between two f32-representable values."""
    def mono(bits):
        return (~bits & 0xFFFFFFFF) if bits & 0x80000000 else (bits | 0x80000000)
    return abs(mono(to_bits_f32(a)) - mono(to_bits_f32(b)))


def _as_f32_buffer(x):
    """Return (ctypes pointer, length, keepalive, converted_array_or_None).

    Accepts NumPy arrays and PyTorch tensors (converted through NumPy)
    with no copy when already contiguous float32; anything else is
    converted via `array('f')` (C double->float rounding per element).
    """
    # PyTorch tensor duck-typing.
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        try:
            import numpy as np

            x = x.detach().cpu().numpy()
        except Exception:
            pass
    if hasattr(x, "ctypes") and hasattr(x, "dtype"):
        import numpy as np

        arr = np.ascontiguousarray(x, dtype=np.float32)
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(arr.size), arr, None
    arr = _array("f", [float(v) for v in x])
    ptr = ctypes.cast(arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    return ptr, len(arr), arr, arr


def _as_f64_buffer(x):
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        try:
            import numpy as np

            x = x.detach().cpu().numpy()
        except Exception:
            pass
    if hasattr(x, "ctypes") and hasattr(x, "dtype"):
        import numpy as np

        arr = np.ascontiguousarray(x, dtype=np.float64)
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), int(arr.size), arr, None
    arr = _array("d", [float(v) for v in x])
    ptr = ctypes.cast(arr.buffer_info()[0], ctypes.POINTER(ctypes.c_double))
    return ptr, len(arr), arr, arr


def _mode_id(mode):
    if mode in ("sep", "StrictSep", 0):
        return 0
    if mode in ("fma", "StrictFma", 1):
        return 1
    raise ValueError(f"unknown reduction mode: {mode!r} (use 'sep' or 'fma')")


def dot_f32(a, b, mode="sep"):
    pa, na, ka, _ = _as_f32_buffer(a)
    pb, nb, kb, _ = _as_f32_buffer(b)
    if na != nb:
        raise ValueError("dot_f32 length mismatch")
    return float(_lib().bem_dot_f32(pa, pb, na, _mode_id(mode)))


def dot_f64(a, b, mode="sep"):
    pa, na, ka, _ = _as_f64_buffer(a)
    pb, nb, kb, _ = _as_f64_buffer(b)
    if na != nb:
        raise ValueError("dot_f64 length mismatch")
    return float(_lib().bem_dot_f64(pa, pb, na, _mode_id(mode)))


def sum_f32(values, mode="sep"):
    p, n, k, _ = _as_f32_buffer(values)
    return float(_lib().bem_sum_f32(p, n, _mode_id(mode)))


def sum_f64(values, mode="sep"):
    p, n, k, _ = _as_f64_buffer(values)
    return float(_lib().bem_sum_f64(p, n, _mode_id(mode)))


def deterministic_layer(weights, inputs, bias=0.0):
    """`tanh_f32(dot_StrictSep(weights, inputs) + bias)` in the Rust kernel."""
    pw, nw, kw, _ = _as_f32_buffer(weights)
    px, nx, kx, _ = _as_f32_buffer(inputs)
    if nw != nx:
        raise ValueError("deterministic_layer length mismatch")
    return float(_lib().bem_deterministic_layer_f32(pw, px, nw, ctypes.c_float(float(bias))))


def rust_reference_bits(weights, inputs, bias=0.0):
    """Bit pattern (u32) of `deterministic_layer(weights, inputs, bias)`."""
    return to_bits_f32(deterministic_layer(weights, inputs, bias))


def mul_add_sep_f32(a, b, c):
    return float(_lib().bem_mul_add_sep_f32(a, b, c))


def mul_add_fused_f32(a, b, c):
    return float(_lib().bem_mul_add_fused_f32(a, b, c))


def _scalar(name, x):
    return float(getattr(_lib(), name)(x))


def exp_f32(x):
    return _scalar("bem_exp_f32", x)


def exp_f64(x):
    return _scalar("bem_exp_f64", x)


def exp2_f32(x):
    return _scalar("bem_exp2_f32", x)


def exp2_f64(x):
    return _scalar("bem_exp2_f64", x)


def expm1_f32(x):
    return _scalar("bem_expm1_f32", x)


def expm1_f64(x):
    return _scalar("bem_expm1_f64", x)


def ln_f32(x):
    return _scalar("bem_ln_f32", x)


def ln_f64(x):
    return _scalar("bem_ln_f64", x)


def log2_f32(x):
    return _scalar("bem_log2_f32", x)


def log2_f64(x):
    return _scalar("bem_log2_f64", x)


def sin_f32(x):
    return _scalar("bem_sin_f32", x)


def sin_f64(x):
    return _scalar("bem_sin_f64", x)


def cos_f32(x):
    return _scalar("bem_cos_f32", x)


def cos_f64(x):
    return _scalar("bem_cos_f64", x)


def tanh_f32(x):
    return _scalar("bem_tanh_f32", x)


def tanh_f64(x):
    return _scalar("bem_tanh_f64", x)


def erf_f32(x):
    return _scalar("bem_erf_f32", x)


def erf_f64(x):
    return _scalar("bem_erf_f64", x)


def log1p_f32(x):
    return _scalar("bem_log1p_f32", x)


def log1p_f64(x):
    return _scalar("bem_log1p_f64", x)


def sigmoid_f32(x):
    return _scalar("bem_sigmoid_f32", x)


def sigmoid_f64(x):
    return _scalar("bem_sigmoid_f64", x)


def log_sigmoid_f32(x):
    return _scalar("bem_log_sigmoid_f32", x)


def log_sigmoid_f64(x):
    return _scalar("bem_log_sigmoid_f64", x)


def softplus_f32(x):
    return _scalar("bem_softplus_f32", x)


def softplus_f64(x):
    return _scalar("bem_softplus_f64", x)


def silu_f32(x):
    return _scalar("bem_silu_f32", x)


def silu_f64(x):
    return _scalar("bem_silu_f64", x)


def gelu_f32(x):
    return _scalar("bem_gelu_f32", x)


def gelu_f64(x):
    return _scalar("bem_gelu_f64", x)


def _buffer_kind(x):
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        return "torch"
    if hasattr(x, "ctypes") and hasattr(x, "dtype"):
        return "numpy"
    return "py"


def _out_pointer(out, n, f64):
    """Pointer to a caller-owned contiguous buffer. Refuses a copy."""
    ptr_ty = ctypes.POINTER(ctypes.c_double if f64 else ctypes.c_float)
    code = "d" if f64 else "f"
    if hasattr(out, "detach") and hasattr(out, "data_ptr"):
        try:
            import torch
        except Exception as exc:
            raise TypeError("softmax out tensor requires PyTorch") from exc
        want = torch.float64 if f64 else torch.float32
        if out.dtype != want:
            raise ValueError(f"out dtype must be {want}")
        if not out.is_contiguous():
            raise ValueError("out tensor must be contiguous")
        if int(out.numel()) != n:
            raise ValueError("length mismatch")
        return ctypes.cast(out.data_ptr(), ptr_ty), out
    if hasattr(out, "ctypes") and hasattr(out, "dtype"):
        import numpy as np

        want = np.float64 if f64 else np.float32
        if out.dtype != want or not out.flags.c_contiguous:
            raise ValueError(f"out must be a contiguous {want} array")
        if int(out.size) != n:
            raise ValueError("length mismatch")
        return out.ctypes.data_as(ptr_ty), out
    if isinstance(out, _array) and out.typecode == code:
        if len(out) != n:
            raise ValueError("length mismatch")
        return ctypes.cast(out.buffer_info()[0], ptr_ty), out
    raise TypeError("out must be a contiguous float buffer, NumPy array, or PyTorch tensor")


def _alloc_out(n, f64, kind):
    if kind in ("numpy", "torch"):
        import numpy as np

        dest = np.empty(n, dtype=np.float64 if f64 else np.float32)
        ptr_ty = ctypes.POINTER(ctypes.c_double if f64 else ctypes.c_float)
        return dest.ctypes.data_as(ptr_ty), dest
    code = "d" if f64 else "f"
    dest = _array(code, [0.0]) * n
    ptr_ty = ctypes.POINTER(ctypes.c_double if f64 else ctypes.c_float)
    return ctypes.cast(dest.buffer_info()[0], ptr_ty), dest


def _slice_call(symbol, x, out, f64):
    kind = _buffer_kind(x)
    if f64:
        px, n, _keep_in, _ = _as_f64_buffer(x)
    else:
        px, n, _keep_in, _ = _as_f32_buffer(x)
    if out is None:
        po, dest = _alloc_out(n, f64, kind)
    else:
        po, dest = _out_pointer(out, n, f64)
    rc = getattr(_lib(), symbol)(px, po, n)
    if rc != 0:
        raise ValueError(f"{symbol}: invalid arguments")
    return dest


def logsumexp_f32(x):
    """Log-sum-exp. Empty and all `-inf` return `-inf`. NULL is a Rust concern."""
    p, n, _k, _ = _as_f32_buffer(x)
    return float(_lib().bem_logsumexp_f32(p, n))


def logsumexp_f64(x):
    """Log-sum-exp over f64 values."""
    p, n, _k, _ = _as_f64_buffer(x)
    return float(_lib().bem_logsumexp_f64(p, n))


def softmax_f32(x, out=None):
    """Softmax into `out` (contiguous float32) or a new buffer. Zero-copy reads."""
    return _slice_call("bem_softmax_f32", x, out, False)


def softmax_f64(x, out=None):
    """Softmax into `out` (contiguous float64) or a new buffer. Zero-copy reads."""
    return _slice_call("bem_softmax_f64", x, out, True)


def log_softmax_f32(x, out=None):
    """Log-softmax into `out` or a new buffer. Zero-copy reads of `x`."""
    return _slice_call("bem_log_softmax_f32", x, out, False)


def log_softmax_f64(x, out=None):
    """Log-softmax into `out` or a new buffer. Zero-copy reads of `x`."""
    return _slice_call("bem_log_softmax_f64", x, out, True)


def sqrt_f32(x):
    return _scalar("bem_sqrt_f32", x)


def sqrt_f64(x):
    return _scalar("bem_sqrt_f64", x)


def pow_f32(x, y):
    lib = _lib()
    lib.bem_pow_f32.restype = ctypes.c_float
    return float(lib.bem_pow_f32(x, y))


def pow_f64(x, y):
    lib = _lib()
    lib.bem_pow_f64.restype = ctypes.c_double
    return float(lib.bem_pow_f64(x, y))


def shadow_check(fn=None, *, tolerance_ulp=0):
    """Decorator: run `fn(weights, inputs, bias=...)` (a pure-Python
    reference layer) and verify its output bits against the Rust kernel.

    Raises `AssertionError` with the ULP distance if they differ by
    more than `tolerance_ulp` (default: must be bit-identical).
    """

    def wrap(func):
        def inner(weights, inputs, bias=0.0, *args, **kwargs):
            result = func(weights, inputs, bias=bias, *args, **kwargs)
            expected = deterministic_layer(weights, inputs, bias)
            got_bits = to_bits_f32(result)
            exp_bits = to_bits_f32(expected)
            if got_bits != exp_bits:
                dist = ulp_distance_f32(result, expected)
                if dist > tolerance_ulp:
                    raise AssertionError(
                        f"shadow check failed: python={result!r} "
                        f"(bits {got_bits:08x}) vs rust={expected!r} "
                        f"(bits {exp_bits:08x}), ulp distance {dist}"
                    )
            return result

        inner.__name__ = getattr(func, "__name__", "shadow_checked")
        inner.__doc__ = getattr(func, "__doc__", None)
        return inner

    return wrap(fn) if fn is not None else wrap
