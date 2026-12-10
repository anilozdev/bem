"""NumPy zero-copy integration example for the bem-ffi library.

Run (after `cargo build --release -p bem-ffi`):

    python examples/python/numpy_zero_copy.py

Demonstrates contiguous f32/f64 zero-copy calls (dot, GEMM via the
C ABI, in-place elementwise buffers), safe handling of
non-contiguous slices via `np.ascontiguousarray`, and bit-identical
verification with `view(np.uint32)` / `view(np.uint64)`.
"""

import ctypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import bem_py  # noqa: E402
import bem_py.reference as ref  # noqa: E402

FAILURES = []


def check(label, ok):
    print(f"{label}: {'OK' if ok else 'FAIL'}")
    if not ok:
        FAILURES.append(label)


def gemm_f32_np(a, b, mode=0):
    """GEMM through the raw C ABI (`bem_gemm_f32`) on NumPy buffers."""
    import numpy as np

    lib = bem_py.load_library()
    lib.bem_gemm_f32.restype = ctypes.c_int32
    lib.bem_gemm_f32.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
    ]
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    m, k = a.shape
    k2, n = b.shape
    assert k == k2
    out = np.empty((m, n), dtype=np.float32)
    rc = lib.bem_gemm_f32(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m, k, n, mode,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"bem_gemm_f32 failed with status {rc}")
    return out


def main():
    import numpy as np

    rng = np.random.default_rng(42)
    a32 = (rng.standard_normal(4096) * 0.01).astype(np.float32)
    b32 = rng.standard_normal(4096, dtype=np.float32)
    a64 = a32.astype(np.float64)
    b64 = b32.astype(np.float64)

    # --- dot products, zero-copy on contiguous arrays ----------------
    dot32 = bem_py.dot_f32(a32, b32, "sep")
    dot64 = bem_py.dot_f64(a64, b64, "sep")
    check("dot_f32 bits == python reference",
          bem_py.to_bits_f32(dot32) == ref.to_bits_f32(ref.dot_f32(a32.tolist(), b32.tolist(), "sep")))
    check("dot_f32 fma bits == python reference",
          bem_py.to_bits_f32(bem_py.dot_f32(a32, b32, "fma"))
          == ref.to_bits_f32(ref.dot_f32(a32.tolist(), b32.tolist(), "fma")))
    print(f"  dot_f64 = {dot64!r} bits={bem_py.to_bits_f64(dot64):016x}")

    # --- non-contiguous slices are made safe via ascontiguousarray ---
    a_big = np.zeros(8192, dtype=np.float32)
    b_big = np.zeros(8192, dtype=np.float32)
    a_big[::2] = a32
    b_big[::2] = b32
    a_view, b_view = a_big[::2], b_big[::2]
    print(f"  strided view contiguous? {a_view.flags['C_CONTIGUOUS']} (bem_py copies safely)")
    check("dot on strided views == contiguous dot",
          bem_py.to_bits_f32(bem_py.dot_f32(a_view, b_view, "sep")) == bem_py.to_bits_f32(dot32))
    check("ascontiguousarray round-trip bits",
          np.array_equal(np.ascontiguousarray(a_view).view(np.uint32), a32.view(np.uint32)))

    # --- GEMM through the C ABI, verified against row-wise dots ------
    A = rng.standard_normal((7, 65)).astype(np.float32)
    B = rng.standard_normal((65, 5)).astype(np.float32)
    got = gemm_f32_np(A, B, mode=0)
    want = np.empty((7, 5), dtype=np.float32)
    for i in range(7):
        for j in range(5):
            want[i, j] = ref.dot_f32(A[i].tolist(), B[:, j].tolist(), "sep")
    check("gemm_f32 bits == reference (view uint32)",
          np.array_equal(got.view(np.uint32), want.view(np.uint32)))

    # --- in-place elementwise buffer op (same array object) ----------
    lib = bem_py.load_library()
    vals = np.array([0.0, 0.5, -1.25, 10.0], dtype=np.float32)
    ptr_before = vals.ctypes.data
    lib.bem_tanh_f32_buf(vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), vals.size)
    expected = np.array([bem_py.tanh_f32(float(v)) for v in [0.0, 0.5, -1.25, 10.0]],
                        dtype=np.float32)
    check("tanh_f32_buf in-place, same buffer",
          vals.ctypes.data == ptr_before and np.array_equal(vals.view(np.uint32), expected.view(np.uint32)))
    vals64 = np.array([1.0, 2.0, 100.0], dtype=np.float64)
    lib.bem_exp_f64_buf(vals64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), vals64.size)
    expected64 = np.array([bem_py.exp_f64(float(v)) for v in [1.0, 2.0, 100.0]], dtype=np.float64)
    check("exp_f64_buf bits (view uint64)",
          np.array_equal(vals64.view(np.uint64), expected64.view(np.uint64)))

    if FAILURES:
        print(f"FAIL: {len(FAILURES)} check(s) failed")
        return 1
    print("PASS: NumPy zero-copy example bit-identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
