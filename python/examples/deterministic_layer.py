"""Runnable example (plan §5): NumPy -> Rust kernel, bit-checked
against the pure-Python reference.

    PYTHONPATH=python python python/examples/deterministic_layer.py
"""

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import bem_py
import bem_py.reference as ref


def main():
    rng = np.random.default_rng(42)
    weights = (rng.standard_normal(4096) * 0.01).astype(np.float32)
    inputs = rng.standard_normal(4096, dtype=np.float32)

    out = bem_py.deterministic_layer(weights, inputs, bias=0.125)
    ref_out = ref.deterministic_layer(weights.tolist(), inputs.tolist(), 0.125)
    bits = bem_py.to_bits_f32(out)
    print(f"output          = {out!r}")
    print(f"rust bits       = {bits:08x}")
    print(f"reference bits  = {ref.to_bits_f32(ref_out):08x}")
    assert bits == bem_py.rust_reference_bits(weights, inputs, 0.125)
    assert bits == ref.to_bits_f32(ref_out)
    assert struct.pack("<f", out) == struct.pack("<f", ref_out)
    print("OK: Python/NumPy and Rust agree bit-for-bit")


if __name__ == "__main__":
    main()
