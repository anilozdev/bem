"""PyTorch shadow-verification example for bem_py.

Run (after `cargo build --release -p bem-ffi`):

    python examples/python/pytorch_shadow_verify.py

Always runs the NumPy path. If PyTorch is not installed it prints a
skip message for the Torch section and exits 0. With Torch present it
wraps a one-neuron `nn.Module`: the host forward pass uses PyTorch
ops, the shadow pass uses the pure-Python reference layer checked
bit-for-bit against the Rust kernel via `@bem_py.shadow_check`, and
the host-vs-BEM ULP divergence is reported.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import bem_py  # noqa: E402
import bem_py.reference as ref  # noqa: E402


def run_numpy_path():
    import numpy as np

    rng = np.random.default_rng(7)
    w = (rng.standard_normal(256) * 0.05).astype(np.float32)
    x = rng.standard_normal(256, dtype=np.float32)
    got = bem_py.deterministic_layer(w, x, bias=0.125)
    want = ref.deterministic_layer(w.tolist(), x.tolist(), 0.125)
    ok = bem_py.to_bits_f32(got) == ref.to_bits_f32(want)
    print(f"numpy path: bits={bem_py.to_bits_f32(got):08x} match={ok}")
    return ok


def main():
    if not run_numpy_path():
        print("FAIL: NumPy path mismatch")
        return 1
    try:
        import torch
        from torch import nn
    except Exception as exc:
        print(f"SKIP: torch not installed ({exc}); NumPy path already verified")
        return 0

    class Neuron(nn.Module):
        """Host forward: tanh(x @ w + b) with stock PyTorch ops."""

        def __init__(self, weights, bias):
            super().__init__()
            self.register_buffer("w", torch.tensor(weights, dtype=torch.float32))
            self.bias = float(bias)

        def forward(self, x):
            return torch.tanh(x @ self.w + self.bias)

    rng_weights = [0.05 * (1 + (i % 7)) - 0.1 for i in range(128)]
    rng_inputs = [((i * 37) % 11 - 5) * 0.173 for i in range(128)]
    model = Neuron(rng_weights, bias=0.25)
    x = torch.tensor(rng_inputs, dtype=torch.float32)

    # Host PyTorch result (vendor BLAS/libm — may differ by a few ULP).
    host = model(x).item()

    # BEM result straight from the Torch tensors (zero-copy bridge).
    bem = bem_py.deterministic_layer(model.w, x, bias=model.bias)
    ulp = bem_py.ulp_distance_f32(host, bem)
    print(f"torch host : {host!r} bits={bem_py.to_bits_f32(host):08x}")
    print(f"bem direct : {bem!r} bits={bem_py.to_bits_f32(bem):08x}")
    print(f"host-vs-bem ULP divergence: {ulp}")

    # Shadow verification: the pure-Python reference layer is checked
    # bit-for-bit against the Rust kernel by the decorator.
    @bem_py.shadow_check
    def reference_layer(weights, inputs, bias=0.0):
        return ref.deterministic_layer(weights, inputs, bias)

    shadowed = reference_layer(model.w.tolist(), x.tolist(), bias=model.bias)
    ok = bem_py.to_bits_f32(shadowed) == bem_py.to_bits_f32(bem)
    print(f"shadow-verified reference layer match: {ok}")
    if not ok:
        print("FAIL: shadow verification mismatch")
        return 1
    print("PASS: PyTorch shadow verification (host divergence reported above)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
