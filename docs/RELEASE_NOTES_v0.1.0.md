# BitExact-Math v0.1.0 — Release Notes

**Release date:** 2026-12-10 · **Workspace version:** `0.1.0`
(`Cargo.toml`) · **Fingerprint SHA-256:**
`e5a2be0820033bc350a4bfe7451527b3fce76fb64683c14696815e43b12bbbd2`

## Overview

BitExact-Math (BEM) eliminates cross-platform floating-point drift —
implicit FMA contraction, reduction-order differences, and divergent
host-`libm` transcendentals — with a zero-external-dependency,
`std`-only Rust workspace whose outputs are **bit-identical
(`to_bits()`, 0 ULP)** across languages (Rust ↔ Python/NumPy/PyTorch),
compilers, optimisation profiles, and CPU architectures. Deterministic
reductions use a fixed 64-leaf/4-lane/pairwise-tree topology under an
explicit `StrictSep`/`StrictFma` contract; transcendentals are evaluated
in double-double arithmetic (~106-bit significand) with runtime-computed
constants and exact big-integer argument reduction, never host `libm`.

## Highlights

- **Core (`bem-core`)** — `StrictSep`/`StrictFma` MACs, fixed-topology
  `sum`/`dot`, deterministic GEMV/GEMM (transposed `B`, reusable
  zero-allocation scratch, width-4/width-16 blocked kernels with
  ≤2-leaf fast paths). Output bits are invariant to SIMD width, thread
  count, and alignment.
- **Elementary (`bem-elem`)** — `exp`, `exp2`, `expm1`, `ln`, `log2`,
  `sin`, `cos`, `tanh`, `erf`, `pow`, `sqrt` for `f32`/`f64` in
  double-double arithmetic; Cody–Waite fast path plus Payne–Hanek
  reduction (fixed-array, reciprocal-quotient forms) for large
  arguments; AVX-512 batch kernels for `exp`/`ln`/`erf`/`sin`/`cos`
  (including a vectorized Payne–Hanek path for large batch lanes)
  with per-lane scalar fallback; FMA-vs-Dekker `two_prod` boundary
  parity suite.
- **FFI / Python (`bem-ffi`, `bem_py`)** — zero-copy C-ABI shared
  library (`bem.h`, 45 exported symbols incl. GEMV/GEMM and batch
  buffers, drift-tested header), C/C++ and NumPy/PyTorch examples,
  and a pure-Python double-double oracle used as the differential
  reference. See [`FFI_INTEGRATION.md`](FFI_INTEGRATION.md).
- **Audit / CLI (`bem-audit`, `bem-cli`)** — Python-source scanner for
  host-`libm`/implicit-FMA/nondeterministic-reduction patterns;
  `bem eval` bit-pattern inspection; `bem ulp-diff`; parallel
  exhaustive `2^32` sweeps; and `bem fingerprint`, a canonical
  LF-only manifest (40 lines, 3125 bytes) over deterministic
  workloads with a `std`-only SHA-256 implementation.
- **Benchmarks (`bem-bench`)** — zero-dependency harness (warmup +
  21-sample median/p95, table/CSV output) over plain-`std` baselines.
- **CI** — fmt/clippy gate; test matrix (ubuntu/windows/macos ×
  debug/opt-level-3/`-C target-cpu=native`); aarch64 type-check;
  C/C++ example smoke builds; and a `cross-platform-verify` matrix
  (linux-x86_64, linux-x86_64-native, macos-aarch64, windows-x86_64)
  whose fingerprints must match byte-for-byte in `verify-parity`.

## Verification Summary

All figures below were re-measured for this release on 2026-12-10
unless noted as documented runs.

| Check | Scope | Result |
|---|---|---|
| `cargo test --workspace` | default target / `-C target-cpu=native` | **112 passed / 114 passed**, 0 failed (difference is cfg-gated SIMD tests); release-profile suites also green on both |
| Golden vectors | `tests/vectors/`: 504 `f64` + 501 `f32` vectors vs mpmath at 80 digits | **0 mismatches** |
| Differential (Rust vs Python mirror) | `tests/differential/run_differential.py` | **1,897 checks, max ULP = 0** |
| Chained drift | `tests/differential/chained_drift.py`: Lorenz 10,000 steps (checkpoints 1000/5000/10000) + STFT→Mel→Conv1D→iSTFT chain | bit-identical (128/128 mel samples; chain SHA-256 identical) |
| Exhaustive `f32` sweeps (`bem exhaustive`, 32 threads, vs the f64 double-double route) | `exp_f32`, `erf_f32`, `tanh_f32`: **full 2³² patterns, 0 mismatches** (10.0 s / 37.2 s / 22.8 s on the release machine below); `sin_f32` stride 257: 16,711,936 patterns, 0 mismatches (full sweep not run to completion — see Limitations) | **0 f64-route mismatches** |
| Fingerprint | `bem fingerprint` (generic and `-C target-cpu=native` release builds) | SHA-256 `e5a2be08…bbbd2` (above), **byte-identical** across both profiles |

Host-`libm` disagreements found by the sweeps are ≤1 ULP and, where
sampled and adjudicated against mpmath at 80 digits, resolve in BEM's
favour (see `README.md`).

## Benchmark Snapshot

`bem-bench` (median ns/op; elementwise rows are 4,096 elements,
GEMM rows are total ns per multiplication). Baselines are the plain
`std` loops built into `bem-bench` (compiler-vectorized `libm` where
applicable; `erf` baseline is an Abramowitz–Stegun approximation —
`std` has no `erf`). Measured 2026-12-10 on an AMD Ryzen 9 9950X
(Zen 5, AVX-512F), Windows, rustc/cargo 1.99.1, `--release`;
run-to-run variance of roughly ±10% was observed, so treat the last
digit as approximate.

| Kernel | Generic BEM (vs std) | Native BEM (vs std) |
|---|---:|---:|
| dot f32 StrictSep, 1024 | 184.5 ns (0.17×) | 143.7 ns (0.21×) |
| sum f64 StrictSep, 4096 | 393.8 ns (0.27×) | 345.3 ns (0.24×) |
| GEMM 32³ | 4314 ns (1.40×) | 1788 ns (0.64×) |
| GEMM 64³ | 22176 ns (1.21×) | 10528 ns (0.75×) |
| GEMM 128³ | 211534 ns (1.63×) | 97231 ns (1.22×) |
| exp (scalar) | 31.0 ns/elem (17.1×) | 19.9 ns/elem (11.0×) |
| exp (batch) | 22.5 ns/elem (12.8×) | 5.6 ns/elem (3.2×) |
| ln (scalar) | 78.3 ns/elem (31.7×) | 70.4 ns/elem (28.6×) |
| ln (batch) | 88.8 ns/elem (35.9×) | 7.9 ns/elem (3.2×) |
| sin (scalar) | 62.5 ns/elem (10.1×) | 48.8 ns/elem (7.9×) |
| cos (scalar) | 59.7 ns/elem (9.3×) | 47.9 ns/elem (7.8×) |
| tanh (scalar) | 48.3 ns/elem (8.1×) | 36.0 ns/elem (5.8×) |
| sin large 1e30 (scalar) | 63.0 ns/elem (7.9×) | 45.1 ns/elem (5.6×) |
| erf (batch) | 224 ns/elem (58×, scalar fallback) | 30.9 ns/elem (8.2×) |

Reductions (`dot`/`sum`/`GEMV`) beat the `std` baselines at scale;
correctly-rounded double-double transcendentals remain multiples of
host-`libm` cost, with the batch APIs closing most of the gap on
AVX-512 targets. Full tables: `cargo run --release -p bem-bench`
(optionally with `RUSTFLAGS="-C target-cpu=native"`).

## Getting Started

Rust:

```rust
use bem_core::{dot_product_f32, ReductionMode};
use bem_elem::tanh_f32;

pub fn deterministic_layer(weights: &[f32], input: &[f32], bias: f32) -> f32 {
    let acc = dot_product_f32(weights, input, ReductionMode::StrictSep);
    tanh_f32(acc + bias)
}
```

C (after `cargo build --release -p bem-ffi`; full guide in
[`FFI_INTEGRATION.md`](FFI_INTEGRATION.md)):

```sh
gcc -std=c99 -Wall -Wextra -Werror -Icrates/bem-ffi/include \
  examples/c/basic_bem.c -Ltarget/release -lbem \
  -Wl,-rpath,$PWD/target/release -o /tmp/basic_bem && /tmp/basic_bem
```

```c
#include "bem.h"
double y = bem_exp_f64(1.25);
float  d = bem_dot_f32(w, x, 4096, 0 /* StrictSep */);
```

Python (NumPy arrays are passed zero-copy; see
`examples/python/numpy_zero_copy.py`):

```python
import bem_py

out = bem_py.deterministic_layer(weights, inputs, bias=0.125)
assert bem_py.to_bits_f32(out) == bem_py.rust_reference_bits(weights, inputs, 0.125)
```

## Known Limitations

- **Scalar transcendental cost.** Double-double evaluation is
  inherently more expensive than host `libm` (see the table above);
  the AVX-512 batch kernels are the intended fast path on supported
  targets. On generic (non-AVX-512) targets the batch APIs fall back
  to interleaved or scalar loops and do not gain the SIMD speedups.
- **Accuracy bounds.** Results are accurate to a few double-double
  ulps; `exp_f64` documents its bound explicitly (correctly rounded
  except for inputs whose true result lies within ~2⁻⁸⁵ relative of
  a rounding midpoint, dominated by the degree-4 series truncation
  on the ln2/16384 grid). Golden-vector and sweep corpora show no
  deviation from correctly-rounded values.
- **`two_prod` subnormal corner.** For subnormal products/error
  terms, the Dekker and FMA forms can differ by at most one
  subnormal ulp in the error term (including ±0 sign), pinned by
  `dd_parity_tests.rs`; production series/reduction ranges do not
  reach it with normal products.
- **`sin_f32` exhaustive sweep** is run strided (stride 257 sample
  clean, fresh run above); a full 2³² sweep was not run to
  completion for this release. `exp`/`erf`/`tanh` full sweeps are
  complete (above).
- **Toolchain pin.** The workspace `Cargo.toml` declares
  `rust-version = "1.99"`; builds use the pinned nightly-era rustc
  available in the release environment (1.99.1).
- **`erf` benchmark baseline** is an Abramowitz–Stegun polynomial
  approximation (Rust `std` has no `erf`); treat its overhead ratio
  as indicative only.
