# BitExact-Math v0.2.0 — Release Notes

**Release date:** 2026-12-11 · **Workspace version:** `0.2.0`
(`Cargo.toml` and `python/pyproject.toml`) · **Fingerprint SHA-256:**
`fa79b69dbe5c273a6d6cf195417488c8d8b95a796aefd473016f2e55ff8c0353`

## Overview

v0.2.0 adds bit-exact `log1p` and the scalar activations `sigmoid`,
`log_sigmoid`, `softplus`, `silu`, and `gelu` (f32 and f64) on the
existing double-double engine, with one final rounding. It also
ships the community and package-metadata work merged from `main`
(README badges and install section, `CONTRIBUTING.md`,
`CODE_OF_CONDUCT.md`, `SECURITY.md`, GitHub issue and pull-request
templates, and PyPI / crates.io discoverability metadata).

Output bits of every function that already shipped in v0.1.0 are
unchanged. The fingerprint manifest appends twelve lines after
`stft_mel_conv_istft_f32`. The previous 40 lines (3,125 bytes) are an
unchanged prefix whose SHA-256 is still
`e5a2be0820033bc350a4bfe7451527b3fce76fb64683c14696815e43b12bbbd2`.
The new manifest is 52 lines, 4,043 bytes.

No tag is cut and nothing is published by the commit that adds these
notes. Publishing stays on the tag-triggered workflow in
[`RELEASING.md`](RELEASING.md).

## Highlights

### New functions and stability forms

All six functions live in `bem-elem` (`activate.rs`) and are mirrored,
branch for branch, in `python/bem_py/reference.py`. Every threshold
and series length is a fixed constant, so the branch taken does not
depend on the OS, compiler, or CPU. Nothing in this path calls host
`libm`.

- **`log1p(x) = ln(1 + x)`.** For `|x| < 1/16` a fixed 20-term series
  (the first omitted term is below `2^-100` at the bound). Larger
  `|x|` is `ln(1 + x)` in double-double, with an exact `1 + x`.
  `log1p(-0) = -0`, `log1p(-1) = -∞`, and `x < -1` is NaN.
- **`sigmoid`.** Split so neither side overflows:
  `1 / (1 + exp(-x))` for `x ≥ 0`, and `exp(x) / (1 + exp(x))`
  otherwise. Saturates to `1` at `x ≥ 40` (`exp(-40)` is below half
  an ulp of 1) and to `+0` at `x ≤ -750` (the same cutoff as `exp`).
- **`softplus(x) = ln(1 + exp(x))`.** For `0 < x < 40` the stable form
  is `x + log1p(exp(-x))`, so a large positive argument never asks
  `exp` for a value past the linear threshold. For `x ≤ 0` it is
  `log1p(exp(x))`. For `x ≥ 40` it is exactly `x`.
- **`log_sigmoid(x) = -softplus(-x)`.** This is `ln(sigmoid(x))`
  without evaluating a sigmoid that has already underflowed to zero.
- **`silu(x) = x · sigmoid(x)`.** Signed zero is preserved
  (`silu(±0) = ±0`). `x ≥ 40` returns `x`; `x ≤ -750` returns `-0`.
- **`gelu`** is the exact error-function form
  `0.5 · x · (1 + erf(x / √2))`, not the tanh approximation.
  `|x / √2| ≤ 4` uses the erf series. Larger positive arguments
  subtract an erfc continued fraction (`x - 0.5 · x · erfc(z)`). The
  negative tail (`-50 < x`, with `|x / √2| > 4`) scales `exp(-z²)`
  through `k·ln2` so subnormals near `x ≈ -38` are not flushed early.
  `x ≥ 10` is exactly `x` (the erfc correction is below half an ulp).
  `x ≤ -50`, including `-∞`, is `-0`. `gelu(±0) = ±0`.

f32 entry points preserve an f32 NaN payload and signed zero, then
return one cast of the f64 result. That is the double-rounding route
the golden-vector generator and `bem exhaustive` already compare
against.

### C ABI, Python, and CLI

- Twelve new C symbols, declared in `crates/bem-ffi/include/bem.h`:
  `bem_log1p_{f32,f64}`, `bem_sigmoid_{f32,f64}`,
  `bem_log_sigmoid_{f32,f64}`, `bem_softplus_{f32,f64}`,
  `bem_silu_{f32,f64}`, `bem_gelu_{f32,f64}`. No new `*_buf` exports.
  The header now declares 57 symbols (45 in v0.1.0, plus these 12).
  The header-drift test still guards the list.
- `bem_py` wrappers of the same names, plus the pure-Python mirror.
- `bem eval` accepts the six names. `bem exhaustive --fn` accepts
  them, and `--fn all` expands to include them. `log1p`'s host oracle
  is `ln_1p`. The activations have no host `std` equivalent.

### Community files and package metadata

README badges (CI, PyPI, crates.io, docs.rs, license, Python
versions) and an Install section (`pip install bitexact-math`,
`cargo add bem-core bem-elem`, `cargo install bem-cli`).
`CONTRIBUTING.md`, the Contributor Covenant `CODE_OF_CONDUCT.md`,
`SECURITY.md`, GitHub issue templates, and a pull-request template.

PyPI `keywords`, `classifiers`, and project URLs (Changelog, Issues,
Source) are written into the wheel `METADATA` by
`scripts/build_wheel.py`, with the README as the markdown long
description. Publishable crates inherit `keywords` and `categories`
and declare `readme` plus a docs.rs `documentation` URL. These
metadata fields do not change output bits.

## Verification Summary

All figures below were measured for this release on 2026-12-11 unless
noted as carried forward from v0.1.0. Existing-function bits were not
re-derived: the manifest prefix check below is the evidence they
match v0.1.0.

| Check | Scope | Result |
|---|---|---|
| `cargo fmt --all -- --check` | workspace | exit 0 |
| `cargo clippy --workspace --all-targets -- -D warnings` | workspace | exit 0 (rustc 1.100.1). Cargo also prints a manifest warning that `package.homepage` duplicates `package.repository`; that warning is not a rustc lint and does not fail `-D warnings` |
| `cargo test --workspace --release` | release profile | **120 passed, 0 failed** |
| Golden vectors | `tests/vectors/` vs mpmath at 80 digits, including the six new functions | included in the release tests above (0 failures); historical vector lines are an unchanged prefix |
| Differential (Rust vs Python mirror) | `tests/differential/run_differential.py` | **3,032 checks, max ULP = 0** |
| Fingerprint | `cargo run --release -p bem-cli -- fingerprint` | 52 lines, 4,043 bytes, SHA-256 `fa79b69dbe5c273a6d6cf195417488c8d8b95a796aefd473016f2e55ff8c0353` |
| Manifest prefix | first 40 lines (3,125 bytes), through `stft_mel_conv_istft_f32` | SHA-256 `e5a2be0820033bc350a4bfe7451527b3fce76fb64683c14696815e43b12bbbd2` (the v0.1.0 manifest) |
| `cargo publish --dry-run` | `docs/RELEASING.md` / `release.yml` | `bem-core` full dry-run exit 0; `bem-audit` `--no-verify` exit 0; `cargo package --list` exit 0 for all five publishable crates. `bem-elem`, `bem-ffi`, and `bem-cli` cannot resolve `0.2.0` from crates.io (the index has `0.1.0` only). `release.yml` dry-runs `bem-core` only until that version is published |
| Wheel | `scripts/build_wheel.py` + `scripts/verify_wheel.py` | `dist/bitexact_math-0.2.0-py3-none-manylinux_2_17_x86_64.whl` built and smoke-verified (bit-identical dot, GEMM, sin, exp, tanh) |

v0.1.0's exhaustive f32 sweeps and benchmark snapshot still describe
the kernels that did not change. Full `2^32` sweeps of the new
functions were not re-run for this release. Host-`libm` disagreements
on the sweeps that were run for v0.1.0 remain ≤1 ULP and, where
sampled against mpmath, resolve in BEM's favour (see `README.md` and
[`RELEASE_NOTES_v0.1.0.md`](RELEASE_NOTES_v0.1.0.md)).

## Benchmark Snapshot

No new timings were taken for v0.2.0. Reductions and the v0.1.0
transcendentals are bit-identical to that release, so the
2026-12-10 `bem-bench` table in
[`RELEASE_NOTES_v0.1.0.md`](RELEASE_NOTES_v0.1.0.md) still applies to
those kernels. The new activations are scalar double-double
evaluations (sigmoid and softplus call `exp` / `log1p`; GELU calls
`erf` or a fixed-depth erfc continued fraction) and sit in the same
cost band as the other scalar transcendentals. Reproduce with
`cargo run --release -p bem-bench`.

## Getting Started

Rust:

```rust
use bem_core::{dot_product_f32, ReductionMode};
use bem_elem::{gelu_f32, tanh_f32};

pub fn deterministic_layer(weights: &[f32], input: &[f32], bias: f32) -> f32 {
    let acc = dot_product_f32(weights, input, ReductionMode::StrictSep);
    gelu_f32(acc + bias)
}

pub fn tanh_layer(weights: &[f32], input: &[f32], bias: f32) -> f32 {
    let acc = dot_product_f32(weights, input, ReductionMode::StrictSep);
    tanh_f32(acc + bias)
}
```

`sigmoid_f32`, `log_sigmoid_f32`, `softplus_f32`, `silu_f32`, and
`log1p_f32` (and the `_f64` twins) are the same module.

C (after `cargo build --release -p bem-ffi`; full guide in
[`FFI_INTEGRATION.md`](FFI_INTEGRATION.md)):

```c
#include "bem.h"
float y = bem_gelu_f32(bem_log1p_f32(x));
```

Python (NumPy arrays are passed zero-copy; see
`examples/python/numpy_zero_copy.py`):

```python
import bem_py

y = bem_py.silu_f32(bem_py.softplus_f32(x))
```

## Known Limitations

- **No tanh-approximation GELU**, and no softmax / log-softmax. GELU
  is only the error-function form above.
- **Scalar only.** The new functions have no `*_buf` batch exports.
  On AVX-512 targets the existing `exp` / `ln` / `erf` / `sin` / `cos`
  batch kernels are unchanged; activations still call the scalar
  double-double path.
- **f32 is one cast of f64.** That double-rounding route is what the
  golden vectors and `bem exhaustive` check. It is not a separately
  rounded f32 series.
- **Accuracy bounds.** Same double-double contract as v0.1.0: a few
  double-double ulps, with golden vectors showing no deviation from
  the correctly-rounded values they record. The negative-GELU tail
  rounds subnormal results to an integer multiple of `2^-1074`.
- **Exhaustive sweeps of the new functions** were not run to
  completion for this release. `bem exhaustive --fn` accepts them
  when you want a sweep.
- **Toolchain pin.** The workspace `Cargo.toml` declares
  `rust-version = "1.99"`, unchanged from v0.1.0.
- **Benchmark ratios** in the v0.1.0 notes were measured on an AMD
  Ryzen 9 9950X. They are not re-measured here.
