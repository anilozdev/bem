# BitExact-Math v0.3.0 — Release Notes

**Release date:** 2026-12-12 · **Workspace version:** `0.3.0`
(`Cargo.toml` and `python/pyproject.toml`) · **Fingerprint SHA-256:**
`0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`

## Overview

v0.3.0 adds deterministic slice `logsumexp`, `softmax`, and
`log_softmax` for f32 and f64. The maximum is an exact index-order
fold. Shifted exponentials are summed in double-double on the
existing 64-element leaf / 4-lane / adjacent-pair tree, and each f64
result is one rounding of that pair. f32 promotes, runs that kernel,
and casts once.

Output bits of every function that already shipped in v0.2.0 are
unchanged. The fingerprint manifest appends six lines after
`gelu_f32`. The previous 52 lines (4,043 bytes) are an unchanged
prefix whose SHA-256 is still
`fa79b69dbe5c273a6d6cf195417488c8d8b95a796aefd473016f2e55ff8c0353`.
The new manifest is 58 lines, 4,517 bytes.

No tag is cut and nothing is published by the commit that adds these
notes. Publishing stays on the tag-triggered workflow in
[`RELEASING.md`](RELEASING.md).

## Highlights

### Slice kernels

All three functions live in `bem-elem` (`softmax.rs`) and are
mirrored, step for step, in `python/bem_py/reference.py`. Nothing in
this path calls host `libm`. The accumulator is a double-double, not
`sum_f64`. The leaf size, the four lanes `(l0 + l1) + (l2 + l3)`, and
the adjacent-pair tree are the same topology `bem-core` uses. The
multiply-by-one of the scalar reduction is the identity on a
normalised pair, so it is not applied. Output bits do not depend on
alignment or on whether the length sits on a leaf boundary.

- **`logsumexp`.** Maximum plus `ln` of the double-double sum of
  `exp(x_i - max)`. An input equal to the max (including `+0` and
  `-0`) contributes exact `1`. Every other finite input uses an
  error-free difference. When the sum is the exact pair `(1, 0)`,
  `ln` is skipped, so a single finite element is bit-identical to
  itself and a lone `-0` returns `+0`.
- **`softmax`.** Each shifted exponential divided by that same sum,
  then one `hi + lo` rounding. For finite inputs the outputs sum to 1
  within rounding.
- **`log_softmax`.** Each input minus the unrounded double-double
  log-sum-exp, then one rounding. It does not subtract the
  already-rounded f64 `logsumexp`.

f32 entry points keep the first f32 NaN payload in index order and
write it into every softmax / log-softmax output. Any other input is
promoted with `f64::from`. A NaN the kernel manufactures (not a
payload copied from the input) is the quiet pattern
`0x7ff8000000000000` (f64) / `0x7fc00000` (f32), because an f64-to-f32
NaN cast is not a stable bit pattern.

| Input | `logsumexp` | `softmax` | `log_softmax` |
|---|---|---|---|
| empty | `-∞` | no stores | no stores |
| any NaN | first NaN payload | that payload in every output | that payload in every output |
| any `+∞`, no NaN | `+∞` | `1/k` on each `+∞`, `+0` elsewhere | `-∞` on finite inputs, canonical NaN on non-finite |
| all `-∞` | `-∞` | canonical NaN | canonical NaN |

NaN wins over `+∞`. `k` is the number of `+∞` values, and `1/k` is
one f64 division of that count. `out` may alias the input: every read
finishes before the first store. A length mismatch panics.

### C ABI and Python

- Six new C symbols, declared in `crates/bem-ffi/include/bem.h`:
  `bem_logsumexp_{f32,f64}`, `bem_softmax_{f32,f64}`,
  `bem_log_softmax_{f32,f64}`. `bem_logsumexp_*` returns the value
  (NaN on a null pointer with `n > 0`, `-∞` for `n == 0`).
  `bem_softmax_*` and `bem_log_softmax_*` return status `0` / `1` and
  leave `out` untouched on failure. No new `*_buf` exports. The
  header now declares 63 symbols (57 in v0.2.0, plus these 6). The
  header-drift test still guards the list.
- `bem_py` wrappers of the same names. NumPy arrays and contiguous
  PyTorch tensors are passed zero-copy. An optional `out` buffer must
  already be contiguous float32 or float64; a converting copy is
  refused. The pure-Python mirror uses the same tree, the same
  exact-`1` shortcut, and the same canonical NaN payloads.

`bem eval` and `bem exhaustive` do not take these slice functions.
The fingerprint manifest does: `logsumexp`, `softmax`, and
`log_softmax`, each `_f64` then `_f32`, over lengths 63, 64, 65, 256,
257, and 4097.

`bem-audit` flags SciPy, PyTorch, and NumPy spellings of `softmax`,
`log_softmax`, and `logsumexp` and names the `bem_py` replacement.
Qualified `bem_py.softmax_*` call sites are not flagged.

## Verification Summary

All figures below were measured for this release on 2026-12-12 unless
noted as carried forward from v0.2.0. Existing-function bits were not
re-derived: the manifest prefix check below is the evidence they
match v0.2.0.

| Check | Scope | Result |
|---|---|---|
| `cargo fmt --all -- --check` | workspace | exit 0 |
| `cargo clippy --workspace --all-targets -- -D warnings` | workspace | exit 0 (rustc 1.99.1) |
| `cargo test --workspace --release` | release profile | **133 passed, 0 failed** |
| Golden vectors | `tests/vectors/` vs mpmath at 80 digits, including `softmax_f32.txt` and `softmax_f64.txt` | included in the release tests above (0 failures); unary vector files are byte-identical to v0.2.0 |
| Differential (Rust vs Python mirror) | `tests/differential/run_differential.py` | **4,918 checks, max ULP = 0** |
| Fingerprint | `cargo run --release -p bem-cli -- fingerprint` | 58 lines, 4,517 bytes, SHA-256 `0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498` |
| Manifest prefix | first 52 lines (4,043 bytes), through `gelu_f32` | SHA-256 `fa79b69dbe5c273a6d6cf195417488c8d8b95a796aefd473016f2e55ff8c0353` (the v0.2.0 manifest) |
| `cargo publish --dry-run` | `docs/RELEASING.md` / `release.yml` | `bem-core` full dry-run exit 0; `bem-audit` `--no-verify` exit 0; `cargo package --list` exit 0 for all five publishable crates. `bem-elem` cannot select `bem-core` `^0.3.0` from crates.io (the index has `0.2.0` and `0.1.0`). `bem-ffi` and `bem-cli` depend on that unpublished crate the same way. `release.yml` dry-runs `bem-core` only until `0.3.0` is published |
| Wheel | `scripts/build_wheel.py` + `scripts/verify_wheel.py` | `dist/bitexact_math-0.3.0-py3-none-manylinux_2_17_x86_64.whl` built and smoke-verified (bit-identical dot, GEMM, sin, exp, tanh) |

v0.2.0's exhaustive f32 sweeps and benchmark snapshot still describe
the kernels that did not change. Full `2^32` sweeps do not apply to
these slice functions. Host-`libm` disagreements on the sweeps that
were run for earlier releases remain ≤1 ULP and, where sampled
against mpmath, resolve in BEM's favour (see `README.md` and
[`RELEASE_NOTES_v0.2.0.md`](RELEASE_NOTES_v0.2.0.md)).

## Benchmark Snapshot

No new timings were taken for v0.3.0. Reductions and the v0.2.0
transcendentals are bit-identical to that release, so the
2026-12-10 `bem-bench` table in
[`RELEASE_NOTES_v0.1.0.md`](RELEASE_NOTES_v0.1.0.md) still applies to
those kernels. The new slice kernels are one pass for the maximum,
one double-double `exp` per finite element, a fixed-topology
double-double sum, and one `ln` (or one division per output).
Reproduce with `cargo run --release -p bem-bench`.

## Getting Started

Rust:

```rust
use bem_elem::{log_softmax_f32, logsumexp_f32, softmax_f32};

pub fn stable_logits(x: &[f32]) -> (f32, Vec<f32>, Vec<f32>) {
    let mut probs = vec![0.0; x.len()];
    let mut log_probs = vec![0.0; x.len()];
    softmax_f32(x, &mut probs);
    log_softmax_f32(x, &mut log_probs);
    (logsumexp_f32(x), probs, log_probs)
}
```

The `_f64` twins are the same module.

C (after `cargo build --release -p bem-ffi`; full guide in
[`FFI_INTEGRATION.md`](FFI_INTEGRATION.md)):

```c
#include "bem.h"
double lse = bem_logsumexp_f64(x, n);
int32_t status = bem_softmax_f64(x, out, n);
```

Python (NumPy arrays are passed zero-copy; see
`examples/python/numpy_zero_copy.py`):

```python
import numpy as np
import bem_py

logits = np.array([1.0, 2.0, 3.0], dtype=np.float32)
probs = bem_py.softmax_f32(logits)
```

## Known Limitations

- **No axis or batched 2-D form.** Each call is one contiguous slice.
- **No tanh-approximation GELU**, and no `sinh` / `cosh` / inverse
  trig. GELU remains the error-function form from v0.2.0.
- **Scalar activations stay scalar.** v0.2.0's `log1p`, `sigmoid`,
  `log_sigmoid`, `softplus`, `silu`, and `gelu` still have no `*_buf`
  exports. On AVX-512 targets the existing `exp` / `ln` / `erf` /
  `sin` / `cos` batch kernels are unchanged.
- **f32 is one cast of f64.** That double-rounding route is what the
  golden vectors check. It is not a separately rounded f32 series.
- **80-digit golden inputs stay inside about 140 nats of spread.**
  At 80 decimal digits, `exp(x - max)` for a spread of hundreds of
  nats falls out of the oracle's working precision. Those magnitudes
  are covered by unit tests and the differential suite, not by the
  golden files.
- **`bem eval` and `bem exhaustive` do not accept the slice
  functions.** The fingerprint and the golden-vector test do.
- **Toolchain pin.** The workspace `Cargo.toml` declares
  `rust-version = "1.99"`, unchanged from v0.2.0. These notes were
  checked with rustc 1.99.1.
- **Benchmark ratios** in the v0.1.0 notes were measured on an AMD
  Ryzen 9 9950X. They are not re-measured here.
