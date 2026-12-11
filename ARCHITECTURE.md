# BEM architecture (as built)

## Layers

```text
  4  bem-audit        Python-source scanner (host libm / unspecified
                      reductions / activation / implicit-FMA sites)
  3  bem-ffi + bem_py Zero-copy C-ABI bridge; ctypes over the cdylib.
                      NumPy/PyTorch buffers are passed by pointer.
  2  bem-elem         exp/exp2/expm1, ln/log2/log1p, sin/cos, tanh, erf,
                      sigmoid/log_sigmoid/softplus/silu/gelu, pow,
                      sqrt, and slice logsumexp/softmax/log_softmax
                      in double-double arithmetic (no host libm)
  1  bem-core         StrictSep/StrictFma MACs; 64-element-leaf fixed
                      reduction tree; GEMM via transposed B + reusable
                      zero-allocation scratch (bit-identical)
```

The Rust core is `std`-only with `#![forbid(unsafe_code)]` in every
crate except `bem-ffi`, where `unsafe` is confined to converting
caller pointers to slices (null/short pointers yield NaN, never UB).

## Determinism contracts

### FMA (`bem-core/src/fma.rs`)

- `StrictSep`: `round(round(a*b) + c)`. A `black_box` barrier between
  multiply and add prevents LLVM from contracting the pair into a
  single FMA at any optimisation level.
- `StrictFma`: `a.mul_add(b, c)` — one rounding, hardware or software.

### Reductions (`bem-core/src/reduce.rs`)

Accumulation order is a pure function of the logical index: fixed
64-element leaves; lanes `index % 4` combined `(l0+l1)+(l2+l3)`; leaf
partials combined by an adjacent-pair binary tree. Parallel variants
split whole leaves across scoped threads and combine in leaf order —
identical bits for any thread count, SIMD width, or alignment.

### Transendentals (`bem-elem`)

All functions evaluate in **double-double** arithmetic: an unevaluated
pair `(hi, lo)` of binary64 numbers (~106-bit significand) using only
error-free transformations (Knuth two-sum, Dekker splitting product).
No operation depends on FMA availability or contraction, so results
are bit-identical everywhere — and the identical operation sequence is
mirrored in `python/bem_py/reference.py`, which Python executes with
the same per-operation IEEE rounding.

- **Constants are computed, not typed.** `ln2` comes from the atanh
  series at `1/3`; `π` from Machin's formula
  `16·atan(1/5) − 4·atan(1/239)`, both in DD at runtime (cached in
  `OnceLock`s). No hand-copied decimal digits beyond f64.
- **Argument reduction.** `exp`: `x = k·ln2 + r`, Taylor on `|r|≤0.35`,
  exact power-of-two scaling. `ln`: exact exponent extraction to
  `[√½, √2)`, atanh series. `expm1`: direct series near zero (no
  cancellation). `tanh`: via `expm1(2x)` near zero, via `exp` else.
- **sin/cos** reduce modulo π/2 by two interchangeable paths feeding
  one DD Taylor kernel. For `|x| ≤ 2^20` the Cody–Waite fast path
  (`cody_waite.rs`) subtracts `k·(π/2)` in double-double using four
  runtime-derived 33-bit π/2 limbs (exact `k·Pi` products; `k` rounded
  by magic-number float addition, no libm). A cancellation guard
  (`|r| < 2^-24` near a multiple of π/2, or a suspicious residual)
  falls back to Payne–Hanek: `q·(π/2)` formed with big-integer
  arithmetic (`bigint.rs`) at a bit scale adapted to the argument's
  exponent. The fallback covers all large magnitudes (verified
  against mpmath at `1e30`+), and a dedicated test asserts the fast
  path is **bit-identical** to Payne–Hanek over 100,000+70,000
  deterministic/adversarial inputs (~15–20× faster on moderate ranges).
- **`pow`**: binary exponentiation in DD for integer exponents;
  `exp(y·ln x)` in DD otherwise; full IEEE/C99 special cases
  (`0⁰=1`, `1^NaN=1`, signed zeros, odd-integer signs).
- **`sqrt`** delegates to the hardware instruction — IEEE 754 already
  mandates correct rounding for square root, so it is bit-exact on
  every compliant platform by construction.
- **`log1p` and activations** (`activate.rs`, mirrored in
  `reference.py`). `log1p` is a fixed 20-term series for `|x| < 1/16`
  and `ln(1+x)` in double-double otherwise; `log1p(-0) = -0`,
  `log1p(-1) = -∞`, `x < -1` is NaN. `sigmoid` is
  `1/(1+exp(-x))` for `x ≥ 0` and `exp(x)/(1+exp(x))` otherwise, and
  saturates to `1` at `+40` and to `+0` at `-750` (the `exp` cutoff).
  `softplus(x) = x + log1p(exp(-x))` for `0 < x < 40` and
  `log1p(exp(x))` for `x ≤ 0`; it is exactly `x` for `x ≥ 40`.
  `log_sigmoid(x) = -softplus(-x)`. `silu(x) = x·sigmoid(x)`, with
  signed zero preserved and `-∞` mapping to `-0`. `gelu` is
  `0.5·x·(1+erf(x/√2))` — the error-function form, not the tanh
  approximation. `|x/√2| ≤ 4` uses the erf series; larger positive
  arguments subtract an erfc continued fraction; the negative tail
  (`x > -50`) scales `exp(-z²)` through `k·ln2` so subnormals near
  `x ≈ -38` are not flushed early, and `x ≤ -50` (and `-∞`) is `-0`.
  `x ≥ 10` is exactly `x`. The f32 entry points preserve an f32 NaN
  payload and signed zero, then return one cast of the f64 result —
  the same double-rounding route the golden generator and
  `bem exhaustive` compare against.
- **`logsumexp`, `softmax`, `log_softmax`** (`softmax.rs`, mirrored in
  `reference.py`). The maximum is an index-order fold (`v > m`).
  Shifted exponentials are double-doubles (`1` when `x_i` equals the
  max; `exp` of the error-free difference otherwise) and are summed
  with bem-core's topology: 64-element leaves, four lanes
  `(l0+l1)+(l2+l3)`, adjacent-pair tree. The lane operation is
  double-double addition, not `sum_f64` — the extra limb is kept
  until one `to_f64` (`hi + lo`). `logsumexp` is `m + ln(sum)`, and
  when the sum is the exact pair `(1, 0)` the `ln` is skipped
  (`ln 1 = 0`; a zero maximum becomes `+0`). `softmax` divides each
  shifted exponential by that sum. `log_softmax` subtracts the
  double-double log-sum-exp (not the already-rounded f64) and rounds
  once. f32 promotes with `f64::from`, runs that kernel, and casts
  once, except that the first f32 NaN payload is preserved and a NaN
  this kernel manufactures is the quiet payload `0x7fc00000`
  (f64 `0x7ff8000000000000`). Empty input: log-sum-exp is `-∞`.
  Any NaN wins over `+∞` and fills every softmax / log-softmax
  output. Any `+∞` and no NaN: log-sum-exp is `+∞`, softmax writes
  `1/k` on those positions and `+0` elsewhere, log-softmax writes
  `-∞` on finite inputs and a canonical NaN on non-finite inputs.
  All `-∞`: log-sum-exp is `-∞`; softmax and log-softmax are
  canonical NaN. `out` may alias the input.
- **Rounding out:** DD→f64 is a single f64 addition of the pair (the
  pair's exact sum). DD→f32 uses a midpoint/step-to-neighbour method —
  the pair is compared against the exact f32 midpoints adjacent to the
  f64-rounded candidate — avoiding double-rounding misroundings.

Accuracy note: DD's ~106-bit significand makes f32 results correctly
rounded except when the true value lies within ~2⁻¹⁰⁰ (relative) of a
rounding midpoint; f64 results are likewise correctly rounded in all
tested cases (see golden vectors). This is the standard engineering
trade-off vs full CORE-MATH/rlibm table proofs; the exhaustive-sweep
CLI (`bem exhaustive`) exists to hunt for counterexamples over the
whole f32 domain.

## Python bridge

`bem_py` loads `bem.dll`/`libbem.so`/`libbem.dylib` (env `BEM_LIB`, or
`target/{release,debug}/`). Contiguous float32 NumPy arrays and
PyTorch tensors are passed by pointer (`ctypes.data` /
`data_ptr()`), zero-copy. `bem_py.shadow_check` decorates a
pure-Python reference layer and asserts bit-equality with the Rust
kernel at runtime.

## Audit (`bem-audit`)

Line-oriented heuristic scanner (no Python grammar dependency):
flags host-libm calls (`np.exp`, `math.sin`, `torch.tanh`, …), `**`/`.pow(`,
activations routed through libm (`gelu`, `silu`, `sigmoid`,
`softmax`, `log_softmax`, …), `logsumexp`,
unspecified-order reductions (`sum`, `mean`, `matmul`, `@`, …), and
`a * b + c`-shaped assignments that may be FMA-contracted. Advisory
only — each finding is a site to review, by design.

## Verification protocol (plan §4)

| Stage | Implementation | Gate |
|---|---|---|
| 1 corner/hard vectors | `tests/vectors/*.txt` vs mpmath @80 digits (infinities, signed zeros*, subnormals, huge/tiny) | `cargo test -p bem-elem --test vectors` |
| 2 exhaustive + invariance | `bem exhaustive <fn_f32>` (all 2³² patterns, parallel); thread/alignment invariance unit tests | explicit run (minutes) |
| 3 differential fuzzing | `tests/differential/run_differential.py` (seeded, wide ranges) | exit code; budget max ULP = 0 |
| 4 compiler/target matrix | `.github/workflows/ci.yml` (opt-levels 0/2/3, `target-cpu=native`, x86_64 win/linux/mac, aarch64 check) | CI |
| 5 chained drift | `crates/bem-core/tests/lorenz.rs` (10⁴ steps, recorded bits) + `tests/differential/chained_drift.py` (Lorenz cross-language; STFT magnitudes and STFT→Mel→Conv1D→iSTFT waveform SHA-256) | both must agree bit-for-bit |

\* Signed-zero semantics are asserted in Rust unit tests (mpmath's
generation path loses the sign of −0, so generated vectors exclude it).
