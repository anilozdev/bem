# Changelog

All notable changes to BitExact-Math (BEM) will be documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The workspace version is declared in `Cargo.toml` (`workspace.package.version = "0.11.0"`).

## [Unreleased]

## [0.11.0] - 2027-01-01

### Added

- **Plain-f64 fast paths for scalar `exp_f32` and `ln_f32`.** Each
  call evaluates a Cody–Waite reduction, a 32-entry table, and a
  short binary64 Horner polynomial (FMA-assisted on FMA tiers, with
  a separate-rounding route otherwise). The result is accepted only
  when an absolute-slack Ziv test proves that `[y − ε, y + ε]` lies
  in one binary32 rounding bin of the existing `DD::to_f32` midpoint
  method. `ε` covers both the fast-path error and the documented
  error of the current DD kernel, so an accepted value equals the
  legacy result. Hard-to-round, out-of-window, and unproven cases
  fall back to the unchanged DD kernel. Subnormal binary32 `exp`
  results, overflow, and underflow-to-zero are included in the Ziv
  bins. `bem exhaustive --compare-legacy` checks every `2^32` f32
  pattern against the legacy kernel and reports the fallback rate.
  Fingerprint SHA-256 is still
  `0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`.
- `bem_elem::exp_f32_legacy` and `ln_f32_legacy`, the pre-fast-path
  DD oracles used by the compare sweep and by `bem-bench`.

### Changed

- Workspace version is `0.11.0` in the root `Cargo.toml` and
  `python/pyproject.toml`. Path dependencies match `0.11.0`.
- `bem exhaustive --fn` accepts `ln` / `ln_f32`.

## [0.10.0] - 2026-12-31

### Added

- **Vectorized Ziv-style quick path for batch `exp_f64` and `ln_f64`.**
  Each lane evaluates the same table-plus-polynomial approximation as
  the scalar quick path and commits a result only when the proven
  slack-aware bound guarantees the same rounded bits as the existing
  double-double kernel. Hard-to-round, special, and out-of-domain
  lanes fall back to that DD kernel. The `exp` window stays
  `-630 < x < 709`, so scaled double-word limbs remain normal,
  including near underflow. Production dispatch enables the path
  where `bem-bench` measured a speedup: Generic batch `exp`/`ln` and
  FMA-tier batch `ln`. FMA-tier batch `exp`, AVX2+FMA, AVX-512, and
  NEON stay on the DD kernels. SIMD images of those unused quick
  kernels are still checked bit-for-bit in tests. Fingerprint SHA-256
  is still
  `0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`.
- Stress tests for near-midpoint, domain-edge, and near-underflow
  inputs, comparing batch results with the DD oracle on every
  available dispatch tier.

### Changed

- Workspace version is `0.10.0` in the root `Cargo.toml` and
  `python/pyproject.toml`. Path dependencies match `0.10.0`.
- CI now runs `push` only on `main` (pull requests still run the full
  matrix), cancels superseded runs on the same ref, and sets per-job
  `timeout-minutes`. This stops duplicate macOS jobs from exhausting
  GitHub-hosted runner capacity. Output bits are unchanged.

## [0.9.0] - 2026-12-29

### Added

- **Ziv-style scalar quick paths for `exp_f64` and `ln_f64`.** Each
  call first evaluates a small L1-resident table plus a mixed-precision
  polynomial, then accepts the rounded `f64` only when a slack-aware
  test proves that the existing double-double kernel would round to
  the same bits. The fallback is the unchanged DD kernel, so every
  output stays bit-identical. `ε_quick` is composed from the
  `bounds.rs` lemmas; the rounding test uses
  `ε_quick + ε_DD`. Fallback counters are compiled only for tests and
  the `quick_stats` feature. `bem-bench` fails if the measured
  fallback rate exceeds 5 % (`exp`) or 20 % (`ln`). An old-vs-new
  differential test covers all binades, subnormals, specials, and
  hard cases (20 000 draws in CI, 2 000 000 in the ignored long
  test). The `exp` quick path is limited to `-630 < x < 709`, so
  both the quick and DD double-word results stay in the normal
  range; values outside that window use the unchanged DD kernel.
  Fingerprint SHA-256 is still
  `0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`.
- Cheaper ulp forms of the binary64 Ziv test
  (`ziv_round_f64_ulp`, `ziv_round_f64_ulp_abs`) for the quick paths.

### Changed

- Workspace version is `0.9.0` in the root `Cargo.toml` and
  `python/pyproject.toml`. Path dependencies match `0.9.0`.

## [0.8.0] - 2026-12-25

### Added

- **Rigorous double-word error bounds.** Every primitive in
  `crates/bem-elem/src/dd.rs` is mapped to the algorithm it actually
  executes: Knuth 2Sum / Fast2Sum, FMA or Dekker `2Prod`, JMP 2017
  DWPlusFP (Alg. 4), AccurateDWPlusDW (Alg. 6), DWTimesFP2 (Alg. 8),
  and DWTimesDW1 (Alg. 10). Proven relative bounds in `u = 2^{-53}`
  are stated next to the code and in `ARCHITECTURE.md`. Three-round
  `div` / `div_f64`, two-round `div_compensated`, compensated Horner,
  and Newton `sqrt` are documented as **not** the JMP division or
  ARITH 2026 FASTFMA_DW sequences; they carry conservative working
  bounds. `bounds.rs` publishes those constants and slack-aware Ziv
  tests for upcoming f32 and f64 quick paths. Existing DD operation
  sequences are unchanged. Fingerprint SHA-256 is still
  `0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`.
- Adversarial unit tests (including the JMP 2017 add and multiply
  examples) and `tests/differential/dd_error_bounds.py` check measured
  relative errors against a high-precision oracle on cancellation,
  near-overlapping limbs, and exponents near `2^{±900}`.

### Changed

- Workspace version is `0.8.0` in the root `Cargo.toml` and
  `python/pyproject.toml`. Path dependencies match `0.8.0`.

## [0.7.0] - 2026-12-23

### Changed

- **AVX2+FMA and NEON batch lane kernels.** CPUs with AVX2 and FMA
  but without AVX-512 now run 4-lane `__m256d` kernels for batch
  `exp` / `ln` / `erf` / `sin` / `cos` (Cody–Waite and Payne–Hanek)
  and for the double-double `exp` used by `logsumexp` / `softmax` /
  `log_softmax`. AArch64 runs the same per-lane IEEE-754 sequence on
  2-lane NEON `float64x2_t` registers, with Dekker products matching
  the scalar aarch64 path. AVX-512-only operations are replaced with
  bit-exact equivalents: magic-number ties-to-even rounding,
  `mul_pow2` scaling, and scalar table loads. Out-of-range, subnormal,
  NaN/Inf, and special lanes still fall back to the scalar function.
  Runtime dispatch selects these kernels on a generic build (no
  `target-cpu=native`). Fingerprint SHA-256 is still
  `0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`.
- Workspace version is `0.7.0` in the root `Cargo.toml` and
  `python/pyproject.toml`. Path dependencies match `0.7.0`.

### Added

- Dispatch tier `Neon` for aarch64 batch transcendentals, plus
  `use_avx2_batch` / `use_neon_batch`. `--cfg bem_dispatch_tier="neon"`
  is accepted. Existing `Generic` / `Fma` / `Avx2` / `Avx512` tiers
  and thread-local test overrides are unchanged.

## [0.6.0] - 2026-12-22

### Changed

- **GEMM/GEMV register tiling, runtime kernel choice, and row
  parallelism.** GEMM packs `B` into `NR`-wide blocks (`NR = 4` on
  Generic/FMA, `NR = 16` on AVX2/AVX-512, chosen from the cached
  runtime CPU tier) and evaluates `MR × NR` tiles so each loaded `B`
  vector is reused across `MR = 4` rows of `A`. `(MC, NC)` panels
  keep those blocks cache-local. Per output cell the operation
  sequence is unchanged: leaf lanes `j, j+4, ...`,
  `(l0+l1)+(l2+l3)`, adjacent-pair tree, `StrictSep`/`StrictFma`
  MAC. Small shapes keep the v0.5.0 one-row kernels. Default GEMM
  and GEMV split independent output rows across `std::thread::scope`
  workers when the problem is large enough to hide spawn overhead;
  bits do not depend on thread count. Fingerprint SHA-256 is still
  `0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`.
- Workspace version is `0.6.0` in the root `Cargo.toml` and
  `python/pyproject.toml`. Path dependencies match `0.6.0`.

### Added

- `gemm_*_mode_parallel` and `gemv_*_mode_parallel` entry points that
  take an explicit thread count. Results match the serial `_mode`
  functions for every `threads >= 1`.

## [0.5.0] - 2026-12-19

### Changed

- **Batched double-double `exp` in `logsumexp` / `softmax` /
  `log_softmax`.** Shifted exponentials are evaluated four lanes at a
  time with the same reduction, series, turn table, and `mul_pow2`
  scale as scalar `exp_dd`, including the runtime FMA/Dekker product.
  Special lanes (`v == m` → exact `(1, 0)`, non-finite → `(0, 0)`)
  stay on the scalar exits. The AVX-512 `exp8_dd512` core is not used
  here: it matches scalar `exp_dd` after `to_f64`, but the DD `lo`
  limb can differ, and these kernels keep the pair. Accumulation
  stays on the 64-element leaf / 4-lane `(l0+l1)+(l2+l3)` /
  adjacent-pair tree. Per-output `e.div(sum).to_f64()` stays scalar
  so the compile-time `DD::div` product is unchanged.
- **Fewer per-call allocations.** `softmax` / `log_softmax` no longer
  copy `x` solely for aliasing: every read of `x` finishes before the
  first store, or the `+∞` mask is snapshotted. f32 kernels promote
  in 64-element stack tiles. Shifted exponentials and leaf partials
  reuse thread-local scratch. Output bits are unchanged. Fingerprint
  SHA-256 is still
  `0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`.
- Workspace version is `0.5.0` in the root `Cargo.toml` and
  `python/pyproject.toml`. Path dependencies match `0.5.0`.

### Added

- `bem-bench` scenarios for `logsumexp`, `softmax`, and `log_softmax`
  (`f32` and `f64`; `n = 64, 1024, 4096, 65536`).

## [0.4.0] - 2026-12-14

### Changed

- **Runtime CPU dispatch.** A default release build (no `RUSTFLAGS`)
  detects FMA, AVX2, and AVX-512F+AVX-512DQ once (`is_x86_feature_detected!`,
  cached in an atomic) and calls the existing bit-identical kernels:
  hardware-FMA `two_prod`, the width-16 GEMM micro-kernel, and the
  AVX-512 batch `exp` / `ln` / `sin` / `cos` / `erf` paths. Builds that
  already enable the feature (`-C target-cpu=native`) constant-fold
  the choice and do not load the atomic. AArch64 has no
  `target_feature = "fma"` cfg, so it stays on the v0.3.0 Dekker /
  width-4 kernels, also as a constant. CI forces a
  tier with `--cfg bem_dispatch_tier="generic|fma|avx2|avx512"`; the
  library does not read an environment variable. `bem-elem` now
  depends on `bem-core` for that shared detector. `bem-core` is
  `#![deny(unsafe_code)]` so the GEMM `#[target_feature]` call can
  live in `gemm_block::isa`. No arithmetic change. Fingerprint
  SHA-256 is still
  `0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`.
- Workspace version is `0.4.0` in the root `Cargo.toml` and
  `python/pyproject.toml`. Path dependencies match `0.4.0`.

### Documentation

- Add `llms.txt` and `llms-full.txt` at the repository root, following
  the [llms.txt](https://llmstxt.org/) proposal, and link them from
  the README. `scripts/check_llms_txt.py` checks that in-repo links in
  `llms.txt` name files that exist; CI runs it. The files are not
  packaged into the crates or the Python wheel.

## [0.3.0] - 2026-12-12

### Added

- **Slice `logsumexp`, `softmax`, and `log_softmax`** for `f32` and
  `f64`. The maximum is an exact index-order fold. Shifted
  exponentials are summed in double-double on the existing 64-element
  leaf / 4-lane / adjacent-pair tree (not `sum_f64`), and each f64
  result is one `hi + lo` rounding. f32 promotes, runs that kernel,
  and casts once. An f32 NaN payload is preserved; a NaN the kernel
  manufactures is the quiet payload `0x7ff8000000000000` (f64) /
  `0x7fc00000` (f32). Empty and all `-inf` log-sum-exp are `-inf`.
  Any NaN wins over `+inf`. Any `+inf` and no NaN: softmax writes
  `1/k` on those positions and `+0` elsewhere; log-softmax writes
  `-inf` on finite inputs and a canonical NaN on non-finite inputs.
  `out` may alias the input.
- C ABI: `bem_logsumexp_{f32,f64}` (NaN on a null pointer with
  `n > 0`, `-inf` for `n == 0`), `bem_softmax_{f32,f64}` and
  `bem_log_softmax_{f32,f64}` (status `0` / `1`, `out` untouched on
  failure). Python: `bem_py` wrappers (NumPy / contiguous PyTorch,
  optional `out` buffer) and the same tree in `reference.py`.
- Golden vectors (`tests/vectors/softmax_f32.txt`,
  `softmax_f64.txt`) against mpmath at 80 digits, in new files so
  the unary vector lines stay byte-identical. Differential coverage
  is in `run_differential.py` (4,918 checks, max ULP = 0).
- Fingerprint: six lines appended after `gelu_f32`
  (`logsumexp`, `softmax`, `log_softmax`, each `_f64` then `_f32`).
  The previous 52 lines stay a byte-identical prefix whose SHA-256
  is still
  `fa79b69dbe5c273a6d6cf195417488c8d8b95a796aefd473016f2e55ff8c0353`
  (52 lines, 4,043 bytes). New manifest: 58 lines, 4,517 bytes,
  SHA-256
  `0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`.
- `bem-audit` flags SciPy / PyTorch / NumPy spellings of `softmax`,
  `log_softmax`, and `logsumexp` and names the `bem_py` replacement.
  `bem_py.softmax_*` call sites are not flagged.

### Changed

- Workspace version is `0.3.0` in the root `Cargo.toml` and
  `python/pyproject.toml`. Path dependencies between publishable
  crates (`bem-elem`'s dev-dependency on `bem-core`, `bem-ffi`, and
  `bem-cli`) and the unpublished `bem-bench` package match `0.3.0`.

## [0.2.0] - 2026-12-11

### Added

- **`log1p` and scalar activations** (`sigmoid`, `log_sigmoid`,
  `softplus`, `silu`, `gelu`) for `f32` and `f64`, on the existing
  double-double engine with one final rounding. GELU is the exact
  `0.5·x·(1+erf(x/√2))` form, not the tanh approximation. Every
  branch and threshold is a fixed constant (`log1p` series for
  `|x| < 1/16`; sigmoid saturates at `+40` / `-750`; softplus is
  linear for `x ≥ 40`; gelu is linear for `x ≥ 10` and flushes to
  `-0` for `x ≤ -50`). f32 is one cast of the f64 result, which is
  the route the golden vectors and `bem exhaustive` already check.
  Signed zero is preserved (`log1p(-0) = -0`, `silu(±0) = ±0`,
  `gelu(±0) = ±0`, `gelu(-∞) = -0`).
- C ABI: `bem_log1p_{f32,f64}`, `bem_sigmoid_{f32,f64}`,
  `bem_log_sigmoid_{f32,f64}`, `bem_softplus_{f32,f64}`,
  `bem_silu_{f32,f64}`, `bem_gelu_{f32,f64}` (declared in `bem.h`;
  no new `*_buf` symbols). Python: matching `bem_py` wrappers and a
  pure-Python mirror in `reference.py`.
- CLI: `bem eval` accepts the six names; `bem exhaustive --fn` accepts
  them (and `all` expands to include them). `log1p`'s host oracle is
  `ln_1p`; the activations have no host `std` equivalent.
- Golden vectors and the differential suite cover the six functions
  (3,032 checks, max ULP = 0). The fingerprint manifest appends
  twelve lines after `stft_mel_conv_istft_f32`; the previous 40 lines
  (3,125 bytes) are an unchanged prefix whose SHA-256 is still
  `e5a2be0820033bc350a4bfe7451527b3fce76fb64683c14696815e43b12bbbd2`.
  New manifest: 52 lines, 4,043 bytes, SHA-256
  `fa79b69dbe5c273a6d6cf195417488c8d8b95a796aefd473016f2e55ff8c0353`.
- Discoverability and community files: README badges (CI, PyPI,
  crates.io, docs.rs, license, Python versions) and an Install section
  (`pip install bitexact-math`, `cargo add bem-core bem-elem`,
  `cargo install bem-cli`); `CONTRIBUTING.md`, Contributor Covenant
  `CODE_OF_CONDUCT.md`, `SECURITY.md`, GitHub issue templates, and a
  pull request template. No output bits change.
- Package metadata: PyPI `keywords`, `classifiers`, and project URLs
  (Changelog, Issues, Source) are written into the wheel `METADATA` by
  `scripts/build_wheel.py`, including the README as the markdown long
  description. Publishable crates inherit `keywords` and `categories`
  and declare `readme` plus a docs.rs `documentation` URL.

### Changed

- Workspace version is `0.2.0` in the root `Cargo.toml` and
  `python/pyproject.toml`. Path dependencies between publishable
  crates (`bem-elem`'s dev-dependency on `bem-core`, `bem-ffi`, and
  `bem-cli`) and the unpublished `bem-bench` package match `0.2.0`.

## [0.1.0] - 2026-12-10

Initial release. BEM is a zero-dependency, `std`-only Rust workspace
(`bem-core`, `bem-elem`, `bem-ffi`, `bem-audit`, `bem-cli`, `bem-bench`)
with `#![forbid(unsafe_code)]` in `bem-core`/`bem-audit`/`bem-bench`,
`#![deny(unsafe_code)]` in `bem-elem` (isolated AVX-512 intrinsics
modules only), and `unsafe` confined to pointer-to-slice conversion in
`bem-ffi`. It guarantees 0 ULP deviation at the `to_bits()` level across
languages (Rust ↔ Python/NumPy/PyTorch), compilers, optimisation
profiles, and CPU architectures (see `README.md` and `ARCHITECTURE.md`).

### Added

- **`bem-core` deterministic kernels**: explicit `StrictSep`/`StrictFma`
  multiply-add contracts (never bare `a * b + c`), fixed reduction
  topology (64-element leaf blocks, 4 lanes combined `(l0+l1)+(l2+l3)`,
  adjacent-pair binary tree; output bits invariant to SIMD width,
  thread count, and alignment), and deterministic GEMV/GEMM over a
  transposed `B` with a reusable zero-allocation `ReductionScratch`.
  GEMM dispatches a width-4 SLP kernel on baseline targets, a
  width-16 blocked kernel on AVX targets, a ≤2-leaf locals fast path
  on both, and per-cell dot products for remainders — all
  bit-identical per cell.
- **`bem-elem` double-double transcendentals** (~106-bit significand,
  no host `libm` anywhere; `sqrt` uses the IEEE-mandated hardware
  operation): `exp`, `exp2`, `expm1`, `ln`, `log2`, `sin`, `cos`,
  `tanh`, `erf`, `pow` for `f32`/`f64`, plus AVX-512 batch kernels
  (`exp`/`ln`/`erf`/`sin`/`cos` buffers) with scalar fallback per lane.
  Constants (`ln2`, π, factorials, π/2 limbs, reciprocal tables) are
  computed at runtime from series/big-integer Machin formulas — no
  hand-typed decimal digits. Argument reduction is two-path:
  a Cody–Waite double-double fast path for `|x| ≤ 2²⁰` with a
  cancellation guard, and exact big-integer Payne–Hanek reduction
  (fixed-array form with 192/256-bit reciprocal quotients) for large
  magnitudes, bit-identical to each other at `f64` (170k-case test).
  FMA `two_prod` and Dekker-splitting `two_prod` are both exposed and
  pinned by the boundary parity suite in
  `crates/bem-elem/src/dd_parity_tests.rs`.
- **`bem-ffi` C-ABI shared library** (`bem.dll`/`libbem.so`/
  `libbem.dylib`): 45 exported symbols declared in the hand-authored
  `crates/bem-ffi/include/bem.h` (guarded by a header-drift test),
  including GEMV/GEMM status-code calls and batch buffer exports.
  Null/short buffers yield `NaN`, never UB. Compiled C/C++ examples
  (`examples/c/basic_bem.c`, `examples/cpp/`) and NumPy/PyTorch
  examples (`examples/python/`) with a full guide in
  `docs/FFI_INTEGRATION.md`.
- **`bem_py` Python package**: ctypes zero-copy bridge
  (`bem_py.deterministic_layer`, `bem_py.to_bits_f32`,
  `bem_py.rust_reference_bits`) plus a pure-Python double-double
  mirror (`python/bem_py/reference.py`) used as the differential
  oracle. Python may use NumPy/PyTorch locally; the Rust binaries
  use none of it.
- **`bem-audit` and `bem-cli`** (`bem` binary): line-oriented Python
  scanner for non-deterministic floating-point patterns (host `libm`,
  implicit FMA contraction, pairwise summation); `eval` bit-pattern
  inspection; ULP-diff; a parallel dynamically-chunked exhaustive
  `2^32` sweep engine (`--fn tanh|exp|sin|erf|all`, `--threads`,
  `--stride`, `--sample-limit`); and a canonical LF-only
  `bem fingerprint` manifest (40 lines, 3125 bytes, SHA-256 computed
  by a `std`-only implementation with runtime-derived constants).
- **`bem-bench`**: zero-dependency benchmark harness (warmup +
  21-sample median/p95, `--filter`, `--format table|csv`) comparing
  BEM against `std` baselines.
- **Cross-platform CI** (`.github/workflows/ci.yml`): fmt/clippy gate;
  test matrix across ubuntu/windows/macos at debug, opt-level 3, and
  `-C target-cpu=native`; an aarch64 `cargo check`; C/C++ example
  smoke builds; Python differential + chained-drift steps; and a
  `cross-platform-verify` matrix (linux-x86_64, linux-x86_64-native,
  macos-aarch64, windows-x86_64) with a `verify-parity` job asserting
  byte-for-byte identical fingerprint manifests.

### Changed

- Performance work keeping every output bit-identical (each step
  re-verified against the fingerprint manifest): Cody–Waite fast path
  for `sin`/`cos` reduction (with compensated accumulation and
  hi-only quotient selection with a near-half guard), transposed-`B`
  zero-allocation GEMM, allocation-free fixed-array Payne–Hanek with
  reciprocal quotients and u128 column accumulation, `ln2/16384`
  exp reduction grid with binary-squaring turn tables, geometric
  table splits for `ln` mantissas, cancellation-free positive-term
  `erf` series, adaptive series-degree tiers across exp/ln/sin/cos/erf,
  plain-f64 derivative corrections, quick-two-sum compensated Horner,
  mode-specialized leaf kernels, and AVX-512 batch kernels for all
  transcendentals (including a vectorized Payne–Hanek path for
  large-argument batch `sin`/`cos`).
- Rejected after measurement (documented in commit history): heuristic
  f64 fast paths for `exp` (1-ULP common-mode errors), Estrin-compensated
  series forms, split-half Horner evaluation, and per-step branchy
  quick-two-sum selection in `erf`.

### Fixed

- `expm1(-0.0)` now returns `-0.0` (sign bit preserved) in Rust and
  the Python mirror, via explicit zero checks in the `f64`/`f32`
  wrappers.
- `pow` double-double overflow/underflow: `pow(f64::MAX, 2.0)` and
  peers now return `±inf`/`±0` per IEEE-754 instead of `NaN`, by
  returning `hi` directly for infinite `hi` in `DD::to_f64`/`to_f32`,
  short-circuiting infinite products in `DD::mul`/`mul_f64` to
  `(±inf, 0)`, prescaling overflowing operands by 2⁻²⁸ in
  `two_prod_dekker` so finite products stay exact on the Dekker path,
  and guarding reciprocal-of-overflow/underflow in `pow_int_dd`.
  Mirrored identically in `bem_py/reference.py`.
- `two_prod` documentation corrected to state the exact domains
  (split overflow handled by prescaling; subnormal error terms may
  differ between FMA and Dekker forms by at most one subnormal ulp,
  including ±0 sign — pinned by `dd_parity_tests.rs`).

### Verification status at release

- `cargo test --workspace`: 112 passed (default target) / 114 passed
  (`-C target-cpu=native`), 0 failed — counts differ by cfg-gated
  SIMD tests. Release-profile suites also green on both targets.
- Golden vectors vs mpmath at 80 decimal digits
  (`tests/vectors/`, 504 `f64` + 501 `f32` vectors): 0 mismatches.
- Rust-vs-Python differential (`tests/differential/run_differential.py`):
  1,897 checks, max ULP = 0.
- Chained drift (`tests/differential/chained_drift.py`): 10,000-step
  Lorenz bit-identical at steps 1000/5000/10000; STFT→Mel→Conv1D→iSTFT
  chain SHA-256 identical (128/128 mel samples bit-identical).
- Exhaustive `f32` sweeps (all 2³² patterns, compared against the
  f64 double-double route; host-`libm` disagreements are ≤1 ULP and
  adjudicated in BEM's favour where sampled): `exp_f32` 0 mismatches,
  `erf_f32` 0, `tanh_f32` 0 (full sweeps); `sin_f32` clean at stride
  257 (16,711,936 patterns) — the full `sin_f32` sweep is not run to
  completion for this release.
- Fingerprint manifest SHA-256
  `e5a2be0820033bc350a4bfe7451527b3fce76fb64683c14696815e43b12bbbd2`
  byte-identical across generic, `--release`, and
  `-C target-cpu=native` builds (verified locally 2026-12-10; CI
  asserts the same across OS/architecture).
