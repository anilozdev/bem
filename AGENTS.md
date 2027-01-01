# BitExact-Math (BEM) — Agent Instructions

Cross-language (Rust ↔ Python/NumPy/PyTorch) IEEE 754 kernel guaranteeing **0 ULP** deviation at the `to_bits()` level across languages, compilers, and CPU architectures. `start-plan.md` is the original design doc; `ARCHITECTURE.md` describes the as-built system.

## Status

Implemented workspace: `bem-core`, `bem-elem`, `bem-ffi` (cdylib `bem`), `bem-audit`, `bem-cli` (binary `bem`), `python/bem_py` (+ pure-Python mirror `reference.py`), golden vectors in `tests/vectors/`, differential + chained-drift suites in `tests/differential/`.

## Commands (verified)

```sh
cargo test --workspace                                            # unit + golden-vector + lorenz tests
cargo test -p bem-elem --test vectors                             # mpmath golden vectors only
cargo test -p bem-elem trig_matches_std_moderate                  # single test by substring
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release -p bem-ffi -p bem-cli                       # produces target/release/bem.{dll,so,dylib} + bem[.exe]
PYTHONPATH=python python tests/differential/run_differential.py   # Rust-vs-Python-mirror, ~1.9k checks
PYTHONPATH=python python tests/differential/chained_drift.py      # Lorenz 10k + STFT-chain SHA-256
python tests/differential/generate_vectors.py                     # regenerate tests/vectors (needs mpmath)
cargo run --release -p bem-cli -- eval tanh_f32 0.5 -1.25         # prints in/out bit patterns
cargo run --release -p bem-cli -- audit some_file.py               # exit 1 if findings
cargo run --release -p bem-cli -- exhaustive --fn exp --threads 32            # full 2^32 sweep (exp ~65s, erf ~127s on 32 threads)
cargo run --release -p bem-cli -- exhaustive --fn exp --compare-legacy --threads 32  # new vs legacy DD, reports fallback rate
cargo run --release -p bem-cli -- exhaustive --fn sin --stride 257            # sin full sweep ~70min: stride it in CI
cargo run --release -p bem-cli -- exhaustive tanh_f32 32                      # legacy positional form still works
cargo run --release -p bem-bench [-- --filter gemm --format csv]  # overhead vs std baselines; ~30s, debug builds warn
cargo run --release -p bem-cli -- fingerprint --out fp.txt        # canonical SHA-256 manifest; must be byte-identical across OS/profiles (CI verify-parity)
python examples/python/numpy_zero_copy.py                          # needs release bem-ffi built; PYTHONPATH=python if run outside examples/
gcc -std=c99 -Wall -Wextra -Werror -Icrates/bem-ffi/include examples/c/basic_bem.c -Ltarget/release -lbem -Wl,-rpath,$PWD/target/release -o /tmp/basic_bem && /tmp/basic_bem   # C example (Linux/macOS)
```

On Windows PowerShell set `$env:PYTHONPATH="python"` instead. The Python suites need the release cdylib built first (`cargo build --release -p bem-ffi`), or set `BEM_LIB`.

## Non-negotiable invariants (the mistakes this project exists to prevent)

- **Zero third-party dependencies** in the Rust workspace: `std`-only. `bem-cli`, `bem-audit`, and `bem-bench` are `#![forbid(unsafe_code)]`. `bem-core` and `bem-elem` are `#![deny(unsafe_code)]` at the crate root. `unsafe` is only the `bem-ffi` pointer→slice conversion (null/short pointers yield NaN, never UB), the `#[target_feature]` calls in `bem-elem`'s `fma_dispatch.rs` and SIMD modules (`simd_exp.rs`/`simd_ln.rs`/`simd_erf.rs`/`simd_trig.rs`/`simd_payne.rs`/`simd_avx2.rs`/`simd_neon.rs`/`simd_lane.rs`), and the `#[target_feature]` calls in `bem-core`'s `gemm_block::isa` and `gemm_tile::isa_rt`. Do not add crates to work around missing primitives. Python mirror/tests may use numpy/mpmath/torch — they are test/dev-only.
- **Runtime CPU dispatch** (`bem-core/src/dispatch.rs`): a baseline x86_64 build picks FMA `two_prod`, the width-16 GEMM kernel, and AVX-512 or AVX2+FMA batch kernels with `is_x86_feature_detected!` (cached in an atomic). AVX-512 batch and GEMM wrappers require AVX-512F and AVX-512DQ (`vcvtpd2qq` / `vandps`). AVX2+FMA without AVX-512 selects the 4-lane batch kernels. `target-cpu=native` folds the tier to a constant (no atomic load). AArch64 has no `target_feature = "fma"` cfg, so scalar `two_prod` stays Dekker and GEMM stays width-4; the batch transcendental tier is `Neon` (2-lane kernels, Dekker products). CI forces a tier with `--cfg bem_dispatch_tier="generic|fma|avx2|avx512"` (and `neon` on aarch64); that is not an environment variable, and the library does not read one. Tests may call `force_tier_for_tests` only when `dispatch_is_runtime_selectable()` is true. Do not change the Dekker or FMA formulas; their divergence domains in `dd.rs` stay unreachable from production callers.
- **No host `libm`, BLAS, or implicit compiler contraction** for math: no glibc/msvcrt/musl/SVML/SLEEF transcendentals, no MKL/OpenBLAS. Transcendentals live in `bem-elem` in double-double arithmetic (error-free transformations, no FMA dependence): Cody-Waite-style reduction → fixed series → DD rounding. Constants `ln2`/`π` are computed at runtime from series in `dd.rs`, never hand-typed decimal digits. `sqrt` is the sole exception (IEEE mandates hardware correctness).
- **sin/cos reduction is two-path** (`bem-elem/src/cody_waite.rs` fast path for `|x| ≤ 2^20`, Payne–Hanek fallback in `payne_fixed.rs` — fixed-array, bit-identical to the original `bigint.rs` algorithm (`reduce_pi2_payne_hanek_slow`, kept for `e > 127` and as test oracle)): the Cody–Waite guard (`|r.hi| < 2^-24` near a π/2 multiple, or `|r.hi| > 0.8`) must fall back, and the bit-identity test (`fast_path_bit_identical_to_payne_hanek`) must stay green. A plain DD `π/2` constant silently loses all accuracy for large arguments. The Python mirror uses the big-integer reduction only — outputs are bit-identical, so parity holds without mirroring the fast path.
- **Explicit FMA contract, never bare `a * b + c`:** `StrictSep` (`black_box` barrier forces intermediate rounding) or `StrictFma` (`mul_add`). A distinguishing test vector lives in `bem-core/src/fma.rs`.
- **Fixed reduction topology:** 64-element leaf blocks, 4 lanes `(l0+l1)+(l2+l3)`, adjacent-pair binary tree (`bem-core/src/reduce.rs`). Output bits invariant to SIMD width, thread count, alignment. Never `.iter().sum()`, NumPy pairwise summation, or thread-count-dependent chunking.
- **Mirror parity:** any change to `crates/bem-elem/src/dd.rs` series/operation order must be mirrored in `python/bem_py/reference.py` in the same commit, or differential tests will (correctly) fail. Same for `reduce.rs` topology.
- **f32 intermediate trap:** Python `float` is f64-then-cast; Rust f32 ops round once. DD→f32 conversion uses the midpoint method in `dd.rs::to_f32` (not `(hi+lo) as f32`) to avoid double rounding.
- **f32 exp/ln fast paths** (`crates/bem-elem/src/quick_f32.rs`): scalar `exp_f32` and `ln_f32` try a plain-f64 table-plus-polynomial kernel first. Accept only when `ziv_round_f32_abs` proves the same `DD::to_f32` bits as the legacy DD kernel; otherwise run the unchanged DD path (`exp_f32_legacy` / `ln_f32_legacy`). `ε` includes the documented DD error. The Cody–Waite `ln2` split is derived at runtime from `ln2_dd` (14 mantissa bits cleared for `exp` so `k_total · ln2_hi` stays exact). `bem exhaustive --compare-legacy --fn exp|ln` must report 0 differing patterns over all `2^32` inputs. Do not enable a fast path in production if `bem-bench` shows it is not faster than the legacy kernel.

## Verification protocol (acceptance: `max ΔULP = 0`)

1. Golden vectors (`tests/vectors/`, mpmath @80 digits) — bit-exact match required. Regenerate with `generate_vectors.py` after intentional algorithm changes; never hand-edit expected bits to make a test pass without an independent oracle.
2. Differential fuzzing (`run_differential.py`, seeded): wide ranges (1e-30…1e30, subnormals), not uniform-[0,1] only.
3. Invariance: thread counts and alignments must not change bits (unit tests cover).
4. CI matrix (`.github/workflows/ci.yml`): opt-level 0/2/3, `target-cpu=native`, x86_64 win/linux/mac, aarch64 check.
5. Chained drift: Lorenz step-state constants are recorded in **both** `crates/bem-core/tests/lorenz.rs` and `tests/differential/chained_drift.py` — update both from a fresh Rust run if the algorithm legitimately changes.

Approximate-equality assertions (`assert_almost_equal`, epsilons) do **not** satisfy this protocol for the differential/golden suites — comparisons are on bit patterns. (Unit tests may use ≤1 ULP vs platform libm as a smoke check only.)

## Interface contracts to preserve

- Python passes raw pointers (`data_ptr()` / `ctypes.data`) — **zero-copy**; null pointer with `len>0` at the FFI must return NaN.
- Spec'd API names (plan §5): `dot_product_f32(weights, input, ReductionMode::StrictSep)`, `tanh_f32`, `bem_py.deterministic_layer`, `bem_py.to_bits_f32`, `bem_py.rust_reference_bits`.
- Batch transcendentals `exp_f64_batch`/`ln_f64_batch`/`erf_f64_batch` (bem-elem) process 4 evaluations interleaved with identical per-lane operation order — bit-identical to scalar calls; `bem_exp_f64_buf`/`bem_ln_f64_buf`/`bem_erf_f64_buf` (FFI) use them. Erf batch only interleaves on FMA targets (scalar loop elsewhere).
- `bem` CLI exit codes: `ulp-diff`/`audit` exit 1 on findings/mismatches, 2 on usage errors; `exhaustive` exits 1 if f64-route mismatches > 0.
- `bem.h` drift is guarded by `crates/bem-ffi/tests/header.rs` (scans Rust sources incl. macro-generated symbols); any new `extern "C"` export must be declared in `crates/bem-ffi/include/bem.h`. GEMM/GEMV FFI calls return status codes (0 ok / 1 invalid, `out` untouched); other float APIs report invalid args as NaN. Actual artifacts are named `bem.dll`/`libbem.so`, not `bem_ffi`.

## Gotchas

- `bem-ffi` (lib `bem`) and `bem-cli` (bin `bem`) share the output stem `bem` — cargo warns about a `.pdb` filename collision on Windows; harmless, both artifacts are produced.
- `exhaustive` compares against `(f64 fn) as f32` (double-rounding route) and host std f32 — mismatches vs std include legitimate host libm error; adjudicate any f64-route mismatch against mpmath before "fixing".
- The audit crate is a line-oriented heuristic scanner (no Python parser): expect advisory false positives, keep the `bem_code_is_clean` test passing for `bem_py` call sites.
