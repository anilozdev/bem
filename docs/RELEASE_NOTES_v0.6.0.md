# BitExact-Math v0.6.0 — Release Notes

**Release date:** 2026-12-22 · **Workspace version:** `0.6.0`
(`Cargo.toml` and `python/pyproject.toml`) · **Fingerprint SHA-256:**
`0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`
(unchanged from v0.5.0)

## Overview

v0.6.0 speeds up GEMM (and keeps GEMV bits and timings) without
changing output bits. Large products pack `B` into `NR`-wide blocks,
evaluate `4 × NR` tiles so each loaded `B` vector is reused across
four rows of `A`, and walk `(m, n)` cache panels. The micro-kernel
width still comes from the cached runtime CPU tier, so a default
release build (no `RUSTFLAGS`) selects width 16 on AVX2/AVX-512 and
width 4 otherwise. Independent output rows may run on
`std::thread::scope` workers; the per-cell reduction order does not
depend on the thread count.

Small GEMMs keep the v0.5.0 one-row kernels so tile setup does not
tax 32³ / 64³. GEMV still evaluates each row with the scratch-backed
dot kernel; large row counts may split across workers.

No tag is cut and nothing is published by the commit that adds these
notes. Publishing stays on the tag-triggered workflow in
[`RELEASING.md`](RELEASING.md).

## What changed

- Runtime ISA snapshot for GEMM (`dispatch::use_wide_gemm` /
  `use_avx512_gemm`) so worker threads honour a test-tier override.
- `MR × NR` register tile (`MR = 4`; `NR = 4` or `16`) with the same
  leaf / lane / tree order as `dot_with_scratch`.
- Cache panels `MC = 64`, `NC = 64` over `m` and `n` only. A cell's
  k-reduction is never split.
- Optional row-parallel GEMM/GEMV. Default entry points stay serial
  below 128³ MACs (GEMM) or 16 rows. Explicit
  `gemm_*_mode_parallel` / `gemv_*_mode_parallel` take a thread count.
- New bit-identity tests: non-multiple tile shapes,
  `k = 0, 1, 63, 64, 65, 127, 128, 129, 4097`, both reduction modes,
  thread counts `1..4`, and Generic / FMA / AVX2 / AVX-512 parity.

## What did not change

- Output bits. Golden vectors, the differential suite (4,918 checks,
  max ULP 0), and the fingerprint SHA-256 above are the v0.5.0
  results. GEMM fingerprint lines and `lorenz.rs` are unchanged.
- Existing public names and C ABI signatures.
- The Python mirror.

## Measurements

`cargo run --release -p bem-bench -- --filter gemm` and
`--filter gemv` with no `RUSTFLAGS`, rustc 1.99.0, on an Intel Xeon
(family 6, model 207, stepping 2) with FMA, AVX2, AVX-512F, and
AVX-512DQ, 4 cores. BEM column is median nanoseconds. Lower is
faster. The std baseline is a naive loop and is not bit-exact.

### GEMM (`gemm_f32_strictsep`)

| Size | Before (v0.5.0) | After (v0.6.0) | Speedup |
|---|---:|---:|---:|
| 32×32×32 | 4377.3 | 4149.6 | 1.05x |
| 64×64×64 | 26539.0 | 26400.0 | 1.01x |
| 128×128×128 | 237470.0 | 191276.6 | 1.24x |

### GEMV (`gemv_f32_strictsep`)

| Size | Before (v0.5.0) | After (v0.6.0) | Speedup |
|---|---:|---:|---:|
| 64×64 | 728.5 | 737.3 | 0.99x |
| 256×256 | 10729.3 | 10960.2 | 0.98x |
| 1024×1024 | 199405.5 | 202297.3 | 0.99x |

128³ GEMM is the shape that takes the tiled path and shows the
gain. 32³ / 64³ stay on the v0.5.0 one-row kernels. GEMV stays on
the per-row scratch kernel; timings match v0.5.0 within bench noise.
After numbers are the median of three CSV rounds.
