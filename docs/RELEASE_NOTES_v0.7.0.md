# BitExact-Math v0.7.0 — Release Notes

**Release date:** 2026-12-23 · **Workspace version:** `0.7.0`
(`Cargo.toml` and `python/pyproject.toml`) · **Fingerprint SHA-256:**
`0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`
(unchanged from v0.6.0)

## Overview

v0.7.0 extends the AVX-512 batch transcendentals to CPUs that have
AVX2+FMA without AVX-512, and to aarch64 NEON. A default release
build (no `RUSTFLAGS`) detects the CPU once and selects 4-lane
`__m256d` kernels or 2-lane `float64x2_t` kernels. Each lane executes
the same IEEE-754 operation sequence as the scalar and AVX-512 paths.
AVX-512-only operations are replaced with bit-exact equivalents:
magic-number ties-to-even rounding (`cody_waite::round_nearest_i64`),
`mul_pow2` scaling, and scalar table loads. Out-of-range, subnormal,
NaN/Inf, and special lanes fall back to the scalar function.

AArch64 scalar `two_prod` stays Dekker (there is no
`target_feature = "fma"` cfg), so the NEON kernels use Dekker
products as well. Softmax / logsumexp / log_softmax keep the
double-double pair (`hi` and `lo`) identical to scalar `exp_dd`.

No tag is cut and nothing is published by the commit that adds these
notes. Publishing stays on the tag-triggered workflow in
[`RELEASING.md`](RELEASING.md).

## What changed

- Runtime tiers: x86_64 distinguishes `Avx2` (AVX2+FMA batches) from
  `Avx512`; aarch64 batch transcendentals use `Neon`. Scalar aarch64
  products and width-4 GEMM are unchanged.
- Shared 2-/4-lane kernels in `simd_lane.rs`, with AVX2 and NEON
  backends in `simd_avx2.rs` and `simd_neon.rs`. `unsafe` stays
  confined to those SIMD modules.
- Batch entry points (`exp`, `ln`, `erf`, `sin`/`cos`) and softmax
  DD `exp` dispatch to the new kernels when the tier is `Avx2` or
  `Neon`.
- Per-ISA bit-exact tests: batch vs scalar on random, adversarial,
  edge, and boundary-straddling lanes, with tier overrides.

## What did not change

- Output bits. Golden vectors, the differential suite (4,918 checks,
  max ULP 0), chained-drift hashes, and the fingerprint SHA-256 above
  match v0.6.0 on this x86_64 host (runtime AVX-512, forced Generic,
  forced AVX2) and under qemu-aarch64.
- Existing public names and C ABI signatures.
- The Python mirror.

## Measurements

`bem-bench` batch and softmax scenarios, median of 21 samples,
rustc 1.100.1, on an Intel Xeon Processor with FMA, AVX2, AVX-512F,
and AVX-512DQ, 4 cores. Forced with `--cfg bem_dispatch_tier=...`
except the AVX-512 column, which is the default runtime tier on this
CPU. BEM column is median nanoseconds per element. Lower is faster.

### Batch transcendentals (4096 elements)

| Kernel | Generic | AVX2+FMA | AVX-512 | AVX2 vs Generic |
|---|---:|---:|---:|---:|
| `exp` | 47.7 | 17.8 | 12.7 | 2.68x |
| `ln` | 165.4 | 27.0 | 20.6 | 6.13x |
| `sin` | 110.5 | 39.3 | 23.1 | 2.81x |
| `cos` | 106.9 | 38.3 | 23.1 | 2.79x |
| `erf` | 406.8 | 106.9 | 80.2 | 3.81x |
| `sin` (large args) | 114.4 | 90.6 | 74.6 | 1.26x |
| `cos` (large args) | 112.2 | 88.7 | 81.6 | 1.27x |

### Softmax family (`f64`, n = 4096)

| Kernel | Generic | AVX2+FMA | AVX-512 | AVX2 vs Generic |
|---|---:|---:|---:|---:|
| `logsumexp` | 61.8 | 37.3 | 48.5 | 1.66x |
| `softmax` | 86.1 | 61.1 | 67.2 | 1.41x |
| `log_softmax` | 65.8 | 40.6 | 47.0 | 1.62x |

AVX-512 softmax still evaluates shifted exponentials with the
interleaved scalar DD `exp` (the AVX-512 `exp8_dd512` `lo` limb can
differ). AVX2 uses the new DD lane kernel, so softmax on this host is
faster on the AVX2 tier than on AVX-512. NEON timings were not
measured on native aarch64 hardware; qemu-aarch64 confirmed bit
identity of the NEON kernels against the scalar path.
