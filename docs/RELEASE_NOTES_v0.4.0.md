# BitExact-Math v0.4.0 — Release Notes

**Release date:** 2026-12-14 · **Workspace version:** `0.4.0`
(`Cargo.toml` and `python/pyproject.toml`) · **Fingerprint SHA-256:**
`0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`
(unchanged from v0.3.0)

## Overview

v0.4.0 selects the existing fast kernels at runtime. A default
`cargo build --release` (no `RUSTFLAGS`) used to compile them out,
because `cfg(target_feature)` is false unless the compiler was told
the CPU has the feature. PyPI wheels and crates.io builds took the
Dekker / width-4 / scalar-batch paths on every machine.

The arithmetic is unchanged. Dekker and hardware-FMA `two_prod` still
match on every input production callers reach. The fingerprint
manifest is byte-identical to v0.3.0 on every tier.

No tag is cut and nothing is published by the commit that adds these
notes. Publishing stays on the tag-triggered workflow in
[`RELEASING.md`](RELEASING.md).

## Dispatch

Detection lives in `bem-core/src/dispatch.rs`. It uses
`is_x86_feature_detected!` (std-only), stores the tier in an atomic,
and reads that atomic on later calls. `bem-elem` depends on
`bem-core` so GEMM and the transcendentals share one answer.

| Tier | Product | GEMM | Batch exp / ln / sin / cos / erf |
|---|---|---|---|
| Generic | Dekker | width 4 | interleaved or scalar |
| Fma | hardware FMA | width 4 | FMA-interleaved erf; interleaved exp/ln; scalar trig |
| Avx2 | hardware FMA | width 16, AVX2 codegen | same as Fma |
| Avx512 | hardware FMA | width 16, AVX-512 codegen | AVX-512 kernels |

The AVX-512 tier requires AVX-512F, AVX-512DQ, AVX2, and FMA.
`_mm512_cvtpd_epi64` lowers to `vcvtpd2qq` and `_mm512_and_pd` to
`vandps`; both are AVX-512DQ. The wrappers enable
`avx512f,avx512dq,fma`. Checking only AVX-512F would leave those
intrinsics as out-of-line calls and would be illegal on a CPU that
has AVX-512F without AVX-512DQ.

`-C target-cpu=native` folds the tier to a constant and does not load
the atomic. AArch64 has no `target_feature = "fma"` cfg (that name is
x86-only; `#[target_feature(enable = "fma")]` does not compile there).
Its tier is the constant `Generic`: Dekker products and the width-4
GEMM kernel, which is what v0.3.0 compiled on AArch64.

CI compiles one binary per tier with
`--cfg bem_dispatch_tier="generic|fma|avx2|avx512"`. The library does
not read an environment variable. A test on a baseline x86_64 binary
can force a tier on the current thread; the hook returns `None` when
the binary was built with a fixed tier or the CPU cannot execute the
requested one. A tier the runner lacks is skipped, not forced.

`OnceLock` tables are filled with the compile-time algorithm, so
their bits do not depend on which tier ran first.

## What did not change

- Output bits. Golden vectors, the differential suite (max ULP 0),
  and the fingerprint SHA-256 above are the v0.3.0 results.
- The Python mirror. It still evaluates the Dekker sequence. The
  operation order of each algorithm is the same, so `reference.py`
  was not edited.
- `StrictSep` / `StrictFma` dots and sums. Those contracts were
  already explicit. This release does not add a runtime FMA path for
  them. On a baseline build, `StrictFma` still calls the libm
  `mul_add` software fallback.
- The public names: `tanh_f32`, `dot_product_f32`, the batch
  functions, and the C ABI are unchanged.

## Unsafe

`bem-core` moved from `#![forbid(unsafe_code)]` to
`#![deny(unsafe_code)]` so `gemm_block::isa` can allow the
`#[target_feature]` call that enters the width-16 kernel. `bem-elem`
already denied unsafe at the crate root; `fma_dispatch.rs` is a new
module with the same allow, next to the existing `simd_*.rs` modules.
The unsafe operations are the feature-gated calls. The arithmetic
inside them is the previous safe code, inlined so `mul_add` becomes
`vfmadd` / `vfmsub`.

## Measurements

`cargo run --release -p bem-bench` with no `RUSTFLAGS`, rustc 1.100.1,
on an Intel Xeon (family 6, model 207, stepping 2) with FMA, AVX2,
AVX-512F, and AVX-512DQ. BEM column, ns/op, before this change and
after. Lower is faster. Full tables are in the pull request.

| Benchmark | Before | After | Native v0.3.0 build |
|---|---:|---:|---:|
| gemm 32×32×32 | 8418 | 4884 | 4509 |
| gemm 128×128×128 | 306397 | 238397 | 223539 |
| exp (scalar) | 63.1 | 40.0 | 39.3 |
| exp batch | 42.9 | 12.7 | 12.3 |
| ln batch | 162.2 | 20.4 | 20.3 |
| sin batch | 118.4 | 23.6 | 22.8 |
| erf (scalar) | 491.4 | 306.7 | 301.4 |
| erf batch | 490.3 | 80.2 | 78.9 |
| sqrt | 2.5 | 2.5 | 2.5 |

Scalar `exp` lands within 1 ns of a `target-cpu=native` build. That
gap is the out-of-line call into the `#[target_feature]` wrapper.
`StrictFma` dots are unchanged (about 198 ns at length 64): this
release does not dispatch them, so they still use the software
`mul_add` on a baseline build. `sqrt` is the hardware instruction
either way.
