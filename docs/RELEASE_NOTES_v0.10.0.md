# BitExact-Math v0.10.0 — Release Notes

**Release date:** 2026-12-31 · **Workspace version:** `0.10.0`
(`Cargo.toml` and `python/pyproject.toml`) · **Fingerprint SHA-256:**
`0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`
(unchanged from v0.9.0)

## Overview

v0.10.0 adds a vectorized Ziv-style quick path for batch `exp_f64`
and `ln_f64`. Each lane evaluates the same table-plus-polynomial
approximation as the scalar quick path from v0.9.0 and accepts the
rounded `f64` only when a slack-aware test proves that the existing
double-double kernel would round to the same bits. Failed lanes
(hard-to-round, special, or out of domain) run the unchanged DD
kernel, so every output stays bit-identical to v0.9.0.

The proven bound is the scalar bound, applied independently per
lane. SIMD evaluation is the per-lane image of that sequence. The
`exp` accepted window remains `-630 < x < 709`, which keeps scaled
double-word limbs normal, including near underflow. The Python
mirror is unchanged.

## What changed

- Generic batch `exp_f64` and `ln_f64` try the 4-lane quick path
  first and fall back per lane to the interleaved DD kernel.
- FMA-tier batch `ln_f64` uses the same 4-lane quick path.
- FMA-tier batch `exp_f64`, AVX2+FMA batch `exp`/`ln`, AVX-512
  batch `exp`/`ln`, and NEON batch `exp`/`ln` stay on the existing
  DD kernels. `bem-bench` showed no measurable speedup from the
  vectorized quick path on those tiers.
- Stress tests cover near-midpoint samples, domain edges, and
  near-underflow inputs, and compare batch results with the DD
  oracle on every available dispatch tier.
- `ARCHITECTURE.md` section **Vectorized Ziv quick paths**, with
  the bound derivation.
- CI now runs `push` only on `main`, cancels superseded runs on the
  same ref, and sets per-job timeouts.

## What did not change

- Output bits. Golden vectors, the differential suite, chained-drift
  hashes, and the fingerprint SHA-256 above match v0.9.0.
- Existing public names and C ABI signatures.
- The Python mirror (`reference.py` operation order is untouched).
- DD arithmetic sequences in `dd.rs`.
- Scalar `exp_f64` / `ln_f64` quick paths from v0.9.0.

## Measured batch throughput

`bem-bench` ns/elem on the development VM (`--cfg bem_dispatch_tier`,
4096-element batch, median of 21 samples):

| Tier | `exp_f64_batch` v0.9.0 | `exp_f64_batch` v0.10.0 | `ln_f64_batch` v0.9.0 | `ln_f64_batch` v0.10.0 |
|---|---:|---:|---:|---:|
| Generic | 47.7 | 36.0 | 185.7 | 58.7 |
| FMA | 29.9 | 29.9 (DD) | 90.3 | 50.4 |
| AVX2+FMA | 18.1 | 18.1 (DD) | 26.7 | 26.7 (DD) |
| AVX-512 | 12.5 | 12.5 (DD) | 20.6 | 20.6 (DD) |

The Generic `exp` figure is the first 21-sample run (47.7 → 36.0).
Five later 31-sample repeats clustered at about 47.5 → 35.9. The
FMA `ln` after figure is the median of five 31-sample repeats
(about 50.4); the first 21-sample run measured 70.6. AVX2 `ln`
repeats stayed within noise of the DD kernel (about 26.7 either
way), so that tier remains on DD. NEON was not timed on this
x86_64 VM and stays on DD.
