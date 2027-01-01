# BitExact-Math v0.11.0 — Release Notes

**Release date:** 2027-01-01 · **Workspace version:** `0.11.0`
(`Cargo.toml` and `python/pyproject.toml`) · **Fingerprint SHA-256:**
`0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`
(unchanged from v0.10.0)

## Overview

v0.11.0 adds dedicated plain-f64 fast paths for scalar `exp_f32` and
`ln_f32`. Each call first evaluates a Cody–Waite reduction, a
32-entry table, and a short binary64 polynomial, then accepts the
binary32 result only when a conservative Ziv test proves that the
existing double-double kernel would round to the same bits through
`DD::to_f32`. Failed lanes run the unchanged DD kernel, so every
output stays bit-identical to v0.10.0.

The slack covers both the fast-path error and the documented error
of the current DD path. The Ziv bins include subnormal binary32
`exp` results, overflow to `±∞`, and underflow to `+0`. The Python
mirror is unchanged.

## What changed

- Scalar `exp_f32` and `ln_f32` try the f64 fast path first and fall
  back to the DD kernel. Batch C buffers that call the scalar
  functions inherit the same path.
- FMA tiers use `mul_add` in the Horner loop; other tiers use
  separate multiply and add. Both routes share one conservative
  bound, and both fall back to the same DD oracle.
- `bem exhaustive --compare-legacy` compares production output with
  `exp_f32_legacy` / `ln_f32_legacy` on every sampled pattern,
  including NaN payloads, signed zeros, and subnormals, and reports
  the fast-path fallback rate.
- `bem exhaustive --fn ln` is accepted.
- `bem-bench` reports scalar and batch `exp_f32` / `ln_f32` against
  the legacy kernels, plus the f32 fallback rate.

## What did not change

- Output bits. Golden vectors, the differential suite, chained-drift
  hashes, and the fingerprint SHA-256 above match v0.10.0.
- Existing public names and C ABI signatures.
- The Python mirror (`reference.py` operation order is untouched).
- DD arithmetic sequences in `dd.rs`.
- Scalar and batch f64 quick paths from v0.9.0 and v0.10.0.

## Measured throughput

`bem-bench` ns/op on the development VM (4096-element arrays, median
of 21 samples, default runtime dispatch):

| Kernel | Legacy DD (ns/op) | Fast path (ns/op) | Speedup |
|---|---:|---:|---:|
| `exp_f32` scalar | 52.9 | 47.1 | 1.12× |
| `exp_f32` batch | 52.9 | 47.1 | 1.12× |
| `ln_f32` scalar | 113.4 | 54.2 | 2.09× |
| `ln_f32` batch | 113.5 | 54.3 | 2.09× |

On the same bench domain the measured f32 fallback rate was 0 / 8192
for both `exp_f32` and `ln_f32`.

## Exhaustive certification

`bem exhaustive --compare-legacy --threads 4` on this VM, all
`2^32` binary32 patterns:

```
exp_f32 compare-legacy patterns=4294967296 stride=1 threads=4 elapsed=61.57s throughput=69.76 Mpatterns/s differing=0
  fast-path fallback=801 / 4278190080 rate=0.000000
ln_f32 compare-legacy patterns=4294967296 stride=1 threads=4 elapsed=85.95s throughput=49.97 Mpatterns/s differing=0
  fast-path fallback=785 / 2139095038 rate=0.000000
```
