# BitExact-Math v0.9.0 — Release Notes

**Release date:** 2026-12-29 · **Workspace version:** `0.9.0`
(`Cargo.toml` and `python/pyproject.toml`) · **Fingerprint SHA-256:**
`0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`
(unchanged from v0.8.0)

## Overview

v0.9.0 adds Ziv-style quick paths for scalar `exp_f64` and `ln_f64`.
Each call first evaluates a short table-plus-polynomial approximation
and accepts the rounded `f64` only when a slack-aware test proves
that the existing double-double kernel would round to the same bits.
On rejection the caller runs the unchanged DD kernel, so every output
stays bit-identical to v0.8.0, including any rare input where the
current DD path is not correctly rounded.

The quick-path error bounds are composed from the proven lemmas in
`crates/bem-elem/src/bounds.rs` (v0.8.0). The rounding slack is
`ε_quick + ε_DD`, with `ε_DD` the documented error of the current
kernel. The Python mirror is unchanged.

## What changed

- `exp_f64`: 512-entry DD table (8 KiB) built from `exp_dd`,
  reduction modulo `ln2/512`, mixed-precision polynomial with the
  leading `1+r` kept in double-word arithmetic. The quick path
  runs only for `-630 < x < 709`, where both the quick and DD
  double-word results stay normal. Other finite inputs use the
  unchanged DD kernel.
- `ln_f64`: 256-entry mid-bucket table on `[1, 2)`, mixed-precision
  `ln(1+z)` series, absolute slack `2^{-64}` plus the DD enclosure
  scaled by `|y|`.
- Cheaper ulp Ziv tests in `bounds.rs` used by the quick paths.
- Old-vs-new differential tests (CI count and an ignored long test)
  over all binades, subnormals, specials, and hard cases.
- Fallback-rate counters for tests and `bem-bench` (`quick_stats`);
  `bem-bench` fails if the rate exceeds 5 % (`exp`) or 20 % (`ln`).
- `ARCHITECTURE.md` section **Scalar Ziv quick paths**, with the
  bound derivation.

## What did not change

- Output bits. Golden vectors, the differential suite, chained-drift
  hashes, and the fingerprint SHA-256 above match v0.8.0.
- Existing public names and C ABI signatures.
- The Python mirror (`reference.py` operation order is untouched).
- DD arithmetic sequences in `dd.rs`.
- Batch `exp` / `ln` kernels, except that scalar fallbacks inside
  those kernels inherit the same bit-identical `exp_f64` / `ln_f64`.

## Measured scalar throughput

`bem-bench` ns/elem on the development VM (generic / `target-cpu=native`):

| Function | v0.8.0 | v0.9.0 |
|---|---:|---:|
| `exp_f64` | 39.7 / 41.3 | 32.7 / 31.3 |
| `ln_f64` | 98.7 / 115.3 | 61.4 / 56.4 |

Fallback rates on the same bench domain: `exp` 0 / 8192, `ln`
9 / 8192 (about 0.11 %).
