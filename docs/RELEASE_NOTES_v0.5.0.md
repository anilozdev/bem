# BitExact-Math v0.5.0 — Release Notes

**Release date:** 2026-12-19 · **Workspace version:** `0.5.0`
(`Cargo.toml` and `python/pyproject.toml`) · **Fingerprint SHA-256:**
`0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`
(unchanged from v0.4.0)

## Overview

v0.5.0 speeds up slice `logsumexp`, `softmax`, and `log_softmax`
without changing output bits. Shifted double-double exponentials run
four lanes at a time with the same `exp_dd` sequence as the scalar
kernel. Per-call copies (`x.to_vec()`, f32 `promoted` / `tmp`) are
gone: aliasing is handled by finishing every read of `x` before the
first store, and scratch buffers are reused.

The AVX-512 `exp8_dd512` core was measured against scalar `exp_dd` on
the DD pair softmax keeps. `hi` can match while `lo` differs, so that
packed kernel is not used here. Every tier, including AVX-512, uses
the bit-identical four-wide batch (FMA products when the runtime tier
selects them).

No tag is cut and nothing is published by the commit that adds these
notes. Publishing stays on the tag-triggered workflow in
[`RELEASING.md`](RELEASING.md).

## What changed

- Four-wide `exp_dd` for shifted exponentials. Special lanes
  (`v == m` → `(1, 0)`, non-finite → `(0, 0)`) keep the scalar exits.
- The 64-element leaf, four lanes `(l0 + l1) + (l2 + l3)`, and the
  adjacent-pair tree are unchanged. Leaf partials reuse a
  thread-local buffer.
- Softmax still divides with scalar `DD::div` and one `to_f64`, so
  the compile-time product inside `div` is the same as v0.4.0.
- f32 entry points promote in 64-element stack tiles. An f32 NaN
  payload is still preserved.
- The original scalar `prepare` remains as a `#[cfg(test)]` oracle.
  New tests compare bits for `n = 0..300`, signed zeros, NaN
  payloads, `±∞`, and spreads that drive shifted exponentials into
  the subnormal / underflow range. Dispatch tier-parity tests cover
  the three slice functions.

## What did not change

- Output bits. Golden vectors, the differential suite (4,918 checks,
  max ULP 0), and the fingerprint SHA-256 above are the v0.4.0
  results.
- Public names and C ABI signatures.
- The Python mirror. `reference.py` still evaluates the same scalar
  sequence; bits match, so it was not edited.

## Measurements

`cargo run --release -p bem-bench -- --filter elem_logsumexp|elem_softmax|elem_log_softmax`
with no `RUSTFLAGS`, rustc 1.100.1, on an Intel Xeon (family 6,
model 207, stepping 2) with FMA, AVX2, AVX-512F, and AVX-512DQ.
BEM column is median nanoseconds for one whole slice call. Lower is
faster. The std baseline is host `exp` / `ln` and is not bit-exact.

| Benchmark | n | Before | After |
|---|---:|---:|---:|
| logsumexp f64 | 64 | 3075.5 | 2819.7 |
| logsumexp f32 | 64 | 3117.3 | 2875.5 |
| logsumexp f64 | 1024 | 48889.6 | 43764.6 |
| logsumexp f32 | 1024 | 49607.4 | 44130.0 |
| logsumexp f64 | 4096 | 197607.2 | 177876.1 |
| logsumexp f32 | 4096 | 200239.6 | 180419.7 |
| logsumexp f64 | 65536 | 3147198.0 | 2884240.0 |
| logsumexp f32 | 65536 | 3195516.0 | 2921825.0 |
| softmax f64 | 64 | 4601.5 | 4221.3 |
| softmax f32 | 64 | 4714.1 | 4816.2 |
| softmax f64 | 1024 | 73246.6 | 67618.3 |
| softmax f32 | 1024 | 74447.7 | 69205.1 |
| softmax f64 | 4096 | 295414.1 | 274601.2 |
| softmax f32 | 4096 | 300652.3 | 280280.1 |
| softmax f64 | 65536 | 4736242.0 | 4442075.0 |
| softmax f32 | 65536 | 4818588.0 | 4545454.0 |
| log_softmax f64 | 64 | 3280.6 | 3038.2 |
| log_softmax f32 | 64 | 3407.4 | 3120.1 |
| log_softmax f64 | 1024 | 52210.7 | 47243.1 |
| log_softmax f32 | 1024 | 53381.9 | 48138.7 |
| log_softmax f64 | 4096 | 211278.2 | 192240.0 |
| log_softmax f32 | 4096 | 216657.8 | 196099.0 |
| log_softmax f64 | 65536 | 3379503.0 | 3127400.0 |
| log_softmax f32 | 65536 | 3473150.0 | 3190132.0 |

Most rows are faster. `softmax_f32` at `n = 64` measured 4816.2 ns
after the change versus 4714.1 ns before; that single small-n f32
row did not improve on this run.
