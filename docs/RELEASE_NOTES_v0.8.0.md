# BitExact-Math v0.8.0 — Release Notes

**Release date:** 2026-12-25 · **Workspace version:** `0.8.0`
(`Cargo.toml` and `python/pyproject.toml`) · **Fingerprint SHA-256:**
`0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498`
(unchanged from v0.7.0)

## Overview

v0.8.0 records rigorous double-word error bounds for the primitives
already used by the kernels, without changing a single DD operation
sequence. Each function in `crates/bem-elem/src/dd.rs` is matched to
the algorithm it actually runs. Where Joldes–Muller–Popescu (ACM TOMS
2017) analysed that exact sequence, the proven relative bound is
stated in units of `u = 2^{-53}`. Where the code runs a different
sequence — three-round division, compensated Horner, Newton square
root — the notes say so and give a conservative working bound instead
of copying a nearby theorem.

`crates/bem-elem/src/bounds.rs` holds the constants and the
slack-aware Ziv rounding tests that upcoming f32 kernels and f64
quick paths will call. The module is not on any existing evaluation
path.

No tag is cut and nothing is published by the commit that adds these
notes. Publishing stays on the tag-triggered workflow in
[`RELEASING.md`](RELEASING.md).

## What changed

- Doc comments on every audited `dd.rs` primitive: algorithm name,
  proven or working bound, domain preconditions, FMA versus Dekker.
- `ARCHITECTURE.md` section **Double-word error bounds**, with the
  mapping table and the composition recipe for a quick-path `ε`.
- `bounds.rs`: `U_F64`, primitive `EPS_*` constants, bound
  composition, and `ziv_round_f64` / `ziv_round_f32`.
- Unit tests that replay the JMP 2017 AccurateDWPlusDW and
  DWTimesDW1 examples, adversarial normalized inputs (cancellation,
  near-overlapping limbs, exponents near `2^{±900}`), and Ziv
  safe-to-round versus midpoint cases.
- `tests/differential/dd_error_bounds.py`: mpmath check of the same
  bounds on the Python Dekker mirror.

## What did not change

- Output bits. Golden vectors, the differential suite, chained-drift
  hashes, and the fingerprint SHA-256 above match v0.7.0.
- Existing public names and C ABI signatures.
- The Python mirror (`reference.py` operation order is untouched).
- DD arithmetic sequences in `dd.rs`.

## Bound summary

| Primitive | Sequence | Bound used |
|---|---|---|
| `add` / `sub` | JMP Alg. 6 AccurateDWPlusDW | `3 u² + 13 u³` |
| `add_f64` / `sub_f64` | JMP Alg. 4 DWPlusFP | `2 u²` |
| `mul` | JMP Alg. 10 DWTimesDW1 (FMA and Dekker) | `7 u²` |
| `mul_f64` | JMP Alg. 8 DWTimesFP2 | `3 u²` |
| `div` | three-round QD `accurate_div` | working `8 u²` |
| `div_f64` | three-round DW÷FP | working `4 u²` |
| `div_compensated` | two-round residual | working `16 u²` |

Saturation, subnormals, overflow, and underflow stay outside the
claimed domain. A Ziv test that used a bound smaller than the true
error would silently misround; the working bounds are therefore
larger than the errors measured against mpmath.
