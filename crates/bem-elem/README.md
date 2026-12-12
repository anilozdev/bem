# bem-elem

Self-contained correctly-rounded elementary functions (`exp`, `exp2`,
`expm1`, `ln`, `log2`, `log1p`, `sin`, `cos`, `tanh`, `erf`, `pow`,
`sqrt`), scalar activations (`sigmoid`, `log_sigmoid`, `softplus`,
`silu`, `gelu` — exact `erf` form), and slice `logsumexp` / `softmax`
/ `log_softmax` for `f32`/`f64`. Evaluated in double-double arithmetic
with runtime-computed constants and no host `libm`. The slice sum uses
the 64-leaf reduction tree; activation thresholds are fixed constants.

Part of [BitExact-Math](../../README.md): see the workspace README for
the full design, verification status, and benchmarks.
