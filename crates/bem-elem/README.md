# bem-elem

Self-contained correctly-rounded elementary functions (`exp`, `exp2`,
`expm1`, `ln`, `log2`, `log1p`, `sin`, `cos`, `tanh`, `erf`, `pow`,
`sqrt`) and scalar activations (`sigmoid`, `log_sigmoid`, `softplus`,
`silu`, `gelu` — exact `erf` form) for `f32`/`f64`, evaluated in
double-double arithmetic with runtime-computed constants and no host
`libm`. Activation thresholds are fixed constants.

Part of [BitExact-Math](../../README.md): see the workspace README for
the full design, verification status, and benchmarks.
