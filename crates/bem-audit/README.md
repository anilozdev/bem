# bem-audit

Static analyzer flagging non-deterministic floating-point patterns
(host `libm` calls, implicit FMA contraction, pairwise summation,
`softmax` / `log_softmax` / `logsumexp`, thread-count-dependent
reductions) in Python sources.

Part of [BitExact-Math](../../README.md): see the workspace README for
the full design and verification status.
