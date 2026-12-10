# bem-core

Bit-exact deterministic core arithmetic: explicit `StrictSep`/`StrictFma`
FMA contracts and fixed-topology reductions (64-element leaves, 4 lanes,
adjacent-pair binary tree) plus deterministic GEMV/GEMM — output bits are
invariant to SIMD width, thread count, and alignment.

Part of [BitExact-Math](../../README.md): see the workspace README for
the full design, verification status, and benchmarks.
