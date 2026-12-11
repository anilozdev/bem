---
name: Bug report
about: Report a defect, including any deviation from the 0 ULP determinism contract
title: "[bug] "
labels: bug
assignees: ''
---

## Summary

A clear and concise description of the bug.

## Reproduction

Steps or a minimal code sample that triggers the problem. For a
bit-exactness report, include the exact inputs and the `to_bits()`
values you observed versus expected.

```text
# command / code and output here
```

## Expected behavior

What you expected to happen.

## Environment

- BEM version (crate / `bitexact-math` wheel):
- Language and binding (Rust / Python / C / C++):
- OS and architecture (e.g. Linux x86_64, macOS aarch64, Windows x86_64):
- Rust toolchain / Python version:
- `RUSTFLAGS` (e.g. `-C target-cpu=native`), if any:

## Additional context

Anything else that helps — fingerprint manifest diffs, golden-vector
mismatches, differential-suite output, etc.
