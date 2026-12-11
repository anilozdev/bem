## Summary

<!-- What does this PR change, and why? -->

## Checklist

- [ ] `cargo fmt --all -- --check` passes
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes
- [ ] `cargo test --workspace` (and `--release`) passes
- [ ] Differential suites pass with **0 ULP** deviation
      (`run_differential.py`, `chained_drift.py`)
- [ ] Fingerprint is unchanged, **or** output bits changed intentionally
      and the new fingerprint SHA is recorded in `CHANGELOG.md` with a
      justification (and golden vectors + Lorenz constants updated)
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] Any `dd.rs` / `reduce.rs` change is mirrored in
      `python/bem_py/reference.py` in this same PR

## Output-bit impact

<!--
Does this change alter any produced bit pattern? If NO, say so.
If YES, this is a breaking change to the core contract: explain the
justification, the oracle used to validate it, and list every recorded
artifact updated (golden vectors, Lorenz constants, fingerprint SHA).
-->

## Notes

<!-- Anything reviewers should know: trade-offs, follow-ups, etc. -->
