# Contributing to BitExact-Math (BEM)

Thanks for your interest in contributing. BEM exists to guarantee
**0 ULP** deviation at the `to_bits()` level across languages (Rust ↔
Python/NumPy/PyTorch), compilers, optimisation levels, and CPU
architectures. The single most important rule follows from that goal:

> **Output bits must never change without an explicit, documented
> justification.** A change that alters any produced bit pattern is a
> breaking change to the project's core contract, even if the new value
> is "more accurate". Treat it as such.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the as-built design and
[`AGENTS.md`](AGENTS.md) for the detailed invariants this project exists
to protect.

## Development setup

- **Rust**: a recent stable toolchain (see `rust-version` in
  `Cargo.toml`) with `rustfmt` and `clippy`. The Rust workspace has
  **zero third-party dependencies** (`std`-only) — do not add crates.
- **Python** (test/dev only): Python 3.9+ with `numpy` and `mpmath`
  (`pip install numpy mpmath`). `torch` is optional. The Python mirror
  and test suites may use these; the Rust binaries use none of them.

## Commands

Run the full local suite before opening a pull request:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace                     # unit + golden-vector + lorenz
cargo test --workspace --release           # opt-level 3

# Build the shared library, then run the cross-language suites.
cargo build --release -p bem-ffi -p bem-cli
PYTHONPATH=python python tests/differential/run_differential.py   # ~1.9k checks, max ULP = 0
PYTHONPATH=python python tests/differential/chained_drift.py      # Lorenz + STFT-chain SHA-256
```

On Windows PowerShell, set `$env:PYTHONPATH="python"` instead of the
inline `PYTHONPATH=...` prefix.

Useful extras:

```sh
cargo run --release -p bem-cli -- eval tanh_f32 0.5 -1.25   # inspect bit patterns
cargo run --release -p bem-cli -- audit some_file.py        # scan Python for non-determinism
cargo run --release -p bem-cli -- fingerprint --out fp.txt  # canonical SHA-256 manifest
cargo run --release -p bem-cli -- exhaustive --fn exp --threads 32
```

## The bit-exactness contract

- Any change to the double-double series/operation order in
  `crates/bem-elem/src/dd.rs` **must** be mirrored in
  `python/bem_py/reference.py` in the **same commit**, or the
  differential tests will (correctly) fail. The same applies to the
  reduction topology in `crates/bem-core/src/reduce.rs`.
- Golden vectors (`tests/vectors/`) are generated from an independent
  mpmath oracle. Never hand-edit expected bits to make a test pass;
  regenerate with `python tests/differential/generate_vectors.py` only
  after an intentional, justified algorithm change.
- Approximate-equality assertions (epsilons, `assert_almost_equal`) do
  **not** satisfy the differential/golden protocol — comparisons are on
  bit patterns, and acceptance is `max ΔULP = 0`.
- If a change legitimately alters output bits, update every recorded
  artifact in the same PR: golden vectors, the Lorenz constants in
  **both** `crates/bem-core/tests/lorenz.rs` and
  `tests/differential/chained_drift.py`, and the fingerprint SHA
  recorded in the CHANGELOG. Explain the justification in the PR body.

## Pull request flow

1. Fork and/or create a topic branch; do not push to `main` directly.
2. Make your change, keeping the bit-exactness contract above intact.
3. Run the full command list and confirm everything is green locally.
4. Add a `CHANGELOG.md` entry under `[Unreleased]` using the
   [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) categories.
   **A changelog entry is required** for every user-visible change.
5. Open a pull request against `main` and fill in the pull request
   template. CI (fmt, clippy `-D warnings`, tests on three OSes, the
   Python differential suites, and the cross-platform fingerprint
   parity job) must be green before merge.

## Reporting bugs and requesting features

Use the issue templates under
[`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE). For security
reports, follow [`SECURITY.md`](SECURITY.md) — do **not** open a public
issue for a vulnerability.
