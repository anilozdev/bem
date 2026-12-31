# Releasing BitExact-Math

How a release is cut, end to end. The automation lives in
`.github/workflows/release.yml`; this document is the manual checklist
it assumes.

## Versioning

- Single version source: `[workspace.package] version` in the root
  `Cargo.toml` (currently `0.10.0`). Every member crate inherits it.
- `python/pyproject.toml` (`project.version`) must match. The release
  workflow asserts `Cargo.toml` == `pyproject.toml` == tag (minus the
  leading `v`) on every run.
- Internal path dependencies between publishable crates must also
  carry `version = "0.10.0"` (`bem-elem`'s dependency on `bem-core`,
  plus `bem-ffi` / `bem-cli` / `bem-bench`). `bem-bench` is
  `publish = false` and is never published; its path dependencies
  carry the same version so Cargo's requirement matches the
  workspace packages.

## Pre-release checklist

1. Bump `version` in root `Cargo.toml` **and** `python/pyproject.toml`
   (keep them identical). Do not bump per-crate versions separately.
2. Update `CHANGELOG.md`: move entries from `[Unreleased]` into a new
   `[X.Y.Z] - YYYY-MM-DD` section (Keep a Changelog categories).
3. Write `docs/RELEASE_NOTES_<tag>.md` (e.g.
   `docs/RELEASE_NOTES_v0.2.0.md`) from the previous release's file;
   the `github-release` job uses it as the release body when present
   and falls back to generated notes otherwise.
4. Confirm package metadata is still wired for crates.io and PyPI
   (already set; do not drop it when bumping the version):
   - `[workspace.package]` has `repository` and `homepage`
     (`https://github.com/anilozdev/bem`). Each publishable crate
     (`bem-core`, `bem-elem`, `bem-ffi`, `bem-audit`, `bem-cli`)
     inherits `keywords` and `categories`, and sets `readme = "README.md"`
     plus `documentation = "https://docs.rs/<crate>"`.
   - `python/pyproject.toml` has `keywords`, `classifiers`, and
     `[project.urls]` (Homepage, Repository, Changelog, Issues, Source).
     `scripts/build_wheel.py` copies those fields into the wheel
     `METADATA`, with `Description-Content-Type: text/markdown` and the
     root `README.md` as the long description (setuptools rejects a
     `readme` path outside `python/`, so the wheel script is the source
     of the PyPI description).
   The git remote must exist for the tag/release jobs.
5. Local dry runs (never publish from a workstation):
   ```sh
   cargo test --workspace --release
   cargo publish --dry-run -p bem-core          # full verify (no deps)
   cargo publish --dry-run --no-verify -p bem-elem   # dependents: not on
   cargo publish --dry-run --no-verify -p bem-ffi    # crates.io yet on a
   cargo publish --dry-run --no-verify -p bem-audit  # first release
   cargo publish --dry-run --no-verify -p bem-cli
   cargo build --release -p bem-ffi
   python scripts/build_wheel.py
   python scripts/verify_wheel.py dist/<wheel>
   cargo run --release -p bem-cli -- fingerprint --out fp.txt
   ```
6. Configure secrets/integrations **once**:
   - GitHub repo secret `CARGO_REGISTRY_TOKEN` (crates.io API token
     with publish scope).
   - PyPI Trusted Publisher for project `bitexact-math`: owner/repo must
     match, workflow filename `release.yml`, environment `pypi`
     (the `publish-pypi` job already requests `id-token: write` and
     uses environment `pypi`; no PyPI token secret is stored).
7. Run the `release` workflow via **workflow_dispatch** with
   `dry_run = true` (the default) on the release commit. Confirm:
   `validate-release` (version match, fmt/clippy/release tests,
   package listings, publish dry-runs), `build-wheels` (all three
   platforms build + clean-venv verify), and that the two publish
   jobs are skipped.
8. Tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`.
   The tag push re-runs validation and wheels, then (in order)
   `publish-crates` (bem-core → bem-elem → bem-ffi → bem-audit →
   bem-cli, with 30 s index-propagation sleeps), `publish-pypi`
   (all wheel artifacts via OIDC), and `github-release` (wheels
   attached; body from `docs/RELEASE_NOTES_<tag>.md`).

## Notes

- Publishing order matters only for the first release (dependents
  resolve `bem-core`/`bem-elem` from the crates.io index). On later
  releases the dry-run validation still uses `--no-verify` for
  dependents so a same-version re-run behaves identically.
- `bem-bench` is intentionally unpublished (`publish = false`); the
  PyPI sdist is not produced — `bem_py` ships as binary wheels only,
  built by `scripts/build_wheel.py` (stdlib-only, no PEP 517 backend
  invocation). Installing from source still works via
  `pip install python/` for the pure-Python mirror, but the native
  library must then be provided via `BEM_LIB` or a local
  `cargo build -p bem-ffi`.
- Wheel platform tags: `manylinux_2_17_x86_64` (linux-x86_64),
  `macosx_11_0_arm64` (macos-14), `win_amd64` (windows-x86_64).
  `scripts/build_wheel.py --plat-name` overrides the detected tag.
- If a publish step fails mid-sequence (e.g. index lag), re-running
  the workflow is safe for not-yet-published crates; crates.io
  rejects exact re-publication of an existing version, so bump the
  version rather than retrying a partially-published release.
