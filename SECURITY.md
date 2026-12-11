# Security Policy

## Supported versions

BitExact-Math is pre-1.0. Security fixes are provided for the latest
`0.1.x` release only. Please upgrade to the most recent release before
reporting an issue.

| Version | Supported          |
|---------|--------------------|
| 0.1.x (latest) | :white_check_mark: |
| older   | :x:                |

## Reporting a vulnerability

**Please do not report security vulnerabilities through public GitHub
issues, pull requests, or discussions.**

Instead, report them privately through GitHub Security Advisories:

1. Go to the repository's **Security** tab.
2. Click **Report a vulnerability** (this opens a private advisory via
   [GitHub Security Advisories](https://github.com/anilozdev/bem/security/advisories/new)).
3. Provide a clear description, the affected version(s), reproduction
   steps, and the impact you have observed.

You will receive a response acknowledging the report. We will work with
you to understand and resolve the issue, and will coordinate disclosure
once a fix is available.

## Scope

Because BEM's core promise is bit-exact, deterministic output, reports
that demonstrate a reproducible deviation from the documented
determinism contract (for example, differing `to_bits()` output across
supported platforms for the same input) are in scope alongside more
conventional memory-safety or supply-chain concerns.
