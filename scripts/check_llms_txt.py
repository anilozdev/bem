#!/usr/bin/env python3
"""Check that llms.txt links into this repository point at real paths.

External documentation links (docs.rs, crates.io, PyPI, the llms.txt
proposal) are allowed and are not fetched. GitHub blob/tree URLs and
raw.githubusercontent.com URLs for anilozdev/bem must use the ``main``
branch and must name a file or directory in the checkout.

Run from anywhere:

    python3 scripts/check_llms_txt.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")

REPO_PREFIXES = (
    "https://github.com/anilozdev/bem/blob/main/",
    "https://github.com/anilozdev/bem/tree/main/",
    "https://raw.githubusercontent.com/anilozdev/bem/main/",
    "https://raw.githubusercontent.com/anilozdev/bem/refs/heads/main/",
)


def repo_path(url: str) -> Optional[str]:
    """Return a repo-relative path, or None if ``url`` is external.

    Raises ``ValueError`` when the URL points at this repository but
    is not a ``main`` content link the checker can resolve.
    """
    parts = urlsplit(url)
    bare = parts._replace(fragment="", query="").geturl()
    if bare.startswith("https://github.com/anilozdev/bem") or bare.startswith(
        "https://raw.githubusercontent.com/anilozdev/bem"
    ):
        for prefix in REPO_PREFIXES:
            if bare.startswith(prefix):
                return unquote(bare[len(prefix) :])
        raise ValueError(
            f"{url} is an anilozdev/bem URL but not a main blob, tree, or raw link"
        )
    if parts.scheme:
        return None
    return unquote(bare)


def check_file(path: Path, errors: list[str]) -> None:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("# "):
        errors.append(f"{path.name}: must start with an H1")
    saw_quote = False
    saw_h2 = False
    current_h2: str | None = None
    h2_links: dict[str, int] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.startswith("> ") and not saw_h2:
            saw_quote = True
        if line.startswith("## "):
            saw_h2 = True
            current_h2 = line[3:].strip()
            h2_links.setdefault(current_h2, 0)
        for match in LINK_RE.finditer(line):
            url = match.group(1)
            if current_h2 is not None and line.lstrip().startswith("- "):
                h2_links[current_h2] = h2_links.get(current_h2, 0) + 1
            try:
                rel = repo_path(url)
            except ValueError as exc:
                errors.append(f"{path.name}:{lineno}: {exc}")
                continue
            if rel is None:
                continue
            rel = rel.rstrip("/")
            if rel == "" or rel.startswith("/") or ".." in Path(rel).parts:
                errors.append(f"{path.name}:{lineno}: link escapes the repo: {url}")
                continue
            target = ROOT / rel
            if not target.exists():
                errors.append(f"{path.name}:{lineno}: missing path {rel} ({url})")
        if (
            path.name == "llms.txt"
            and current_h2 is not None
            and line.startswith("- ")
            and LINK_RE.search(line) is None
        ):
            errors.append(f"{path.name}:{lineno}: H2 list item has no markdown link")
    if path.name == "llms.txt":
        if not saw_quote:
            errors.append("llms.txt: missing blockquote summary before the first H2")
        if "Optional" not in h2_links:
            errors.append("llms.txt: missing '## Optional' section")
        for title, count in h2_links.items():
            if count < 1:
                errors.append(f"llms.txt: section {title!r} has no linked list items")
        if "llms-full.txt" not in text:
            errors.append("llms.txt: does not link to llms-full.txt")


def main() -> int:
    errors: list[str] = []
    llms = ROOT / "llms.txt"
    full = ROOT / "llms-full.txt"
    readme = ROOT / "README.md"
    for path in (llms, full, readme):
        if not path.is_file():
            errors.append(f"missing {path.relative_to(ROOT)}")
    if llms.is_file():
        check_file(llms, errors)
    if full.is_file():
        check_file(full, errors)
    if readme.is_file():
        readme_text = readme.read_text(encoding="utf-8")
        for name in ("llms.txt", "llms-full.txt"):
            if name not in readme_text:
                errors.append(f"README.md does not mention {name}")
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print("PASS: llms.txt links resolve inside the repository")
    return 0


if __name__ == "__main__":
    sys.exit(main())
