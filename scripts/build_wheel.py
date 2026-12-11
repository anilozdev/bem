"""Build a platform wheel for `bem_py` bundling the compiled bem-ffi
shared library, using only the Python standard library.

Usage (from the repository root, after `cargo build --release -p bem-ffi`):

    python scripts/build_wheel.py [--plat-name TAG] [--lib PATH]
                                  [--out-dir dist] [--version X.Y.Z]

The library is copied into `bem_py/_libs/` inside the wheel (the
loader in `bem_py/__init__.py` checks that location first). The
wheel is a plain PEP 427 archive (METADATA/WHEEL/RECORD with
SHA-256 entries) with a deterministic zip timestamp.

METADATA is assembled from `python/pyproject.toml` (summary, license,
requires-python, keywords, classifiers, project URLs, and optional
extras) plus the repository README as the markdown long description.
setuptools cannot point `readme` at a file outside `python/`, so this
script is what puts the README on PyPI.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import platform
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST_NAME = "bitexact_math"
PROJECT_NAME = "BitExact-Math"


def lib_name() -> str:
    if sys.platform.startswith("win"):
        return "bem.dll"
    if sys.platform == "darwin":
        return "libbem.dylib"
    return "libbem.so"


def default_plat_tag() -> str:
    machine = platform.machine().lower()
    if sys.platform.startswith("win"):
        return "win_amd64"
    if sys.platform == "darwin":
        if machine in ("arm64", "aarch64"):
            return "macosx_11_0_arm64"
        return "macosx_10_9_x86_64"
    # Linux: manylinux tag (glibc floor stated by the release workflow).
    if machine in ("x86_64", "amd64"):
        return "manylinux_2_17_x86_64"
    if machine in ("aarch64", "arm64"):
        return "manylinux_2_17_aarch64"
    return f"linux_{machine}"


def read_version(explicit: str | None) -> str:
    if explicit:
        return explicit
    project = load_pyproject()["project"]
    version = project.get("version")
    if not isinstance(version, str) or not version:
        raise SystemExit("could not determine version from python/pyproject.toml")
    return version


def _strip_comment(line: str) -> str:
    """Drop a `#` comment that is not inside a double-quoted string."""
    out: list[str] = []
    in_str = False
    esc = False
    for ch in line:
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == "#":
            break
        if ch == '"':
            in_str = True
        out.append(ch)
    return "".join(out).strip()


def _balanced(text: str) -> bool:
    """True when [], {}, and quotes are balanced (good enough for our toml)."""
    square = curly = 0
    in_str = False
    esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[":
            square += 1
        elif ch == "]":
            square -= 1
        elif ch == "{":
            curly += 1
        elif ch == "}":
            curly -= 1
    return square == 0 and curly == 0 and not in_str


def _parse_string(text: str) -> str:
    text = text.strip()
    if len(text) < 2 or text[0] != '"' or text[-1] != '"':
        raise SystemExit(f"expected a quoted string, got: {text!r}")
    return bytes(text[1:-1], "utf-8").decode("unicode_escape")


def _split_toplevel(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    in_str = False
    esc = False
    depth = 0
    for ch in text:
        if in_str:
            buf.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
        elif ch in "[{":
            depth += 1
            buf.append(ch)
        elif ch in "]}":
            depth -= 1
            buf.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_value(text: str):
    text = text.strip()
    if text.startswith('"'):
        return _parse_string(text)
    if text.startswith("["):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_value(part) for part in _split_toplevel(inner, ",")]
    if text.startswith("{"):
        inner = text[1:-1].strip()
        table: dict[str, object] = {}
        if not inner:
            return table
        for part in _split_toplevel(inner, ","):
            key, val = part.split("=", 1)
            table[key.strip()] = _parse_value(val)
        return table
    return text


def load_pyproject() -> dict[str, dict]:
    """Read the `[project]` tables from python/pyproject.toml.

    Stdlib-only (no tomllib) so the release wheel build stays on the
    same interpreter floor as the rest of this script.
    """
    text = (ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8")
    tables: dict[str, dict] = {"": {}}
    current = ""
    pending_key: str | None = None
    buf = ""
    for raw in text.splitlines():
        line = _strip_comment(raw)
        if pending_key is not None:
            buf += " " + line
            if _balanced(buf):
                tables[current][pending_key] = _parse_value(buf)
                pending_key = None
                buf = ""
            continue
        if not line:
            continue
        if line.startswith("[") and line.endswith("]") and "=" not in line:
            current = line[1:-1].strip()
            tables.setdefault(current, {})
            continue
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if (val.startswith("[") or val.startswith("{")) and not _balanced(val):
            pending_key = key
            buf = val
            continue
        tables[current][key] = _parse_value(val)
    if pending_key is not None:
        raise SystemExit(f"unclosed value for {pending_key!r} in pyproject.toml")
    return tables


def render_metadata(version: str) -> str:
    """Core metadata + README long description for the wheel METADATA file."""
    tables = load_pyproject()
    project = tables.get("project")
    if not project:
        raise SystemExit("python/pyproject.toml has no [project] table")
    urls = tables.get("project.urls") or {}
    extras = tables.get("project.optional-dependencies") or {}

    summary = project.get("description")
    if not isinstance(summary, str) or not summary:
        raise SystemExit("[project].description is missing")
    license_field = project.get("license")
    if isinstance(license_field, dict):
        license_text = str(license_field.get("text") or "")
    else:
        license_text = str(license_field or "")
    if not license_text:
        raise SystemExit("[project].license is missing")
    requires = project.get("requires-python")
    if not isinstance(requires, str):
        raise SystemExit("[project].requires-python is missing")
    keywords = project.get("keywords") or []
    classifiers = project.get("classifiers") or []
    if not isinstance(keywords, list) or not keywords:
        raise SystemExit("[project].keywords is missing")
    if not isinstance(classifiers, list) or not classifiers:
        raise SystemExit("[project].classifiers is missing")

    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    if not readme.endswith("\n"):
        readme += "\n"

    lines = [
        "Metadata-Version: 2.1",
        f"Name: {PROJECT_NAME}",
        f"Version: {version}",
        f"Summary: {summary}",
        f"License: {license_text}",
    ]
    for label, url in urls.items():
        lines.append(f"Project-URL: {label}, {url}")
    lines.append("Keywords: " + ",".join(str(k) for k in keywords))
    for classifier in classifiers:
        lines.append(f"Classifier: {classifier}")
    lines.append(f"Requires-Python: {requires}")
    lines.append("Description-Content-Type: text/markdown")
    # Stable extra order matches the historical hand-written METADATA.
    for extra in ("numpy", "torch", "test"):
        deps = extras.get(extra)
        if not isinstance(deps, list):
            raise SystemExit(f"missing [project.optional-dependencies].{extra}")
        lines.append(f"Provides-Extra: {extra}")
        for dep in deps:
            lines.append(f'Requires-Dist: {dep}; extra == "{extra}"')

    metadata = "\n".join(lines) + "\n\n" + readme
    _require_metadata(metadata)
    return metadata


def _require_metadata(metadata: str) -> None:
    header, sep, body = metadata.partition("\n\n")
    required = [
        "Project-URL: Homepage, https://github.com/anilozdev/bem",
        "Project-URL: Changelog, https://github.com/anilozdev/bem/blob/main/CHANGELOG.md",
        "Project-URL: Issues, https://github.com/anilozdev/bem/issues",
        "Project-URL: Source, https://github.com/anilozdev/bem",
        "Keywords: ",
        "Classifier: Development Status :: 4 - Beta",
        "Classifier: License :: OSI Approved :: MIT License",
        "Description-Content-Type: text/markdown",
    ]
    missing = [item for item in required if item not in header]
    if not sep or not body.startswith("# BitExact-Math"):
        missing.append("README long description")
    if missing:
        raise SystemExit("wheel METADATA missing: " + "; ".join(missing))


def sha256_record(data: bytes) -> tuple[str, int]:
    digest = hashlib.sha256(data).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii"), len(data)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plat-name", default=None, help="wheel platform tag")
    ap.add_argument("--lib", default=None, help="path to the bem shared library")
    ap.add_argument("--out-dir", default="dist", help="output directory")
    ap.add_argument("--version", default=None, help="version (default: from pyproject.toml)")
    args = ap.parse_args()

    version = read_version(args.version)
    plat = args.plat_name or default_plat_tag()
    name = lib_name()
    lib_path = Path(args.lib) if args.lib else ROOT / "target" / "release" / name
    if not lib_path.exists():
        raise SystemExit(
            f"shared library not found: {lib_path}\n"
            "build it first: cargo build --release -p bem-ffi"
        )
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = render_metadata(version)
    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: bem scripts/build_wheel.py\n"
        "Root-Is-Purelib: false\n"
        f"Tag: py3-none-{plat}\n"
    )

    # Stage package files + bundled library.
    files: dict[str, bytes] = {}
    pkg_src = ROOT / "python" / "bem_py"
    for py in sorted(pkg_src.glob("*.py")):
        files[f"bem_py/{py.name}"] = py.read_bytes()
    files[f"bem_py/_libs/{name}"] = lib_path.read_bytes()
    dist_info = f"{DIST_NAME}-{version}.dist-info"
    files[f"{dist_info}/METADATA"] = metadata.encode("utf-8")
    files[f"{dist_info}/WHEEL"] = wheel_meta.encode("utf-8")

    record_lines = []
    for arcname in sorted(files):
        digest, size = sha256_record(files[arcname])
        record_lines.append(f"{arcname},sha256={digest},{size}")
    record_lines.append(f"{dist_info}/RECORD,,")
    files[f"{dist_info}/RECORD"] = ("\n".join(record_lines) + "\n").encode("utf-8")

    wheel_name = f"{DIST_NAME}-{version}-py3-none-{plat}.whl"
    wheel_path = out_dir / wheel_name
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname in sorted(files):
            info = zipfile.ZipInfo(arcname, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            if arcname.endswith((".so", ".dylib", ".dll")):
                info.external_attr = 0o755 << 16
            zf.writestr(info, files[arcname])
    print(f"built {wheel_path} ({len(files)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
