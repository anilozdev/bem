"""Build a platform wheel for `bem_py` bundling the compiled bem-ffi
shared library, using only the Python standard library.

Usage (from the repository root, after `cargo build --release -p bem-ffi`):

    python scripts/build_wheel.py [--plat-name TAG] [--lib PATH]
                                  [--out-dir dist] [--version X.Y.Z]

The library is copied into `bem_py/_libs/` inside the wheel (the
loader in `bem_py/__init__.py` checks that location first). The
wheel is a plain PEP 427 archive (METADATA/WHEEL/RECORD with
SHA-256 entries) with a deterministic zip timestamp.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import platform
import re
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
    text = (ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^\s*version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not m:
        raise SystemExit("could not determine version from python/pyproject.toml")
    return m.group(1)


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

    metadata = (
        "Metadata-Version: 2.1\n"
        f"Name: {PROJECT_NAME}\n"
        f"Version: {version}\n"
        "Summary: Python bridge for the BitExact-Math deterministic floating-point kernel\n"
        "License: MIT\n"
        "Requires-Python: >=3.9\n"
        "Provides-Extra: numpy\n"
        'Requires-Dist: numpy; extra == "numpy"\n'
        "Provides-Extra: torch\n"
        'Requires-Dist: torch; extra == "torch"\n'
        "Provides-Extra: test\n"
        'Requires-Dist: mpmath; extra == "test"\n'
        'Requires-Dist: numpy; extra == "test"\n'
    )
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
