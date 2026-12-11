"""Verify a built bem_py wheel in an isolated venv.

Usage (from the repository root):

    python scripts/verify_wheel.py dist/bitexact_math-0.2.0-py3-none-win_amd64.whl [--keep]

Creates a temporary venv, installs the wheel with no dependencies
(the wheel bundles the shared library; NumPy/PyTorch are optional
extras exercised only by the examples), then runs a smoke script
from a temporary directory outside the repository so the local
source tree cannot shadow the installed package. The smoke script
asserts exact bit-identical outputs for dot, GEMM, sin, exp, and
tanh against the pure-Python reference oracle shipped in the wheel.
Exits non-zero on any failure. Temporary directories are removed
unless `--keep` is given.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SMOKE = r'''
import ctypes
import sys
from pathlib import Path

import bem_py
import bem_py.reference as ref

name = {"win32": "bem.dll", "darwin": "libbem.dylib"}.get(sys.platform, "libbem.so")
bundled = Path(bem_py.__file__).resolve().parent / "_libs" / name
assert bundled.exists(), f"bundled library missing: {bundled}"
lib = bem_py.load_library()
assert lib.bem_abi_version() >= 1, "unexpected ABI version"

w = [1.0, 2.0, 3.0]
x = [4.0, 5.0, 6.0]
assert bem_py.dot_f32(w, x, "sep") == 32.0

# GEMM via the raw C ABI on the loaded library handle.
lib.bem_gemm_f32.restype = ctypes.c_int32
lib.bem_gemm_f32.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
]
a = (ctypes.c_float * 4)(1.0, 2.0, 3.0, 4.0)
b = (ctypes.c_float * 4)(5.0, 6.0, 7.0, 8.0)
out = (ctypes.c_float * 4)()
rc = lib.bem_gemm_f32(a, b, 2, 2, 2, 0, out)
assert rc == 0, f"bem_gemm_f32 rc={rc}"
assert list(out) == [19.0, 22.0, 43.0, 50.0], list(out)

for v in [0.0, 0.5, 1.0, -2.25, 100.0]:
    assert bem_py.to_bits_f64(bem_py.sin_f64(v)) == bem_py.to_bits_f64(ref.sin_f64(v)), v
for v in [0.5, 1.0, -1.0, 10.0]:
    assert bem_py.to_bits_f64(bem_py.exp_f64(v)) == bem_py.to_bits_f64(ref.exp_f64(v)), v
for v in [0.25, -0.5, 2.0, 10.0]:
    assert bem_py.to_bits_f64(bem_py.tanh_f64(v)) == bem_py.to_bits_f64(ref.tanh_f64(v)), v
print("SMOKE OK")
'''


def run(cmd: list[str], **kw) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, **kw)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wheel", help="path to the wheel file to verify")
    ap.add_argument("--keep", action="store_true", help="keep the temporary venv")
    args = ap.parse_args()

    wheel = Path(args.wheel).resolve()
    if not wheel.exists():
        raise SystemExit(f"wheel not found: {wheel}")

    activate_note = "Scripts\\activate.bat" if sys.platform == "win32" else "bin/activate"
    tmp = Path(tempfile.mkdtemp(prefix="bem-wheel-verify-"))
    try:
        venv = tmp / "venv"
        run([sys.executable, "-m", "venv", str(venv)])
        if sys.platform == "win32":
            venv_py = venv / "Scripts" / "python.exe"
        else:
            venv_py = venv / "bin" / "python"
        run(
            [
                str(venv_py), "-m", "pip", "install",
                "--no-deps", "--no-index", "--disable-pip-version-check",
                str(wheel),
            ]
        )
        smoke = tmp / "smoke.py"
        smoke.write_text(SMOKE, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "BEM_LIB")}
        # cwd is the isolated temp dir: the repo's python/ tree is not
        # importable from here, so bem_py must come from the wheel.
        run([str(venv_py), str(smoke)], cwd=str(tmp), env=env)
        print(f"verify_wheel: OK ({wheel.name})")
        return 0
    finally:
        if args.keep:
            print(f"kept temporary directory: {tmp} (activate with {activate_note})")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
