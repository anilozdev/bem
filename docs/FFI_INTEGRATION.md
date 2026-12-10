# FFI integration guide (`bem-ffi`)

`bem-ffi` exposes the BitExact-Math deterministic kernel as a C ABI
shared library with a hand-authored header at
[`crates/bem-ffi/include/bem.h`](../crates/bem-ffi/include/bem.h)
(a Rust test asserts every exported symbol is declared there).
Results are bit-identical on every OS, CPU, thread count, and
optimisation profile; mode ids matter:

| Mode id | Constant | Semantics |
|---:|---|---|
| `0` | `BEM_MODE_STRICT_SEP` | `round(a*b)` then `+ c` (separate rounding, no FMA contraction) |
| `1` | `BEM_MODE_STRICT_FMA` | single-rounding fused multiply-add |

## Build

```sh
cargo build --release -p bem-ffi
```

| OS | Shared library | Import library (link) |
|---|---|---|
| Linux | `target/release/libbem.so` | `-lbem` (link against `libbem.so`) |
| macOS | `target/release/libbem.dylib` | `-lbem` |
| Windows | `target/release/bem.dll` | `target/release/bem.dll.lib` |

## C (C99) — compile & run

```sh
# Linux
gcc -std=c99 -Wall -Wextra -Werror -Icrates/bem-ffi/include \
    examples/c/basic_bem.c -Ltarget/release -lbem \
    -Wl,-rpath,$PWD/target/release -o /tmp/basic_bem && /tmp/basic_bem

# macOS (same, with clang)
clang -std=c99 -Wall -Wextra -Werror -Icrates/bem-ffi/include \
    examples/c/basic_bem.c -Ltarget/release -lbem \
    -Wl,-rpath,$PWD/target/release -o /tmp/basic_bem && /tmp/basic_bem
```

Windows (MSVC, from a Developer Command Prompt):

```bat
cl /std:c11 /W4 /EHsc /Icrates\bem-ffi\include examples\c\basic_bem.c ^
   target\release\bem.dll.lib /Fe:basic_bem.exe
set PATH=%CD%\target\release;%PATH%
basic_bem.exe
```

With clang on Windows, link the import library directly:
`clang -Icrates/bem-ffi/include examples/c/basic_bem.c target/release/bem.dll.lib -o basic_bem.exe`
and put `target/release` on `PATH` so `bem.dll` is found at runtime.

## C++ (C++17)

```sh
g++ -std=c++17 -Wall -Wextra -Werror -Icrates/bem-ffi/include \
    examples/cpp/bem_raii_demo.cpp -Ltarget/release -lbem \
    -Wl,-rpath,$PWD/target/release -o /tmp/bem_raii_demo && /tmp/bem_raii_demo
```

(MSVC: `cl /std:c++17 /W4 /EHsc /Icrates\bem-ffi\include examples\cpp\bem_raii_demo.cpp target\release\bem.dll.lib`.)
`examples/cpp/bem_raii.hpp` is a minimal header-only span/RAII
wrapper (`FloatVector::gemv/gemm/dot`) you can copy into your project.

## Python (NumPy / PyTorch)

```sh
PYTHONPATH=python python examples/python/numpy_zero_copy.py
PYTHONPATH=python python examples/python/pytorch_shadow_verify.py
```

Library lookup order in `bem_py`: `$BEM_LIB`, then
`<repo>/target/release/`, then `<repo>/target/debug/`, then the
package directory. Set `BEM_LIB=/path/to/libbem.so` (or `.dylib` /
`bem.dll`) to override.

Memory-layout rules:

- Buffers must be **C-contiguous** with dtype `float32`/`float64`.
  `bem_py` passes contiguous NumPy arrays and CPU tensors by pointer
  (zero-copy); non-contiguous slices are first made contiguous with
  `np.ascontiguousarray` (a copy) — check `arr.flags['C_CONTIGUOUS']`
  if zero-copy matters to you.
- PyTorch tensors must be on CPU, contiguous, `torch.float32`/`torch.float64`.
- In-place `*_buf` functions modify the caller's buffer in place
  (same address before/after).

## Error handling

- Float-returning functions (`bem_dot_*`, scalars, buffers): invalid
  arguments (NULL buffer with non-zero length, unknown mode) yield
  NaN. A NULL pointer with zero extent is accepted and never
  dereferenced.
- `bem_gemm_*` / `bem_gemv_*` return `BEM_OK` (0) or
  `BEM_ERR_INVALID` (1) — also for dimension overflow — and leave
  `out` untouched on failure. Zero output elements succeed without
  accessing the inputs.
- All functions are pure and thread-safe given disjoint buffers;
  results do not depend on thread count, SIMD width, or OS.

## Scalar activations

`log1p` and the ML activations are scalar-only (no `*_buf` variants).
f32 is one round-to-nearest cast of the f64 result. Thresholds are
fixed: sigmoid saturates at `+40` / `-750`, softplus is linear for
`x ≥ 40`, gelu is `0.5*x*(1+erf(x/sqrt(2)))` and is linear for
`x ≥ 10`.

| Symbol | Meaning |
|---|---|
| `bem_log1p_f32` / `bem_log1p_f64` | `ln(1+x)`; `-0` stays `-0`; `-1` is `-inf`; `x < -1` is NaN |
| `bem_sigmoid_f32` / `bem_sigmoid_f64` | `1/(1+exp(-x))`, overflow-safe |
| `bem_log_sigmoid_f32` / `bem_log_sigmoid_f64` | `ln(sigmoid(x)) = -softplus(-x)` |
| `bem_softplus_f32` / `bem_softplus_f64` | `ln(1+exp(x))` |
| `bem_silu_f32` / `bem_silu_f64` | `x·sigmoid(x)`; signed zero preserved |
| `bem_gelu_f32` / `bem_gelu_f64` | exact erf GELU, not the tanh approximation |

## Troubleshooting

- **`libbem.so`/`bem.dll` not found at runtime** — add `target/release`
  to the loader search path (`-Wl,-rpath` on Linux/macOS, `PATH` on
  Windows) or set `BEM_LIB`.
- **Wrong library architecture** — rebuild with the matching target
  triple (`cargo build --release -p bem-ffi --target aarch64-apple-darwin`, …).
- **Results differ in last ULP vs your own `a*b+c`** — that is mode
  selection, not a bug: pick `BEM_MODE_STRICT_SEP`/`STRICT_FMA`
  explicitly; never rely on compiler contraction.
- **Non-contiguous NumPy slice along the wrong axis** — make it
  C-contiguous (`np.ascontiguousarray`) before passing pointers.
- **Header/symbol mismatch** — rebuild `bem-ffi` after changing
  exports; `cargo test -p bem-ffi --test header` guards drift.
