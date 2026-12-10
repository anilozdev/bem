# BitExact-Math (BEM): Cross-Language Bit-Exact Deterministic Floating-Point Engine

**BitExact-Math (BEM)** is a zero-dependency (`std`-only) deterministic computation kernel and verification framework designed to guarantee **0 ULP (Units in the Last Place)** deviation across different programming languages (primarily Python/NumPy/PyTorch and Rust), compilers, and CPU architectures. It ensures that IEEE 754 (`f32`/`f64`) mathematical operations produce bit-for-bit identical outputs down to the final bit.

---

## 1. Problem Statement and Core Objectives

In scientific computing, audio synthesis (STFT/vocoders), physics simulations, and deep learning inference pipelines, research and prototyping typically occur in Python, while high-performance production deployments are ported to Rust. Even when two codebases appear mathematically identical, subtle floating-point discrepancies accumulate across iterative loops and deep network layers, eventually causing complete divergence in outputs.

### Four Primary Sources of Divergence

1. **Implicit FMA (Fused Multiply-Add) Contraction:** Compiler optimizations (`LLVM fp-contract=fast`) or BLAS backends (MKL, OpenBLAS) may fuse `a * b + c` into a single hardware instruction (`vfmadd`) without intermediate rounding, whereas standard scalar code rounds the multiplication and addition separately.
2. **Reduction Topology Differences:** Floating-point addition is non-associative: $(a + b) + c \neq a + (b + c)$. NumPy/PyTorch's pairwise summation trees, Rust's sequential `.iter().sum()` loops, and varying SIMD lane widths (AVX2 vs. AVX-512) accumulate different rounding residuals.
3. **Transcendental Function Discrepancies:** While the IEEE 754 standard mandates bit-exactness for basic arithmetic and square root (`sqrt`), it leaves the rounding accuracy of `exp`, `log`, `sin`, `cos`, `tanh`, `erf`, and `pow` to platform-specific `libm` or vector math libraries (SVML, SLEEF).
4. **Intermediate Precision and Tie-Breaking Modes:** Python's built-in `float` always computes in `f64` before casting down to `f32`, whereas Rust evaluates intermediate `f32` expressions directly. Furthermore, differing half-way tie-breaking rules in `round()` (round-half-to-even vs. round-half-away-from-zero) alter discrete boundaries.

### Project Objectives

* **0 ULP Determinism:** Produce 100% identical outputs at the `to_bits()` level across Python and Rust for identical input tensors or vectors.
* **Hardware-Accelerated Throughput:** Avoid the orders-of-magnitude slowdown of software floating-point emulation (`softfloat`) by strictly orchestrating native hardware IEEE 754 FPU and SIMD (AVX2 / AVX-512 / NEON) units.
* **Zero External Dependencies:** Build the core engine strictly using the Rust standard library (`std`) with `#![forbid(unsafe_code)]` (or an isolated, auditable SIMD/FFI boundary) to eliminate supply-chain risk and build friction.

---

## 2. System Architecture and Methodology

BEM is structured into four modular layers:

```text
+-------------------------------------------------------------------+
|               4. Verification & Tracing Layer (bem-audit)         |
|   ULP Diff Analyzer | Computation Graph Mapper | CI Matrix        |
+-------------------------------------------------------------------+
|               3. Language Bridge Layer (bem-ffi / Python)         |
|   Zero-Copy C-ABI Wrapper | NumPy / PyTorch Tensor Bindings       |
+-------------------------------------------------------------------+
|               2. Deterministic Transcendental Engine (bem-elem)   |
|   Fixed-Coefficient Remez/Minimax Polynomials | Range Reduction   |
+-------------------------------------------------------------------+
|               1. Core Arithmetic & Reduction (bem-core)           |
|   Strict FMA Control | Fixed-Topology Pairwise SIMD Tree          |
+-------------------------------------------------------------------+
```

### Method 1: Strict FMA and Reduction Contract (`bem-core`)

To prevent compiler flags and hardware register widths from altering evaluation order, arithmetic operations are bound to explicit execution contracts:

* **Explicit Rounding Boundaries:** Multiply-accumulate operations are split into two deterministic modes:
  * `StrictSep`: Enforces an IEEE 754 intermediate rounding boundary between `a * b` and `+ c`, preventing LLVM from contracting instructions into an FMA.
  * `StrictFma`: Explicitly invokes hardware FMA (`a.mul_add(b, c)`). On targets lacking hardware FMA support, it falls back to bit-exact Dekker/Veltkamp splitting or double-precision intermediate emulation.
* **Fixed-Radix Pairwise Reduction Tree:**
  * Vector summations and dot products (`dot`) are invariant to host CPU SIMD register width (128-bit, 256-bit, or 512-bit) and thread count.
  * Input slices are logically partitioned into fixed **64-element leaf blocks**. Each leaf block accumulates using a fixed 4-way unrolled lane structure, and block partials are combined via a deterministic binary reduction tree. Consequently, a single-core embedded target and a 16-core workstation yield the exact same `u32`/`u64` bit pattern.

### Method 2: Self-Contained Correctly Rounded `libm` (`bem-elem`)

To eliminate reliance on host `libm` implementations (`glibc`, `msvcrt`, `musl`), transcendental functions are implemented from scratch following `CORE-MATH` and `rlibm` methodologies:

1. **Range Reduction:** Inputs $x$ are decomposed into integer and fractional components ($x = k \cdot \ln(2) + r$) using high-precision Cody-Waite constants.
2. **Minimax (Remez) Polynomial Evaluation:** Over the reduced narrow interval ($|r| \le \frac{\ln 2}{2}$), precomputed hexadecimal floating-point coefficients are evaluated via fixed Horner or Estrin schemes.
3. **Ziv's Rounding Test:** If the fast-path polynomial evaluation lands within the uncertainty threshold of a rounding boundary (the midpoint between two adjacent floating-point numbers), execution automatically falls back to an extended-precision (double-double) path to guarantee **0.5 ULP** faithful rounding.

### Method 3: Single-Source Python C-ABI Bridge (`bem-ffi`)

To keep Python reference pipelines and Rust production code synchronized, BEM provides two execution modes:

* **Direct Execution Mode:** The Rust core compiles into a shared library (`cdylib`: `libbem.so` / `bem.dll` / `libbem.dylib`). Python passes raw memory pointers (`data_ptr()`) from NumPy `ndarray` and PyTorch `Tensor` buffers across `ctypes`/`cffi` with zero memory copies.
* **Shadow Verification Mode:** While running existing pure-Python/PyTorch code unmodified, a BEM decorator intercepts intermediate layer tensors and validates them bit-by-bit against the Rust reference kernel in the background.

### Method 4: Computation Graph and AST Analyzer (`bem-audit`)

Static analysis inspects Python ASTs or PyTorch `torch.fx` graphs to:
* Detect implicit FMA contractions,
* Identify axis reduction orders,
* Flag activation functions (`gelu`, `silu`, `sigmoid`) relying on system `libm`,
* Emit an equivalent, deterministically ordered BEM Rust execution pipeline.

---

## 3. Repository Structure

```text
bitexact-math/
├── Cargo.toml                  # Workspace manifest (zero third-party dependencies)
├── ARCHITECTURE.md             # System specification and verification protocol
├── crates/
│   ├── bem-core/               # Core arithmetic, StrictFma, fixed pairwise reduction tree
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── fma.rs          # FMA and intermediate rounding primitives
│   │       ├── reduce.rs       # 64-element fixed-topology sum and dot product
│   │       └── linalg.rs       # Deterministic GEMV / GEMM tiling kernels
│   ├── bem-elem/               # Pure-Rust correctly rounded transcendental functions
│   │   └── src/
│   │       ├── exp.rs          # exp, exp2, expm1 (0.5 ULP)
│   │       ├── trig.rs         # sin, cos, tanh
│   │       └── log_pow.rs      # ln, log2, pow
│   ├── bem-ffi/                # C-ABI export layer (cdylib)
│   └── bem-cli/                # ULP diff reporter and adversarial vector generator
├── python/
│   └── bem_py/                 # Python wrapper, PyTorch/NumPy bridge, and shadow harness
└── tests/
    ├── vectors/                # Known hard-to-round IEEE 754 boundary vectors (hex float)
    └── differential/           # Python vs. Rust cross-language validation suites
```

---

## 4. Qualified Testing and Verification Protocol

Bit-exact determinism cannot be verified with simple Gaussian random vectors alone. Reliability is enforced through a five-stage qualification pipeline:

### Stage 1: IEEE 754 Corner Cases and Hard-to-Round Vectors
Tests explicitly target edge-case bit patterns where floating-point implementations commonly diverge:
* **Special Values:** `+0.0`, `-0.0`, `NaN` (quiet and signaling payloads), `+∞`, `-∞`, and subnormal numbers ($< 10^{-38}$ for `f32`).
* **Table-Maker's Dilemma Vectors:** Known worst-case inputs (`CORE-MATH` stress vectors) where exact mathematical results of `exp`, `sin`, or `tanh` fall within $0.5 \pm 2^{-53}$ ULP of a rounding midpoint.

### Stage 2: Exhaustive Bit-Space Sweeps and Invariance Properties
* **Exhaustive `f32` Domain Sweep:** For unary functions (`exp`, `tanh`, `sin`, `sqrt`), all $2^{32}$ (`4,294,967,296`) possible `u32` bit patterns are evaluated in parallel. On modern multi-core hardware, a full sweep completes in seconds and mathematically proves 0 ULP deviation across the entire `f32` domain.
* **Invariance Assertions:**
  * *Thread-Count Invariance:* Identical matrix multiplications are executed across 1, 4, 16, and 32 worker threads; resulting tensor SHA-256 digests must match bit-for-bit.
  * *Memory Alignment Invariance:* Buffers aligned to 4-byte, 16-byte, and 64-byte boundaries are verified to yield identical outputs.

### Stage 3: Cross-Language Differential Fuzzing
The Python reference runner and Rust kernel are executed concurrently over millions of PRNG-seeded inputs:
* Inputs span wide dynamic ranges (`1e-30` to `1e30`), subnormal regimes, and ill-conditioned matrices rather than uniform `[0, 1]` distributions.
* Element-wise ULP distance is computed as:
  $$\Delta_{\text{ULP}}(a, b) = \left| \text{bits}(a) - \text{bits}(b) \right|$$
* **Acceptance Criterion:** $\max(\Delta_{\text{ULP}}) = 0$ across all test suites.

### Stage 4: Multi-Compiler and Target Architecture CI Matrix
To verify that compiler optimization passes never break determinism, the test suite runs across a cross-product matrix and asserts identical binary output hashes:
* **Optimization Profiles:** `opt-level = 0` (debug), `opt-level = 2`, `opt-level = 3`, and `-C target-cpu=native`.
* **Target Triples:** `x86_64-unknown-linux-gnu` (AVX2 and AVX-512), `x86_64-pc-windows-msvc`, and `aarch64-unknown-linux-gnu` (NEON via native hardware and QEMU user-mode emulation).

### Stage 5: End-to-End Chained Drift Benchmarks
Beyond isolated operators, cumulative error propagation is tested on two long-horizon real-world pipelines:
1. **10,000-Step Chaotic Dynamical System (Lorenz / N-Body Integration):** A test sensitive to the butterfly effect where a single 1 ULP deviation diverges completely within a few hundred steps. Python and Rust state vectors must remain bit-identical after all 10,000 steps.
2. **Deep Audio / Signal Processing Chain (STFT $\rightarrow$ Mel Filterbank $\rightarrow$ Conv1D Layers $\rightarrow$ iSTFT):** SHA-256 digests of every intermediate feature map and the final synthesized waveform are compared across both runtimes.

---

## 5. Usage Example

### Rust Core (`bem-core` + `bem-elem`)
```rust
use bem_core::{dot_product_f32, ReductionMode};
use bem_elem::tanh_f32;

pub fn deterministic_layer(weights: &[f32], input: &[f32], bias: f32) -> f32 {
    let acc = dot_product_f32(weights, input, ReductionMode::StrictSep);
    tanh_f32(acc + bias)
}
```

### Python Bridge (`bem_py`)
```python
import numpy as np
import bem_py

weights = np.random.default_rng(42).standard_normal(4096, dtype=np.float32)
inputs = np.random.default_rng(99).standard_normal(4096, dtype=np.float32)

# Bit-exact evaluation backed by the Rust deterministic kernel
out_py = bem_py.deterministic_layer(weights, inputs, bias=0.125)

# Bit-level verification (u32 representation)
assert bem_py.to_bits_f32(out_py) == bem_py.rust_reference_bits(weights, inputs, 0.125)
```