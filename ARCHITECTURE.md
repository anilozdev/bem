# BEM architecture (as built)

## Layers

```text
  4  bem-audit        Python-source scanner (host libm / unspecified
                      reductions / activation / implicit-FMA sites)
  3  bem-ffi + bem_py Zero-copy C-ABI bridge; ctypes over the cdylib.
                      NumPy/PyTorch buffers are passed by pointer.
  2  bem-elem         exp/exp2/expm1, ln/log2/log1p, sin/cos, tanh, erf,
                      sigmoid/log_sigmoid/softplus/silu/gelu, pow,
                      sqrt, and slice logsumexp/softmax/log_softmax
                      in double-double arithmetic (no host libm)
  1  bem-core         StrictSep/StrictFma MACs; 64-element-leaf fixed
                      reduction tree; GEMM via packed B panels,
                      MR×NR tiles, and reusable scratch (bit-identical)
```

The Rust core is `std`-only. `bem-cli`, `bem-audit`, and `bem-bench`
are `#![forbid(unsafe_code)]`. `bem-core` and `bem-elem` are
`#![deny(unsafe_code)]` at the crate root. `unsafe` is confined to
`bem-ffi` pointer-to-slice conversion (null or short pointers yield
NaN, never UB), the `#[target_feature]` calls in `bem-elem`
(`fma_dispatch.rs` and the `simd_*.rs` modules), and the
`#[target_feature]` calls in `bem-core`'s `gemm_block::isa` and
`gemm_tile::isa_rt`.

### Runtime CPU dispatch (`bem-core/src/dispatch.rs`)

Release wheels and crates are built without `-C target-feature`, so a
`cfg(target_feature)` kernel was previously compiled out. The same
kernels are now selected at runtime on x86_64. Detection is
`is_x86_feature_detected!`, stored in an atomic after the first
check. Tiers, each a superset of the ones below it:

| Tier | `two_prod` | GEMM micro-kernel | Batch exp/ln/sin/cos/erf |
|---|---|---|---|
| Generic | Dekker split | width 4 | interleaved or scalar |
| Fma | hardware FMA | width 4 | FMA-interleaved (erf) / scalar trig |
| Avx2 | hardware FMA | width 16, AVX2 codegen | AVX2+FMA 4-lane kernels |
| Avx512 | hardware FMA | width 16, AVX-512 codegen | AVX-512 kernels |
| Neon | Dekker split | width 4 | NEON 2-lane kernels |

The AVX-512 tier requires AVX-512F, AVX-512DQ, AVX2, and FMA.
`_mm512_cvtpd_epi64` is `vcvtpd2qq` and `_mm512_and_pd` is `vandps`;
both are AVX-512DQ, so the `#[target_feature]` wrappers enable
`avx512f,avx512dq,fma` and the detector checks those features. A
function that only enables `avx512f` does not inline those intrinsics.

When the crate is already compiled with the feature
(`-C target-cpu=native` on x86_64), the query is a constant and does
not load the atomic. AArch64 has no `target_feature = "fma"` cfg —
that feature name is x86 — so scalar `two_prod` stays Dekker and
GEMM stays width-4. The batch transcendental tier on aarch64 is
`Neon` (2-lane kernels with Dekker products, matching the scalar
path). A baseline aarch64 build can still force `Generic` in tests.

CI passes `--cfg bem_dispatch_tier="generic|fma|avx2|avx512"` to force
one tier for a whole binary (`neon` is also accepted). The library
does not read an environment variable. A baseline x86_64 or aarch64
test binary can force a tier on the current thread; that hook is
`#[doc(hidden)]` and returns `None` when the tier was folded at
compile time or the CPU cannot execute it.

Dekker and FMA `two_prod` differ for subnormal error terms and for
overflow products (`dd.rs`). Production callers do not reach those
inputs, so every tier reproduces the same bits. Cached `OnceLock`
tables are filled with the compile-time algorithm, which keeps them
independent of which tier ran first. The Python mirror stays on the
Dekker sequence; the arithmetic order did not change.

## Determinism contracts

### FMA (`bem-core/src/fma.rs`)

- `StrictSep`: `round(round(a*b) + c)`. A `black_box` barrier between
  multiply and add prevents LLVM from contracting the pair into a
  single FMA at any optimisation level.
- `StrictFma`: `a.mul_add(b, c)` — one rounding, hardware or software.

### Reductions (`bem-core/src/reduce.rs`)

Accumulation order is a pure function of the logical index: fixed
64-element leaves; lanes `index % 4` combined `(l0+l1)+(l2+l3)`; leaf
partials combined by an adjacent-pair binary tree. Parallel variants
split whole leaves across scoped threads and combine in leaf order —
identical bits for any thread count, SIMD width, or alignment.

### Transendentals (`bem-elem`)

All functions evaluate in **double-double** arithmetic: an unevaluated
pair `(hi, lo)` of binary64 numbers (~106-bit significand) using
error-free transformations (Knuth two-sum, and either a Dekker
splitting product or an FMA error term). On the domains production
callers reach, the two product forms match bit for bit, so results do
not depend on which form the runtime tier selected. The Dekker
sequence is mirrored in `python/bem_py/reference.py`.

- **Constants are computed, not typed.** `ln2` comes from the atanh
  series at `1/3`; `π` from Machin's formula
  `16·atan(1/5) − 4·atan(1/239)`, both in DD at runtime (cached in
  `OnceLock`s). No hand-copied decimal digits beyond f64.
- **Argument reduction.** `exp`: `x = k·ln2 + r`, Taylor on `|r|≤0.35`,
  exact power-of-two scaling. `ln`: exact exponent extraction to
  `[√½, √2)`, atanh series. `expm1`: direct series near zero (no
  cancellation). `tanh`: via `expm1(2x)` near zero, via `exp` else.
- **sin/cos** reduce modulo π/2 by two interchangeable paths feeding
  one DD Taylor kernel. For `|x| ≤ 2^20` the Cody–Waite fast path
  (`cody_waite.rs`) subtracts `k·(π/2)` in double-double using four
  runtime-derived 33-bit π/2 limbs (exact `k·Pi` products; `k` rounded
  by magic-number float addition, no libm). A cancellation guard
  (`|r| < 2^-24` near a multiple of π/2, or a suspicious residual)
  falls back to Payne–Hanek: `q·(π/2)` formed with big-integer
  arithmetic (`bigint.rs`) at a bit scale adapted to the argument's
  exponent. The fallback covers all large magnitudes (verified
  against mpmath at `1e30`+), and a dedicated test asserts the fast
  path is **bit-identical** to Payne–Hanek over 100,000+70,000
  deterministic/adversarial inputs (~15–20× faster on moderate ranges).
- **`pow`**: binary exponentiation in DD for integer exponents;
  `exp(y·ln x)` in DD otherwise; full IEEE/C99 special cases
  (`0⁰=1`, `1^NaN=1`, signed zeros, odd-integer signs).
- **`sqrt`** delegates to the hardware instruction — IEEE 754 already
  mandates correct rounding for square root, so it is bit-exact on
  every compliant platform by construction.
- **`log1p` and activations** (`activate.rs`, mirrored in
  `reference.py`). `log1p` is a fixed 20-term series for `|x| < 1/16`
  and `ln(1+x)` in double-double otherwise; `log1p(-0) = -0`,
  `log1p(-1) = -∞`, `x < -1` is NaN. `sigmoid` is
  `1/(1+exp(-x))` for `x ≥ 0` and `exp(x)/(1+exp(x))` otherwise, and
  saturates to `1` at `+40` and to `+0` at `-750` (the `exp` cutoff).
  `softplus(x) = x + log1p(exp(-x))` for `0 < x < 40` and
  `log1p(exp(x))` for `x ≤ 0`; it is exactly `x` for `x ≥ 40`.
  `log_sigmoid(x) = -softplus(-x)`. `silu(x) = x·sigmoid(x)`, with
  signed zero preserved and `-∞` mapping to `-0`. `gelu` is
  `0.5·x·(1+erf(x/√2))` — the error-function form, not the tanh
  approximation. `|x/√2| ≤ 4` uses the erf series; larger positive
  arguments subtract an erfc continued fraction; the negative tail
  (`x > -50`) scales `exp(-z²)` through `k·ln2` so subnormals near
  `x ≈ -38` are not flushed early, and `x ≤ -50` (and `-∞`) is `-0`.
  `x ≥ 10` is exactly `x`. The f32 entry points preserve an f32 NaN
  payload and signed zero, then return one cast of the f64 result —
  the same double-rounding route the golden generator and
  `bem exhaustive` compare against.
- **`logsumexp`, `softmax`, `log_softmax`** (`softmax.rs`, mirrored in
  `reference.py`). The maximum is an index-order fold (`v > m`).
  Shifted exponentials are double-doubles (`1` when `x_i` equals the
  max; `exp` of the error-free difference otherwise) and are summed
  with bem-core's topology: 64-element leaves, four lanes
  `(l0+l1)+(l2+l3)`, adjacent-pair tree. The lane operation is
  double-double addition, not `sum_f64` — the extra limb is kept
  until one `to_f64` (`hi + lo`). `logsumexp` is `m + ln(sum)`, and
  when the sum is the exact pair `(1, 0)` the `ln` is skipped
  (`ln 1 = 0`; a zero maximum becomes `+0`). `softmax` divides each
  shifted exponential by that sum. `log_softmax` subtracts the
  double-double log-sum-exp (not the already-rounded f64) and rounds
  once. f32 promotes with `f64::from`, runs that kernel, and casts
  once, except that the first f32 NaN payload is preserved and a NaN
  this kernel manufactures is the quiet payload `0x7fc00000`
  (f64 `0x7ff8000000000000`). Empty input: log-sum-exp is `-∞`.
  Any NaN wins over `+∞` and fills every softmax / log-softmax
  output. Any `+∞` and no NaN: log-sum-exp is `+∞`, softmax writes
  `1/k` on those positions and `+0` elsewhere, log-softmax writes
  `-∞` on finite inputs and a canonical NaN on non-finite inputs.
  All `-∞`: log-sum-exp is `-∞`; softmax and log-softmax are
  canonical NaN. `out` may alias the input.
- **Rounding out:** DD→f64 is a single f64 addition of the pair (the
  pair's exact sum). DD→f32 uses a midpoint/step-to-neighbour method —
  the pair is compared against the exact f32 midpoints adjacent to the
  f64-rounded candidate — avoiding double-rounding misroundings.

Accuracy note: DD's ~106-bit significand makes f32 results correctly
rounded except when the true value lies within ~2⁻¹⁰⁰ (relative) of a
rounding midpoint; f64 results are likewise correctly rounded in all
tested cases (see golden vectors). This is the standard engineering
trade-off vs full CORE-MATH/rlibm table proofs; the exhaustive-sweep
CLI (`bem exhaustive`) exists to hunt for counterexamples over the
whole f32 domain.

## Double-word error bounds

The existing DD operation sequences in `crates/bem-elem/src/dd.rs` are
unchanged. This section records which published algorithm each
primitive actually implements, the proven relative error bound when
one exists, and the domain on which that bound is claimed. Working
constants and the slack-aware Ziv tests live in
`crates/bem-elem/src/bounds.rs` for upcoming f32 kernels, scalar f64
quick paths, and vectorized f64 quick paths.

Notation follows Joldes, Muller, Popescu, *Tight and Rigorous Error
Bounds for Basic Building Blocks of Double-Word Arithmetic*, ACM TOMS
2017 (DOI [10.1145/3121432](https://doi.org/10.1145/3121432)):
`u = 2^{-53}` is the binary64 unit roundoff, and a double-word is a
pair `(x_h, x_ℓ)` with `x_h = RN(x_h + x_ℓ)`. FMA-backed `two_prod` is
JMP Algorithm 3; Dekker splitting is the FMA-free `2Prod`. JMP treats
the two as interchangeable whenever both return the exact product
pair. Jeannerod, Joldeş, Louvet, Muller, *Extended-Precision FMA Under
Parameterized Double-Word Overlap*, IEEE ARITH 2026
(DOI [10.1109/ARITH69512.2026.00012](https://doi.org/10.1109/ARITH69512.2026.00012)),
bounds FASTFMA_DW kernels that the current Horner routines do **not**
implement. Graillat, Muller, Ogita, *Computing ab+cd and other
expressions with correct rounding*, arXiv:2611.30415 (2026), correctly
round the **sum of two DW numbers**; `DD::to_f64` only rounds one
pair.

Every proven bound below assumes normalized DW inputs, round-to-nearest
binary64 arithmetic, and no overflow or underflow. BEM saturation
paths (`±inf` products mapped to `(±inf, 0)`, signed-zero `to_f64` /
`to_f32`) and subnormal operands or error terms are **excluded**.
Muller and Rideau, ACM TOMS 2022, formally checked the 2017 theorems
and tightened the ties-to-even DW×DW bound; quick-path constants keep
the 2017 figures.

| Primitive | Algorithm actually executed | Proven / working relative bound | Numeric (`u = 2^{-53}`) | Domain excluded | FMA vs Dekker |
|---|---|---|---|---|---|
| `two_sum` | JMP Alg. 2 (Knuth 2Sum) | 0 (error-free pair) | 0 | overflow of `a+b` | unused |
| `quick_two_sum` | JMP Alg. 1 (Fast2Sum) | 0 if `\|a\| ≥ \|b\|` | 0 | overflow; Fast2Sum precondition | unused |
| `two_prod_fma` | JMP Alg. 3 (Fast2Mult) | 0 (error-free pair) | 0 | overflow; subnormal error term | FMA |
| `two_prod_dekker` | Dekker–Veltkamp split, with 2^{-28} prescale | 0 on the same exact-product domain | 0 | overflow of the unscaled split without prescale; subnormal error term | no FMA |
| `DD::add_f64` | JMP Alg. 4 DWPlusFP | `2 u²` (Thm. 2.2) | `≈ 2.47×10^{-32}` | unnormalized / overflow / underflow / `±inf` | unused |
| `DD::sub_f64` | `add_f64(-b)` | `2 u²` | `≈ 2.47×10^{-32}` | same as `add_f64` | unused |
| `DD::add` | JMP Alg. 6 AccurateDWPlusDW | `3 u²/(1−4u) < 3 u² + 13 u³` (Thm. 3.1) | `≈ 3.70×10^{-32}` | sloppy Alg. 5 is **not** used; overflow / underflow / `±inf` | unused |
| `DD::sub` | `add(o.neg())` | `3 u² + 13 u³` | `≈ 3.70×10^{-32}` | same as `add` | unused |
| `DD::mul_f64` | JMP Alg. 8 DWTimesFP2 | `3 u²` (Thm. 4.2) | `≈ 3.70×10^{-32}` | overflow product `(±inf, 0)`; underflow | `2Prod` may be FMA; cross term is **not** Alg. 9 |
| `DD::mul` | JMP Alg. 10 DWTimesDW1 | `7 u²/(1+u)² < 7 u²` (Thm. 5.1) | `≈ 8.63×10^{-32}` | overflow product; underflow; `lo_x lo_y` is dropped | both tiers run Alg. 10, not Alg. 11/12 |
| `DD::div_f64` | three-round QD-style DW÷FP | working `4 u²` (not JMP Alg. 15) | `≈ 4.93×10^{-32}` | zero / non-normal divisor; overflow / underflow | `mul_f64` product only |
| `DD::div` | three-round QD `accurate_div` | working `8 u²` (not JMP Alg. 16/17/18) | `≈ 9.86×10^{-32}` | zero / non-normal divisor; overflow / underflow | `mul_f64` product only |
| `DD::div_compensated` | two-round residual + `Fast2Sum(q1,q2)` | working `16 u²` (not JMP Alg. 17) | `≈ 1.97×10^{-31}` | same as `div` | `two_prod` only |
| `polyval_compensated` | compensated DW Horner (`2Prod`+`2Sum`+error word) | working `(4+2n) u²` if well-conditioned | degree 11: `≈ 3.20×10^{-31}` | ill-conditioned cancellation; overflow / underflow | `2Prod` may be FMA; **not** FASTFMA_DW |
| `polyval_compensated_qts` | same, Fast2Sum under `\|coeff.hi\| > \|p x\|` | same working bound | same | Fast2Sum precondition; series ranges in the `dd.rs` comment | same |
| `DD::sqrt` | 4 Newton steps from `sqrt(hi)` | working `8 u²` | `≈ 9.86×10^{-32}` | `a ≤ 0`; non-normal intermediates | inherits `div` / `add` |
| `DD::to_f64` | `RN(hi+lo)` of one pair | `< u` versus the pair | `≈ 1.11×10^{-16}` | not a CR rounding of a DW op; signed zero; overflowed product | unused |
| `DD::to_f32` | midpoint / neighbour test on the pair | `≤ 2^{-24}` versus the pair | `≈ 5.96×10^{-8}` | NaN / Inf / signed zero; not a CR rounding of a DW op | unused |

JMP Algorithm 15 (DWDivFP3) has proven bound `3 u²`, and Algorithms
16/17 (two-round DW÷DW) have proven bound `15 u² + 56 u³`. Those
sequences are not the ones `dd.rs` runs. The three-round divider is
more accurate in the measured samples (about `2.3 u²` for `div` and
`0.5 u²` for `div_f64` against mpmath) but the table records a
conservative working bound until a theorem for that exact sequence is
adopted. A working bound that is too small would make a Ziv test
accept a misrounding.

### Composing a quick-path ε

A Ziv rounding test needs a proven (or conservative working) relative
bound `ε` on the value that will be rounded. The helpers in
`bounds.rs` compose bounds and then test whether the computed pair,
inflated by that slack, still lies strictly inside one rounding bin.

1. **f32 kernels (upcoming #9).** Evaluate the existing DD kernel, or
   a cheaper DW subset, and take `ε` as the composition of the
   primitives actually executed (for example `mul` then `add`:
   `compose_rel_mul` is not required for a pure Horner, but a product
   of two DW approximations uses `ε_x + ε_y + ε_x ε_y`). Convert the
   relative bound to an absolute slack with `abs_error_bound`. Call
   `ziv_round_f32(hi, lo, ε)`. If the inflated pair stays strictly
   between the two binary32 midpoints adjacent to `to_f32(hi, lo)`,
   that rounding is the correctly rounded binary32 value of the true
   real result. If a midpoint is inside the slack, fall back to the
   current DD path and `to_f32`.
2. **Scalar f64 quick paths (#10, `exp_f64` and `ln_f64`).** Same
   open-bin condition, implemented by the cheaper ulp tests
   `ziv_round_f64_ulp` / `ziv_round_f64_ulp_abs`. Binary64 midpoints
   need 54 significand bits, so the original helper stores each
   midpoint as an exact DW pair. `to_f64` alone is **not** a Ziv
   test: it correctly rounds the pair, not the true real result.
   Graillat–Muller–Ogita Algorithms 8 and 9 correctly round
   `(x_h + x_ℓ) + (y_h + y_ℓ)` and are the reference for a later
   correctly-rounded DW+DW final step; they are not wired into the
   current kernels. See **Scalar Ziv quick paths** below.
3. **Vectorized f64 quick paths (#16, batch `exp_f64` and `ln_f64`).**
   Each lane carries its own `(hi, lo)` and the same scalar `ε`. A
   lane that fails the Ziv test falls back independently. The proven
   domain is per-lane: a lane whose intermediates overflow, underflow,
   or become subnormal must take the accurate path even if
   neighbouring lanes succeed. See **Vectorized Ziv quick paths**
   below.

The composition is only valid on the domain of every primitive in the
chain. Saturation, signed zeros, NaNs, and subnormals stay on the
existing special-case exits and are outside the ε used by the Ziv
test.

## Scalar Ziv quick paths

Scalar `exp_f64` and `ln_f64` try a short table-plus-polynomial
evaluation first (`crates/bem-elem/src/quick.rs`). The rounded `f64`
is accepted only when a slack-aware test proves that the existing
double-double kernel would round to the same bits. On rejection the
caller runs the unchanged DD kernel. Specials, subnormals, overflow,
and underflow stay on the original special-case exits. The Python
mirror is unchanged: the Cody–Waite `sin`/`cos` fast path set the
same precedent (bit-identical outputs, fallback is the original
algorithm).

The rounding test uses slack `ε = ε_quick + ε_DD`. `ε_DD` is the
documented error of the current kernel: `2^{-80}` relative for
`exp` (the `exp.rs` comment quotes `~2^{-85}`) and `2^{-70}`
relative for `ln`. `ε_quick` is composed from the lemmas in
`bounds.rs`:

- **`exp`.** Reduction `r = x − k·(ln2/512)` uses `DD::mul_f64`
  (`3 u²`) and `DD::sub` (`3 u² + 13 u³`). `1 + r.hi` is Fast2Sum
  (exact). The leftover, `r.lo`, and the f64 tail through `r^6/6!`
  are recovered with Knuth two-sum. `|r| ≤ ln2/1024` keeps
  `|r²/2| ≲ 2.3×10^{-7}`, so a few ulps of that magnitude stay
  below `2^{-72}` absolute. The 512-entry table is built from
  `exp_dd`, so each entry inherits `ε_DD`, and the final product
  is DWTimesDW1 (`7 u²`). `EPS_QUICK_EXP = 2^{-68}` encloses that
  budget.
- **`ln`.** A 256-entry mid-bucket table on `[1, 2)` keeps
  `|z| ≤ 1/512`. `z − z²/2` stays double-word (`two_prod` is exact
  on this domain). The tail from `z³/3` is f64. The omitted
  `|z|^9/9` term is `< 4×10^{-26}`. The test is absolute:
  `ABS_QUICK_LN = 2^{-64}` plus `ε_DD · |y|`, because a relative
  slack is the wrong model when `e·ln2 + ln(m)` cancels.

The `exp` quick path runs only for `-630 < x < 709`. Both the quick
evaluation and `exp_dd` scale an unscaled double-word pair by `2^k`,
and that scale is exact while every nonzero limb stays normal.
Keeping only the high word normal (`x > -708`) still allows the low
word to become subnormal, which leaves the `bounds.rs` domain. The
cutoff `-630` keeps a conservative `2^{-90}` unscaled low word at
least `2^8` above `2^{-1022}`, with further magnitude margin, and
`x < 709` keeps `hi + |lo|` finite. A scaled pair with a subnormal
limb falls back. The `ln` quick path forms its result by addition:
normal inputs yield values in about `[-708.4, 709.8]`, subnormal
inputs and `|ln x| < 2^{-20}` fall back, and the remaining
intermediates stay normal.

`ziv_round_f64_ulp` accepts a candidate only when the residual of
`RN(hi+lo)` plus the absolute slack stays strictly inside the
rounding bin, including the quarter-ulp gap on the short side of a
power of two. The absolute enclosure uses
`mag · ε · (1 + 2ε) ≥ mag · ε / (1 − ε)` for `ε ≤ 1/2`, so the
hot path does not divide. A rejection is always safe.

Fallback counters compile only for `cfg(test)` and the `quick_stats`
feature used by `bem-bench`. The release hot path has no atomics.
`bem-bench` fails if the measured fallback rate on the scalar bench
domain is at least 5 % for `exp` or 20 % for `ln`.

## Vectorized Ziv quick paths

Batch `exp_f64` and `ln_f64` reuse the scalar quick-path design from
the previous section. Each lane evaluates the same table, the same
mixed-precision polynomial, and the same slack-aware Ziv test. A lane
is committed only when that test proves the rounded bits match the
existing double-double kernel. Hard-to-round, special, and
out-of-domain lanes run the unchanged DD kernel (scalar lane fix-up
or the existing interleaved DD batch). Neighbouring lanes do not
share a rounding decision.

The proven bound is the scalar bound, applied independently per lane.
SIMD evaluation is the per-lane image of the scalar sequence, so
`EPS_QUICK_EXP = 2^{-68}`, `ABS_QUICK_LN = 2^{-64}`, `EPS_DD_EXP`,
`EPS_DD_LN`, and the domain exclusions in `quick.rs` apply to every
lane. The composition follows the #12 methodology:

- Every primitive stays inside the `bounds.rs` domain: normalised
  double-word inputs, no overflow, no underflow, no subnormal limbs.
- The `exp` accepted window is the scalar window `-630 < x < 709`.
  Both the quick pair and `exp_dd` scale an unscaled double-word by
  `2^k`. That scale is exact only while every nonzero limb stays
  normal. Keeping only the high word normal (`x > -708`) still lets
  the low word become subnormal. The cutoff `-630` keeps a
  conservative `2^{-90}` unscaled low word at least `2^8` above
  `2^{-1022}`. A scaled pair with a non-finite or nonzero-subnormal
  limb falls back, so the relative slack is never applied after a
  rounded scale.
- The `ln` path refuses subnormal inputs and `|ln x| < 2^{-20}`.
  Normal inputs produce results in about `[-708.4, 709.8]`. A
  nonzero subnormal limb falls back. The test is absolute:
  `ABS_QUICK_LN + ε_DD · |y|`.

Production dispatch enables the quick path only where `bem-bench`
showed a speedup on this development VM: Generic batch `exp` and
`ln`, and FMA-tier batch `ln`. The FMA-tier batch `exp`, AVX2+FMA
batch `exp`/`ln`, AVX-512 batch `exp`/`ln`, and NEON batch
`exp`/`ln` stay on the existing DD kernels. SIMD images of the
unused quick kernels remain in the tree and are checked bit-for-bit
against the DD oracle in tests.

## Python bridge

`bem_py` loads `bem.dll`/`libbem.so`/`libbem.dylib` (env `BEM_LIB`, or
`target/{release,debug}/`). Contiguous float32 NumPy arrays and
PyTorch tensors are passed by pointer (`ctypes.data` /
`data_ptr()`), zero-copy. `bem_py.shadow_check` decorates a
pure-Python reference layer and asserts bit-equality with the Rust
kernel at runtime.

## Audit (`bem-audit`)

Line-oriented heuristic scanner (no Python grammar dependency):
flags host-libm calls (`np.exp`, `math.sin`, `torch.tanh`, …), `**`/`.pow(`,
activations routed through libm (`gelu`, `silu`, `sigmoid`,
`softmax`, `log_softmax`, …), `logsumexp`,
unspecified-order reductions (`sum`, `mean`, `matmul`, `@`, …), and
`a * b + c`-shaped assignments that may be FMA-contracted. Advisory
only — each finding is a site to review, by design.

## Verification protocol (plan §4)

| Stage | Implementation | Gate |
|---|---|---|
| 1 corner/hard vectors | `tests/vectors/*.txt` vs mpmath @80 digits (infinities, signed zeros*, subnormals, huge/tiny) | `cargo test -p bem-elem --test vectors` |
| 2 exhaustive + invariance | `bem exhaustive <fn_f32>` (all 2³² patterns, parallel); thread/alignment invariance unit tests | explicit run (minutes) |
| 3 differential fuzzing | `tests/differential/run_differential.py` (seeded, wide ranges) | exit code; budget max ULP = 0 |
| 4 compiler/target matrix | `.github/workflows/ci.yml` (opt-levels 0/2/3, `target-cpu=native`, x86_64 win/linux/mac, aarch64 check) | CI |
| 5 chained drift | `crates/bem-core/tests/lorenz.rs` (10⁴ steps, recorded bits) + `tests/differential/chained_drift.py` (Lorenz cross-language; STFT magnitudes and STFT→Mel→Conv1D→iSTFT waveform SHA-256) | both must agree bit-for-bit |

\* Signed-zero semantics are asserted in Rust unit tests (mpmath's
generation path loses the sign of −0, so generated vectors exclude it).
