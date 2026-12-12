/*
 * bem.h — C/C++ ABI for the BitExact-Math deterministic kernel.
 *
 * BitExact-Math guarantees 0-ULP (bit-identical) floating-point
 * results across operating systems, CPUs, thread counts and
 * optimisation profiles: the same inputs always produce the same
 * output bit patterns, on every platform. This header is
 * hand-maintained against the `#[no_mangle] extern "C"` exports of
 * the bem-ffi crate (a Rust test asserts that every exported symbol
 * appears below, so the header cannot silently drift).
 *
 * Buffer contract (all functions):
 *  - Input buffers must be contiguous (row-major for matrices),
 *    naturally aligned for their element type, and valid for the
 *    declared length for the duration of the call.
 *  - Input pointers are borrowed (never freed or retained by bem);
 *    output pointers must be valid for writing the declared extent.
 *  - A NULL pointer is accepted only when no elements are accessed
 *    (zero extent, or a GEMM/GEMV with zero output elements); such
 *    pointers are then never dereferenced.
 *  - Float-returning functions report invalid arguments (NULL with
 *    non-zero length, unknown mode) by returning NaN.
 *  - bem_gemm_* / bem_gemv_* and bem_softmax_* / bem_log_softmax_*
 *    return BEM_OK (0) on success and BEM_ERR_INVALID (1) on invalid
 *    arguments, leaving `out` untouched on failure.
 *  - All functions are pure and thread-safe: concurrent calls with
 *    disjoint buffers are safe, and results are independent of the
 *    calling thread count, CPU SIMD width, and OS.
 */
#ifndef BEM_H
#define BEM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Reduction modes (uint32_t mode_id parameters). */
#define BEM_MODE_STRICT_SEP 0u /* round(a*b) then + c, separate rounding */
#define BEM_MODE_STRICT_FMA 1u /* single-rounding fused multiply-add   */

/* Status codes returned by bem_gemm_* / bem_gemv_* and by
 * bem_softmax_* / bem_log_softmax_*. */
#define BEM_OK 0
#define BEM_ERR_INVALID 1

/* ABI version: major*10000 + minor*100 + patch (currently 1). */
uint32_t bem_abi_version(void);

/* ---- Reductions ---------------------------------------------------- */
/* Fixed-topology dot products and sums; identical bit patterns on
 * every platform regardless of SIMD width or thread count. */
float bem_dot_f32(const float *a, const float *b, size_t len, uint32_t mode);
double bem_dot_f64(const double *a, const double *b, size_t len, uint32_t mode);
float bem_sum_f32(const float *ptr, size_t len, uint32_t mode);
double bem_sum_f64(const double *ptr, size_t len, uint32_t mode);

/* tanh_f32(dot_StrictSep(weights, inputs) + bias). */
float bem_deterministic_layer_f32(const float *weights, const float *inputs,
                                  size_t len, float bias);

/* Scalar multiply-add primitives.
 * bem_mul_add_sep_f32:   round(round(a*b) + c)  (no FMA contraction)
 * bem_mul_add_fused_f32: round(exact(a*b + c))  (single rounding)   */
float bem_mul_add_sep_f32(float a, float b, float c);
float bem_mul_add_fused_f32(float a, float b, float c);

/* ---- Matrix kernels ------------------------------------------------ */
/* Row-major GEMM/GEMV via the deterministic fixed-tree reduction.
 * `out` must hold m*n (gemm) or rows (gemv) elements.
 * Returns BEM_OK on success, BEM_ERR_INVALID on bad arguments. */
int32_t bem_gemm_f32(const float *a, const float *b, size_t m, size_t k,
                     size_t n, uint32_t mode, float *out);
int32_t bem_gemm_f64(const double *a, const double *b, size_t m, size_t k,
                     size_t n, uint32_t mode, double *out);
int32_t bem_gemv_f32(const float *a, const float *x, size_t rows, size_t cols,
                     uint32_t mode, float *out);
int32_t bem_gemv_f64(const double *a, const double *x, size_t rows, size_t cols,
                     uint32_t mode, double *out);

/* ---- Elementary functions (f32) ------------------------------------ */
/* Self-contained double-double implementations; no host libm is
 * consulted, so results are bit-identical everywhere. NaN inputs
 * propagate as NaN; infinities follow IEEE semantics. */
float bem_exp_f32(float x);
float bem_exp2_f32(float x);
float bem_expm1_f32(float x);
float bem_ln_f32(float x);
float bem_log2_f32(float x);
float bem_sin_f32(float x);
float bem_cos_f32(float x);
float bem_tanh_f32(float x);
float bem_erf_f32(float x);
float bem_sqrt_f32(float x);
float bem_pow_f32(float x, float y);
/* log1p and the scalar ML activations. Every threshold is a fixed
 * constant (see bem-elem activate.rs): sigmoid saturates at +40 / -750,
 * softplus is linear for x >= 40, gelu is the erf form
 * 0.5*x*(1+erf(x/sqrt(2))) — not the tanh approximation. f32 is one
 * cast of the f64 result. */
float bem_log1p_f32(float x);
float bem_sigmoid_f32(float x);
float bem_log_sigmoid_f32(float x);
float bem_softplus_f32(float x);
float bem_silu_f32(float x);
float bem_gelu_f32(float x);

/* ---- Elementary functions (f64) ------------------------------------ */
double bem_exp_f64(double x);
double bem_exp2_f64(double x);
double bem_expm1_f64(double x);
double bem_ln_f64(double x);
double bem_log2_f64(double x);
double bem_sin_f64(double x);
double bem_cos_f64(double x);
double bem_tanh_f64(double x);
double bem_erf_f64(double x);
double bem_sqrt_f64(double x);
double bem_pow_f64(double x, double y);
double bem_log1p_f64(double x);
double bem_sigmoid_f64(double x);
double bem_log_sigmoid_f64(double x);
double bem_softplus_f64(double x);
double bem_silu_f64(double x);
double bem_gelu_f64(double x);

/* ---- logsumexp / softmax / log_softmax ---------------------------- */
/* Fixed 64-leaf reduction of shifted exponentials, accumulated in
 * double-double and rounded once. f32 is one cast of that f64 result
 * (an f32 NaN payload is preserved; a manufactured NaN is the quiet
 * payload 0x7fc00000). logsumexp: NULL with n > 0 returns NaN; n == 0
 * returns -inf and does not dereference. softmax / log_softmax return
 * BEM_OK or BEM_ERR_INVALID and leave `out` untouched on failure.
 * n == 0 succeeds without dereferencing. `out` may alias `x`.
 * Empty -> logsumexp -inf. Any NaN -> that first payload. Any +inf
 * (no NaN) -> logsumexp +inf, softmax 1/k on those positions and +0
 * elsewhere, log_softmax -inf on finite inputs and a canonical NaN
 * on non-finite inputs. All -inf -> logsumexp -inf, softmax and
 * log_softmax canonical NaN. */
float bem_logsumexp_f32(const float *x, size_t n);
double bem_logsumexp_f64(const double *x, size_t n);
int32_t bem_softmax_f32(const float *x, float *out, size_t n);
int32_t bem_softmax_f64(const double *x, double *out, size_t n);
int32_t bem_log_softmax_f32(const float *x, float *out, size_t n);
int32_t bem_log_softmax_f64(const double *x, double *out, size_t n);

/* ---- In-place elementwise buffers ---------------------------------- */
/* Apply the named function elementwise in place over `len` elements;
 * NULL is accepted only when len == 0. */
void bem_exp_f32_buf(float *ptr, size_t len);
void bem_tanh_f32_buf(float *ptr, size_t len);
void bem_sin_f32_buf(float *ptr, size_t len);
void bem_cos_f32_buf(float *ptr, size_t len);
void bem_ln_f32_buf(float *ptr, size_t len);
void bem_exp_f64_buf(double *ptr, size_t len);
void bem_tanh_f64_buf(double *ptr, size_t len);
void bem_sin_f64_buf(double *ptr, size_t len);
void bem_cos_f64_buf(double *ptr, size_t len);
void bem_ln_f64_buf(double *ptr, size_t len);
void bem_erf_f64_buf(double *ptr, size_t len);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BEM_H */
