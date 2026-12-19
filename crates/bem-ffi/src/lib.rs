//! `bem-ffi`: zero-copy C-ABI bridge (layer 3).
//!
//! The crate builds `bem.dll` / `libbem.so` / `libbem.dylib`. Callers
//! pass raw pointers to contiguous `f32`/`f64` buffers (e.g. NumPy
//! `ndarray.ctypes.data` or PyTorch `Tensor.data_ptr()`); nothing is
//! copied. This is the one crate allowed `unsafe` code, confined to
//! converting caller pointers into slices.
//!
//! Pointer contract: for `len > 0` the pointer must be non-null,
//! correctly aligned, and valid for reads (or reads+writes for the
//! in-place buffer functions) of `len` elements for the call duration.
//! A null pointer with `len > 0`, or an unknown reduction-mode id,
//! yields NaN rather than UB. `len == 0` never dereferences the pointer.
//!
//! Reduction mode ids: `0` = StrictSep, `1` = StrictFma.

#![allow(clippy::missing_safety_doc)]

mod gemm;

use bem_core::{dot_product_f32, dot_product_f64, sum_f32, sum_f64, ReductionMode};

/// ABI version encoded as `major * 10000 + minor * 100 + patch` (here 1).
#[no_mangle]
pub extern "C" fn bem_abi_version() -> u32 {
    1
}

pub(crate) fn mode(id: u32) -> Option<ReductionMode> {
    match id {
        0 => Some(ReductionMode::StrictSep),
        1 => Some(ReductionMode::StrictFma),
        _ => None,
    }
}

/// # Safety
/// See crate-level pointer contract.
pub(crate) unsafe fn slice_f32<'a>(ptr: *const f32, len: usize) -> Option<&'a [f32]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// # Safety
/// See crate-level pointer contract.
pub(crate) unsafe fn slice_f64<'a>(ptr: *const f64, len: usize) -> Option<&'a [f64]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// # Safety
/// See crate-level pointer contract.
pub(crate) unsafe fn slice_mut_f32<'a>(ptr: *mut f32, len: usize) -> Option<&'a mut [f32]> {
    if len == 0 {
        return Some(&mut []);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

/// # Safety
/// See crate-level pointer contract.
pub(crate) unsafe fn slice_mut_f64<'a>(ptr: *mut f64, len: usize) -> Option<&'a mut [f64]> {
    if len == 0 {
        return Some(&mut []);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

#[no_mangle]
pub unsafe extern "C" fn bem_dot_f32(
    a: *const f32,
    b: *const f32,
    len: usize,
    mode_id: u32,
) -> f32 {
    let (Some(m), Some(sa), Some(sb)) = (mode(mode_id), unsafe { slice_f32(a, len) }, unsafe {
        slice_f32(b, len)
    }) else {
        return f32::NAN;
    };
    dot_product_f32(sa, sb, m)
}

#[no_mangle]
pub unsafe extern "C" fn bem_dot_f64(
    a: *const f64,
    b: *const f64,
    len: usize,
    mode_id: u32,
) -> f64 {
    let (Some(m), Some(sa), Some(sb)) = (mode(mode_id), unsafe { slice_f64(a, len) }, unsafe {
        slice_f64(b, len)
    }) else {
        return f64::NAN;
    };
    dot_product_f64(sa, sb, m)
}

#[no_mangle]
pub unsafe extern "C" fn bem_sum_f32(ptr: *const f32, len: usize, mode_id: u32) -> f32 {
    let (Some(m), Some(s)) = (mode(mode_id), unsafe { slice_f32(ptr, len) }) else {
        return f32::NAN;
    };
    sum_f32(s, m)
}

#[no_mangle]
pub unsafe extern "C" fn bem_sum_f64(ptr: *const f64, len: usize, mode_id: u32) -> f64 {
    let (Some(m), Some(s)) = (mode(mode_id), unsafe { slice_f64(ptr, len) }) else {
        return f64::NAN;
    };
    sum_f64(s, m)
}

/// The plan §5 example kernel: `tanh_f32(dot_StrictSep(w, x) + bias)`.
///
/// # Safety
/// See crate-level pointer contract.
#[no_mangle]
pub unsafe extern "C" fn bem_deterministic_layer_f32(
    weights: *const f32,
    inputs: *const f32,
    len: usize,
    bias: f32,
) -> f32 {
    let (Some(w), Some(x)) = (unsafe { slice_f32(weights, len) }, unsafe {
        slice_f32(inputs, len)
    }) else {
        return f32::NAN;
    };
    let acc = dot_product_f32(w, x, ReductionMode::StrictSep);
    bem_elem::tanh_f32(acc + bias)
}

#[no_mangle]
pub extern "C" fn bem_mul_add_sep_f32(a: f32, b: f32, c: f32) -> f32 {
    bem_core::mul_add_sep_f32(a, b, c)
}

#[no_mangle]
pub extern "C" fn bem_mul_add_fused_f32(a: f32, b: f32, c: f32) -> f32 {
    bem_core::mul_add_fused_f32(a, b, c)
}

macro_rules! scalar_f32 {
    ($name:ident, $bem_name:ident) => {
        #[no_mangle]
        pub extern "C" fn $bem_name(x: f32) -> f32 {
            bem_elem::$name(x)
        }
    };
}

macro_rules! scalar_f64 {
    ($name:ident, $bem_name:ident) => {
        #[no_mangle]
        pub extern "C" fn $bem_name(x: f64) -> f64 {
            bem_elem::$name(x)
        }
    };
}

scalar_f32!(exp_f32, bem_exp_f32);
scalar_f32!(exp2_f32, bem_exp2_f32);
scalar_f32!(expm1_f32, bem_expm1_f32);
scalar_f32!(ln_f32, bem_ln_f32);
scalar_f32!(log2_f32, bem_log2_f32);
scalar_f32!(sin_f32, bem_sin_f32);
scalar_f32!(cos_f32, bem_cos_f32);
scalar_f32!(tanh_f32, bem_tanh_f32);
scalar_f32!(erf_f32, bem_erf_f32);
scalar_f32!(sqrt_f32, bem_sqrt_f32);
scalar_f32!(log1p_f32, bem_log1p_f32);
scalar_f32!(sigmoid_f32, bem_sigmoid_f32);
scalar_f32!(log_sigmoid_f32, bem_log_sigmoid_f32);
scalar_f32!(softplus_f32, bem_softplus_f32);
scalar_f32!(silu_f32, bem_silu_f32);
scalar_f32!(gelu_f32, bem_gelu_f32);

scalar_f64!(exp_f64, bem_exp_f64);
scalar_f64!(exp2_f64, bem_exp2_f64);
scalar_f64!(expm1_f64, bem_expm1_f64);
scalar_f64!(ln_f64, bem_ln_f64);
scalar_f64!(log2_f64, bem_log2_f64);
scalar_f64!(sin_f64, bem_sin_f64);
scalar_f64!(cos_f64, bem_cos_f64);
scalar_f64!(tanh_f64, bem_tanh_f64);
scalar_f64!(erf_f64, bem_erf_f64);
scalar_f64!(sqrt_f64, bem_sqrt_f64);
scalar_f64!(log1p_f64, bem_log1p_f64);
scalar_f64!(sigmoid_f64, bem_sigmoid_f64);
scalar_f64!(log_sigmoid_f64, bem_log_sigmoid_f64);
scalar_f64!(softplus_f64, bem_softplus_f64);
scalar_f64!(silu_f64, bem_silu_f64);
scalar_f64!(gelu_f64, bem_gelu_f64);

/// `logsumexp` over `n` f64 values. NULL with `n > 0` returns NaN.
/// `n == 0` returns `-inf` and does not dereference `x`.
///
/// # Safety
/// See crate-level pointer contract.
#[no_mangle]
pub unsafe extern "C" fn bem_logsumexp_f64(x: *const f64, n: usize) -> f64 {
    match unsafe { slice_f64(x, n) } {
        Some(s) => bem_elem::logsumexp_f64(s),
        None => f64::NAN,
    }
}

/// `logsumexp` over `n` f32 values. NULL with `n > 0` returns NaN.
/// `n == 0` returns `-inf` and does not dereference `x`.
///
/// # Safety
/// See crate-level pointer contract.
#[no_mangle]
pub unsafe extern "C" fn bem_logsumexp_f32(x: *const f32, n: usize) -> f32 {
    match unsafe { slice_f32(x, n) } {
        Some(s) => bem_elem::logsumexp_f32(s),
        None => f32::NAN,
    }
}

/// Softmax into `out`. Returns 0 on success and 1 on invalid arguments
/// (NULL with `n > 0`), leaving `out` untouched. `n == 0` succeeds
/// without dereferencing either pointer. `out` may alias `x`.
///
/// # Safety
/// See crate-level pointer contract.
#[no_mangle]
pub unsafe extern "C" fn bem_softmax_f64(x: *const f64, out: *mut f64, n: usize) -> i32 {
    let (Some(xs), Some(ys)) = (unsafe { slice_f64(x, n) }, unsafe { slice_mut_f64(out, n) })
    else {
        return 1;
    };
    bem_elem::softmax_f64(xs, ys);
    0
}

/// f32 [`bem_softmax_f64`].
///
/// # Safety
/// See crate-level pointer contract.
#[no_mangle]
pub unsafe extern "C" fn bem_softmax_f32(x: *const f32, out: *mut f32, n: usize) -> i32 {
    let (Some(xs), Some(ys)) = (unsafe { slice_f32(x, n) }, unsafe { slice_mut_f32(out, n) })
    else {
        return 1;
    };
    bem_elem::softmax_f32(xs, ys);
    0
}

/// Log-softmax into `out`. Same status convention as [`bem_softmax_f64`].
///
/// # Safety
/// See crate-level pointer contract.
#[no_mangle]
pub unsafe extern "C" fn bem_log_softmax_f64(x: *const f64, out: *mut f64, n: usize) -> i32 {
    let (Some(xs), Some(ys)) = (unsafe { slice_f64(x, n) }, unsafe { slice_mut_f64(out, n) })
    else {
        return 1;
    };
    bem_elem::log_softmax_f64(xs, ys);
    0
}

/// f32 [`bem_log_softmax_f64`].
///
/// # Safety
/// See crate-level pointer contract.
#[no_mangle]
pub unsafe extern "C" fn bem_log_softmax_f32(x: *const f32, out: *mut f32, n: usize) -> i32 {
    let (Some(xs), Some(ys)) = (unsafe { slice_f32(x, n) }, unsafe { slice_mut_f32(out, n) })
    else {
        return 1;
    };
    bem_elem::log_softmax_f32(xs, ys);
    0
}

#[no_mangle]
pub extern "C" fn bem_pow_f32(x: f32, y: f32) -> f32 {
    bem_elem::pow_f32(x, y)
}

#[no_mangle]
pub extern "C" fn bem_pow_f64(x: f64, y: f64) -> f64 {
    bem_elem::pow_f64(x, y)
}

macro_rules! buf_f32 {
    ($bem_name:ident, $f:ident) => {
        /// In-place elementwise application over `len` f32 values.
        ///
        /// # Safety
        /// See crate-level pointer contract.
        #[no_mangle]
        pub unsafe extern "C" fn $bem_name(ptr: *mut f32, len: usize) {
            if let Some(s) = unsafe { slice_mut_f32(ptr, len) } {
                for v in s.iter_mut() {
                    *v = bem_elem::$f(*v);
                }
            }
        }
    };
}

macro_rules! buf_f64 {
    ($bem_name:ident, $f:ident) => {
        /// In-place elementwise application over `len` f64 values.
        ///
        /// # Safety
        /// See crate-level pointer contract.
        #[no_mangle]
        pub unsafe extern "C" fn $bem_name(ptr: *mut f64, len: usize) {
            if let Some(s) = unsafe { slice_mut_f64(ptr, len) } {
                for v in s.iter_mut() {
                    *v = bem_elem::$f(*v);
                }
            }
        }
    };
}

buf_f32!(bem_exp_f32_buf, exp_f32);
buf_f32!(bem_tanh_f32_buf, tanh_f32);
buf_f32!(bem_sin_f32_buf, sin_f32);
buf_f32!(bem_cos_f32_buf, cos_f32);
buf_f32!(bem_ln_f32_buf, ln_f32);
// bem_exp_f64_buf / bem_ln_f64_buf / bem_erf_f64_buf are defined in
// gemm.rs via the batch kernels.
buf_f64!(bem_tanh_f64_buf, tanh_f64);
// bem_sin_f64_buf / bem_cos_f64_buf defined in gemm.rs (batch).
// bem_ln_f64_buf defined in gemm.rs (batch).

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_via_ffi() {
        let a = [1.0f32, 2.0, 3.0];
        let b = [4.0f32, 5.0, 6.0];
        let r = unsafe { bem_dot_f32(a.as_ptr(), b.as_ptr(), 3, 0) };
        assert_eq!(r, 32.0);
        assert!(unsafe { bem_dot_f32(std::ptr::null(), b.as_ptr(), 3, 0) }.is_nan());
        assert_eq!(
            unsafe { bem_dot_f32(std::ptr::null(), std::ptr::null(), 0, 0) },
            0.0
        );
        assert!(unsafe { bem_dot_f32(a.as_ptr(), b.as_ptr(), 3, 99) }.is_nan());
    }

    #[test]
    fn layer_and_scalars() {
        let w = [1.0f32, 0.0];
        let x = [0.5f32, 100.0];
        let r = unsafe { bem_deterministic_layer_f32(w.as_ptr(), x.as_ptr(), 2, 0.0) };
        assert_eq!(r.to_bits(), bem_elem::tanh_f32(0.5).to_bits());
        assert_eq!(
            bem_tanh_f32(0.5).to_bits(),
            bem_elem::tanh_f32(0.5).to_bits()
        );
        assert_eq!(bem_exp_f64(1.0).to_bits(), bem_elem::exp_f64(1.0).to_bits());
    }

    #[test]
    fn buf_in_place() {
        let mut buf = [0.0f32, 1.0, -1.0];
        unsafe { bem_sin_f32_buf(buf.as_mut_ptr(), buf.len()) };
        assert_eq!(buf[0].to_bits(), 0.0f32.to_bits());
        assert!((buf[1] - 1.0f32.sin()).abs() < 1e-7);
        // Null with len 0 must not crash; null with len > 0 is a no-op.
        unsafe { bem_sin_f32_buf(std::ptr::null_mut(), 0) };
        unsafe { bem_sin_f32_buf(std::ptr::null_mut(), 3) };
    }

    #[test]
    fn softmax_ffi_null_empty_and_alias() {
        assert!(unsafe { bem_logsumexp_f64(std::ptr::null(), 4) }.is_nan());
        assert!(unsafe { bem_logsumexp_f32(std::ptr::null(), 2) }.is_nan());
        assert_eq!(
            unsafe { bem_logsumexp_f64(std::ptr::null(), 0) }.to_bits(),
            f64::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            unsafe { bem_logsumexp_f32(std::ptr::null(), 0) }.to_bits(),
            f32::NEG_INFINITY.to_bits()
        );
        assert_eq!(
            unsafe { bem_softmax_f64(std::ptr::null(), std::ptr::null_mut(), 3) },
            1
        );
        assert_eq!(
            unsafe { bem_log_softmax_f32(std::ptr::null(), std::ptr::null_mut(), 1) },
            1
        );
        assert_eq!(
            unsafe { bem_softmax_f64(std::ptr::null(), std::ptr::null_mut(), 0) },
            0
        );

        let mut buf = [1.0f64, 2.0, 3.0];
        let mut expect = [0.0; 3];
        bem_elem::softmax_f64(&buf, &mut expect);
        let rc = unsafe { bem_softmax_f64(buf.as_ptr(), buf.as_mut_ptr(), buf.len()) };
        assert_eq!(rc, 0);
        for (got, want) in buf.iter().zip(expect.iter()) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        let mut ls_buf = [1.0f64, 2.0, 3.0];
        let mut ls_expect_small = [0.0; 3];
        bem_elem::log_softmax_f64(&ls_buf, &mut ls_expect_small);
        let rc = unsafe { bem_log_softmax_f64(ls_buf.as_ptr(), ls_buf.as_mut_ptr(), ls_buf.len()) };
        assert_eq!(rc, 0);
        for (got, want) in ls_buf.iter().zip(ls_expect_small.iter()) {
            assert_eq!(got.to_bits(), want.to_bits());
        }

        let mut infs: Vec<f64> = vec![1.0; 70];
        infs[0] = f64::INFINITY;
        infs[64] = f64::INFINITY;
        infs[10] = f64::NEG_INFINITY;
        let mut sm_expect = vec![0.0; infs.len()];
        let mut ls_expect = vec![0.0; infs.len()];
        bem_elem::softmax_f64(&infs, &mut sm_expect);
        bem_elem::log_softmax_f64(&infs, &mut ls_expect);
        let mut sm_alias = infs.clone();
        let mut ls_alias = infs.clone();
        assert_eq!(
            unsafe { bem_softmax_f64(sm_alias.as_ptr(), sm_alias.as_mut_ptr(), sm_alias.len()) },
            0
        );
        assert_eq!(
            unsafe {
                bem_log_softmax_f64(ls_alias.as_ptr(), ls_alias.as_mut_ptr(), ls_alias.len())
            },
            0
        );
        for i in 0..infs.len() {
            assert_eq!(sm_alias[i].to_bits(), sm_expect[i].to_bits(), "sm i={i}");
            assert_eq!(ls_alias[i].to_bits(), ls_expect[i].to_bits(), "ls i={i}");
        }
        let infs32: Vec<f32> = infs.iter().map(|v| *v as f32).collect();
        let mut sm32_expect = vec![0.0f32; infs32.len()];
        let mut ls32_expect = vec![0.0f32; infs32.len()];
        bem_elem::softmax_f32(&infs32, &mut sm32_expect);
        bem_elem::log_softmax_f32(&infs32, &mut ls32_expect);
        let mut sm32_alias = infs32.clone();
        let mut ls32_alias = infs32.clone();
        assert_eq!(
            unsafe {
                bem_softmax_f32(
                    sm32_alias.as_ptr(),
                    sm32_alias.as_mut_ptr(),
                    sm32_alias.len(),
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                bem_log_softmax_f32(
                    ls32_alias.as_ptr(),
                    ls32_alias.as_mut_ptr(),
                    ls32_alias.len(),
                )
            },
            0
        );
        for i in 0..infs32.len() {
            assert_eq!(
                sm32_alias[i].to_bits(),
                sm32_expect[i].to_bits(),
                "sm32 i={i}"
            );
            assert_eq!(
                ls32_alias[i].to_bits(),
                ls32_expect[i].to_bits(),
                "ls32 i={i}"
            );
        }
        let x = [0.0f32, 0.0];
        let mut out = [0.0f32; 2];
        assert_eq!(
            unsafe { bem_softmax_f32(x.as_ptr(), out.as_mut_ptr(), 2) },
            0
        );
        assert_eq!(out[0].to_bits(), 0.5f32.to_bits());
        assert_eq!(out[1].to_bits(), 0.5f32.to_bits());
        assert_eq!(
            unsafe { bem_logsumexp_f32(x.as_ptr(), 2) }.to_bits(),
            bem_elem::logsumexp_f32(&x).to_bits()
        );
    }
}
