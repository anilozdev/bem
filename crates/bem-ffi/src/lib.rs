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
}
