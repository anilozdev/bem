//! GEMV/GEMM exports for the C ABI.
//!
//! Unlike the scalar/dot entry points (which surface errors as NaN),
//! these return an `int32_t` status: `0` on success, `1` on invalid
//! argument (null buffer for a non-empty extent, unknown reduction
//! mode, or dimension overflow). On failure `out` is left untouched.

use crate::{mode, slice_f32, slice_f64, slice_mut_f32, slice_mut_f64};
use bem_core::{gemm_f32_mode, gemm_f64_mode, gemv_f32_mode, gemv_f64_mode};

fn checked_product(a: usize, b: usize) -> Option<usize> {
    a.checked_mul(b)
}

/// `out = A * B` for f32 (`a` is `m x k`, `b` is `k x n`, `out` is
/// `m x n`, all row-major contiguous). See module docs for status codes.
///
/// # Safety
/// Crate-level pointer contract, plus each extent's length must match
/// the declared dimensions.
#[no_mangle]
pub unsafe extern "C" fn bem_gemm_f32(
    a: *const f32,
    b: *const f32,
    m: usize,
    k: usize,
    n: usize,
    mode_id: u32,
    out: *mut f32,
) -> i32 {
    let (Some(mode), Some(mk), Some(kn), Some(mn)) = (
        mode(mode_id),
        checked_product(m, k),
        checked_product(k, n),
        checked_product(m, n),
    ) else {
        return 1;
    };
    if mn == 0 {
        return 0; // no output elements: inputs are never accessed
    }
    let (Some(av), Some(bv), Some(ov)) = (
        unsafe { slice_f32(a, mk) },
        unsafe { slice_f32(b, kn) },
        unsafe { slice_mut_f32(out, mn) },
    ) else {
        return 1;
    };
    let result = gemm_f32_mode(av, bv, m, k, n, mode);
    ov.iter_mut().zip(result.iter()).for_each(|(o, v)| *o = *v);
    0
}

/// `out = A * B` for f64. See [`bem_gemm_f32`].
///
/// # Safety
/// Crate-level pointer contract, plus matching extents.
#[no_mangle]
pub unsafe extern "C" fn bem_gemm_f64(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    mode_id: u32,
    out: *mut f64,
) -> i32 {
    let (Some(mode), Some(mk), Some(kn), Some(mn)) = (
        mode(mode_id),
        checked_product(m, k),
        checked_product(k, n),
        checked_product(m, n),
    ) else {
        return 1;
    };
    if mn == 0 {
        return 0; // no output elements: inputs are never accessed
    }
    let (Some(av), Some(bv), Some(ov)) = (
        unsafe { slice_f64(a, mk) },
        unsafe { slice_f64(b, kn) },
        unsafe { slice_mut_f64(out, mn) },
    ) else {
        return 1;
    };
    let result = gemm_f64_mode(av, bv, m, k, n, mode);
    ov.iter_mut().zip(result.iter()).for_each(|(o, v)| *o = *v);
    0
}

/// `out = A * x` for f32 (`a` is `rows x cols`). See module docs.
///
/// # Safety
/// Crate-level pointer contract, plus matching extents.
#[no_mangle]
pub unsafe extern "C" fn bem_gemv_f32(
    a: *const f32,
    x: *const f32,
    rows: usize,
    cols: usize,
    mode_id: u32,
    out: *mut f32,
) -> i32 {
    let (Some(mode), Some(rc)) = (mode(mode_id), checked_product(rows, cols)) else {
        return 1;
    };
    if rows == 0 {
        return 0;
    }
    let (Some(av), Some(xv), Some(ov)) = (
        unsafe { slice_f32(a, rc) },
        unsafe { slice_f32(x, cols) },
        unsafe { slice_mut_f32(out, rows) },
    ) else {
        return 1;
    };
    let result = gemv_f32_mode(av, xv, rows, cols, mode);
    ov.iter_mut().zip(result.iter()).for_each(|(o, v)| *o = *v);
    0
}

/// `out = A * x` for f64. See [`bem_gemv_f32`].
///
/// # Safety
/// Crate-level pointer contract, plus matching extents.
#[no_mangle]
pub unsafe extern "C" fn bem_gemv_f64(
    a: *const f64,
    x: *const f64,
    rows: usize,
    cols: usize,
    mode_id: u32,
    out: *mut f64,
) -> i32 {
    let (Some(mode), Some(rc)) = (mode(mode_id), checked_product(rows, cols)) else {
        return 1;
    };
    if rows == 0 {
        return 0;
    }
    let (Some(av), Some(xv), Some(ov)) = (
        unsafe { slice_f64(a, rc) },
        unsafe { slice_f64(x, cols) },
        unsafe { slice_mut_f64(out, rows) },
    ) else {
        return 1;
    };
    let result = gemv_f64_mode(av, xv, rows, cols, mode);
    ov.iter_mut().zip(result.iter()).for_each(|(o, v)| *o = *v);
    0
}

fn batch_buf(ptr: *mut f64, len: usize, batch: fn(&[f64], &mut [f64])) {
    if let Some(slice) = unsafe { slice_mut_f64(ptr, len) } {
        let (full, rem) = slice.as_chunks_mut::<4>();
        for chunk in full.iter_mut() {
            let mut inp = [0.0f64; 4];
            for (slot, v) in inp.iter_mut().zip(chunk.iter()) {
                *slot = *v;
            }
            batch(&inp, chunk.as_mut_slice());
        }
        let inp: Vec<f64> = rem.to_vec();
        batch(&inp, rem);
    }
}

/// In-place batch `exp` over `len` f64 values (interleaved
/// four-wide kernel; bit-identical to per-element `bem_exp_f64`).
///
/// # Safety
/// Crate-level pointer contract.
#[no_mangle]
pub unsafe extern "C" fn bem_exp_f64_buf(ptr: *mut f64, len: usize) {
    batch_buf(ptr, len, bem_elem::exp_f64_batch);
}

/// In-place batch `sin` over `len` f64 values.
///
/// # Safety
/// Crate-level pointer contract.
#[no_mangle]
pub unsafe extern "C" fn bem_sin_f64_buf(ptr: *mut f64, len: usize) {
    batch_buf(ptr, len, bem_elem::sin_f64_batch);
}

/// In-place batch `cos` over `len` f64 values.
///
/// # Safety
/// Crate-level pointer contract.
#[no_mangle]
pub unsafe extern "C" fn bem_cos_f64_buf(ptr: *mut f64, len: usize) {
    batch_buf(ptr, len, bem_elem::cos_f64_batch);
}

/// In-place batch `ln` over `len` f64 values.
///
/// # Safety
/// Crate-level pointer contract.
#[no_mangle]
pub unsafe extern "C" fn bem_ln_f64_buf(ptr: *mut f64, len: usize) {
    batch_buf(ptr, len, bem_elem::ln_f64_batch);
}

/// In-place batch `erf` over `len` f64 values.
///
/// # Safety
/// Crate-level pointer contract.
#[no_mangle]
pub unsafe extern "C" fn bem_erf_f64_buf(ptr: *mut f64, len: usize) {
    batch_buf(ptr, len, bem_elem::erf_f64_batch);
}

#[cfg(test)]
mod tests {
    use super::*;
    use bem_core::ReductionMode;

    #[test]
    fn gemm_status_and_values() {
        // 2x3 @ 3x2 with exactly-representable values.
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0f32; 4];
        let rc = unsafe { bem_gemm_f32(a.as_ptr(), b.as_ptr(), 2, 3, 2, 0, out.as_mut_ptr()) };
        assert_eq!(rc, 0);
        assert_eq!(out, [58.0, 64.0, 139.0, 154.0]);
        // Unknown mode / null out / overflowing dims fail and leave out.
        assert_eq!(
            unsafe { bem_gemm_f32(a.as_ptr(), b.as_ptr(), 2, 3, 2, 99, out.as_mut_ptr()) },
            1
        );
        assert_eq!(out, [58.0, 64.0, 139.0, 154.0]);
        assert_eq!(
            unsafe { bem_gemm_f32(a.as_ptr(), b.as_ptr(), 2, 3, 2, 0, std::ptr::null_mut()) },
            1
        );
        assert_eq!(
            unsafe {
                bem_gemm_f32(
                    a.as_ptr(),
                    b.as_ptr(),
                    usize::MAX,
                    2,
                    2,
                    0,
                    out.as_mut_ptr(),
                )
            },
            1
        );
        // Zero-sized dimensions succeed without dereferencing pointers.
        assert_eq!(
            unsafe {
                bem_gemm_f32(
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    3,
                    2,
                    1,
                    std::ptr::null_mut(),
                )
            },
            0
        );
    }

    #[test]
    fn exp_buf_batch_matches_scalar() {
        let mut buf: Vec<f64> = (-20i32..20).map(|i| i as f64 * 0.37).collect();
        buf.push(709.0);
        buf.push(-709.0);
        let want: Vec<u64> = buf
            .iter()
            .map(|x| bem_elem::exp_f64(*x).to_bits())
            .collect();
        unsafe { bem_exp_f64_buf(buf.as_mut_ptr(), buf.len()) };
        assert!(buf.iter().zip(want.iter()).all(|(x, w)| x.to_bits() == *w));
    }

    #[test]
    fn gemv_and_f64_paths() {
        let a = [1.0f64, 2.0, 3.0, 4.0];
        let x = [5.0f64, 6.0];
        let mut out = [0.0f64; 2];
        assert_eq!(
            unsafe { bem_gemv_f64(a.as_ptr(), x.as_ptr(), 2, 2, 0, out.as_mut_ptr()) },
            0
        );
        assert_eq!(out, [17.0, 39.0]);
        let want = bem_core::gemm_f64(&a, &a, 2, 2, 2);
        let mut out2 = [0.0f64; 4];
        assert_eq!(
            unsafe { bem_gemm_f64(a.as_ptr(), a.as_ptr(), 2, 2, 2, 1, out2.as_mut_ptr(),) },
            0
        );
        assert!(out2
            .iter()
            .zip(want.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits()));
        let _ = ReductionMode::StrictSep;
    }
}
