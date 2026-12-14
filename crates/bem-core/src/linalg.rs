//! Deterministic matrix kernels.
//!
//! GEMM transposes `B` once into a contiguous `Bᵀ` buffer and computes
//! every output cell as the dot product of two contiguous rows (one
//! row of `A` and one row of `Bᵀ`) using the shared fixed-topology reduction with a
//! reusable scratch buffer (see `scratch.rs`): the inner loop performs
//! zero heap allocations and never touches strided columns of `B`.
//! Accumulation order per cell is exactly the `dot_product` order, so
//! results are bit-identical to the previous tiled/indexed kernel.
//! Matrices are row-major. No direct slice indexing anywhere below.

use crate::reduce::Red;
use crate::scratch::{dot_with_scratch, ReductionScratch};
use crate::ReductionMode;

fn check_len(actual: usize, expected: usize, name: &str) {
    assert_eq!(actual, expected, "{name} length mismatch");
}

/// Transpose row-major `k x n` matrix `b` into row-major `n x k` `b_t`
/// (element (p, j) of `b` becomes element (j, p) of `b_t`), iterator-only.
/// Callers guarantee `k`, `n > 0` when the result is used.
fn transpose_b<T: Red>(b: &[T], k: usize, n: usize) -> Vec<T> {
    let mut b_t = vec![T::zero(); n * k];
    for (p, b_row) in b.chunks_exact(n).enumerate() {
        for (bt_row, &value) in b_t.chunks_exact_mut(k).zip(b_row.iter()) {
            if let Some(slot) = bt_row.get_mut(p) {
                *slot = value;
            }
        }
    }
    b_t
}

/// Pack full 16-column blocks of row-major `k x n` matrix `b` into
/// blocked layout `[block][t][cell]` (element `t·16+c` of a block is
/// `b[t][block·16+c]`), for `gemm_row_block16`. Only complete
/// 16-column blocks are packed; the caller handles the remainder
/// columns through the transposed layout.
fn blocked_b16<T: Red>(b: &[T], k: usize, n: usize) -> Vec<T> {
    let nblocks = n / 16;
    // Append segments in blocked order directly (single write
    // pass; every element is written exactly once).
    let mut blocked = Vec::with_capacity(nblocks * k * 16);
    for blk in 0..nblocks {
        for b_row in b.chunks_exact(n) {
            let seg = b_row.get(blk * 16..blk * 16 + 16).unwrap_or(&[]);
            blocked.extend_from_slice(seg);
        }
    }
    blocked
}

fn gemm_impl<T: Red>(
    a: &[T],
    b: &[T],
    m: usize,
    k: usize,
    n: usize,
    mode: ReductionMode,
) -> Vec<T> {
    check_len(a.len(), m * k, "gemm left matrix");
    check_len(b.len(), k * n, "gemm right matrix");
    if m == 0 || n == 0 {
        return Vec::new();
    }
    if k == 0 {
        return vec![T::zero(); m * n];
    }
    // The width-4 SLP kernel wins on baseline (SSE2-class) targets;
    // with AVX2/AVX-512 available the width-16 blocked kernel packs
    // sixteen cells per register row. Both paths (and the per-cell
    // fallback for remainders) are bit-identical; this only chooses
    // codegen shape. On a baseline build the choice is made from the
    // cached CPU tier (`dispatch`); native builds fold it to a constant.
    let wide = crate::dispatch::use_wide_gemm();
    let use_block4 = !wide;
    let use_block16 = wide && n >= 16;
    let has_remainder = !use_block16 || !n.is_multiple_of(16);
    let b_t = if has_remainder {
        transpose_b(b, k, n)
    } else {
        Vec::new()
    };
    let blocked = if use_block16 {
        blocked_b16(b, k, n)
    } else {
        Vec::new()
    };
    let mut c = vec![T::zero(); m * n];
    let mut scratches: [ReductionScratch<T>; 4] = std::array::from_fn(|_| ReductionScratch::new());
    let mut scratches16: [ReductionScratch<T>; 16] =
        std::array::from_fn(|_| ReductionScratch::new());
    for (a_row, c_row) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        let mut col = 0usize;
        if use_block16 {
            let mut blk = 0usize;
            while col + 16 <= n {
                let bt_block = blocked.get(blk * k * 16..(blk + 1) * k * 16).unwrap_or(&[]);
                if let Some(c_block) = c_row.get_mut(col..col + 16) {
                    crate::gemm_block::gemm_row_block16_dispatch(
                        a_row,
                        bt_block,
                        c_block,
                        &mut scratches16,
                        k,
                        mode,
                    );
                }
                col += 16;
                blk += 1;
            }
        }
        while col + 4 <= n {
            if use_block4 {
                let bt_block = b_t.get(col * k..(col + 4) * k).unwrap_or(&[]);
                if let Some(c_block) = c_row.get_mut(col..col + 4) {
                    crate::gemm_block::gemm_row_block4(
                        a_row,
                        bt_block,
                        c_block,
                        &mut scratches,
                        k,
                        mode,
                    );
                }
            } else if let Some(scratch0) = scratches.first_mut() {
                for (bt_row, cell) in b_t
                    .chunks_exact(k)
                    .skip(col)
                    .take(4)
                    .zip(c_row.iter_mut().skip(col).take(4))
                {
                    *cell = dot_with_scratch(a_row, bt_row, mode, scratch0);
                }
            }
            col += 4;
        }
        for (bt_row, cell) in b_t
            .chunks_exact(k)
            .skip(col)
            .zip(c_row.iter_mut().skip(col))
        {
            if let Some(scratch0) = scratches.first_mut() {
                *cell = dot_with_scratch(a_row, bt_row, mode, scratch0);
            }
        }
    }
    c
}

fn gemv_impl<T: Red>(a: &[T], x: &[T], rows: usize, cols: usize, mode: ReductionMode) -> Vec<T> {
    check_len(a.len(), rows * cols, "gemv matrix");
    check_len(x.len(), cols, "gemv vector");
    if cols == 0 {
        return vec![T::zero(); rows];
    }
    let mut scratch = ReductionScratch::<T>::new();
    a.chunks_exact(cols)
        .map(|row| dot_with_scratch(row, x, mode, &mut scratch))
        .collect()
}

/// Deterministic GEMV: `y = A * x`, `a` is `rows x cols` row-major.
pub fn gemv_f32_mode(
    a: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    mode: ReductionMode,
) -> Vec<f32> {
    gemv_impl(a, x, rows, cols, mode)
}

/// Deterministic GEMV under `StrictSep`.
pub fn gemv_f32(a: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    gemv_f32_mode(a, x, rows, cols, ReductionMode::StrictSep)
}

/// Deterministic GEMV for f64.
pub fn gemv_f64_mode(
    a: &[f64],
    x: &[f64],
    rows: usize,
    cols: usize,
    mode: ReductionMode,
) -> Vec<f64> {
    gemv_impl(a, x, rows, cols, mode)
}

/// Deterministic GEMV for f64 under `StrictSep`.
pub fn gemv_f64(a: &[f64], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    gemv_f64_mode(a, x, rows, cols, ReductionMode::StrictSep)
}

/// Deterministic GEMM: `c = A * B`, `a` is `m x k`, `b` is `k x n`, both
/// row-major; output is `m x n` row-major.
pub fn gemm_f32_mode(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    mode: ReductionMode,
) -> Vec<f32> {
    gemm_impl(a, b, m, k, n, mode)
}

/// Deterministic GEMM under `StrictSep`.
pub fn gemm_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    gemm_f32_mode(a, b, m, k, n, ReductionMode::StrictSep)
}

/// Deterministic GEMM for f64.
pub fn gemm_f64_mode(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    mode: ReductionMode,
) -> Vec<f64> {
    gemm_impl(a, b, m, k, n, mode)
}

/// Deterministic GEMM for f64 under `StrictSep`.
pub fn gemm_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    gemm_f64_mode(a, b, m, k, n, ReductionMode::StrictSep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dot_product_f32;
    use crate::reduce::reduce_indexed;

    /// Reference GEMM using the original per-cell `reduce_indexed` logic
    /// over strided `B` columns (the pre-optimization algorithm).
    fn reference_gemm<T: Red>(
        a: &[T],
        b: &[T],
        m: usize,
        k: usize,
        n: usize,
        mode: ReductionMode,
    ) -> Vec<T> {
        (0..m)
            .flat_map(|i| {
                (0..n).map(move |j| {
                    reduce_indexed(
                        k,
                        |t| {
                            (
                                a.get(i * k + t).copied().unwrap_or_else(T::zero),
                                b.get(t * n + j).copied().unwrap_or_else(T::zero),
                            )
                        },
                        mode,
                    )
                })
            })
            .collect()
    }

    fn gen_f32(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / 16_777_216.0 - 0.5) * 4.0
            })
            .collect()
    }

    fn gen_f64(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                ((s >> 40) as f64 / 16_777_216.0 - 0.5) * 4.0
            })
            .collect()
    }

    const SHAPES: &[(usize, usize, usize)] = &[
        (1, 1, 1),
        (7, 13, 5),
        (32, 32, 32),
        (64, 65, 63),
        (128, 128, 128),
        (3, 63, 4),
        (3, 64, 4),
        (3, 65, 4),
        (2, 129, 3),
        (5, 0, 4),
        (0, 5, 3),
        (4, 5, 0),
    ];

    #[test]
    fn gemm_bit_identical_to_reference_f32() {
        for &(m, k, n) in SHAPES.iter() {
            let a = gen_f32(m * k, 1000 + (m * 31 + k * 7 + n) as u64);
            let b = gen_f32(k * n, 2000 + (n * 17 + k) as u64);
            for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
                let got = gemm_f32_mode(&a, &b, m, k, n, mode);
                let want = reference_gemm(&a, &b, m, k, n, mode);
                assert_eq!(got.len(), want.len(), "shape {m}x{k}x{n}");
                assert!(
                    got.iter()
                        .zip(want.iter())
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "f32 {m}x{k}x{n} {mode:?}"
                );
            }
        }
    }

    #[test]
    fn gemm_bit_identical_to_reference_f64() {
        for &(m, k, n) in SHAPES.iter() {
            let a = gen_f64(m * k, 3000 + (m * 13 + k) as u64);
            let b = gen_f64(k * n, 4000 + (n * 7 + k) as u64);
            for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
                let got = gemm_f64_mode(&a, &b, m, k, n, mode);
                let want = reference_gemm(&a, &b, m, k, n, mode);
                assert_eq!(got.len(), want.len(), "shape {m}x{k}x{n}");
                assert!(
                    got.iter()
                        .zip(want.iter())
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "f64 {m}x{k}x{n} {mode:?}"
                );
            }
        }
    }

    #[test]
    fn gemm_special_values_f32() {
        // Zeros (incl. -0.0), subnormals, huge cancellation pairs.
        let a: Vec<f32> = vec![0.0, -0.0, 1e-42, 1e20, 1.0, -1e20, 1e-40, -1e-42, 3.5];
        let b: Vec<f32> = vec![1.0, 2.0, -0.0, 1e-40, 1.0, -1.0];
        for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
            let got = gemm_f32_mode(&a, &b, 3, 3, 2, mode);
            let want = reference_gemm(&a, &b, 3, 3, 2, mode);
            assert!(got
                .iter()
                .zip(want.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }

    #[test]
    fn gemm_special_values_f64() {
        let a: Vec<f64> = vec![0.0, -0.0, 1e-310, 1e300, 1.0, -1e300, 5e-324, -1e-310, 3.5];
        let b: Vec<f64> = vec![1.0, 2.0, -0.0, 1e-310, 1.0, -1.0];
        for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
            let got = gemm_f64_mode(&a, &b, 3, 3, 2, mode);
            let want = reference_gemm(&a, &b, 3, 3, 2, mode);
            assert!(got
                .iter()
                .zip(want.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }

    #[test]
    fn gemv_matches_dot_rows() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = vec![0.5, -1.0];
        let y = gemv_f32(&a, &x, 3, 2);
        assert_eq!(y, vec![-1.5, -2.5, -3.5]);
        for (row, &v) in a.as_chunks::<2>().0.iter().zip(y.iter()) {
            assert_eq!(
                v.to_bits(),
                dot_product_f32(row, &x, ReductionMode::StrictSep).to_bits()
            );
        }
    }

    #[test]
    fn gemm_matches_dot_at_cell() {
        let (m, k, n) = (40usize, 37usize, 41usize);
        let a: Vec<f32> = gen_f32(m * k, 99);
        let b: Vec<f32> = gen_f32(k * n, 100);
        let c = gemm_f32(&a, &b, m, k, n);
        let bt = transpose_b(&b, k, n);
        let row = a.chunks_exact(k).nth(17).expect("row 17");
        let col = bt.chunks_exact(k).nth(39).expect("col 39");
        let cell = c
            .chunks_exact(n)
            .nth(17)
            .and_then(|r| r.get(39))
            .copied()
            .expect("cell");
        assert_eq!(
            cell.to_bits(),
            dot_product_f32(row, col, ReductionMode::StrictSep).to_bits()
        );
    }

    #[test]
    fn transpose_b_roundtrip() {
        let b: Vec<f32> = (0..6).map(|i| i as f32).collect(); // 2x3
        let bt = transpose_b(&b, 2, 3); // 3x2
        assert_eq!(bt, vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }
}
