//! Deterministic matrix kernels.
//!
//! Output elements are tiled for cache locality, but every output element
//! is accumulated with the same fixed-topology reduction over the logical
//! contraction index used by [`crate::dot_product_f32`]; tiling therefore
//! cannot change result bits. Matrices are row-major.

use crate::reduce::reduce_indexed;
use crate::ReductionMode;

fn check_len(actual: usize, expected: usize, name: &str) {
    assert_eq!(actual, expected, "{name} length mismatch");
}

/// Deterministic GEMV: `y = A * x`, `a` is `rows x cols` row-major.
pub fn gemv_f32_mode(
    a: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    mode: ReductionMode,
) -> Vec<f32> {
    check_len(a.len(), rows * cols, "gemv matrix");
    check_len(x.len(), cols, "gemv vector");
    (0..rows)
        .map(|r| reduce_indexed(cols, |k| (a[r * cols + k], x[k]), mode))
        .collect()
}

/// Deterministic GEMV under `StrictSep`.
pub fn gemv_f32(a: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    gemv_f32_mode(a, x, rows, cols, ReductionMode::StrictSep)
}

/// Deterministic GEMM: `c = A * B`, `a` is `m x k`, `b` is `k x n`, both
/// row-major; output is `m x n` row-major. Output tiles are visited in
/// `tile x tile` blocks, but accumulation order per element is unchanged.
pub fn gemm_f32_mode(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    mode: ReductionMode,
) -> Vec<f32> {
    check_len(a.len(), m * k, "gemm left matrix");
    check_len(b.len(), k * n, "gemm right matrix");
    const TILE: usize = 32;
    let mut c = vec![0.0f32; m * n];
    let mut i0 = 0;
    while i0 < m {
        let i1 = (i0 + TILE).min(m);
        let mut j0 = 0;
        while j0 < n {
            let j1 = (j0 + TILE).min(n);
            for i in i0..i1 {
                for j in j0..j1 {
                    c[i * n + j] = reduce_indexed(k, |t| (a[i * k + t], b[t * n + j]), mode);
                }
            }
            j0 = j1;
        }
        i0 = i1;
    }
    c
}

/// Deterministic GEMM under `StrictSep`.
pub fn gemm_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    gemm_f32_mode(a, b, m, k, n, ReductionMode::StrictSep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dot_product_f32;

    #[test]
    fn gemv_matches_dot_rows() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = vec![0.5, -1.0];
        let y = gemv_f32(&a, &x, 3, 2);
        assert_eq!(y, vec![-1.5, -2.5, -3.5]);
        for (r, &v) in y.iter().enumerate() {
            let row = &a[r * 2..r * 2 + 2];
            assert_eq!(
                v.to_bits(),
                dot_product_f32(row, &x, ReductionMode::StrictSep).to_bits()
            );
        }
    }

    #[test]
    fn gemm_matches_dot_rows_and_cols() {
        let a: Vec<f32> = (0..12).map(|i| i as f32 * 0.25 - 1.0).collect(); // 3x4
        let b: Vec<f32> = (0..8).map(|i| 1.0 - i as f32 * 0.125).collect(); // 4x2
        let c = gemm_f32(&a, &b, 3, 4, 2);
        for i in 0..3 {
            for j in 0..2 {
                let col: Vec<f32> = (0..4).map(|t| b[t * 2 + j]).collect();
                let row = &a[i * 4..i * 4 + 4];
                assert_eq!(
                    c[i * 2 + j].to_bits(),
                    dot_product_f32(row, &col, ReductionMode::StrictSep).to_bits()
                );
            }
        }
    }

    #[test]
    fn gemm_tiling_invariance() {
        // Larger than one tile in both dimensions: the tiled result must
        // still equal untiled row/column dots bit-for-bit.
        let (m, k, n) = (40usize, 37usize, 41usize);
        let mut s: u64 = 99;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 40) as f32 / 16_777_216.0 - 0.5
        };
        let a: Vec<f32> = (0..m * k).map(|_| next()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| next()).collect();
        let c = gemm_f32(&a, &b, m, k, n);
        let col: Vec<f32> = (0..k).map(|t| b[t * n + 39]).collect();
        assert_eq!(
            c[17 * n + 39].to_bits(),
            dot_product_f32(&a[17 * k..17 * k + k], &col, ReductionMode::StrictSep).to_bits()
        );
    }
}
