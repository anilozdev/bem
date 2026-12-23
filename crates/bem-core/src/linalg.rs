//! Deterministic matrix kernels.
//!
//! GEMM packs `B` into `NR`-wide `[t][cell]` blocks and evaluates
//! `MR × NR` tiles so each loaded `B` vector is reused across several
//! rows of `A`. `(MC, NC)` panels keep those blocks cache-local.
//! GEMV evaluates each row with the scratch-backed dot kernel; large
//! row counts may split independent rows across workers. Per output
//! cell the operation sequence is exactly the `dot_product` order
//! (leaf lanes `j, j+4, ...`, `(l0+l1)+(l2+l3)`, adjacent-pair tree),
//! so results are bit-identical to the per-cell kernel.
//!
//! Kernel width is chosen from the cached runtime CPU tier
//! (`dispatch::use_wide_gemm`): width 4 on Generic/FMA, width 16 on
//! AVX2/AVX-512. Default entry points split independent output rows
//! across `std::thread::scope` workers when the problem is large
//! enough to hide spawn overhead; bits do not depend on thread count.
//! Matrices are row-major.

use crate::gemm_tile::{pack_b_nr, GemmIsa};
use crate::reduce::Red;
use crate::ReductionMode;

/// Below this many MACs, default GEMM/GEMV stay on the calling thread.
const PARALLEL_MAC_THRESHOLD: usize = 128 * 128 * 128;

/// Default GEMM/GEMV also stay serial when there are fewer rows than this.
const PARALLEL_MIN_ROWS: usize = 16;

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

fn available_threads() -> usize {
    std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .max(1)
}

fn gemm_thread_count(m: usize, n: usize, k: usize, requested: Option<usize>) -> usize {
    let cap = m.max(1);
    match requested {
        Some(threads) => threads.max(1).min(cap),
        None => {
            let work = m.saturating_mul(n).saturating_mul(k);
            if m < PARALLEL_MIN_ROWS || work < PARALLEL_MAC_THRESHOLD {
                1
            } else {
                available_threads().min(cap)
            }
        }
    }
}

fn gemv_thread_count(rows: usize, cols: usize, requested: Option<usize>) -> usize {
    let cap = rows.max(1);
    match requested {
        Some(threads) => threads.max(1).min(cap),
        None => {
            let work = rows.saturating_mul(cols);
            if rows < PARALLEL_MIN_ROWS || work < PARALLEL_MAC_THRESHOLD {
                1
            } else {
                available_threads().min(cap)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm_compute<T: Red>(
    a: &[T],
    packed_b: &[T],
    b_t: &[T],
    c: &mut [T],
    m: usize,
    k: usize,
    n: usize,
    mode: ReductionMode,
    isa: GemmIsa,
    threads: usize,
) {
    let workers = threads.max(1).min(m.max(1));
    if workers == 1 || m <= 1 {
        crate::gemm_tile::gemm_panel(isa, a, packed_b, b_t, c, m, k, n, mode);
        return;
    }
    let rows_per = m.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut a_rest = a;
        let mut c_rest = c;
        let mut remaining = m;
        while remaining > 0 {
            let take = rows_per.min(remaining);
            let a_len = take.saturating_mul(k);
            let c_len = take.saturating_mul(n);
            let (a_chunk, a_next) = a_rest.split_at(a_len.min(a_rest.len()));
            let (c_chunk, c_next) = c_rest.split_at_mut(c_len.min(c_rest.len()));
            a_rest = a_next;
            c_rest = c_next;
            remaining -= take;
            scope.spawn(move || {
                crate::gemm_tile::gemm_panel(
                    isa, a_chunk, packed_b, b_t, c_chunk, take, k, n, mode,
                );
            });
        }
    });
}

fn gemv_compute<T: Red>(
    a: &[T],
    x: &[T],
    y: &mut [T],
    cols: usize,
    mode: ReductionMode,
    threads: usize,
) {
    let rows = y.len();
    let workers = threads.max(1).min(rows.max(1));
    if workers == 1 || rows <= 1 {
        crate::gemm_tile::gemv_rows(a, x, y, cols, mode);
        return;
    }
    let rows_per = rows.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut a_rest = a;
        let mut y_rest = y;
        let mut remaining = rows;
        while remaining > 0 {
            let take = rows_per.min(remaining);
            let a_len = take.saturating_mul(cols);
            let (a_chunk, a_next) = a_rest.split_at(a_len.min(a_rest.len()));
            let (y_chunk, y_next) = y_rest.split_at_mut(take.min(y_rest.len()));
            a_rest = a_next;
            y_rest = y_next;
            remaining -= take;
            scope.spawn(move || {
                crate::gemm_tile::gemv_rows(a_chunk, x, y_chunk, cols, mode);
            });
        }
    });
}

fn gemm_impl<T: Red>(
    a: &[T],
    b: &[T],
    m: usize,
    k: usize,
    n: usize,
    mode: ReductionMode,
    threads: Option<usize>,
) -> Vec<T> {
    check_len(a.len(), m * k, "gemm left matrix");
    check_len(b.len(), k * n, "gemm right matrix");
    if m == 0 || n == 0 {
        return Vec::new();
    }
    if k == 0 {
        return vec![T::zero(); m * n];
    }
    // Snapshot the ISA on this thread: workers must not re-read the
    // thread-local test override. Width 4 vs 16 only changes which
    // cells share a `B` load; per-cell order is unchanged.
    let isa = GemmIsa::detect();
    let workers = gemm_thread_count(m, n, k, threads);
    let use_tile =
        m >= 4 && n >= isa.nr() && m.saturating_mul(n).saturating_mul(k) >= PARALLEL_MAC_THRESHOLD;
    if !use_tile && workers == 1 {
        return gemm_small(a, b, m, k, n, mode, isa);
    }
    let packed = pack_b_nr(b, k, n, isa.nr());
    let need_bt = !isa.wide || !n.is_multiple_of(16) || n < 16 || !m.is_multiple_of(4);
    let b_t = if need_bt {
        transpose_b(b, k, n)
    } else {
        Vec::new()
    };
    let mut c = vec![T::zero(); m * n];
    gemm_compute(a, &packed, &b_t, &mut c, m, k, n, mode, isa, workers);
    c
}

/// Pack full 16-column blocks of row-major `k x n` matrix `b` into
/// blocked layout `[block][t][cell]`.
fn blocked_b16<T: Red>(b: &[T], k: usize, n: usize) -> Vec<T> {
    let nblocks = n / 16;
    let mut blocked = Vec::with_capacity(nblocks * k * 16);
    for blk in 0..nblocks {
        for b_row in b.chunks_exact(n) {
            let seg = b_row.get(blk * 16..blk * 16 + 16).unwrap_or(&[]);
            blocked.extend_from_slice(seg);
        }
    }
    blocked
}

/// Original one-row GEMM used for small shapes (and as the bit-identical
/// fallback). Same packing and micro-kernels as v0.5.0.
#[inline(always)]
fn gemm_small<T: Red>(
    a: &[T],
    b: &[T],
    m: usize,
    k: usize,
    n: usize,
    mode: ReductionMode,
    isa: GemmIsa,
) -> Vec<T> {
    let wide = isa.wide;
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
    let mut scratches: [crate::scratch::ReductionScratch<T>; 4] =
        std::array::from_fn(|_| crate::scratch::ReductionScratch::new());
    let mut scratches16: [crate::scratch::ReductionScratch<T>; 16] =
        std::array::from_fn(|_| crate::scratch::ReductionScratch::new());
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
                    *cell = crate::scratch::dot_with_scratch(a_row, bt_row, mode, scratch0);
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
                *cell = crate::scratch::dot_with_scratch(a_row, bt_row, mode, scratch0);
            }
        }
    }
    c
}

fn gemv_impl<T: Red>(
    a: &[T],
    x: &[T],
    rows: usize,
    cols: usize,
    mode: ReductionMode,
    threads: Option<usize>,
) -> Vec<T> {
    check_len(a.len(), rows * cols, "gemv matrix");
    check_len(x.len(), cols, "gemv vector");
    if cols == 0 {
        return vec![T::zero(); rows];
    }
    let workers = gemv_thread_count(rows, cols, threads);
    if workers == 1 {
        let mut scratch = crate::scratch::ReductionScratch::<T>::new();
        return a
            .chunks_exact(cols)
            .map(|row| crate::scratch::dot_with_scratch(row, x, mode, &mut scratch))
            .collect();
    }
    let mut y = vec![T::zero(); rows];
    gemv_compute(a, x, &mut y, cols, mode, workers);
    y
}

/// Deterministic GEMV: `y = A * x`, `a` is `rows x cols` row-major.
pub fn gemv_f32_mode(
    a: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    mode: ReductionMode,
) -> Vec<f32> {
    gemv_impl(a, x, rows, cols, mode, None)
}

/// Deterministic GEMV under `StrictSep`.
pub fn gemv_f32(a: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    gemv_f32_mode(a, x, rows, cols, ReductionMode::StrictSep)
}

/// GEMV with up to `threads` row workers. Bits match [`gemv_f32_mode`]
/// for every `threads >= 1`.
pub fn gemv_f32_mode_parallel(
    a: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    mode: ReductionMode,
    threads: usize,
) -> Vec<f32> {
    gemv_impl(a, x, rows, cols, mode, Some(threads))
}

/// Deterministic GEMV for f64.
pub fn gemv_f64_mode(
    a: &[f64],
    x: &[f64],
    rows: usize,
    cols: usize,
    mode: ReductionMode,
) -> Vec<f64> {
    gemv_impl(a, x, rows, cols, mode, None)
}

/// Deterministic GEMV for f64 under `StrictSep`.
pub fn gemv_f64(a: &[f64], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    gemv_f64_mode(a, x, rows, cols, ReductionMode::StrictSep)
}

/// GEMV for f64 with up to `threads` row workers. Bits match
/// [`gemv_f64_mode`] for every `threads >= 1`.
pub fn gemv_f64_mode_parallel(
    a: &[f64],
    x: &[f64],
    rows: usize,
    cols: usize,
    mode: ReductionMode,
    threads: usize,
) -> Vec<f64> {
    gemv_impl(a, x, rows, cols, mode, Some(threads))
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
    gemm_impl(a, b, m, k, n, mode, None)
}

/// Deterministic GEMM under `StrictSep`.
pub fn gemm_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    gemm_f32_mode(a, b, m, k, n, ReductionMode::StrictSep)
}

/// GEMM with up to `threads` row workers. Bits match [`gemm_f32_mode`]
/// for every `threads >= 1`.
pub fn gemm_f32_mode_parallel(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    mode: ReductionMode,
    threads: usize,
) -> Vec<f32> {
    gemm_impl(a, b, m, k, n, mode, Some(threads))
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
    gemm_impl(a, b, m, k, n, mode, None)
}

/// Deterministic GEMM for f64 under `StrictSep`.
pub fn gemm_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    gemm_f64_mode(a, b, m, k, n, ReductionMode::StrictSep)
}

/// GEMM for f64 with up to `threads` row workers. Bits match
/// [`gemm_f64_mode`] for every `threads >= 1`.
pub fn gemm_f64_mode_parallel(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    mode: ReductionMode,
    threads: usize,
) -> Vec<f64> {
    gemm_impl(a, b, m, k, n, mode, Some(threads))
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

    const TILE_KS: &[usize] = &[0, 1, 63, 64, 65, 127, 128, 129, 4097];
    const TILE_MNS: &[(usize, usize)] = &[
        (1, 1),
        (3, 5),
        (4, 4),
        (5, 7),
        (7, 15),
        (8, 16),
        (9, 17),
        (15, 31),
        (16, 32),
        (17, 33),
    ];

    fn bits_eq_f32(got: &[f32], want: &[f32]) -> bool {
        got.len() == want.len()
            && got
                .iter()
                .zip(want.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    fn bits_eq_f64(got: &[f64], want: &[f64]) -> bool {
        got.len() == want.len()
            && got
                .iter()
                .zip(want.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    fn oracle_gemv_f32(
        a: &[f32],
        x: &[f32],
        rows: usize,
        cols: usize,
        mode: ReductionMode,
    ) -> Vec<f32> {
        let mut scratch = crate::scratch::ReductionScratch::<f32>::new();
        a.chunks_exact(cols.max(1))
            .take(rows)
            .map(|row| {
                if cols == 0 {
                    0.0
                } else {
                    crate::scratch::dot_with_scratch(row, x, mode, &mut scratch)
                }
            })
            .collect()
    }

    #[test]
    fn gemm_tile_shapes_match_oracle_f32() {
        for &k in TILE_KS {
            for &(m, n) in TILE_MNS {
                let a = gen_f32(m * k, 11 + (m * 31 + k * 7 + n) as u64);
                let b = gen_f32(k * n, 29 + (n * 17 + k) as u64);
                for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
                    let got = gemm_f32_mode(&a, &b, m, k, n, mode);
                    let want = reference_gemm(&a, &b, m, k, n, mode);
                    assert!(bits_eq_f32(&got, &want), "f32 {m}x{k}x{n} {mode:?}");
                    for threads in 1..=4 {
                        let par = gemm_f32_mode_parallel(&a, &b, m, k, n, mode, threads);
                        assert!(
                            bits_eq_f32(&par, &want),
                            "f32 parallel {m}x{k}x{n} {mode:?} threads={threads}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gemm_tile_shapes_match_oracle_f64() {
        for &k in TILE_KS {
            for &(m, n) in TILE_MNS {
                let a = gen_f64(m * k, 41 + (m + k + n) as u64);
                let b = gen_f64(k * n, 43 + (n + k) as u64);
                for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
                    let got = gemm_f64_mode(&a, &b, m, k, n, mode);
                    let want = reference_gemm(&a, &b, m, k, n, mode);
                    assert!(bits_eq_f64(&got, &want), "f64 {m}x{k}x{n} {mode:?}");
                    for threads in 1..=4 {
                        let par = gemm_f64_mode_parallel(&a, &b, m, k, n, mode, threads);
                        assert!(
                            bits_eq_f64(&par, &want),
                            "f64 parallel {m}x{k}x{n} {mode:?} threads={threads}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gemm_random_shapes_match_oracle() {
        let mut seed = 0xC0FFEE_u64;
        for _ in 0..24 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let m = 1 + (seed as usize % 19);
            seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3);
            let k = seed as usize % 140;
            seed = seed.wrapping_mul(1442695040888963407).wrapping_add(5);
            let n = 1 + (seed as usize % 37);
            let a = gen_f32(m * k, seed);
            let b = gen_f32(k * n, seed ^ 0x9e37);
            for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
                let want = reference_gemm(&a, &b, m, k, n, mode);
                let got = gemm_f32_mode(&a, &b, m, k, n, mode);
                assert!(bits_eq_f32(&got, &want), "rand {m}x{k}x{n} {mode:?}");
            }
        }
    }

    #[test]
    fn gemv_tile_shapes_match_dot_oracle() {
        for &cols in TILE_KS {
            for &rows in &[1usize, 3, 4, 5, 8, 9, 16, 17] {
                let a = gen_f32(rows * cols, 70 + (rows + cols) as u64);
                let x = gen_f32(cols, 90 + cols as u64);
                for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
                    let want = if cols == 0 {
                        vec![0.0f32; rows]
                    } else {
                        oracle_gemv_f32(&a, &x, rows, cols, mode)
                    };
                    let got = gemv_f32_mode(&a, &x, rows, cols, mode);
                    assert!(bits_eq_f32(&got, &want), "gemv {rows}x{cols} {mode:?}");
                    for threads in 1..=4 {
                        let par = gemv_f32_mode_parallel(&a, &x, rows, cols, mode, threads);
                        assert!(
                            bits_eq_f32(&par, &want),
                            "gemv parallel {rows}x{cols} threads={threads}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gemm_dispatch_tiers_match_oracle() {
        if !crate::dispatch_is_runtime_selectable() {
            return;
        }
        let shapes = [
            (5usize, 20usize, 20usize),
            (7, 65, 17),
            (9, 129, 15),
            (4, 64, 16),
            (16, 8192, 16),
            (17, 8193, 19),
        ];
        for &(m, k, n) in &shapes {
            let a = gen_f32(m * k, 100 + (m + n) as u64);
            let b = gen_f32(k * n, 200 + k as u64);
            for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
                let want = reference_gemm(&a, &b, m, k, n, mode);
                for tier in [
                    crate::DispatchTier::Generic,
                    crate::DispatchTier::Fma,
                    crate::DispatchTier::Avx2,
                    crate::DispatchTier::Avx512,
                    crate::DispatchTier::Neon,
                ] {
                    if !crate::tier_supported_by_cpu(tier) {
                        continue;
                    }
                    let _guard = crate::force_tier_for_tests(tier).expect("tier");
                    let got = gemm_f32_mode(&a, &b, m, k, n, mode);
                    assert!(bits_eq_f32(&got, &want), "{tier:?} {m}x{k}x{n} {mode:?}");
                    for threads in 1..=4 {
                        let par = gemm_f32_mode_parallel(&a, &b, m, k, n, mode, threads);
                        assert!(
                            bits_eq_f32(&par, &want),
                            "{tier:?} parallel {m}x{k}x{n} {mode:?} threads={threads}"
                        );
                    }
                }
            }
        }
    }
}
