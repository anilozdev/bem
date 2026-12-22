//! Multi-row GEMM micro-kernel (`MR × NR`) and GEMV row evaluation.
//!
//! Each loaded `B` vector is reused across `MR` rows of `A`. Per
//! output cell the operation sequence is exactly the fixed-tree
//! order: leaf lanes `j, j+4, ...`, combine `(l0+l1)+(l2+l3)`, and the
//! adjacent-pair tree over 64-element leaves. Results are therefore
//! bit-identical to the per-cell `dot_with_scratch` kernel. GEMV
//! keeps the same per-row scratch kernel and only groups rows for
//! parallel callers.
//!
//! `NR` is 4 on the Generic/FMA tiers and 16 on AVX2/AVX-512. The
//! width-16 body is compiled through the same `target_feature`
//! wrappers as the existing one-row kernel so a baseline x86_64
//! build still emits AVX2 or AVX-512 codegen at runtime.

use crate::reduce::{Red, LEAF_BLOCK};
use crate::scratch::ReductionScratch;
use crate::ReductionMode;

/// Rows of `A` computed together so one `B`/`x` load feeds every row.
pub(crate) const MR: usize = 4;

/// Cache panel along `n`. Multiple of both micro-kernel widths.
pub(crate) const NC: usize = 64;

/// Cache panel along `m`. Multiple of [`MR`].
pub(crate) const MC: usize = 64;

/// ISA choice snapshotted on the calling thread so row workers honour
/// a test override (`force_tier_for_tests` is thread-local).
#[derive(Clone, Copy, Debug)]
pub(crate) struct GemmIsa {
    pub wide: bool,
    pub avx512: bool,
}

impl GemmIsa {
    pub(crate) fn detect() -> Self {
        Self {
            wide: crate::dispatch::use_wide_gemm(),
            avx512: crate::dispatch::use_avx512_gemm(),
        }
    }

    pub(crate) fn nr(self) -> usize {
        if self.wide {
            16
        } else {
            4
        }
    }
}

fn mac_mode<const SEP: bool, T: Red>(a: T, b: T, acc: T) -> T {
    if SEP {
        a.mac_sep(b, acc)
    } else {
        a.mac_fma(b, acc)
    }
}

fn lane_combine<T: Red>(l0: T, l1: T, l2: T, l3: T) -> T {
    l0.add(l1).add(l2.add(l3))
}

/// Pack row-major `k × n` `b` into `[block][t][cell]` with width `nr`.
/// The last block is zero-padded when `n` is not a multiple of `nr`.
pub(crate) fn pack_b_nr<T: Red>(b: &[T], k: usize, n: usize, nr: usize) -> Vec<T> {
    let nblocks = n.div_ceil(nr);
    let mut packed = vec![T::zero(); nblocks.saturating_mul(k).saturating_mul(nr)];
    for (blk, block) in packed.chunks_exact_mut(k.saturating_mul(nr)).enumerate() {
        for (t, dst) in block.chunks_exact_mut(nr).enumerate() {
            let row_start = t.saturating_mul(n);
            let src = b.get(row_start..row_start.saturating_add(n)).unwrap_or(&[]);
            for (c, slot) in dst.iter_mut().enumerate() {
                let col = blk.saturating_mul(nr).saturating_add(c);
                *slot = src.get(col).copied().unwrap_or_else(T::zero);
            }
        }
    }
    packed
}

fn a_row<T>(a_panel: &[T], k: usize, row: usize) -> &[T] {
    a_panel
        .get(row.saturating_mul(k)..row.saturating_mul(k).saturating_add(k))
        .unwrap_or(&[])
}

/// Load `NR` packed `B` values (zero-padded) so the compiler can emit
/// a wide load when the slice is contiguous.
#[inline(always)]
fn next_nr<const NR: usize, T: Red>(slice: &[T]) -> [T; NR] {
    let mut it = slice.iter();
    std::array::from_fn(|_| it.next().copied().unwrap_or_else(T::zero))
}

/// One lane accumulator row: `acc[c] mac= a · b[c]`.
#[inline(always)]
fn update_lane<const SEP: bool, const NR: usize, T: Red>(acc: &mut [T; NR], a: T, b: &[T; NR]) {
    for (slot, bv) in acc.iter_mut().zip(b.iter()) {
        *slot = mac_mode::<SEP, T>(a, *bv, *slot);
    }
}

fn store_cell<T: Copy>(c_panel: &mut [T], n: usize, row: usize, col: usize, value: T) {
    if let Some(slot) = c_panel.get_mut(row.saturating_mul(n).saturating_add(col)) {
        *slot = value;
    }
}

/// `MR × NR` tile. `a_panel` holds `mr_used` contiguous rows of length
/// `k`. `b_block` is packed `[t][cell]` with `NR` cells (zero-padded).
/// `c_panel` is `mr_used` output rows, each of length `n`.
#[allow(clippy::too_many_arguments)]
fn gemm_tile_inner<const SEP: bool, const NR: usize, T: Red>(
    a_panel: &[T],
    b_block: &[T],
    c_panel: &mut [T],
    scratches: &mut [ReductionScratch<T>],
    k: usize,
    n: usize,
    col0: usize,
    mr_used: usize,
    nr_used: usize,
) {
    let n_leaves = k.div_ceil(LEAF_BLOCK);
    let cells = MR.saturating_mul(NR);
    for scratch in scratches.iter_mut().take(cells) {
        scratch.clear();
    }
    let mut first = [[T::zero(); NR]; MR];

    for leaf in 0..n_leaves {
        let start = leaf.saturating_mul(LEAF_BLOCK);
        let end = start.saturating_add(LEAF_BLOCK).min(k);
        let mut lanes = [[[T::zero(); NR]; 4]; MR];
        let bt_leaf = b_block
            .get(start.saturating_mul(NR)..end.saturating_mul(NR))
            .unwrap_or(&[]);
        let b_groups = bt_leaf.as_chunks::<NR>().0;
        for (t_rel, chunk) in b_groups.iter().enumerate() {
            let lane = t_rel % 4;
            let bvals = next_nr::<NR, T>(chunk);
            let t = start.saturating_add(t_rel);
            for row in 0..mr_used {
                let a = a_row(a_panel, k, row)
                    .get(t)
                    .copied()
                    .unwrap_or_else(T::zero);
                if let Some(acc) = lanes.get_mut(row).and_then(|r| r.get_mut(lane)) {
                    update_lane::<SEP, NR, T>(acc, a, &bvals);
                }
            }
        }

        for row in 0..mr_used {
            for cell in 0..NR {
                let lane = |i: usize| {
                    lanes
                        .get(row)
                        .and_then(|r| r.get(i))
                        .and_then(|l| l.get(cell))
                        .copied()
                        .unwrap_or_else(T::zero)
                };
                let partial = lane_combine(lane(0), lane(1), lane(2), lane(3));
                let scratch_idx = row.saturating_mul(NR).saturating_add(cell);
                if n_leaves <= 2 {
                    if leaf == 0 {
                        if let Some(slot) = first.get_mut(row).and_then(|r| r.get_mut(cell)) {
                            *slot = partial;
                        }
                    } else if cell < nr_used {
                        let f = first
                            .get(row)
                            .and_then(|r| r.get(cell))
                            .copied()
                            .unwrap_or_else(T::zero);
                        store_cell(c_panel, n, row, col0.saturating_add(cell), f.add(partial));
                    }
                } else if let Some(scratch) = scratches.get_mut(scratch_idx) {
                    scratch.push(partial);
                }
            }
        }
    }

    if n_leaves == 0 {
        for row in 0..mr_used {
            for cell in 0..nr_used {
                store_cell(c_panel, n, row, col0.saturating_add(cell), T::zero());
            }
        }
        return;
    }
    if n_leaves == 1 {
        for row in 0..mr_used {
            for cell in 0..nr_used {
                let partial = first
                    .get(row)
                    .and_then(|r| r.get(cell))
                    .copied()
                    .unwrap_or_else(T::zero);
                store_cell(c_panel, n, row, col0.saturating_add(cell), partial);
            }
        }
        return;
    }
    if n_leaves > 2 {
        for row in 0..mr_used {
            for cell in 0..nr_used {
                let scratch_idx = row.saturating_mul(NR).saturating_add(cell);
                let value = scratches
                    .get_mut(scratch_idx)
                    .map(ReductionScratch::combine_in_place)
                    .unwrap_or_else(T::zero);
                store_cell(c_panel, n, row, col0.saturating_add(cell), value);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm_tile_nr4<T: Red>(
    a_panel: &[T],
    b_block: &[T],
    c_panel: &mut [T],
    scratches: &mut [ReductionScratch<T>],
    k: usize,
    n: usize,
    col0: usize,
    mr_used: usize,
    nr_used: usize,
    mode: ReductionMode,
) {
    match mode {
        ReductionMode::StrictSep => gemm_tile_inner::<true, 4, T>(
            a_panel, b_block, c_panel, scratches, k, n, col0, mr_used, nr_used,
        ),
        ReductionMode::StrictFma => gemm_tile_inner::<false, 4, T>(
            a_panel, b_block, c_panel, scratches, k, n, col0, mr_used, nr_used,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm_tile_nr16<T: Red>(
    a_panel: &[T],
    b_block: &[T],
    c_panel: &mut [T],
    scratches: &mut [ReductionScratch<T>],
    k: usize,
    n: usize,
    col0: usize,
    mr_used: usize,
    nr_used: usize,
    mode: ReductionMode,
) {
    match mode {
        ReductionMode::StrictSep => gemm_tile_inner::<true, 16, T>(
            a_panel, b_block, c_panel, scratches, k, n, col0, mr_used, nr_used,
        ),
        ReductionMode::StrictFma => gemm_tile_inner::<false, 16, T>(
            a_panel, b_block, c_panel, scratches, k, n, col0, mr_used, nr_used,
        ),
    }
}

/// Width-16 tile with the same ISA wrappers as the one-row kernel.
#[allow(clippy::too_many_arguments)]
fn gemm_tile_nr16_dispatch<T: Red>(
    isa: GemmIsa,
    a_panel: &[T],
    b_block: &[T],
    c_panel: &mut [T],
    scratches: &mut [ReductionScratch<T>],
    k: usize,
    n: usize,
    col0: usize,
    mr_used: usize,
    nr_used: usize,
    mode: ReductionMode,
) {
    #[cfg(any(target_feature = "avx2", target_feature = "avx512f"))]
    {
        let _ = isa;
        gemm_tile_nr16(
            a_panel, b_block, c_panel, scratches, k, n, col0, mr_used, nr_used, mode,
        );
    }
    #[cfg(all(
        not(target_feature = "avx2"),
        not(target_feature = "avx512f"),
        any(target_arch = "x86", target_arch = "x86_64"),
    ))]
    {
        isa_rt::gemm_tile_nr16_runtime(
            isa, a_panel, b_block, c_panel, scratches, k, n, col0, mr_used, nr_used, mode,
        );
    }
    #[cfg(all(
        not(any(target_feature = "avx2", target_feature = "avx512f")),
        not(any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    {
        let _ = isa;
        gemm_tile_nr16(
            a_panel, b_block, c_panel, scratches, k, n, col0, mr_used, nr_used, mode,
        );
    }
}

/// One output row against every `B` column, using the proven one-row
/// micro-kernels. `i` is the row index inside this panel (`a`/`c`).
#[allow(clippy::too_many_arguments)]
fn gemm_one_row<T: Red>(
    isa: GemmIsa,
    a_row: &[T],
    packed_b: &[T],
    b_t: &[T],
    c_row: &mut [T],
    k: usize,
    n: usize,
    mode: ReductionMode,
    scratches4: &mut [ReductionScratch<T>; 4],
    scratches16: &mut [ReductionScratch<T>; 16],
    scratch0: &mut ReductionScratch<T>,
) {
    let mut col = 0usize;
    if isa.wide {
        let mut blk = 0usize;
        while col + 16 <= n {
            let bt_block = packed_b
                .get(
                    blk.saturating_mul(k).saturating_mul(16)
                        ..blk.saturating_add(1).saturating_mul(k).saturating_mul(16),
                )
                .unwrap_or(&[]);
            if let Some(c_block) = c_row.get_mut(col..col + 16) {
                crate::gemm_block::gemm_row_block16_dispatch_avx512(
                    a_row,
                    bt_block,
                    c_block,
                    scratches16,
                    k,
                    mode,
                    isa.avx512,
                );
            }
            col += 16;
            blk += 1;
        }
    }
    while col + 4 <= n {
        let bt_block = b_t
            .get(col.saturating_mul(k)..col.saturating_add(4).saturating_mul(k))
            .unwrap_or(&[]);
        if let Some(c_block) = c_row.get_mut(col..col + 4) {
            crate::gemm_block::gemm_row_block4(a_row, bt_block, c_block, scratches4, k, mode);
        }
        col += 4;
    }
    for (bt_row, cell) in b_t
        .chunks_exact(k)
        .skip(col)
        .zip(c_row.iter_mut().skip(col))
    {
        *cell = crate::scratch::dot_with_scratch(a_row, bt_row, mode, scratch0);
    }
}

/// Compute one contiguous row range of `C`.
///
/// Loop order is `(n-tile, MR rows)` so a packed `B` block stays hot
/// while `MR` rows of `A` reuse it. Full `MR × NR` tiles call the
/// register-tiled kernel; a trailing row group or a shape the tile
/// does not cover falls back to the one-row kernels. Per-cell order
/// is identical on every path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_panel<T: Red>(
    isa: GemmIsa,
    a: &[T],
    packed_b: &[T],
    b_t: &[T],
    c: &mut [T],
    m: usize,
    k: usize,
    n: usize,
    mode: ReductionMode,
) {
    let nr = isa.nr();
    let mut scratches: Vec<ReductionScratch<T>> = (0..MR.saturating_mul(nr))
        .map(|_| ReductionScratch::new())
        .collect();
    let mut scratches4: [ReductionScratch<T>; 4] = std::array::from_fn(|_| ReductionScratch::new());
    let mut scratches16: [ReductionScratch<T>; 16] =
        std::array::from_fn(|_| ReductionScratch::new());
    let mut scratch0 = ReductionScratch::<T>::new();

    // Small GEMMs are dominated by tile setup. The proven one-row
    // kernels win there; the MR×NR tile is used once B-reuse pays.
    let use_tile = m >= MR && n >= nr && m.saturating_mul(n).saturating_mul(k) >= 128 * 128 * 128;
    if !use_tile {
        for i in 0..m {
            let a_row = a
                .get(i.saturating_mul(k)..i.saturating_add(1).saturating_mul(k))
                .unwrap_or(&[]);
            let c_off = i.saturating_mul(n);
            if let Some(c_row) = c.get_mut(c_off..c_off.saturating_add(n)) {
                gemm_one_row(
                    isa,
                    a_row,
                    packed_b,
                    b_t,
                    c_row,
                    k,
                    n,
                    mode,
                    &mut scratches4,
                    &mut scratches16,
                    &mut scratch0,
                );
            }
        }
        return;
    }

    // Full MR×NR tiles over (MC, NC) panels so packed B blocks and
    // A-row groups stay cache-local. Per-cell k-reduction is never
    // split across panels.
    let m_full = m - (m % MR);
    let n_full = n - (n % nr);
    let mut m0 = 0usize;
    while m0 < m_full {
        let m1 = m0.saturating_add(MC).min(m_full);
        let mut n0 = 0usize;
        while n0 < n_full {
            let n1 = n0.saturating_add(NC).min(n_full);
            let mut i = m0;
            while i < m1 {
                let a_off = i.saturating_mul(k);
                let a_panel = a
                    .get(a_off..a_off.saturating_add(MR.saturating_mul(k)))
                    .unwrap_or(&[]);
                let c_off = i.saturating_mul(n);
                let c_len = MR.saturating_mul(n);
                let mut j = n0;
                while j < n1 {
                    let blk = j / nr;
                    let b_off = blk.saturating_mul(k).saturating_mul(nr);
                    let b_block = packed_b
                        .get(b_off..b_off.saturating_add(k.saturating_mul(nr)))
                        .unwrap_or(&[]);
                    if let Some(c_panel) = c.get_mut(c_off..c_off.saturating_add(c_len)) {
                        if nr == 16 {
                            gemm_tile_nr16_dispatch(
                                isa,
                                a_panel,
                                b_block,
                                c_panel,
                                &mut scratches,
                                k,
                                n,
                                j,
                                MR,
                                nr,
                                mode,
                            );
                        } else {
                            gemm_tile_nr4(
                                a_panel,
                                b_block,
                                c_panel,
                                &mut scratches,
                                k,
                                n,
                                j,
                                MR,
                                nr,
                                mode,
                            );
                        }
                    }
                    j = j.saturating_add(nr);
                }
                i = i.saturating_add(MR);
            }
            n0 = n1;
        }
        m0 = m1;
    }

    // Trailing rows and trailing columns: one-row kernels.
    for i in 0..m {
        let trailing_row = i >= m_full;
        let a_row = a
            .get(i.saturating_mul(k)..i.saturating_add(1).saturating_mul(k))
            .unwrap_or(&[]);
        let c_off = i.saturating_mul(n);
        if let Some(c_row) = c.get_mut(c_off..c_off.saturating_add(n)) {
            if trailing_row {
                gemm_one_row(
                    isa,
                    a_row,
                    packed_b,
                    b_t,
                    c_row,
                    k,
                    n,
                    mode,
                    &mut scratches4,
                    &mut scratches16,
                    &mut scratch0,
                );
            } else if n_full < n {
                let mut col = n_full;
                while col + 4 <= n {
                    let bt_block = b_t
                        .get(col.saturating_mul(k)..col.saturating_add(4).saturating_mul(k))
                        .unwrap_or(&[]);
                    if let Some(c_block) = c_row.get_mut(col..col + 4) {
                        crate::gemm_block::gemm_row_block4(
                            a_row,
                            bt_block,
                            c_block,
                            &mut scratches4,
                            k,
                            mode,
                        );
                    }
                    col += 4;
                }
                for (bt_row, cell) in b_t
                    .chunks_exact(k)
                    .skip(col)
                    .zip(c_row.iter_mut().skip(col))
                {
                    *cell = crate::scratch::dot_with_scratch(a_row, bt_row, mode, &mut scratch0);
                }
            }
        }
    }
}

/// GEMV rows: reuse one scratch buffer and run the same
/// `dot_with_scratch` leaf kernel on every row.
pub(crate) fn gemv_rows<T: Red>(a: &[T], x: &[T], y: &mut [T], cols: usize, mode: ReductionMode) {
    let mut scratch = ReductionScratch::<T>::new();
    for (row, slot) in a.chunks_exact(cols).zip(y.iter_mut()) {
        *slot = crate::scratch::dot_with_scratch(row, x, mode, &mut scratch);
    }
}

/// Baseline x86_64: instantiate the width-16 tile with AVX2 / AVX-512.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "avx2"),
    not(target_feature = "avx512f"),
))]
mod isa_rt {
    #![allow(unsafe_code)]

    use super::{gemm_tile_nr16, GemmIsa};
    use crate::reduce::Red;
    use crate::scratch::ReductionScratch;
    use crate::ReductionMode;

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile16_avx2<T: Red>(
        a_panel: &[T],
        b_block: &[T],
        c_panel: &mut [T],
        scratches: &mut [ReductionScratch<T>],
        k: usize,
        n: usize,
        col0: usize,
        mr_used: usize,
        nr_used: usize,
        mode: ReductionMode,
    ) {
        gemm_tile_nr16(
            a_panel, b_block, c_panel, scratches, k, n, col0, mr_used, nr_used, mode,
        );
    }

    #[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile16_avx512<T: Red>(
        a_panel: &[T],
        b_block: &[T],
        c_panel: &mut [T],
        scratches: &mut [ReductionScratch<T>],
        k: usize,
        n: usize,
        col0: usize,
        mr_used: usize,
        nr_used: usize,
        mode: ReductionMode,
    ) {
        gemm_tile_nr16(
            a_panel, b_block, c_panel, scratches, k, n, col0, mr_used, nr_used, mode,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_tile_nr16_runtime<T: Red>(
        isa: GemmIsa,
        a_panel: &[T],
        b_block: &[T],
        c_panel: &mut [T],
        scratches: &mut [ReductionScratch<T>],
        k: usize,
        n: usize,
        col0: usize,
        mr_used: usize,
        nr_used: usize,
        mode: ReductionMode,
    ) {
        // Safety: `isa.wide` is true only for the AVX2 and AVX-512
        // tiers, snapshotted on the calling thread so workers honour a
        // test override. AVX-512 codegen is used only when that tier
        // is selected.
        unsafe {
            if isa.avx512 {
                tile16_avx512(
                    a_panel, b_block, c_panel, scratches, k, n, col0, mr_used, nr_used, mode,
                );
            } else {
                tile16_avx2(
                    a_panel, b_block, c_panel, scratches, k, n, col0, mr_used, nr_used, mode,
                );
            }
        }
    }
}
