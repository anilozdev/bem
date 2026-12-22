//! Width-4 GEMM micro-kernel: one row of `A` times four contiguous
//! rows of `Bᵀ`.
//!
//! The sixteen lane accumulators are explicit local variables and the
//! sixteen MACs of each 4-wide group are written out in isomorphic
//! form, so the compiler's SLP vectorizer can pack the four cells'
//! operations into SIMD lanes. Per cell the operation sequence is
//! exactly the fixed-tree order (leaf lanes `j, j+4, ...`, lane
//! combine `(l0+l1)+(l2+l3)`, adjacent-pair tree over leaves in the
//! reusable scratch buffers), so results are bit-identical to the
//! per-cell `dot_with_scratch` kernel.

use crate::reduce::{Red, LEAF_BLOCK};
use crate::scratch::ReductionScratch;
use crate::ReductionMode;

fn next4<T: Red>(slice: &[T]) -> (T, T, T, T) {
    let mut it = slice.iter();
    (
        it.next().copied().unwrap_or_else(T::zero),
        it.next().copied().unwrap_or_else(T::zero),
        it.next().copied().unwrap_or_else(T::zero),
        it.next().copied().unwrap_or_else(T::zero),
    )
}

/// Compute four output cells: `a_row` (length `k`) against the four
/// rows of length `k` packed in `bt_block`, writing into `c_cells`
/// (length 4). `scratches` holds reusable leaf-partial buffers.
pub(crate) fn gemm_row_block4<T: Red>(
    a_row: &[T],
    bt_block: &[T],
    c_cells: &mut [T],
    scratches: &mut [ReductionScratch<T>; 4],
    k: usize,
    mode: ReductionMode,
) {
    for scratch in scratches.iter_mut() {
        scratch.clear();
    }
    let mut rows = bt_block.chunks_exact(k);
    let r0 = rows.next().unwrap_or(&[]);
    let r1 = rows.next().unwrap_or(&[]);
    let r2 = rows.next().unwrap_or(&[]);
    let r3 = rows.next().unwrap_or(&[]);
    let n_leaves = k.div_ceil(LEAF_BLOCK);
    let mut first = [T::zero(); 4];
    for leaf in 0..n_leaves {
        let start = leaf * LEAF_BLOCK;
        let end = (start + LEAF_BLOCK).min(k);
        let a_leaf = a_row.get(start..end).unwrap_or(&[]);
        let b0_leaf = r0.get(start..end).unwrap_or(&[]);
        let b1_leaf = r1.get(start..end).unwrap_or(&[]);
        let b2_leaf = r2.get(start..end).unwrap_or(&[]);
        let b3_leaf = r3.get(start..end).unwrap_or(&[]);
        // Lane accumulators per cell: c{cell}l{lane}.
        let (mut c0l0, mut c0l1, mut c0l2, mut c0l3) = (T::zero(), T::zero(), T::zero(), T::zero());
        let (mut c1l0, mut c1l1, mut c1l2, mut c1l3) = (T::zero(), T::zero(), T::zero(), T::zero());
        let (mut c2l0, mut c2l1, mut c2l2, mut c2l3) = (T::zero(), T::zero(), T::zero(), T::zero());
        let (mut c3l0, mut c3l1, mut c3l2, mut c3l3) = (T::zero(), T::zero(), T::zero(), T::zero());
        let (a_full, a_rem) = a_leaf.as_chunks::<4>();
        let b0_full = b0_leaf.as_chunks::<4>().0;
        let b1_full = b1_leaf.as_chunks::<4>().0;
        let b2_full = b2_leaf.as_chunks::<4>().0;
        let b3_full = b3_leaf.as_chunks::<4>().0;
        for ((((av, b0v), b1v), b2v), b3v) in a_full
            .iter()
            .zip(b0_full.iter())
            .zip(b1_full.iter())
            .zip(b2_full.iter())
            .zip(b3_full.iter())
        {
            let (a0, a1, a2, a3) = next4(av);
            let (b00, b01, b02, b03) = next4(b0v);
            let (b10, b11, b12, b13) = next4(b1v);
            let (b20, b21, b22, b23) = next4(b2v);
            let (b30, b31, b32, b33) = next4(b3v);
            c0l0 = a0.mac(b00, c0l0, mode);
            c1l0 = a0.mac(b10, c1l0, mode);
            c2l0 = a0.mac(b20, c2l0, mode);
            c3l0 = a0.mac(b30, c3l0, mode);
            c0l1 = a1.mac(b01, c0l1, mode);
            c1l1 = a1.mac(b11, c1l1, mode);
            c2l1 = a1.mac(b21, c2l1, mode);
            c3l1 = a1.mac(b31, c3l1, mode);
            c0l2 = a2.mac(b02, c0l2, mode);
            c1l2 = a2.mac(b12, c1l2, mode);
            c2l2 = a2.mac(b22, c2l2, mode);
            c3l2 = a2.mac(b32, c3l2, mode);
            c0l3 = a3.mac(b03, c0l3, mode);
            c1l3 = a3.mac(b13, c1l3, mode);
            c2l3 = a3.mac(b23, c2l3, mode);
            c3l3 = a3.mac(b33, c3l3, mode);
        }
        let b0_rem = b0_leaf.as_chunks::<4>().1;
        let b1_rem = b1_leaf.as_chunks::<4>().1;
        let b2_rem = b2_leaf.as_chunks::<4>().1;
        let b3_rem = b3_leaf.as_chunks::<4>().1;
        for (lane, av) in a_rem.iter().enumerate() {
            let bv = |rem: &[T]| rem.get(lane).copied().unwrap_or_else(T::zero);
            match lane {
                0 => {
                    c0l0 = (*av).mac(bv(b0_rem), c0l0, mode);
                    c1l0 = (*av).mac(bv(b1_rem), c1l0, mode);
                    c2l0 = (*av).mac(bv(b2_rem), c2l0, mode);
                    c3l0 = (*av).mac(bv(b3_rem), c3l0, mode);
                }
                1 => {
                    c0l1 = (*av).mac(bv(b0_rem), c0l1, mode);
                    c1l1 = (*av).mac(bv(b1_rem), c1l1, mode);
                    c2l1 = (*av).mac(bv(b2_rem), c2l1, mode);
                    c3l1 = (*av).mac(bv(b3_rem), c3l1, mode);
                }
                _ => {
                    c0l2 = (*av).mac(bv(b0_rem), c0l2, mode);
                    c1l2 = (*av).mac(bv(b1_rem), c1l2, mode);
                    c2l2 = (*av).mac(bv(b2_rem), c2l2, mode);
                    c3l2 = (*av).mac(bv(b3_rem), c3l2, mode);
                }
            }
        }
        let partials = [
            c0l0.add(c0l1).add(c0l2.add(c0l3)),
            c1l0.add(c1l1).add(c1l2.add(c1l3)),
            c2l0.add(c2l1).add(c2l2.add(c2l3)),
            c3l0.add(c3l1).add(c3l2.add(c3l3)),
        ];
        if n_leaves <= 2 {
            // One/two-leaf fast path: keep partials in locals and
            // combine directly (same pairing as the scratch tree).
            if leaf == 0 {
                first = partials;
            } else {
                for (idx2, cell) in c_cells.iter_mut().enumerate() {
                    let f = first.get(idx2).copied().unwrap_or_else(T::zero);
                    let p = partials.get(idx2).copied().unwrap_or_else(T::zero);
                    *cell = f.add(p);
                }
            }
        } else {
            for (scratch, partial) in scratches.iter_mut().zip(partials.iter()) {
                scratch.push(*partial);
            }
        }
    }
    if n_leaves == 1 {
        for (cell, &p) in c_cells.iter_mut().zip(first.iter()) {
            *cell = p;
        }
        return;
    }
    if n_leaves == 0 {
        for cell in c_cells.iter_mut() {
            *cell = T::zero();
        }
        return;
    }
    if n_leaves > 2 {
        for (cell, scratch) in c_cells.iter_mut().zip(scratches.iter_mut()) {
            *cell = scratch.combine_in_place();
        }
    }
}

/// Load sixteen consecutive values (zero-padded) — the compiler
/// folds this into vector loads when the slice is contiguous.
#[inline(always)]
fn next16<T: Red>(slice: &[T]) -> [T; 16] {
    let mut it = slice.iter();
    std::array::from_fn(|_| it.next().copied().unwrap_or_else(T::zero))
}

/// One lane accumulator row over sixteen cells: `acc[c] mac= a·b[c]`.
#[inline(always)]
fn update_lane16<const SEP: bool, T: Red>(acc: &mut [T; 16], a: T, b: &[T; 16]) {
    for (slot, bv) in acc.iter_mut().zip(b.iter()) {
        *slot = if SEP {
            a.mac_sep(*bv, *slot)
        } else {
            a.mac_fma(*bv, *slot)
        };
    }
}

/// Width-16 GEMM micro-kernel: one row of `A` times sixteen columns
/// whose `Bᵀ` rows are packed in blocked layout
/// `[t][cell]` (`bt_block` has `k·16` elements, element `t·16+c`
/// is `B[t][col0+c]`). Per cell the operation sequence is exactly
/// the fixed-tree order (leaf lanes `j, j+4, ...`, combine
/// `(l0+l1)+(l2+l3)`, adjacent-pair tree), so results are
/// bit-identical to the per-cell kernel. The sixteen cells are
/// independent array lanes, letting the compiler pack each lane
/// row's MACs into a single SIMD register on wide targets.
///
/// Inlined into the `target_feature` wrapper on baseline x86_64 so
/// that body is compiled with AVX2 or AVX-512 enabled.
#[inline(always)]
fn gemm_row_block16_inner<const SEP: bool, T: Red>(
    a_row: &[T],
    bt_block: &[T],
    c_cells: &mut [T],
    scratches: &mut [ReductionScratch<T>; 16],
    k: usize,
) {
    for scratch in scratches.iter_mut() {
        scratch.clear();
    }
    let n_leaves = k.div_ceil(LEAF_BLOCK);
    // One/two-leaf fast path: keep partials in locals and combine
    // directly (same adjacent pairing as the scratch tree).
    let mut first = [T::zero(); 16];
    for leaf in 0..n_leaves {
        let start = leaf * LEAF_BLOCK;
        let end = (start + LEAF_BLOCK).min(k);
        let a_leaf = a_row.get(start..end).unwrap_or(&[]);
        let bt_leaf = bt_block.get(start * 16..end * 16).unwrap_or(&[]);
        let mut l0 = [T::zero(); 16];
        let mut l1 = [T::zero(); 16];
        let mut l2 = [T::zero(); 16];
        let mut l3 = [T::zero(); 16];
        for ((idx, av), bchunk) in a_leaf
            .iter()
            .enumerate()
            .zip(bt_leaf.as_chunks::<16>().0.iter())
        {
            let a = *av;
            let bvals = next16(bchunk);
            match idx % 4 {
                0 => update_lane16::<SEP, T>(&mut l0, a, &bvals),
                1 => update_lane16::<SEP, T>(&mut l1, a, &bvals),
                2 => update_lane16::<SEP, T>(&mut l2, a, &bvals),
                _ => update_lane16::<SEP, T>(&mut l3, a, &bvals),
            }
        }
        let mut partials = [T::zero(); 16];
        for cell in 0..16 {
            let get = |lane_arr: &[T; 16]| lane_arr.get(cell).copied().unwrap_or_else(T::zero);
            let partial = get(&l0).add(get(&l1)).add(get(&l2).add(get(&l3)));
            if let Some(slot) = partials.get_mut(cell) {
                *slot = partial;
            }
        }
        if n_leaves <= 2 {
            if leaf == 0 {
                first = partials;
            } else {
                for (idx2, cell) in c_cells.iter_mut().enumerate() {
                    let f = first.get(idx2).copied().unwrap_or_else(T::zero);
                    let p = partials.get(idx2).copied().unwrap_or_else(T::zero);
                    *cell = f.add(p);
                }
            }
        } else {
            for (scratch, partial) in scratches.iter_mut().zip(partials.iter()) {
                scratch.push(*partial);
            }
        }
    }
    if n_leaves == 1 {
        for (cell, &p) in c_cells.iter_mut().zip(first.iter()) {
            *cell = p;
        }
        return;
    }
    if n_leaves == 0 {
        for cell in c_cells.iter_mut() {
            *cell = T::zero();
        }
        return;
    }
    if n_leaves > 2 {
        for (cell, scratch) in c_cells.iter_mut().zip(scratches.iter_mut()) {
            *cell = scratch.combine_in_place();
        }
    }
}

/// Dispatch on `mode` once per row block (not per element).
#[inline(always)]
pub(crate) fn gemm_row_block16<T: Red>(
    a_row: &[T],
    bt_block: &[T],
    c_cells: &mut [T],
    scratches: &mut [ReductionScratch<T>; 16],
    k: usize,
    mode: ReductionMode,
) {
    match mode {
        ReductionMode::StrictSep => {
            gemm_row_block16_inner::<true, T>(a_row, bt_block, c_cells, scratches, k)
        }
        ReductionMode::StrictFma => {
            gemm_row_block16_inner::<false, T>(a_row, bt_block, c_cells, scratches, k)
        }
    }
}

/// Width-16 kernel, compiled for the crate's own target features when
/// those already include AVX2/AVX-512, and through a `target_feature`
/// wrapper on baseline x86_64.
#[inline(always)]
pub(crate) fn gemm_row_block16_dispatch<T: Red>(
    a_row: &[T],
    bt_block: &[T],
    c_cells: &mut [T],
    scratches: &mut [ReductionScratch<T>; 16],
    k: usize,
    mode: ReductionMode,
) {
    gemm_row_block16_dispatch_avx512(
        a_row,
        bt_block,
        c_cells,
        scratches,
        k,
        mode,
        crate::dispatch::use_avx512_gemm(),
    );
}

/// Same as [`gemm_row_block16_dispatch`], using a caller-snapshotted
/// AVX-512 choice so row workers honour a test-tier override.
#[inline(always)]
pub(crate) fn gemm_row_block16_dispatch_avx512<T: Red>(
    a_row: &[T],
    bt_block: &[T],
    c_cells: &mut [T],
    scratches: &mut [ReductionScratch<T>; 16],
    k: usize,
    mode: ReductionMode,
    avx512: bool,
) {
    #[cfg(any(target_feature = "avx2", target_feature = "avx512f"))]
    {
        let _ = avx512;
        gemm_row_block16(a_row, bt_block, c_cells, scratches, k, mode);
    }
    #[cfg(all(
        not(target_feature = "avx2"),
        not(target_feature = "avx512f"),
        any(target_arch = "x86", target_arch = "x86_64"),
    ))]
    {
        isa::gemm_row_block16_runtime(a_row, bt_block, c_cells, scratches, k, mode, avx512);
    }
    #[cfg(all(
        not(any(target_feature = "avx2", target_feature = "avx512f")),
        not(any(target_arch = "x86", target_arch = "x86_64")),
    ))]
    {
        let _ = avx512;
        gemm_row_block16(a_row, bt_block, c_cells, scratches, k, mode);
    }
}

/// Baseline x86_64 only: the crate was not compiled with AVX, so the
/// width-16 body is instantiated inside a `target_feature` function.
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "avx2"),
    not(target_feature = "avx512f"),
))]
mod isa {
    #![allow(unsafe_code)]

    use super::{gemm_row_block16, Red};
    use crate::scratch::ReductionScratch;
    use crate::ReductionMode;

    #[target_feature(enable = "avx2,fma")]
    unsafe fn block16_avx2<T: Red>(
        a_row: &[T],
        bt_block: &[T],
        c_cells: &mut [T],
        scratches: &mut [ReductionScratch<T>; 16],
        k: usize,
        mode: ReductionMode,
    ) {
        gemm_row_block16(a_row, bt_block, c_cells, scratches, k, mode);
    }

    #[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
    unsafe fn block16_avx512<T: Red>(
        a_row: &[T],
        bt_block: &[T],
        c_cells: &mut [T],
        scratches: &mut [ReductionScratch<T>; 16],
        k: usize,
        mode: ReductionMode,
    ) {
        gemm_row_block16(a_row, bt_block, c_cells, scratches, k, mode);
    }

    pub(super) fn gemm_row_block16_runtime<T: Red>(
        a_row: &[T],
        bt_block: &[T],
        c_cells: &mut [T],
        scratches: &mut [ReductionScratch<T>; 16],
        k: usize,
        mode: ReductionMode,
        avx512: bool,
    ) {
        // Safety: the width-16 kernel is entered only when the wide
        // GEMM tier is selected, and `set`/`detect` refuse a tier the
        // CPU cannot run. AVX-512 codegen is used only when `avx512`
        // is true, which requires AVX-512F+DQ, AVX2, and FMA.
        unsafe {
            if avx512 {
                block16_avx512(a_row, bt_block, c_cells, scratches, k, mode);
            } else {
                block16_avx2(a_row, bt_block, c_cells, scratches, k, mode);
            }
        }
    }
}
