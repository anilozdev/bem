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
        for (scratch, partial) in scratches.iter_mut().zip(partials.iter()) {
            scratch.push(*partial);
        }
    }
    for (cell, scratch) in c_cells.iter_mut().zip(scratches.iter_mut()) {
        *cell = scratch.combine_in_place();
    }
}
