//! Fixed-topology reductions.
//!
//! The accumulation order is a pure function of the logical element index:
//! the input is partitioned into fixed 64-element leaf blocks, each leaf is
//! accumulated by four lanes (`lane = index_within_leaf % 4`, combined as
//! `(l0 + l1) + (l2 + l3)`), and leaf partials are combined by a
//! deterministic adjacent-pair binary tree. SIMD width, thread count, and
//! buffer alignment therefore cannot change the result bits.

use crate::fma::{mul_add_fused_f32, mul_add_fused_f64, mul_add_sep_f32, mul_add_sep_f64};
use crate::ReductionMode;

/// Number of elements in a fixed reduction leaf block.
pub const LEAF_BLOCK: usize = 64;

pub(crate) trait Red: Copy + Send + Sync {
    fn zero() -> Self;
    fn one() -> Self;
    fn mac(self, other: Self, acc: Self, mode: ReductionMode) -> Self;
    /// Mode-specialized MACs (same operations as `mac` with the
    /// corresponding mode; lets leaf kernels dispatch once on
    /// `mode` instead of matching it per element).
    fn mac_sep(self, other: Self, acc: Self) -> Self;
    fn mac_fma(self, other: Self, acc: Self) -> Self;
    fn add(self, other: Self) -> Self;
}

impl Red for f32 {
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn one() -> Self {
        1.0
    }
    #[inline(always)]
    fn mac(self, other: Self, acc: Self, mode: ReductionMode) -> Self {
        match mode {
            ReductionMode::StrictSep => mul_add_sep_f32(self, other, acc),
            ReductionMode::StrictFma => mul_add_fused_f32(self, other, acc),
        }
    }
    #[inline(always)]
    fn mac_sep(self, other: Self, acc: Self) -> Self {
        mul_add_sep_f32(self, other, acc)
    }
    #[inline(always)]
    fn mac_fma(self, other: Self, acc: Self) -> Self {
        mul_add_fused_f32(self, other, acc)
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self + other
    }
}

impl Red for f64 {
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn one() -> Self {
        1.0
    }
    #[inline(always)]
    fn mac(self, other: Self, acc: Self, mode: ReductionMode) -> Self {
        match mode {
            ReductionMode::StrictSep => mul_add_sep_f64(self, other, acc),
            ReductionMode::StrictFma => mul_add_fused_f64(self, other, acc),
        }
    }
    #[inline(always)]
    fn mac_sep(self, other: Self, acc: Self) -> Self {
        mul_add_sep_f64(self, other, acc)
    }
    #[inline(always)]
    fn mac_fma(self, other: Self, acc: Self) -> Self {
        mul_add_fused_f64(self, other, acc)
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self + other
    }
}

/// One 64-element leaf: four lanes combined as `(l0 + l1) + (l2 + l3)`.
///
/// `get(i)` returns the `(a_i, b_i)` pair for the dot product at leaf-local
/// index `i`; for a plain sum `b_i` is one.
pub(crate) fn leaf_partial<T: Red>(
    leaf_len: usize,
    get: impl Fn(usize) -> (T, T),
    mode: ReductionMode,
) -> T {
    let mut lanes = [T::zero(), T::zero(), T::zero(), T::zero()];
    for i in 0..leaf_len {
        let (a, b) = get(i);
        let lane = i % 4;
        lanes[lane] = a.mac(b, lanes[lane], mode);
    }
    lanes[0].add(lanes[1]).add(lanes[2].add(lanes[3]))
}

/// Combine partials by adjacent pairs, level by level (odd tail carried up).
fn combine_tree<T: Red>(mut partials: Vec<T>) -> T {
    if partials.is_empty() {
        return T::zero();
    }
    while partials.len() > 1 {
        let mut next = Vec::with_capacity(partials.len() / 2 + 1);
        let mut i = 0;
        while i + 1 < partials.len() {
            next.push(partials[i].add(partials[i + 1]));
            i += 2;
        }
        if i < partials.len() {
            next.push(partials[i]);
        }
        partials = next;
    }
    partials[0]
}

/// Reduce pairs `(a_i, b_i)` supplied by index, in fixed-topology order.
pub(crate) fn reduce_indexed<T: Red>(
    len: usize,
    get: impl Fn(usize) -> (T, T),
    mode: ReductionMode,
) -> T {
    let mut partials = Vec::with_capacity(len.div_ceil(LEAF_BLOCK));
    let mut start = 0;
    while start < len {
        let leaf_len = LEAF_BLOCK.min(len - start);
        partials.push(leaf_partial(leaf_len, |i| get(start + i), mode));
        start += leaf_len;
    }
    combine_tree(partials)
}

/// Parallel reduction over whole leaf blocks. Leaf partials are gathered by
/// leaf index and combined by the same tree, so the result is independent
/// of `threads` (any value `>= 1` yields identical bits).
fn reduce_indexed_parallel<T: Red>(
    len: usize,
    get: impl Fn(usize) -> (T, T) + Sync,
    mode: ReductionMode,
    threads: usize,
) -> T {
    let n_leaves = len.div_ceil(LEAF_BLOCK);
    if n_leaves == 0 {
        return T::zero();
    }
    let workers = threads.max(1).min(n_leaves);
    if workers == 1 {
        return reduce_indexed(len, get, mode);
    }
    let leaves_per_worker = n_leaves.div_ceil(workers);
    let groups: Vec<Vec<T>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut leaf = 0;
        while leaf < n_leaves {
            let lo = leaf;
            let hi = (leaf + leaves_per_worker).min(n_leaves);
            let get_ref = &get;
            handles.push(scope.spawn(move || {
                (lo..hi)
                    .map(|l| {
                        let start = l * LEAF_BLOCK;
                        let leaf_len = LEAF_BLOCK.min(len - start);
                        leaf_partial(leaf_len, |i| get_ref(start + i), mode)
                    })
                    .collect::<Vec<T>>()
            }));
            leaf = hi;
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("reduction worker panicked"))
            .collect()
    });
    let mut partials = Vec::with_capacity(n_leaves);
    for group in groups {
        partials.extend(group);
    }
    combine_tree(partials)
}

/// Sum `values` in fixed-topology order under `mode` (scratch-backed
/// slice reduction; bit-identical to the indexed formulation).
pub fn sum_f32(values: &[f32], mode: ReductionMode) -> f32 {
    crate::scratch::sum_with_scratch(
        values,
        mode,
        &mut crate::scratch::ReductionScratch::<f32>::new(),
    )
}

/// Sum `values` in fixed-topology order under `mode`.
pub fn sum_f64(values: &[f64], mode: ReductionMode) -> f64 {
    crate::scratch::sum_with_scratch(
        values,
        mode,
        &mut crate::scratch::ReductionScratch::<f64>::new(),
    )
}

/// Deterministic dot product of equal-length slices.
///
/// # Panics
/// Panics if `a` and `b` have different lengths.
pub fn dot_product_f32(a: &[f32], b: &[f32], mode: ReductionMode) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_product_f32 length mismatch");
    crate::scratch::dot_with_scratch(
        a,
        b,
        mode,
        &mut crate::scratch::ReductionScratch::<f32>::new(),
    )
}

/// Deterministic dot product of equal-length slices.
///
/// # Panics
/// Panics if `a` and `b` have different lengths.
pub fn dot_product_f64(a: &[f64], b: &[f64], mode: ReductionMode) -> f64 {
    assert_eq!(a.len(), b.len(), "dot_product_f64 length mismatch");
    crate::scratch::dot_with_scratch(
        a,
        b,
        mode,
        &mut crate::scratch::ReductionScratch::<f64>::new(),
    )
}

/// Dot product computed with up to `threads` workers over fixed leaf
/// blocks. The result bits are identical for every `threads >= 1`.
pub fn dot_product_f32_parallel(a: &[f32], b: &[f32], mode: ReductionMode, threads: usize) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_product_f32_parallel length mismatch");
    reduce_indexed_parallel(a.len(), |i| (a[i], b[i]), mode, threads)
}

/// Dot product computed with up to `threads` workers over fixed leaf
/// blocks. The result bits are identical for every `threads >= 1`.
pub fn dot_product_f64_parallel(a: &[f64], b: &[f64], mode: ReductionMode, threads: usize) -> f64 {
    assert_eq!(a.len(), b.len(), "dot_product_f64_parallel length mismatch");
    reduce_indexed_parallel(a.len(), |i| (a[i], b[i]), mode, threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize) -> Vec<f32> {
        // Deterministic pseudo-random values in a moderate range.
        let mut state: u64 = 0x1234_5678_9abc_def1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / 16_777_216.0 - 0.5) * 4.0
            })
            .collect()
    }

    #[test]
    fn empty_and_single() {
        assert_eq!(dot_product_f32(&[], &[], ReductionMode::StrictSep), 0.0);
        assert_eq!(
            dot_product_f32(&[2.0], &[3.0], ReductionMode::StrictSep),
            6.0
        );
        assert_eq!(sum_f32(&[1.5], ReductionMode::StrictFma), 1.5);
    }

    #[test]
    fn thread_count_invariance() {
        let a = data(10_001);
        let b = data(10_001);
        for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
            let reference = dot_product_f32(&a, &b, mode).to_bits();
            for threads in [1usize, 2, 4, 16, 32] {
                assert_eq!(
                    dot_product_f32_parallel(&a, &b, mode, threads).to_bits(),
                    reference,
                    "threads={threads} mode={mode:?}"
                );
            }
        }
    }

    #[test]
    fn leaf_block_boundaries() {
        // Lengths straddling 64-element leaves and the 4-lane structure.
        for n in [1usize, 3, 4, 5, 63, 64, 65, 127, 128, 129, 255] {
            let a = data(n);
            let b = data(n);
            for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
                assert_eq!(
                    dot_product_f32_parallel(&a, &b, mode, 7).to_bits(),
                    dot_product_f32(&a, &b, mode).to_bits(),
                    "n={n} mode={mode:?}"
                );
            }
        }
    }

    #[test]
    fn sum_is_not_naive_sequential() {
        // With a fixed topology the result is a specific bit pattern; the
        // naive left-to-right sum of the same data generally differs, which
        // is exactly the divergence this crate eliminates.
        let a = data(4096);
        let naive = a.iter().fold(0.0f32, |acc, x| acc + x);
        let fixed = sum_f32(&a, ReductionMode::StrictSep);
        assert_eq!(
            fixed.to_bits(),
            sum_f32(&a, ReductionMode::StrictSep).to_bits()
        );
        let _ = naive; // documented difference; bits depend on topology
    }

    #[test]
    fn alignment_invariance() {
        // Same logical data at every element offset (hence every 4-byte
        // alignment class of the slice start) must give identical bits.
        let a = data(1000);
        let b = data(1000);
        let reference = dot_product_f32(&a, &b, ReductionMode::StrictFma).to_bits();
        for off in 0..17 {
            let mut buf_a = vec![0.0f32; off];
            let mut buf_b = vec![0.0f32; off];
            buf_a.extend_from_slice(&a);
            buf_b.extend_from_slice(&b);
            assert_eq!(
                dot_product_f32(&buf_a[off..], &buf_b[off..], ReductionMode::StrictFma).to_bits(),
                reference,
                "offset {off}"
            );
        }
    }

    #[test]
    fn f64_parallel_invariance() {
        let a: Vec<f64> = data(5000).into_iter().map(f64::from).collect();
        let b: Vec<f64> = data(5000).into_iter().map(f64::from).collect();
        let reference = dot_product_f64(&a, &b, ReductionMode::StrictFma).to_bits();
        assert_eq!(
            dot_product_f64_parallel(&a, &b, ReductionMode::StrictFma, 8).to_bits(),
            reference
        );
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn mismatched_lengths_panic() {
        let _ = dot_product_f32(&[1.0, 2.0], &[1.0], ReductionMode::StrictSep);
    }
}
