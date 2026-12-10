//! Reusable reduction scratch buffer.
//!
//! `dot_with_scratch` runs the exact same 64-element-leaf / 4-lane /
//! adjacent-pair binary-tree reduction as `reduce_indexed`, but leaf
//! partials are written into a caller-owned scratch buffer that is
//! cleared and reused. The tree combine then runs in place (each level
//! compacts pairwise sums toward the front of the same buffer), so after
//! the first call grows the buffer to `ceil(len / 64)` entries, every
//! subsequent dot product performs **zero heap allocations** while
//! producing bit-identical results.

use crate::reduce::{Red, LEAF_BLOCK};
use crate::ReductionMode;

/// Reusable workspace for fixed-tree reduction partials.
pub(crate) struct ReductionScratch<T: Red> {
    partials: Vec<T>,
}

impl<T: Red> ReductionScratch<T> {
    pub(crate) fn new() -> ReductionScratch<T> {
        ReductionScratch {
            partials: Vec::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.partials.clear();
    }

    pub(crate) fn push(&mut self, value: T) {
        self.partials.push(value);
    }

    /// Current number of partials (1 after a combine of a non-empty dot).
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.partials.len()
    }

    /// Allocated capacity; stable across calls once grown (tests assert
    /// the buffer is genuinely reused, not reallocated per dot).
    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.partials.capacity()
    }

    /// Adjacent-pair binary-tree combine, in place: each level writes
    /// pairwise sums toward the front (write index never passes the read
    /// index) and truncates. Identical pairing order to `combine_tree`.
    pub(crate) fn combine_in_place(&mut self) -> T {
        if self.partials.is_empty() {
            return T::zero();
        }
        while self.partials.len() > 1 {
            let mut read = 0usize;
            let mut write = 0usize;
            while read < self.partials.len() {
                let value = if read + 1 < self.partials.len() {
                    let a = self.partials.get(read).copied().unwrap_or_else(T::zero);
                    let b = self.partials.get(read + 1).copied().unwrap_or_else(T::zero);
                    read += 2;
                    a.add(b)
                } else {
                    let v = self.partials.get(read).copied().unwrap_or_else(T::zero);
                    read += 1;
                    v
                };
                if let Some(slot) = self.partials.get_mut(write) {
                    *slot = value;
                }
                write += 1;
            }
            self.partials.truncate(write);
        }
        self.partials.first().copied().unwrap_or_else(T::zero)
    }
}

/// One 64-element leaf over contiguous slices, unrolled by groups of
/// four. Lane `j` receives exactly elements `j, j+4, j+8, ...` — the
/// same per-lane operation sequence as the indexed `leaf_partial` —
/// and lanes combine as `(l0 + l1) + (l2 + l3)`, so results are
/// bit-identical while the compiler sees fixed-width groups instead
/// of a closure with dynamic lane indexing.
/// Mode-specialized MAC dispatch (compile-time branch).
fn mac_mode<const SEP: bool, T: Red>(a: T, b: T, acc: T) -> T {
    if SEP {
        a.mac_sep(b, acc)
    } else {
        a.mac_fma(b, acc)
    }
}

fn leaf_slices_inner<const SEP: bool, T: Red>(a: &[T], b: &[T]) -> T {
    let mut lanes = [T::zero(); 4];
    let (a_full, a_rem) = a.as_chunks::<4>();
    let (b_full, b_rem) = b.as_chunks::<4>();
    for (ac, bc) in a_full.iter().zip(b_full.iter()) {
        let mut ai = ac.iter();
        let mut bi = bc.iter();
        let a0 = ai.next().copied().unwrap_or_else(T::zero);
        let a1 = ai.next().copied().unwrap_or_else(T::zero);
        let a2 = ai.next().copied().unwrap_or_else(T::zero);
        let a3 = ai.next().copied().unwrap_or_else(T::zero);
        let b0 = bi.next().copied().unwrap_or_else(T::zero);
        let b1 = bi.next().copied().unwrap_or_else(T::zero);
        let b2 = bi.next().copied().unwrap_or_else(T::zero);
        let b3 = bi.next().copied().unwrap_or_else(T::zero);
        let [l0, l1, l2, l3] = &mut lanes;
        *l0 = mac_mode::<SEP, T>(a0, b0, *l0);
        *l1 = mac_mode::<SEP, T>(a1, b1, *l1);
        *l2 = mac_mode::<SEP, T>(a2, b2, *l2);
        *l3 = mac_mode::<SEP, T>(a3, b3, *l3);
    }
    for (idx, (av, bv)) in a_rem.iter().zip(b_rem.iter()).enumerate() {
        if let Some(slot) = lanes.get_mut(idx) {
            *slot = mac_mode::<SEP, T>(*av, *bv, *slot);
        }
    }
    let lane = |i: usize| lanes.get(i).copied().unwrap_or_else(T::zero);
    lane(0).add(lane(1)).add(lane(2).add(lane(3)))
}

/// Sum (MAC against one) version of `leaf_slices`; per-lane sequences
/// match the indexed formulation with pairs `(value, 1)`.
fn leaf_slices_sum_inner<const SEP: bool, T: Red>(a: &[T]) -> T {
    let mut lanes = [T::zero(); 4];
    let (full, rem) = a.as_chunks::<4>();
    for ac in full.iter() {
        let mut ai = ac.iter();
        let a0 = ai.next().copied().unwrap_or_else(T::zero);
        let a1 = ai.next().copied().unwrap_or_else(T::zero);
        let a2 = ai.next().copied().unwrap_or_else(T::zero);
        let a3 = ai.next().copied().unwrap_or_else(T::zero);
        let [l0, l1, l2, l3] = &mut lanes;
        *l0 = mac_mode::<SEP, T>(a0, T::one(), *l0);
        *l1 = mac_mode::<SEP, T>(a1, T::one(), *l1);
        *l2 = mac_mode::<SEP, T>(a2, T::one(), *l2);
        *l3 = mac_mode::<SEP, T>(a3, T::one(), *l3);
    }
    for (idx, av) in rem.iter().enumerate() {
        if let Some(slot) = lanes.get_mut(idx) {
            *slot = mac_mode::<SEP, T>(*av, T::one(), *slot);
        }
    }
    let lane = |i: usize| lanes.get(i).copied().unwrap_or_else(T::zero);
    lane(0).add(lane(1)).add(lane(2).add(lane(3)))
}

/// Dispatch on `mode` once per leaf (not per element).
fn leaf_slices<T: Red>(a: &[T], b: &[T], mode: ReductionMode) -> T {
    match mode {
        ReductionMode::StrictSep => leaf_slices_inner::<true, T>(a, b),
        ReductionMode::StrictFma => leaf_slices_inner::<false, T>(a, b),
    }
}

fn leaf_slices_sum<T: Red>(a: &[T], mode: ReductionMode) -> T {
    match mode {
        ReductionMode::StrictSep => leaf_slices_sum_inner::<true, T>(a),
        ReductionMode::StrictFma => leaf_slices_sum_inner::<false, T>(a),
    }
}

/// Dot product of two equal-length slices via the fixed-tree reduction,
/// reusing `scratch` for leaf partials (zero allocation after warmup).
///
/// # Panics
/// Panics if the slices have different lengths.
pub(crate) fn dot_with_scratch<T: Red>(
    a: &[T],
    b: &[T],
    mode: ReductionMode,
    scratch: &mut ReductionScratch<T>,
) -> T {
    assert_eq!(a.len(), b.len(), "dot_with_scratch length mismatch");
    // One/two-leaf fast path (the GEMM cell sizes): same leaf
    // partials and the same adjacent pairing as the scratch tree
    // ([p0] -> p0, [p0, p1] -> p0 + p1), without touching the
    // scratch vector at all.
    if a.len() <= 2 * LEAF_BLOCK {
        let (a0, a1) = a.split_at(a.len().min(LEAF_BLOCK));
        let (b0, b1) = b.split_at(b.len().min(LEAF_BLOCK));
        let p0 = leaf_slices(a0, b0, mode);
        return if a1.is_empty() {
            p0
        } else {
            p0.add(leaf_slices(a1, b1, mode))
        };
    }
    scratch.clear();
    for (a_leaf, b_leaf) in a.chunks(LEAF_BLOCK).zip(b.chunks(LEAF_BLOCK)) {
        scratch.push(leaf_slices(a_leaf, b_leaf, mode));
    }
    scratch.combine_in_place()
}

/// Sum of a slice via the fixed-tree reduction, reusing `scratch`.
pub(crate) fn sum_with_scratch<T: Red>(
    a: &[T],
    mode: ReductionMode,
    scratch: &mut ReductionScratch<T>,
) -> T {
    scratch.clear();
    for leaf in a.chunks(LEAF_BLOCK) {
        scratch.push(leaf_slices_sum(leaf, mode));
    }
    scratch.combine_in_place()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dot_product_f32, dot_product_f64};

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

    #[test]
    fn scratch_dot_matches_dot_product() {
        let mut scratch = ReductionScratch::<f32>::new();
        for n in [0usize, 1, 3, 4, 63, 64, 65, 129, 1000] {
            let a = gen_f32(n, 42 + n as u64);
            let b = gen_f32(n, 99 + n as u64);
            for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
                assert_eq!(
                    dot_with_scratch(&a, &b, mode, &mut scratch).to_bits(),
                    dot_product_f32(&a, &b, mode).to_bits(),
                    "n={n} mode={mode:?}"
                );
            }
        }
        let a: Vec<f64> = gen_f32(500, 7).into_iter().map(f64::from).collect();
        let b: Vec<f64> = gen_f32(500, 8).into_iter().map(f64::from).collect();
        assert_eq!(
            dot_with_scratch(
                &a,
                &b,
                ReductionMode::StrictSep,
                &mut ReductionScratch::<f64>::new()
            )
            .to_bits(),
            dot_product_f64(&a, &b, ReductionMode::StrictSep).to_bits()
        );
    }

    #[test]
    fn scratch_sum_matches_indexed_reference() {
        // Independent oracle: the original indexed formulation.
        let mut scratch = ReductionScratch::<f32>::new();
        for n in [0usize, 1, 3, 4, 63, 64, 65, 129, 1000] {
            let a = gen_f32(n, 1234 + n as u64);
            for mode in [ReductionMode::StrictSep, ReductionMode::StrictFma] {
                let want = crate::reduce::reduce_indexed(
                    n,
                    |i| (a.get(i).copied().unwrap_or(0.0), 1.0f32),
                    mode,
                );
                assert_eq!(
                    sum_with_scratch(&a, mode, &mut scratch).to_bits(),
                    want.to_bits(),
                    "n={n} mode={mode:?}"
                );
            }
        }
    }

    #[test]
    fn scratch_capacity_is_reused() {
        let mut scratch = ReductionScratch::<f32>::new();
        let a = gen_f32(1024, 1);
        let b = gen_f32(1024, 2);
        let _ = dot_with_scratch(&a, &b, ReductionMode::StrictSep, &mut scratch);
        let cap = scratch.capacity();
        assert!(cap >= 16, "capacity {cap}");
        assert_eq!(scratch.len(), 1);
        // Smaller dots afterwards must not grow (reallocate) the buffer.
        let small = gen_f32(65, 3);
        let _ = dot_with_scratch(&small, &small, ReductionMode::StrictFma, &mut scratch);
        assert_eq!(scratch.capacity(), cap);
        let _ = dot_with_scratch(&a, &b, ReductionMode::StrictSep, &mut scratch);
        assert_eq!(scratch.capacity(), cap);
    }
}
