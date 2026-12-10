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

use crate::reduce::{leaf_partial, Red, LEAF_BLOCK};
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
    scratch.clear();
    for (a_leaf, b_leaf) in a.chunks(LEAF_BLOCK).zip(b.chunks(LEAF_BLOCK)) {
        scratch.push(leaf_partial(
            a_leaf.len(),
            |i| {
                (
                    a_leaf.get(i).copied().unwrap_or_else(T::zero),
                    b_leaf.get(i).copied().unwrap_or_else(T::zero),
                )
            },
            mode,
        ));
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
