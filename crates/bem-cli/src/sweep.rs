//! Parallel exhaustive sweep engine (`std` only).
//!
//! The sampled bit-pattern sequence (`u = s * stride` for
//! `s = 0, stride_index, ...` over the full `2^32` space) is split
//! into fixed chunks of 65,536 patterns. Workers in a
//! `std::thread::scope` dynamically claim the next chunk from a shared
//! `AtomicU32` — essential for `sin`, where small exponents take the
//! fast Cody–Waite path and large ones the slow Payne–Hanek path, so
//! static range splits would leave a long tail on one thread.
//!
//! Per-thread statistics are merged after join; disagreement samples
//! are kept as each thread's smallest-input subset, then merged and
//! sorted by input bit pattern and truncated to the sample limit, so
//! reports are thread-count invariant.

use crate::sweep_fns::{same_f32, FnDesc};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

/// Sampled patterns claimed per chunk (dynamic load balancing unit).
const CHUNK_PATTERNS: u64 = 65_536;

/// One recorded host-libm disagreement, for external adjudication.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sample {
    pub input: u32,
    pub bem: u32,
    pub host: u32,
    pub ulp_diff: u64,
}

/// New-vs-legacy compare report (`--compare-legacy`).
#[derive(Clone, Debug)]
pub struct CompareReport {
    pub function: String,
    pub patterns_checked: u64,
    pub stride: u32,
    pub threads: usize,
    pub elapsed_secs: f64,
    /// Bit patterns whose production and legacy outputs differ.
    /// NaN payloads, signed zeros, and subnormals are compared as bits.
    pub differing: u64,
    pub attempts: u64,
    pub fallbacks: u64,
    pub samples: Vec<Sample>,
}

impl CompareReport {
    pub fn fallback_rate(&self) -> f64 {
        if self.attempts == 0 {
            0.0
        } else {
            self.fallbacks as f64 / self.attempts as f64
        }
    }

    pub fn throughput_mpatterns_per_sec(&self) -> f64 {
        if self.elapsed_secs > 0.0 {
            self.patterns_checked as f64 / self.elapsed_secs / 1e6
        } else {
            f64::INFINITY
        }
    }
}

/// Final per-function sweep report.
#[derive(Clone, Debug)]
pub struct FnReport {
    pub function: String,
    pub patterns_checked: u64,
    pub stride: u32,
    pub threads: usize,
    pub elapsed_secs: f64,
    /// Primary-oracle mismatches (`bem_f32` vs `bem_f64` cast).
    pub mismatches_f64: u64,
    /// Host-libm disagreements (`None` = no host oracle, e.g. erf).
    pub host_disagreements: Option<u64>,
    pub max_host_ulp: Option<u64>,
    /// Smallest-input disagreement samples (≤ sample limit).
    pub samples: Vec<Sample>,
}

impl FnReport {
    pub fn throughput_mpatterns_per_sec(&self) -> f64 {
        if self.elapsed_secs > 0.0 {
            self.patterns_checked as f64 / self.elapsed_secs / 1e6
        } else {
            f64::INFINITY
        }
    }
}

/// Per-thread accumulator (merged deterministically after join).
#[derive(Default)]
struct LocalStats {
    checked: u64,
    mismatches_f64: u64,
    host_disagreements: u64,
    max_host_ulp: u64,
    samples: Vec<Sample>,
}

/// ULP distance via the monotonic sign-magnitude mapping.
fn ulp_distance_bits(a: u32, b: u32) -> u64 {
    fn mono(bits: u32) -> u32 {
        if bits & 0x8000_0000 != 0 {
            !bits
        } else {
            bits | 0x8000_0000
        }
    }
    mono(a).abs_diff(mono(b)) as u64
}

/// Keep only a worker's `limit` smallest-input samples (bounded
/// selection), so the merged global smallest-`limit` set is exact
/// regardless of which thread found which disagreement.
fn offer_sample(samples: &mut Vec<Sample>, sample: Sample, limit: usize) {
    if limit == 0 {
        return;
    }
    if samples.len() < limit {
        samples.push(sample);
        return;
    }
    // Find the current largest-input sample; replace only if smaller.
    let mut worst_idx: Option<usize> = None;
    let mut worst_input = 0u32;
    for (idx, s) in samples.iter().enumerate() {
        if worst_idx.is_none() || s.input >= worst_input {
            worst_idx = Some(idx);
            worst_input = s.input;
        }
    }
    if let Some(idx) = worst_idx {
        if sample.input < worst_input {
            if let Some(slot) = samples.get_mut(idx) {
                *slot = sample;
            }
        }
    }
}

/// Run one function's sweep over sampled patterns `s * stride`.
pub fn run_sweep(desc: &FnDesc, threads: usize, stride: u32, sample_limit: usize) -> FnReport {
    let stride64 = stride.max(1) as u64;
    let total_patterns = (1u64 << 32).div_ceil(stride64);
    let total_chunks = total_patterns.div_ceil(CHUNK_PATTERNS);
    let workers = threads.max(1);
    let next_chunk = AtomicU32::new(0);
    let started = Instant::now();

    let locals: Vec<LocalStats> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let next_chunk = &next_chunk;
            handles.push(scope.spawn(move || {
                let mut local = LocalStats::default();
                loop {
                    let chunk = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if u64::from(chunk) >= total_chunks {
                        break;
                    }
                    let first = u64::from(chunk) * CHUNK_PATTERNS;
                    let end = (first + CHUNK_PATTERNS).min(total_patterns);
                    for s in first..end {
                        let input_bits = (s * stride64) as u32;
                        let x = f32::from_bits(input_bits);
                        local.checked += 1;
                        let bem = (desc.bem_f32)(x);
                        let via_f64 = (desc.bem_f64_cast)(x);
                        if !same_f32(bem, via_f64) {
                            local.mismatches_f64 += 1;
                        }
                        if let Some(host_fn) = desc.host_f32 {
                            let host = host_fn(x);
                            if !same_f32(bem, host) {
                                local.host_disagreements += 1;
                                let d = ulp_distance_bits(bem.to_bits(), host.to_bits());
                                local.max_host_ulp = local.max_host_ulp.max(d);
                                offer_sample(
                                    &mut local.samples,
                                    Sample {
                                        input: input_bits,
                                        bem: bem.to_bits(),
                                        host: host.to_bits(),
                                        ulp_diff: d,
                                    },
                                    sample_limit,
                                );
                            }
                        }
                    }
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("sweep worker panicked"))
            .collect()
    });

    let elapsed_secs = started.elapsed().as_secs_f64();
    let mut report = FnReport {
        function: format!("{}_f32", desc.name),
        patterns_checked: 0,
        stride: stride.max(1),
        threads: workers,
        elapsed_secs,
        mismatches_f64: 0,
        host_disagreements: if desc.host_f32.is_some() {
            Some(0)
        } else {
            None
        },
        max_host_ulp: if desc.host_f32.is_some() {
            Some(0)
        } else {
            None
        },
        samples: Vec::new(),
    };
    for local in locals {
        report.patterns_checked += local.checked;
        report.mismatches_f64 += local.mismatches_f64;
        if let Some(total) = report.host_disagreements.as_mut() {
            *total += local.host_disagreements;
        }
        if let Some(mx) = report.max_host_ulp.as_mut() {
            *mx = (*mx).max(local.max_host_ulp);
        }
        report.samples.extend(local.samples);
    }
    report.samples.sort_by_key(|s| s.input);
    report.samples.truncate(sample_limit);
    report
}

#[derive(Default)]
struct CompareLocal {
    checked: u64,
    differing: u64,
    attempts: u64,
    fallbacks: u64,
    samples: Vec<Sample>,
}

/// Compare production f32 output with the legacy DD kernel on every
/// sampled pattern. Requires `desc.legacy_f32`.
pub fn run_compare_legacy(
    desc: &FnDesc,
    threads: usize,
    stride: u32,
    sample_limit: usize,
) -> Result<CompareReport, String> {
    let legacy = desc
        .legacy_f32
        .ok_or_else(|| format!("{} has no legacy f32 kernel", desc.name))?;
    let stride64 = stride.max(1) as u64;
    let total_patterns = (1u64 << 32).div_ceil(stride64);
    let total_chunks = total_patterns.div_ceil(CHUNK_PATTERNS);
    let workers = threads.max(1);
    let next_chunk = AtomicU32::new(0);
    let started = Instant::now();

    let locals: Vec<CompareLocal> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let next_chunk = &next_chunk;
            handles.push(scope.spawn(move || {
                bem_elem::reset_quick_stats();
                let mut local = CompareLocal::default();
                loop {
                    let chunk = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if u64::from(chunk) >= total_chunks {
                        break;
                    }
                    let first = u64::from(chunk) * CHUNK_PATTERNS;
                    let end = (first + CHUNK_PATTERNS).min(total_patterns);
                    for s in first..end {
                        let input_bits = (s * stride64) as u32;
                        let x = f32::from_bits(input_bits);
                        local.checked += 1;
                        let new = (desc.bem_f32)(x);
                        let old = legacy(x);
                        if new.to_bits() != old.to_bits() {
                            local.differing += 1;
                            offer_sample(
                                &mut local.samples,
                                Sample {
                                    input: input_bits,
                                    bem: new.to_bits(),
                                    host: old.to_bits(),
                                    ulp_diff: ulp_distance_bits(new.to_bits(), old.to_bits()),
                                },
                                sample_limit,
                            );
                        }
                    }
                }
                let (ea, ef, la, lf) = bem_elem::f32_stats_snapshot();
                if desc.name == "exp" {
                    local.attempts = ea;
                    local.fallbacks = ef;
                } else if desc.name == "ln" {
                    local.attempts = la;
                    local.fallbacks = lf;
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("sweep worker panicked"))
            .collect()
    });

    let elapsed_secs = started.elapsed().as_secs_f64();
    let mut report = CompareReport {
        function: format!("{}_f32", desc.name),
        patterns_checked: 0,
        stride: stride.max(1),
        threads: workers,
        elapsed_secs,
        differing: 0,
        attempts: 0,
        fallbacks: 0,
        samples: Vec::new(),
    };
    for local in locals {
        report.patterns_checked += local.checked;
        report.differing += local.differing;
        report.attempts += local.attempts;
        report.fallbacks += local.fallbacks;
        report.samples.extend(local.samples);
    }
    report.samples.sort_by_key(|s| s.input);
    report.samples.truncate(sample_limit);
    Ok(report)
}

/// Print one new-vs-legacy compare summary.
pub fn print_compare_report(report: &CompareReport) {
    println!(
        "{} compare-legacy patterns={} stride={} threads={} elapsed={:.2}s throughput={:.2} Mpatterns/s differing={}",
        report.function,
        report.patterns_checked,
        report.stride,
        report.threads,
        report.elapsed_secs,
        report.throughput_mpatterns_per_sec(),
        report.differing
    );
    println!(
        "  fast-path fallback={} / {} rate={:.6}",
        report.fallbacks,
        report.attempts,
        report.fallback_rate()
    );
    for s in &report.samples {
        println!(
            "  sample input={:08x} new={:08x} legacy={:08x} ulp_diff={}",
            s.input, s.bem, s.host, s.ulp_diff
        );
    }
}

/// Print one function's clean summary block.
pub fn print_report(report: &FnReport) {
    println!(
        "{} patterns={} stride={} threads={} elapsed={:.2}s throughput={:.2} Mpatterns/s f64-mismatches={}",
        report.function,
        report.patterns_checked,
        report.stride,
        report.threads,
        report.elapsed_secs,
        report.throughput_mpatterns_per_sec(),
        report.mismatches_f64
    );
    match (report.host_disagreements, report.max_host_ulp) {
        (Some(n), Some(mx)) => {
            println!("  host-libm disagreements={n} max-host-ulp={mx}");
        }
        _ => println!("  host-libm disagreements=N/A max-host-ulp=N/A"),
    }
    for s in &report.samples {
        println!(
            "  sample input={:08x} bem={:08x} host={:08x} ulp_diff={}",
            s.input, s.bem, s.host, s.ulp_diff
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sweep_fns::descriptor;

    #[test]
    fn thread_count_invariance_strided() {
        let desc = descriptor("tanh").expect("tanh descriptor");
        let one = run_sweep(desc, 1, 65_537, 16);
        let four = run_sweep(desc, 4, 65_537, 16);
        assert_eq!(one.patterns_checked, four.patterns_checked);
        assert_eq!(one.mismatches_f64, four.mismatches_f64);
        assert_eq!(one.host_disagreements, four.host_disagreements);
        assert_eq!(one.max_host_ulp, four.max_host_ulp);
        assert_eq!(one.samples, four.samples);
        assert_eq!(one.mismatches_f64, 0);
        assert!(one.patterns_checked >= 65_536);
    }

    #[test]
    fn stride_one_counts_full_space_on_small_fake() {
        // Stride near 2^32 samples only u=0 (and proves pattern math).
        let desc = descriptor("erf").expect("erf descriptor");
        let r = run_sweep(desc, 2, u32::MAX, 16);
        assert_eq!(r.patterns_checked, 2); // u = 0 and u = u32::MAX
        assert_eq!(r.mismatches_f64, 0);
        assert!(r.host_disagreements.is_none());
        assert!(r.max_host_ulp.is_none());
        let big_stride = 1_000_003u32;
        let r = run_sweep(desc, 2, big_stride, 4);
        assert_eq!(
            r.patterns_checked,
            (1u64 << 32).div_ceil(u64::from(big_stride))
        );
    }

    #[test]
    fn offer_sample_keeps_smallest_inputs() {
        let mk = |input: u32| Sample {
            input,
            bem: 0,
            host: 1,
            ulp_diff: 2,
        };
        let mut samples: Vec<Sample> = Vec::new();
        for v in [50u32, 10, 40, 20, 30] {
            offer_sample(&mut samples, mk(v), 3);
        }
        samples.sort_by_key(|s| s.input);
        let kept: Vec<u32> = samples.iter().map(|s| s.input).collect();
        assert_eq!(kept, vec![10, 20, 30]);
    }

    #[test]
    fn compare_legacy_strided_exp_ln_zero_diffs() {
        for name in ["exp", "ln"] {
            let desc = descriptor(name).expect("desc");
            let r = run_compare_legacy(desc, 2, 65_537, 8).expect("legacy");
            assert_eq!(r.differing, 0, "{name} differing={}", r.differing);
            assert!(r.patterns_checked >= 65_536);
        }
    }

    #[test]
    fn ulp_distance_sign_magnitude() {
        assert_eq!(ulp_distance_bits(0x3F80_0000, 0x3F80_0001), 1);
        assert_eq!(ulp_distance_bits(0xBF80_0000, 0x3F80_0000), 0x7F00_0001);
        assert_eq!(ulp_distance_bits(0, 0), 0);
    }
}
