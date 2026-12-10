//! Measurement engine: warmup + multi-sample timing with `Instant` and
//! `black_box`, median/p95 statistics, and BEM-vs-baseline overhead.
//!
//! Each measured closure performs one whole "op" (a dot product of a
//! given length, one GEMM, or one pass over an element array). To keep
//! timer overhead negligible, the harness calibrates an inner repeat
//! count so one sample lasts at least ~2 ms, then reports per-op times
//! as `elapsed / repeats`. No `unsafe` code anywhere.

use std::hint::black_box;
use std::time::Instant;

/// Minimum wall time targeted for a single sample.
const TARGET_SAMPLE_NS: f64 = 2_000_000.0;
/// Upper bound on calibrated inner repeats per sample.
const MAX_REPS: u64 = 10_000_000;

/// Timing configuration shared by all scenarios.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BenchConfig {
    /// Warmup rounds executed (and discarded) before sampling.
    pub warmup: usize,
    /// Number of samples collected per implementation.
    pub samples: usize,
}

impl Default for BenchConfig {
    fn default() -> Self {
        BenchConfig {
            warmup: 3,
            samples: 21,
        }
    }
}

/// Statistics over per-op sample durations (nanoseconds per batch).
#[derive(Clone, Debug)]
pub struct Stats {
    pub samples_ns: Vec<f64>,
    pub median_ns: f64,
    pub p95_ns: f64,
}

impl Stats {
    pub fn from_samples(samples_ns: Vec<f64>) -> Stats {
        assert!(!samples_ns.is_empty(), "Stats needs at least one sample");
        let mut sorted = samples_ns.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = sorted.len();
        let median_ns = if n % 2 == 1 {
            sorted.get(n / 2).copied().unwrap_or(f64::NAN)
        } else {
            let a = sorted.get(n / 2 - 1).copied().unwrap_or(f64::NAN);
            let b = sorted.get(n / 2).copied().unwrap_or(f64::NAN);
            (a + b) / 2.0
        };
        let rank = ((0.95 * n as f64).ceil() as usize).clamp(1, n);
        let p95_ns = sorted.get(rank - 1).copied().unwrap_or(f64::NAN);
        Stats {
            samples_ns,
            median_ns,
            p95_ns,
        }
    }
}

/// Time `f` with warmup rounds, calibration, and `config.samples`
/// samples. Returns per-op statistics (one op = one call of `f`).
pub fn measure<F, R>(config: BenchConfig, mut f: F) -> Stats
where
    F: FnMut() -> R,
{
    for _ in 0..config.warmup {
        black_box(f());
    }
    // Calibrate repeats so one sample measures >= TARGET_SAMPLE_NS.
    let mut reps: u64 = 1;
    loop {
        let start = Instant::now();
        for _ in 0..reps {
            black_box(f());
        }
        let elapsed = start.elapsed().as_nanos() as f64;
        if elapsed >= TARGET_SAMPLE_NS || reps >= MAX_REPS {
            break;
        }
        reps = reps.saturating_mul(10).min(MAX_REPS);
    }
    let sample_count = config.samples.max(1);
    let mut samples = Vec::with_capacity(sample_count);
    for _ in 0..sample_count {
        let start = Instant::now();
        for _ in 0..reps {
            black_box(f());
        }
        let elapsed = start.elapsed().as_nanos() as f64;
        samples.push(elapsed / reps as f64);
    }
    Stats::from_samples(samples)
}

/// One paired benchmark result: BEM vs baseline on identical inputs.
#[derive(Clone, Debug)]
pub struct BenchResult {
    pub name: String,
    pub size: String,
    /// Work units processed by one op (elements or MACs).
    pub elems_per_op: u64,
    /// Floating-point operations counted for one op (0 if not applicable).
    pub flops_per_op: u64,
    /// Divisor converting per-batch ns to the reported "ns/op"
    /// (1 for whole-vector ops, element count for elementwise baselines).
    pub per_op_divisor: u64,
    pub baseline: Stats,
    pub bem: Stats,
}

impl BenchResult {
    pub fn overhead(&self) -> f64 {
        if self.baseline.median_ns > 0.0 {
            self.bem.median_ns / self.baseline.median_ns
        } else {
            f64::INFINITY
        }
    }

    pub fn baseline_ns_per_op(&self) -> f64 {
        self.baseline.median_ns / self.per_op_divisor.max(1) as f64
    }

    pub fn bem_ns_per_op(&self) -> f64 {
        self.bem.median_ns / self.per_op_divisor.max(1) as f64
    }

    /// Elements (or MACs) per second at the BEM median.
    pub fn bem_elems_per_sec(&self) -> f64 {
        if self.bem.median_ns > 0.0 {
            self.elems_per_op as f64 / (self.bem.median_ns * 1e-9)
        } else {
            f64::INFINITY
        }
    }

    /// GFLOP/s at the BEM median (1 flop/ns == 1 GFLOP/s).
    pub fn bem_gflops(&self) -> f64 {
        if self.bem.median_ns > 0.0 {
            self.flops_per_op as f64 / self.bem.median_ns
        } else {
            0.0
        }
    }

    /// Elements (or MACs) per second at the baseline median.
    pub fn baseline_elems_per_sec(&self) -> f64 {
        if self.baseline.median_ns > 0.0 {
            self.elems_per_op as f64 / (self.baseline.median_ns * 1e-9)
        } else {
            f64::INFINITY
        }
    }

    /// GFLOP/s at the baseline median.
    pub fn baseline_gflops(&self) -> f64 {
        if self.baseline.median_ns > 0.0 {
            self.flops_per_op as f64 / self.baseline.median_ns
        } else {
            0.0
        }
    }
}

/// Measure a baseline/BEM pair and build the result.
#[allow(clippy::too_many_arguments)]
pub fn compare<F, G>(
    config: BenchConfig,
    name: &str,
    size: &str,
    elems_per_op: u64,
    flops_per_op: u64,
    per_op_divisor: u64,
    mut baseline: F,
    mut bem: G,
) -> BenchResult
where
    F: FnMut() -> f64,
    G: FnMut() -> f64,
{
    let baseline_stats = measure(config, &mut baseline);
    let bem_stats = measure(config, &mut bem);
    BenchResult {
        name: name.to_string(),
        size: size.to_string(),
        elems_per_op,
        flops_per_op,
        per_op_divisor,
        baseline: baseline_stats,
        bem: bem_stats,
    }
}

/// Whether `name` passes an optional case-insensitive substring filter.
pub fn should_run(filter: Option<&str>, name: &str) -> bool {
    match filter {
        None => true,
        Some(f) => name.to_lowercase().contains(&f.to_lowercase()),
    }
}

/// Aligned Markdown table with the required columns.
pub fn format_table(results: &[BenchResult]) -> String {
    let mut out = String::new();
    out.push_str("| Benchmark | Size | Baseline (ns/op) | BEM (ns/op) | Overhead |\n");
    out.push_str("|---|---:|---:|---:|---:|\n");
    for r in results {
        out.push_str(&format!(
            "| {} | {} | {:.1} | {:.1} | {:.2}x |\n",
            r.name,
            r.size,
            r.baseline_ns_per_op(),
            r.bem_ns_per_op(),
            r.overhead()
        ));
    }
    out
}

/// Machine-readable CSV with a header row.
pub fn format_csv(results: &[BenchResult]) -> String {
    let mut out = String::new();
    out.push_str("benchmark,size,baseline_ns_per_op,bem_ns_per_op,overhead_x,baseline_median_ns,bem_median_ns,baseline_p95_ns,bem_p95_ns,baseline_elems_per_sec,bem_elems_per_sec,baseline_gflops,bem_gflops,samples\n");
    for r in results {
        out.push_str(&format!(
            "{},{},{:.3},{:.3},{:.4},{:.3},{:.3},{:.3},{:.3},{:.0},{:.0},{:.4},{:.4},{}\n",
            r.name,
            r.size,
            r.baseline_ns_per_op(),
            r.bem_ns_per_op(),
            r.overhead(),
            r.baseline.median_ns,
            r.bem.median_ns,
            r.baseline.p95_ns,
            r.bem.p95_ns,
            r.baseline_elems_per_sec(),
            r.bem_elems_per_sec(),
            r.baseline_gflops(),
            r.bem_gflops(),
            r.baseline.samples_ns.len()
        ));
    }
    out
}

/// Deterministic xorshift64* generator for identical bench inputs.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng { state: seed | 1 }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform value in `[0, 1)` from the top 53 bits.
    pub fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    pub fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    pub fn vec_f64(&mut self, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|_| self.range_f64(lo, hi)).collect()
    }

    pub fn vec_f32(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|_| (lo as f64 + (hi as f64 - lo as f64) * self.unit()) as f32)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_p95() {
        let s = Stats::from_samples(vec![10.0, 30.0, 20.0, 50.0, 40.0]);
        assert_eq!(s.median_ns, 30.0);
        // p95 rank = ceil(0.95*5) = 5 -> largest element.
        assert_eq!(s.p95_ns, 50.0);
        let even = Stats::from_samples(vec![10.0, 20.0, 30.0, 40.0]);
        assert_eq!(even.median_ns, 25.0);
    }

    #[test]
    fn measure_collects_configured_samples() {
        let config = BenchConfig {
            warmup: 1,
            samples: 5,
        };
        let stats = measure(config, || {
            let mut acc = 0.0f64;
            for i in 0..2000 {
                acc += std::hint::black_box(i as f64).sin();
            }
            acc
        });
        assert_eq!(stats.samples_ns.len(), 5);
        assert!(stats.median_ns > 0.0);
        assert!(stats.p95_ns >= stats.median_ns);
    }

    #[test]
    fn overhead_ratio_and_formatting() {
        let mk = |median: f64| Stats {
            samples_ns: vec![median],
            median_ns: median,
            p95_ns: median,
        };
        let r = BenchResult {
            name: "demo".to_string(),
            size: "64".to_string(),
            elems_per_op: 64,
            flops_per_op: 128,
            per_op_divisor: 1,
            baseline: mk(100.0),
            bem: mk(250.0),
        };
        assert_eq!(r.overhead(), 2.5);
        assert_eq!(r.baseline_ns_per_op(), 100.0);
        assert!((r.bem_gflops() - 128.0 / 250.0).abs() < 1e-12);
        let table = format_table(std::slice::from_ref(&r));
        assert!(table.contains("| Benchmark | Size | Baseline (ns/op) | BEM (ns/op) | Overhead |"));
        assert!(table.contains("| demo | 64 | 100.0 | 250.0 | 2.50x |"));
        let csv = format_csv(std::slice::from_ref(&r));
        assert!(csv.starts_with("benchmark,size,baseline_ns_per_op"));
        assert!(csv.contains("demo,64,100.000,250.000,2.5000"));
    }

    #[test]
    fn rng_is_deterministic() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        let va = a.vec_f64(64, -1.0, 1.0);
        let vb = b.vec_f64(64, -1.0, 1.0);
        assert!(va.iter().zip(vb.iter()).all(|(x, y)| x == y));
        assert!(va.iter().all(|x| (-1.0..1.0).contains(x)));
    }

    #[test]
    fn filter_matching() {
        assert!(should_run(None, "dot_f32"));
        assert!(should_run(Some("DOT"), "dot_f32_strictsep"));
        assert!(!should_run(Some("gemm"), "dot_f32_strictsep"));
    }
}
