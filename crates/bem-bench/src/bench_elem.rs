//! `bem-elem` scenarios: double-double transcendentals vs std f64
//! libm over a 4,096-element deterministic array, plus large-magnitude
//! sin/cos exercising the big-integer (Payne–Hanek) reduction path.
//!
//! Rust `std` exposes no `erf`, so its baseline is the classic
//! Abramowitz–Stegun 7.1.26 polynomial approximation — a pure-`std`
//! stand-in whose cost is representative of a libm call.

use crate::harness::{compare, should_run, BenchConfig, BenchResult, Rng};
use bem_elem::{
    cos_f64, cos_f64_batch, erf_f64, erf_f64_batch, exp_f32, exp_f32_legacy, exp_f64,
    exp_f64_batch, f32_stats_snapshot, ln_f32, ln_f32_legacy, ln_f64, ln_f64_batch,
    log_softmax_f32, log_softmax_f64, logsumexp_f32, logsumexp_f64, pow_f64, quick_stats_snapshot,
    reset_quick_stats, sin_f64, sin_f64_batch, softmax_f32, softmax_f64, sqrt_f64, tanh_f64,
};

/// Maximum allowed Ziv fallback rates on the scalar bench domain.
/// Measured rates on this VM are well below 1 %; the thresholds leave
/// headroom for a different rounding-boundary mix without hiding a
/// broken error bound (which would push the rate toward tens of %).
pub const EXP_FALLBACK_LIMIT: f64 = 0.05;
pub const LN_FALLBACK_LIMIT: f64 = 0.20;

const ELEMS: usize = 4_096;

/// Abramowitz–Stegun erf approximation (std has no erf baseline).
fn erf_baseline(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

pub fn run_all(config: BenchConfig, filter: Option<&str>) -> Vec<BenchResult> {
    let mut out = Vec::new();
    let mut rng = Rng::new(0xE1E1);

    let exp_in = rng.vec_f64(ELEMS, -30.0, 30.0);
    if should_run(filter, "elem_exp") {
        row(&mut out, config, "exp", &exp_in, exp_f64, f64::exp);
    }
    let exp32_in: Vec<f32> = exp_in.iter().map(|x| *x as f32).collect();
    if should_run(filter, "elem_exp_f32") {
        row_f32(&mut out, config, "exp_f32", &exp32_in, exp_f32, f32::exp);
    }
    if should_run(filter, "elem_exp_f32_legacy") {
        row_f32(
            &mut out,
            config,
            "exp_f32_legacy",
            &exp32_in,
            exp_f32_legacy,
            f32::exp,
        );
    }
    if should_run(filter, "elem_exp_f32_batch") {
        let baseline = || exp32_in.iter().map(|x| x.exp()).sum::<f32>() as f64;
        let bem = || exp32_in.iter().map(|x| exp_f32(*x)).sum::<f32>() as f64;
        out.push(compare(
            config,
            "elem_exp_f32_batch",
            &format!("{ELEMS} elems"),
            ELEMS as u64,
            ELEMS as u64,
            ELEMS as u64,
            baseline,
            bem,
        ));
    }
    if should_run(filter, "elem_exp_f32_legacy_batch") {
        let baseline = || exp32_in.iter().map(|x| x.exp()).sum::<f32>() as f64;
        let bem = || exp32_in.iter().map(|x| exp_f32_legacy(*x)).sum::<f32>() as f64;
        out.push(compare(
            config,
            "elem_exp_f32_legacy_batch",
            &format!("{ELEMS} elems"),
            ELEMS as u64,
            ELEMS as u64,
            ELEMS as u64,
            baseline,
            bem,
        ));
    }
    if should_run(filter, "elem_exp_batch") {
        let mut exp_out = vec![0.0f64; ELEMS];
        let baseline = || exp_in.iter().map(|x| x.exp()).sum::<f64>();
        let bem = || {
            exp_f64_batch(&exp_in, &mut exp_out);
            exp_out.iter().sum::<f64>()
        };
        out.push(compare(
            config,
            "elem_exp_batch",
            &format!("{ELEMS} elems"),
            ELEMS as u64,
            ELEMS as u64,
            ELEMS as u64,
            baseline,
            bem,
        ));
    }
    let ln_in: Vec<f64> = (0..ELEMS)
        .map(|_| (rng.range_f64(-20.0, 20.0)).exp2())
        .collect();
    if should_run(filter, "elem_ln") {
        row(&mut out, config, "ln", &ln_in, ln_f64, f64::ln);
    }
    let ln32_in: Vec<f32> = ln_in.iter().map(|x| *x as f32).collect();
    if should_run(filter, "elem_ln_f32") {
        row_f32(&mut out, config, "ln_f32", &ln32_in, ln_f32, f32::ln);
    }
    if should_run(filter, "elem_ln_f32_legacy") {
        row_f32(
            &mut out,
            config,
            "ln_f32_legacy",
            &ln32_in,
            ln_f32_legacy,
            f32::ln,
        );
    }
    if should_run(filter, "elem_ln_f32_batch") {
        let baseline = || ln32_in.iter().map(|x| x.ln()).sum::<f32>() as f64;
        let bem = || ln32_in.iter().map(|x| ln_f32(*x)).sum::<f32>() as f64;
        out.push(compare(
            config,
            "elem_ln_f32_batch",
            &format!("{ELEMS} elems"),
            ELEMS as u64,
            ELEMS as u64,
            ELEMS as u64,
            baseline,
            bem,
        ));
    }
    if should_run(filter, "elem_ln_f32_legacy_batch") {
        let baseline = || ln32_in.iter().map(|x| x.ln()).sum::<f32>() as f64;
        let bem = || ln32_in.iter().map(|x| ln_f32_legacy(*x)).sum::<f32>() as f64;
        out.push(compare(
            config,
            "elem_ln_f32_legacy_batch",
            &format!("{ELEMS} elems"),
            ELEMS as u64,
            ELEMS as u64,
            ELEMS as u64,
            baseline,
            bem,
        ));
    }
    if should_run(filter, "elem_ln_batch") {
        let mut ln_out = vec![0.0f64; ELEMS];
        let baseline = || ln_in.iter().map(|x| x.ln()).sum::<f64>();
        let bem = || {
            ln_f64_batch(&ln_in, &mut ln_out);
            ln_out.iter().sum::<f64>()
        };
        out.push(compare(
            config,
            "elem_ln_batch",
            &format!("{ELEMS} elems"),
            ELEMS as u64,
            ELEMS as u64,
            ELEMS as u64,
            baseline,
            bem,
        ));
    }
    let trig_in = rng.vec_f64(ELEMS, -100.0, 100.0);
    if should_run(filter, "elem_sin") {
        row(&mut out, config, "sin", &trig_in, sin_f64, f64::sin);
    }
    if should_run(filter, "elem_cos") {
        row(&mut out, config, "cos", &trig_in, cos_f64, f64::cos);
    }
    if should_run(filter, "elem_sin_batch") {
        let mut sin_out = vec![0.0f64; ELEMS];
        let baseline = || trig_in.iter().map(|x| x.sin()).sum::<f64>();
        let bem = || {
            sin_f64_batch(&trig_in, &mut sin_out);
            sin_out.iter().sum::<f64>()
        };
        out.push(compare(
            config,
            "elem_sin_batch",
            &format!("{ELEMS} elems"),
            ELEMS as u64,
            ELEMS as u64,
            ELEMS as u64,
            baseline,
            bem,
        ));
    }
    if should_run(filter, "elem_cos_batch") {
        let mut cos_out = vec![0.0f64; ELEMS];
        let baseline = || trig_in.iter().map(|x| x.cos()).sum::<f64>();
        let bem = || {
            cos_f64_batch(&trig_in, &mut cos_out);
            cos_out.iter().sum::<f64>()
        };
        out.push(compare(
            config,
            "elem_cos_batch",
            &format!("{ELEMS} elems"),
            ELEMS as u64,
            ELEMS as u64,
            ELEMS as u64,
            baseline,
            bem,
        ));
    }
    let tanh_in = rng.vec_f64(ELEMS, -10.0, 10.0);
    if should_run(filter, "elem_tanh") {
        row(&mut out, config, "tanh", &tanh_in, tanh_f64, f64::tanh);
    }
    let erf_in = rng.vec_f64(ELEMS, -4.0, 4.0);
    if should_run(filter, "elem_erf") {
        row(&mut out, config, "erf", &erf_in, erf_f64, erf_baseline);
    }
    if should_run(filter, "elem_erf_batch") {
        let mut erf_out = vec![0.0f64; ELEMS];
        let baseline = || erf_in.iter().map(|x| erf_baseline(*x)).sum::<f64>();
        let bem = || {
            erf_f64_batch(&erf_in, &mut erf_out);
            erf_out.iter().sum::<f64>()
        };
        out.push(compare(
            config,
            "elem_erf_batch",
            &format!("{ELEMS} elems"),
            ELEMS as u64,
            ELEMS as u64,
            ELEMS as u64,
            baseline,
            bem,
        ));
    }
    let sqrt_in: Vec<f64> = (0..ELEMS)
        .map(|_| (rng.range_f64(-20.0, 20.0)).exp2())
        .collect();
    if should_run(filter, "elem_sqrt") {
        row(&mut out, config, "sqrt", &sqrt_in, sqrt_f64, f64::sqrt);
    }
    if should_run(filter, "elem_pow") {
        let bases: Vec<f64> = (0..ELEMS)
            .map(|_| rng.range_f64(-3.0, 3.0).exp2())
            .collect();
        let exps = rng.vec_f64(ELEMS, -3.0, 3.0);
        let baseline = || {
            bases
                .iter()
                .zip(exps.iter())
                .map(|(x, y)| x.powf(*y))
                .sum::<f64>()
        };
        let bem = || {
            bases
                .iter()
                .zip(exps.iter())
                .map(|(x, y)| pow_f64(*x, *y))
                .sum::<f64>()
        };
        out.push(compare(
            config,
            "elem_pow",
            &format!("{ELEMS} elems"),
            ELEMS as u64,
            ELEMS as u64,
            ELEMS as u64,
            baseline,
            bem,
        ));
    }
    // Large-magnitude sin/cos: Payne–Hanek big-integer reduction path.
    let large_in: Vec<f64> = (0..ELEMS)
        .map(|_| {
            let mag = rng.range_f64(0.5, 1.5) * 1e30;
            if rng.unit() < 0.5 {
                -mag
            } else {
                mag
            }
        })
        .collect();
    if should_run(filter, "elem_sin_large") {
        row(
            &mut out,
            config,
            "sin_large_1e30",
            &large_in,
            sin_f64,
            f64::sin,
        );
    }
    if should_run(filter, "elem_cos_large") {
        row(
            &mut out,
            config,
            "cos_large_1e30",
            &large_in,
            cos_f64,
            f64::cos,
        );
    }
    if should_run(filter, "elem_sin_large_batch") {
        let mut sin_out = vec![0.0f64; ELEMS];
        let baseline = || large_in.iter().map(|x| x.sin()).sum::<f64>();
        let bem = || {
            sin_f64_batch(&large_in, &mut sin_out);
            sin_out.iter().sum::<f64>()
        };
        out.push(compare(
            config,
            "elem_sin_large_batch",
            &format!("{ELEMS} elems"),
            ELEMS as u64,
            ELEMS as u64,
            ELEMS as u64,
            baseline,
            bem,
        ));
    }
    if should_run(filter, "elem_cos_large_batch") {
        let mut cos_out = vec![0.0f64; ELEMS];
        let baseline = || large_in.iter().map(|x| x.cos()).sum::<f64>();
        let bem = || {
            cos_f64_batch(&large_in, &mut cos_out);
            cos_out.iter().sum::<f64>()
        };
        out.push(compare(
            config,
            "elem_cos_large_batch",
            &format!("{ELEMS} elems"),
            ELEMS as u64,
            ELEMS as u64,
            ELEMS as u64,
            baseline,
            bem,
        ));
    }
    softmax_scenarios(config, filter, &mut out);
    out
}

/// `(exp_fallback_rate, ln_fallback_rate)` on the same domains as
/// `elem_exp` / `elem_ln`. Counters exist only with `quick_stats`.
pub fn measure_quick_fallback() -> (f64, f64, u64, u64, u64, u64) {
    reset_quick_stats();
    let mut rng = Rng::new(0xE1E1);
    let n = 8_192usize;
    for _ in 0..n {
        let x = rng.range_f64(-30.0, 30.0);
        let _ = exp_f64(x);
        let xl = rng.range_f64(-20.0, 20.0).exp2();
        let _ = ln_f64(xl);
    }
    let (ea, ef, la, lf) = quick_stats_snapshot();
    let exp_rate = if ea == 0 { 1.0 } else { ef as f64 / ea as f64 };
    let ln_rate = if la == 0 { 1.0 } else { lf as f64 / la as f64 };
    (exp_rate, ln_rate, ea, ef, la, lf)
}

/// f32 fast-path fallback rates on the same domains as `elem_exp_f32` /
/// `elem_ln_f32`.
pub fn measure_f32_fallback() -> (f64, f64, u64, u64, u64, u64) {
    reset_quick_stats();
    let mut rng = Rng::new(0xE1E1);
    let n = 8_192usize;
    for _ in 0..n {
        let x = rng.range_f64(-30.0, 30.0) as f32;
        let _ = exp_f32(x);
        let xl = (rng.range_f64(-20.0, 20.0).exp2()) as f32;
        let _ = ln_f32(xl);
    }
    let (ea, ef, la, lf) = f32_stats_snapshot();
    let exp_rate = if ea == 0 { 1.0 } else { ef as f64 / ea as f64 };
    let ln_rate = if la == 0 { 1.0 } else { lf as f64 / la as f64 };
    (exp_rate, ln_rate, ea, ef, la, lf)
}

/// Slice `logsumexp` / `softmax` / `log_softmax` at the lengths named
/// in the v0.5.0 plan. The std baseline is the textbook max-shift
/// formula using host `exp` / `ln` (not bit-exact). `per_op_divisor`
/// is 1 so the reported ns/op is one whole slice call.
fn softmax_scenarios(config: BenchConfig, filter: Option<&str>, out: &mut Vec<BenchResult>) {
    for n in [64usize, 1_024, 4_096, 65_536] {
        let mut rng = Rng::new(0x50F7 ^ n as u64);
        let x64 = rng.vec_f64(n, -4.0, 4.0);
        let x32: Vec<f32> = x64.iter().map(|v| *v as f32).collect();
        let size = format!("{n}");
        let n64 = n as u64;

        if should_run(filter, "elem_logsumexp_f64") {
            let baseline = || std_logsumexp_f64(&x64);
            let bem = || logsumexp_f64(&x64);
            out.push(compare(
                config,
                "elem_logsumexp_f64",
                &size,
                n64,
                0,
                1,
                baseline,
                bem,
            ));
        }
        if should_run(filter, "elem_logsumexp_f32") {
            let baseline = || std_logsumexp_f32(&x32) as f64;
            let bem = || logsumexp_f32(&x32) as f64;
            out.push(compare(
                config,
                "elem_logsumexp_f32",
                &size,
                n64,
                0,
                1,
                baseline,
                bem,
            ));
        }
        if should_run(filter, "elem_softmax_f64") {
            let mut base_out = vec![0.0f64; n];
            let mut bem_out = vec![0.0f64; n];
            let baseline = || {
                std_softmax_f64(&x64, &mut base_out);
                base_out.iter().sum::<f64>()
            };
            let bem = || {
                softmax_f64(&x64, &mut bem_out);
                bem_out.iter().sum::<f64>()
            };
            out.push(compare(
                config,
                "elem_softmax_f64",
                &size,
                n64,
                0,
                1,
                baseline,
                bem,
            ));
        }
        if should_run(filter, "elem_softmax_f32") {
            let mut base_out = vec![0.0f32; n];
            let mut bem_out = vec![0.0f32; n];
            let baseline = || {
                std_softmax_f32(&x32, &mut base_out);
                base_out.iter().map(|v| *v as f64).sum::<f64>()
            };
            let bem = || {
                softmax_f32(&x32, &mut bem_out);
                bem_out.iter().map(|v| *v as f64).sum::<f64>()
            };
            out.push(compare(
                config,
                "elem_softmax_f32",
                &size,
                n64,
                0,
                1,
                baseline,
                bem,
            ));
        }
        if should_run(filter, "elem_log_softmax_f64") {
            let mut base_out = vec![0.0f64; n];
            let mut bem_out = vec![0.0f64; n];
            let baseline = || {
                std_log_softmax_f64(&x64, &mut base_out);
                base_out.iter().sum::<f64>()
            };
            let bem = || {
                log_softmax_f64(&x64, &mut bem_out);
                bem_out.iter().sum::<f64>()
            };
            out.push(compare(
                config,
                "elem_log_softmax_f64",
                &size,
                n64,
                0,
                1,
                baseline,
                bem,
            ));
        }
        if should_run(filter, "elem_log_softmax_f32") {
            let mut base_out = vec![0.0f32; n];
            let mut bem_out = vec![0.0f32; n];
            let baseline = || {
                std_log_softmax_f32(&x32, &mut base_out);
                base_out.iter().map(|v| *v as f64).sum::<f64>()
            };
            let bem = || {
                log_softmax_f32(&x32, &mut bem_out);
                bem_out.iter().map(|v| *v as f64).sum::<f64>()
            };
            out.push(compare(
                config,
                "elem_log_softmax_f32",
                &size,
                n64,
                0,
                1,
                baseline,
                bem,
            ));
        }
    }
}

fn std_logsumexp_f64(x: &[f64]) -> f64 {
    let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = x.iter().map(|v| (*v - m).exp()).sum();
    m + sum.ln()
}

fn std_softmax_f64(x: &[f64], out: &mut [f64]) {
    let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for (slot, &v) in out.iter_mut().zip(x.iter()) {
        let e = (v - m).exp();
        *slot = e;
        sum += e;
    }
    for slot in out.iter_mut() {
        *slot /= sum;
    }
}

fn std_log_softmax_f64(x: &[f64], out: &mut [f64]) {
    let lse = std_logsumexp_f64(x);
    for (slot, &v) in out.iter_mut().zip(x.iter()) {
        *slot = v - lse;
    }
}

fn std_logsumexp_f32(x: &[f32]) -> f32 {
    let promoted: Vec<f64> = x.iter().copied().map(f64::from).collect();
    std_logsumexp_f64(&promoted) as f32
}

fn std_softmax_f32(x: &[f32], out: &mut [f32]) {
    let promoted: Vec<f64> = x.iter().copied().map(f64::from).collect();
    let mut tmp = vec![0.0; promoted.len()];
    std_softmax_f64(&promoted, &mut tmp);
    for (slot, v) in out.iter_mut().zip(tmp) {
        *slot = v as f32;
    }
}

fn std_log_softmax_f32(x: &[f32], out: &mut [f32]) {
    let promoted: Vec<f64> = x.iter().copied().map(f64::from).collect();
    let mut tmp = vec![0.0; promoted.len()];
    std_log_softmax_f64(&promoted, &mut tmp);
    for (slot, v) in out.iter_mut().zip(tmp) {
        *slot = v as f32;
    }
}

fn row_f32(
    out: &mut Vec<BenchResult>,
    config: BenchConfig,
    label: &str,
    inputs: &[f32],
    bem_fn: fn(f32) -> f32,
    std_fn: fn(f32) -> f32,
) {
    let baseline = || inputs.iter().map(|x| std_fn(*x)).sum::<f32>() as f64;
    let bem = || inputs.iter().map(|x| bem_fn(*x)).sum::<f32>() as f64;
    out.push(compare(
        config,
        &format!("elem_{label}"),
        &format!("{ELEMS} elems"),
        ELEMS as u64,
        ELEMS as u64,
        ELEMS as u64,
        baseline,
        bem,
    ));
}

fn row(
    out: &mut Vec<BenchResult>,
    config: BenchConfig,
    label: &str,
    inputs: &[f64],
    bem_fn: fn(f64) -> f64,
    std_fn: fn(f64) -> f64,
) {
    let baseline = || inputs.iter().map(|x| std_fn(*x)).sum::<f64>();
    let bem = || inputs.iter().map(|x| bem_fn(*x)).sum::<f64>();
    out.push(compare(
        config,
        &format!("elem_{label}"),
        &format!("{ELEMS} elems"),
        ELEMS as u64,
        ELEMS as u64,
        ELEMS as u64,
        baseline,
        bem,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_baseline_approx_matches_bem() {
        for x in [-2.0f64, -0.5, 0.0, 0.25, 1.0, 2.5] {
            let approx = erf_baseline(x);
            let exact = erf_f64(x);
            assert!((approx - exact).abs() < 2e-6, "x={x} {approx} vs {exact}");
        }
    }

    #[test]
    fn loguniform_inputs_positive() {
        let mut rng = Rng::new(3);
        let vals: Vec<f64> = (0..128)
            .map(|_| rng.range_f64(-20.0, 20.0).exp2())
            .collect();
        assert!(vals.iter().all(|v| *v > 0.0 && v.is_finite()));
    }
}
