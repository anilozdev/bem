//! `bem-core` scenarios: dot products (StrictSep/StrictFma vs std f64
//! `mul_add`), fixed-tree reductions vs `iter().sum()`, and GEMV/GEMM
//! vs naive std loops. Inputs are deterministic (seeded `Rng`).

use crate::harness::{compare, should_run, BenchConfig, BenchResult, Rng};
use bem_core::{dot_product_f32, gemm_f32_mode, gemv_f32_mode, sum_f64, ReductionMode};

pub fn run_all(config: BenchConfig, filter: Option<&str>) -> Vec<BenchResult> {
    let mut results = Vec::new();
    dot_scenarios(config, filter, &mut results);
    reduction_scenarios(config, filter, &mut results);
    gemv_scenarios(config, filter, &mut results);
    gemm_scenarios(config, filter, &mut results);
    results
}

fn dot_scenarios(config: BenchConfig, filter: Option<&str>, out: &mut Vec<BenchResult>) {
    for n in [64usize, 1_024, 16_384, 262_144] {
        let mut rng = Rng::new(0xD07 ^ n as u64);
        let a64 = rng.vec_f64(n, -1.0, 1.0);
        let b64 = rng.vec_f64(n, -1.0, 1.0);
        let a32: Vec<f32> = a64.iter().map(|v| *v as f32).collect();
        let b32: Vec<f32> = b64.iter().map(|v| *v as f32).collect();
        let size = format!("{n}");
        let baseline = || {
            a64.iter()
                .zip(b64.iter())
                .fold(0.0f64, |acc, (x, y)| (*x).mul_add(*y, acc))
        };
        for (label, mode) in [
            ("strictsep", ReductionMode::StrictSep),
            ("strictfma", ReductionMode::StrictFma),
        ] {
            let name = format!("dot_f32_{label}");
            if !should_run(filter, &name) {
                continue;
            }
            let bem = || dot_product_f32(&a32, &b32, mode) as f64;
            out.push(compare(
                config,
                &name,
                &size,
                n as u64,
                2 * n as u64,
                1,
                baseline,
                bem,
            ));
        }
    }
}

fn reduction_scenarios(config: BenchConfig, filter: Option<&str>, out: &mut Vec<BenchResult>) {
    for n in [64usize, 4_096, 65_536, 1_048_576] {
        let mut rng = Rng::new(0x5EED ^ n as u64);
        let a = rng.vec_f64(n, -1.0, 1.0);
        let size = format!("{n}");
        let baseline = || a.iter().sum::<f64>();
        for (label, mode) in [
            ("strictsep", ReductionMode::StrictSep),
            ("strictfma", ReductionMode::StrictFma),
        ] {
            let name = format!("sum_f64_{label}");
            if !should_run(filter, &name) {
                continue;
            }
            let bem = || sum_f64(&a, mode);
            out.push(compare(
                config, &name, &size, n as u64, n as u64, 1, baseline, bem,
            ));
        }
    }
}

fn gemv_baseline(a: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    for (row, y) in a.chunks_exact(cols).zip(out.iter_mut().take(rows)) {
        *y = row
            .iter()
            .zip(x.iter())
            .fold(0.0f32, |acc, (av, xv)| (*av).mul_add(*xv, acc));
    }
}

fn gemv_scenarios(config: BenchConfig, filter: Option<&str>, out: &mut Vec<BenchResult>) {
    for (rows, cols) in [(64usize, 64usize), (256, 256), (1024, 1024)] {
        let name = format!("gemv_f32_strictsep_{rows}x{cols}");
        if !should_run(filter, &name) {
            continue;
        }
        let mut rng = Rng::new(0x6E11 ^ (rows * cols) as u64);
        let a = rng.vec_f32(rows * cols, -0.5, 0.5);
        let x = rng.vec_f32(cols, -0.5, 0.5);
        let mut buf = vec![0.0f32; rows];
        let baseline = || {
            gemv_baseline(&a, &x, rows, cols, &mut buf);
            buf.iter().sum::<f32>() as f64
        };
        let bem = || {
            gemv_f32_mode(&a, &x, rows, cols, ReductionMode::StrictSep)
                .iter()
                .sum::<f32>() as f64
        };
        out.push(compare(
            config,
            &name,
            &format!("{rows}x{cols}"),
            (rows * cols) as u64,
            2 * (rows * cols) as u64,
            1,
            baseline,
            bem,
        ));
    }
}

fn gemm_baseline(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
    out.iter_mut().for_each(|v| *v = 0.0);
    for (row_a, row_out) in a.chunks_exact(k).zip(out.chunks_exact_mut(n).take(m)) {
        for (kk, &aik) in row_a.iter().enumerate() {
            if let Some(row_b) = b.chunks_exact(n).nth(kk) {
                row_out
                    .iter_mut()
                    .zip(row_b.iter())
                    .for_each(|(o, bv)| *o += aik * bv);
            }
        }
    }
}

fn gemm_scenarios(config: BenchConfig, filter: Option<&str>, out: &mut Vec<BenchResult>) {
    for (m, k, n) in [(32usize, 32usize, 32usize), (64, 64, 64), (128, 128, 128)] {
        let name = format!("gemm_f32_strictsep_{m}x{k}x{n}");
        if !should_run(filter, &name) {
            continue;
        }
        let mut rng = Rng::new(0x6E12 ^ (m * k * n) as u64);
        let a = rng.vec_f32(m * k, -0.5, 0.5);
        let b = rng.vec_f32(k * n, -0.5, 0.5);
        let mut buf = vec![0.0f32; m * n];
        let baseline = || {
            gemm_baseline(&a, &b, m, k, n, &mut buf);
            buf.iter().sum::<f32>() as f64
        };
        let bem = || {
            gemm_f32_mode(&a, &b, m, k, n, ReductionMode::StrictSep)
                .iter()
                .sum::<f32>() as f64
        };
        out.push(compare(
            config,
            &name,
            &format!("{m}x{k}x{n}"),
            (m * n * k) as u64,
            2 * (m * n * k) as u64,
            1,
            baseline,
            bem,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemv_baseline_matches_bem_core() {
        // Integer-valued inputs: every product/sum is exact in f32, so
        // the sequential baseline and the lane-tree kernel must agree
        // bit-for-bit regardless of accumulation grouping.
        let a: Vec<f32> = (0..12).map(|i| (i % 5 + 1) as f32).collect();
        let x = vec![1.0f32, 2.0, 3.0];
        let mut out = vec![0.0f32; 4];
        gemv_baseline(&a, &x, 4, 3, &mut out);
        let want = gemv_f32_mode(&a, &x, 4, 3, ReductionMode::StrictFma);
        assert!(out.iter().zip(want.iter()).all(|(x, y)| x == y));
    }

    #[test]
    fn gemm_baseline_matches_bem_core() {
        let mut rng = Rng::new(11);
        let a = rng.vec_f32(2 * 3, -0.5, 0.5);
        let b = rng.vec_f32(3 * 2, -0.5, 0.5);
        let mut out = vec![0.0f32; 4];
        gemm_baseline(&a, &b, 2, 3, 2, &mut out);
        let want = gemm_f32_mode(&a, &b, 2, 3, 2, ReductionMode::StrictSep);
        assert!(out.iter().zip(want.iter()).all(|(x, y)| x == y));
    }

    #[test]
    fn dot_baseline_is_sequential_mul_add() {
        let a = [1.0f64, 2.0, 3.0];
        let b = [4.0f64, 5.0, 6.0];
        let got = a
            .iter()
            .zip(b.iter())
            .fold(0.0f64, |acc, (x, y)| (*x).mul_add(*y, acc));
        assert_eq!(got, 32.0);
    }
}
