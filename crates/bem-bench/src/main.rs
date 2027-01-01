//! `bem-bench` — performance/overhead benchmarks for `bem-core` and
//! `bem-elem` against plain `std` baselines. Zero dependencies.
//!
//! ```text
//! bem-bench [--filter <name>] [--format table|csv] [--iters <n>] [--warmup <n>]
//!   --filter <name>   only run benchmarks whose name contains <name>
//!   --format table    aligned Markdown table (default)
//!   --format csv      machine-readable CSV
//!   --iters <n>       samples per implementation (default 21)
//!   --warmup <n>      warmup rounds per implementation (default 3)
//! ```

#![forbid(unsafe_code)]

mod bench_core;
mod bench_elem;
mod harness;

use harness::{format_csv, format_table, BenchConfig};
use std::process::ExitCode;

const USAGE: &str =
    "usage: bem-bench [--filter <name>] [--format table|csv] [--iters <n>] [--warmup <n>]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Table,
    Csv,
}

#[derive(Clone, Debug)]
struct Cli {
    config: BenchConfig,
    filter: Option<String>,
    format: Format,
}

fn parse_args<I>(args: I) -> Result<Cli, String>
where
    I: Iterator<Item = String>,
{
    let mut config = BenchConfig::default();
    let mut filter: Option<String> = None;
    let mut format = Format::Table;
    let mut it = args;
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--filter" => {
                filter = Some(
                    it.next()
                        .ok_or_else(|| "--filter requires a value".to_string())?,
                );
            }
            "--format" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--format requires a value".to_string())?;
                format = match v.as_str() {
                    "table" => Format::Table,
                    "csv" => Format::Csv,
                    other => return Err(format!("unknown --format: {other}")),
                };
            }
            "--iters" | "--samples" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--iters requires a value".to_string())?;
                config.samples = v
                    .parse::<usize>()
                    .map_err(|_| format!("--iters value is not a number: {v}"))?
                    .max(1);
            }
            "--warmup" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--warmup requires a value".to_string())?;
                config.warmup = v
                    .parse::<usize>()
                    .map_err(|_| format!("--warmup value is not a number: {v}"))?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Cli {
        config,
        filter,
        format,
    })
}

fn main() -> ExitCode {
    if cfg!(debug_assertions) {
        eprintln!(
            "warning: bem-bench is built in debug mode; timings will be \
             pessimistic and unrepresentative — rebuild with --release"
        );
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let cli = match parse_args(args.into_iter()) {
        Ok(cli) => cli,
        Err(e) => {
            eprintln!("error: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let mut results = bench_core::run_all(cli.config, cli.filter.as_deref());
    results.extend(bench_elem::run_all(cli.config, cli.filter.as_deref()));
    match cli.format {
        Format::Table => print!("{}", format_table(&results)),
        Format::Csv => print!("{}", format_csv(&results)),
    }
    let check_fallback = cli
        .filter
        .as_deref()
        .is_none_or(|f| f.contains("elem_exp") || f.contains("elem_ln") || f.contains("quick"));
    if check_fallback {
        let (exp_rate, ln_rate, ea, ef, la, lf) = bench_elem::measure_quick_fallback();
        eprintln!(
            "quick-path fallback: exp {exp_rate:.4} ({ef}/{ea}), ln {ln_rate:.4} ({lf}/{la})"
        );
        let (e32, l32, ea32, ef32, la32, lf32) = bench_elem::measure_f32_fallback();
        eprintln!(
            "f32 fast-path fallback: exp {e32:.4} ({ef32}/{ea32}), ln {l32:.4} ({lf32}/{la32})"
        );
        if exp_rate >= bench_elem::EXP_FALLBACK_LIMIT || ln_rate >= bench_elem::LN_FALLBACK_LIMIT {
            eprintln!(
                "error: fallback rate exceeds threshold (exp < {}, ln < {})",
                bench_elem::EXP_FALLBACK_LIMIT,
                bench_elem::LN_FALLBACK_LIMIT
            );
            return ExitCode::from(1);
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owned(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn defaults() {
        let cli = parse_args(owned(&[]).into_iter()).expect("defaults parse");
        assert_eq!(cli.config.samples, 21);
        assert_eq!(cli.config.warmup, 3);
        assert_eq!(cli.filter, None);
        assert_eq!(cli.format, Format::Table);
    }

    #[test]
    fn all_options() {
        let cli = parse_args(
            owned(&[
                "--filter", "gemm", "--format", "csv", "--iters", "7", "--warmup", "2",
            ])
            .into_iter(),
        )
        .expect("full parse");
        assert_eq!(cli.filter.as_deref(), Some("gemm"));
        assert_eq!(cli.format, Format::Csv);
        assert_eq!(cli.config.samples, 7);
        assert_eq!(cli.config.warmup, 2);
    }

    #[test]
    fn rejects_unknown_and_missing() {
        assert!(parse_args(owned(&["--nope"]).into_iter()).is_err());
        assert!(parse_args(owned(&["--filter"]).into_iter()).is_err());
        assert!(parse_args(owned(&["--format", "json"]).into_iter()).is_err());
        assert!(parse_args(owned(&["--iters", "x"]).into_iter()).is_err());
    }

    #[test]
    fn samples_alias_and_zero_clamp() {
        let cli = parse_args(owned(&["--samples", "0"]).into_iter()).expect("alias parse");
        assert_eq!(cli.config.samples, 1);
    }
}
