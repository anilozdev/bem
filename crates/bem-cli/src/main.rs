//! `bem` command-line tool: ULP diff reporter, adversarial vector
//! generator, evaluator, and Python-source auditor.
//!
//! ```text
//! bem eval <fn> <values...>     evaluate a bem-elem function, print bit patterns
//! bem generate <seed> <count>   print random finite f32 bit patterns (hex, one per line)
//! bem ulp-diff <a.txt> <b.txt>  compare two files of hex bit patterns, report max ULP
//! bem audit <file.py>           flag non-deterministic FP patterns in Python source
//! bem version                   print version and ABI info
//! ```

mod eval;
mod fingerprint;
mod fingerprint_chain;
mod fingerprint_elem;
mod sha256;
mod sweep;
mod sweep_fns;

use std::process::ExitCode;

const USAGE: &str = "usage:\n  \
     bem eval <fn> <values...>\n  \
     bem generate <seed> <count>\n  \
     bem ulp-diff <a.txt> <b.txt>\n  \
     bem audit <file.py>\n  \
     bem exhaustive [--fn tanh|exp|ln|sin|erf|log1p|sigmoid|log_sigmoid|softplus|silu|gelu|all] [--threads n] [--stride s] [--sample-limit k] [--compare-legacy]\n  \
     bem fingerprint [--out <path>]\n  \
     bem version";

fn cmd_generate(args: &[String]) -> ExitCode {
    if args.len() != 2 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let Ok(seed) = args.first().map_or("".parse::<u64>(), |s| s.parse::<u64>()) else {
        eprintln!("seed must be an integer");
        return ExitCode::from(2);
    };
    let Ok(count) = args
        .get(1)
        .map_or("".parse::<usize>(), |s| s.parse::<usize>())
    else {
        eprintln!("count must be an integer");
        return ExitCode::from(2);
    };
    // xorshift64* PRNG; emit finite f32 bit patterns across the full
    // dynamic range (exponents biased wide, including subnormal-adjacent).
    let mut state = seed | 1;
    let mut printed = 0;
    while printed < count {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bits = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32;
        let v = f32::from_bits(bits);
        if v.is_finite() {
            println!("{bits:08x}");
            printed += 1;
        }
    }
    ExitCode::SUCCESS
}

fn read_bits_file(path: &str) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.split_whitespace().next().unwrap_or("").to_string())
        .collect())
}

fn ulp_distance(a: &str, b: &str) -> Option<u64> {
    if a.len() == 8 && b.len() == 8 {
        let (x, y) = (
            u32::from_str_radix(a, 16).ok()?,
            u32::from_str_radix(b, 16).ok()?,
        );
        // Monotonic map for sign-magnitude floats.
        let mx = if x & 0x8000_0000 != 0 {
            !x
        } else {
            x | 0x8000_0000
        };
        let my = if y & 0x8000_0000 != 0 {
            !y
        } else {
            y | 0x8000_0000
        };
        Some(mx.abs_diff(my) as u64)
    } else if a.len() == 16 && b.len() == 16 {
        let (x, y) = (
            u64::from_str_radix(a, 16).ok()?,
            u64::from_str_radix(b, 16).ok()?,
        );
        let mx = if x & (1u64 << 63) != 0 {
            !x
        } else {
            x | (1u64 << 63)
        };
        let my = if y & (1u64 << 63) != 0 {
            !y
        } else {
            y | (1u64 << 63)
        };
        Some(mx.abs_diff(my))
    } else {
        // Mixed width: compare as f32 vs f32-from-f64 is meaningless; treat
        // a bare decimal line as an f32 bit pattern via parsing instead.
        None
    }
}

fn cmd_ulp_diff(args: &[String]) -> ExitCode {
    if args.len() != 2 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let (path_a, path_b) = match (args.first(), args.get(1)) {
        (Some(a), Some(b)) => (a.as_str(), b.as_str()),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    let (Ok(a), Ok(b)) = (read_bits_file(path_a), read_bits_file(path_b)) else {
        eprintln!("could not read input files");
        return ExitCode::from(2);
    };
    if a.len() != b.len() {
        eprintln!("length mismatch: {} vs {}", a.len(), b.len());
        return ExitCode::from(2);
    }
    let mut max_ulp: u64 = 0;
    let mut mismatches = 0usize;
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        match ulp_distance(x, y) {
            Some(d) => {
                max_ulp = max_ulp.max(d);
                if d != 0 {
                    mismatches += 1;
                    println!("line {}: {} vs {} ulp={d}", i + 1, x, y);
                }
            }
            None => {
                eprintln!("line {}: cannot compare '{}' vs '{}'", i + 1, x, y);
                return ExitCode::from(2);
            }
        }
    }
    println!(
        "compared {} values: max_ulp={max_ulp} mismatches={mismatches}",
        a.len()
    );
    if max_ulp == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

struct SweepArgs {
    descs: Vec<&'static sweep_fns::FnDesc>,
    threads: usize,
    sample_limit: usize,
    stride: u32,
    compare_legacy: bool,
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

/// Parse exhaustive-sweep arguments. Supports the flag form
/// (`--fn exp --threads 8 --stride 65537 --sample-limit 4`) and the
/// legacy positional form (`tanh_f32 32`, bare names accepted too).
/// `--fn all` expands to every descriptor; the default is `tanh`.
fn parse_sweep_args<I>(args: I) -> Result<SweepArgs, String>
where
    I: Iterator<Item = String>,
{
    let mut fn_token: Option<String> = None;
    let mut threads = default_threads();
    let mut sample_limit: usize = 16;
    let mut stride: u32 = 1;
    let mut compare_legacy = false;
    let mut it = args;
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--compare-legacy" => {
                compare_legacy = true;
            }
            "--fn" => {
                fn_token = Some(
                    it.next()
                        .ok_or_else(|| "--fn requires a value".to_string())?,
                );
            }
            "--threads" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--threads requires a value".to_string())?;
                threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("--threads value is not a number: {v}"))?
                    .max(1);
            }
            "--sample-limit" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--sample-limit requires a value".to_string())?;
                sample_limit = v
                    .parse::<usize>()
                    .map_err(|_| format!("--sample-limit value is not a number: {v}"))?;
            }
            "--stride" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--stride requires a value".to_string())?;
                stride = v
                    .parse::<u32>()
                    .map_err(|_| format!("--stride value is not a number: {v}"))?;
                if stride == 0 {
                    return Err("--stride must be >= 1".to_string());
                }
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown argument: {other}"));
            }
            other => {
                // Legacy positional form: [fn] [threads].
                if fn_token.is_none() && (other == "all" || sweep_fns::descriptor(other).is_some())
                {
                    fn_token = Some(other.to_string());
                } else if let Ok(n) = other.parse::<usize>() {
                    threads = n.max(1);
                } else {
                    return Err(format!("unknown argument: {other}"));
                }
            }
        }
    }
    let descs = match fn_token.as_deref() {
        None => vec![sweep_fns::descriptor("tanh").expect("tanh descriptor")],
        Some("all") => sweep_fns::all_descriptors(),
        Some(token) => vec![sweep_fns::descriptor(token)
            .ok_or_else(|| format!("unknown sweep function: {token}"))?],
    };
    if compare_legacy {
        for desc in &descs {
            if desc.legacy_f32.is_none() {
                return Err(format!(
                    "--compare-legacy requires a function with a legacy f32 kernel (exp, ln); got {}",
                    desc.name
                ));
            }
        }
    }
    Ok(SweepArgs {
        descs,
        threads,
        sample_limit,
        stride,
        compare_legacy,
    })
}

/// Stage-2 exhaustive sweep over sampled f32 bit patterns (see
/// `sweep.rs`): primary oracle is BEM's own f64 route (mismatches
/// fail the command); host-libm disagreements are reported with
/// adjudicable samples.
fn cmd_exhaustive(args: &[String]) -> ExitCode {
    let parsed = match parse_sweep_args(args.iter().cloned()) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let mut any_mismatch = false;
    for desc in &parsed.descs {
        if parsed.compare_legacy {
            match sweep::run_compare_legacy(
                desc,
                parsed.threads,
                parsed.stride,
                parsed.sample_limit,
            ) {
                Ok(report) => {
                    any_mismatch |= report.differing > 0;
                    sweep::print_compare_report(&report);
                }
                Err(e) => {
                    eprintln!("error: {e}\n{USAGE}");
                    return ExitCode::from(2);
                }
            }
        } else {
            let report = sweep::run_sweep(desc, parsed.threads, parsed.stride, parsed.sample_limit);
            any_mismatch |= report.mismatches_f64 > 0;
            sweep::print_report(&report);
        }
    }
    if any_mismatch {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

fn cmd_audit(args: &[String]) -> ExitCode {
    if args.len() != 1 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let Some(path) = args.first() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let Ok(source) = std::fs::read_to_string(path) else {
        eprintln!("cannot read {path}");
        return ExitCode::from(2);
    };
    let findings = bem_audit::analyze_python(&source);
    for f in &findings {
        println!(
            "{}:{}:{}: {} {}",
            path,
            f.line,
            f.column,
            f.kind.as_str(),
            f.message
        );
        println!("    {}", f.snippet);
    }
    println!("{} finding(s) in {path}", findings.len());
    if findings.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest: Vec<String> = args.iter().skip(1).cloned().collect();
    match args.first().map(String::as_str) {
        Some("eval") => eval::cmd_eval(&rest),
        Some("generate") => cmd_generate(&rest),
        Some("ulp-diff") => cmd_ulp_diff(&rest),
        Some("audit") => cmd_audit(&rest),
        Some("exhaustive") => cmd_exhaustive(&rest),
        Some("fingerprint") => fingerprint::cmd_fingerprint(&rest),
        Some("version") => {
            println!(
                "bem {} (bem-core + bem-elem + bem-audit {}), abi=1",
                env!("CARGO_PKG_VERSION"),
                bem_audit::version()
            );
            ExitCode::SUCCESS
        }
        Some("--help") | Some("-h") | Some("help") | None => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("unknown command: {other}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
#[path = "sweep_parser_tests.rs"]
mod sweep_parser_tests;
