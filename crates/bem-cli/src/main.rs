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

use std::process::ExitCode;

const USAGE: &str = "usage:\n  \
     bem eval <fn> <values...>\n  \
     bem generate <seed> <count>\n  \
     bem ulp-diff <a.txt> <b.txt>\n  \
     bem audit <file.py>\n  \
     bem exhaustive <fn_f32> [threads]\n  \
     bem version";

fn parse_f32_arg(s: &str) -> Result<f32, String> {
    if let Some(hex) = s.strip_prefix("0x") {
        let bits = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
        Ok(f32::from_bits(bits))
    } else {
        s.parse::<f32>().map_err(|e| e.to_string())
    }
}

fn parse_f64_arg(s: &str) -> Result<f64, String> {
    if let Some(hex) = s.strip_prefix("0x") {
        let bits = u64::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
        Ok(f64::from_bits(bits))
    } else {
        s.parse::<f64>().map_err(|e| e.to_string())
    }
}

fn eval_f32(name: &str, x: f32) -> Option<f32> {
    Some(match name {
        "exp" | "exp_f32" => bem_elem::exp_f32(x),
        "exp2" | "exp2_f32" => bem_elem::exp2_f32(x),
        "expm1" | "expm1_f32" => bem_elem::expm1_f32(x),
        "ln" | "ln_f32" | "log_f32" => bem_elem::ln_f32(x),
        "log2" | "log2_f32" => bem_elem::log2_f32(x),
        "sin" | "sin_f32" => bem_elem::sin_f32(x),
        "cos" | "cos_f32" => bem_elem::cos_f32(x),
        "tanh" | "tanh_f32" => bem_elem::tanh_f32(x),
        "erf" | "erf_f32" => bem_elem::erf_f32(x),
        "sqrt" | "sqrt_f32" => bem_elem::sqrt_f32(x),
        _ => return None,
    })
}

fn eval_f64(name: &str, x: f64) -> Option<f64> {
    Some(match name {
        "exp" | "exp_f64" => bem_elem::exp_f64(x),
        "exp2" | "exp2_f64" => bem_elem::exp2_f64(x),
        "expm1" | "expm1_f64" => bem_elem::expm1_f64(x),
        "ln" | "ln_f64" | "log_f64" => bem_elem::ln_f64(x),
        "log2" | "log2_f64" => bem_elem::log2_f64(x),
        "sin" | "sin_f64" => bem_elem::sin_f64(x),
        "cos" | "cos_f64" => bem_elem::cos_f64(x),
        "tanh" | "tanh_f64" => bem_elem::tanh_f64(x),
        "erf" | "erf_f64" => bem_elem::erf_f64(x),
        "sqrt" | "sqrt_f64" => bem_elem::sqrt_f64(x),
        _ => return None,
    })
}

fn cmd_eval(args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let name = args[0].as_str();
    let values = &args[1..];
    // pow consumes pairs.
    if name == "pow" || name == "pow_f32" || name == "pow_f64" {
        if !values.len().is_multiple_of(2) {
            eprintln!("pow requires an even number of values");
            return ExitCode::from(2);
        }
        if name.ends_with("32") {
            for pair in values.chunks(2) {
                let (Ok(x), Ok(y)) = (parse_f32_arg(&pair[0]), parse_f32_arg(&pair[1])) else {
                    eprintln!("bad numeric argument");
                    return ExitCode::from(2);
                };
                let r = bem_elem::pow_f32(x, y);
                println!("{:08x} {:08x} {}", x.to_bits(), r.to_bits(), r);
            }
        } else {
            for pair in values.chunks(2) {
                let (Ok(x), Ok(y)) = (parse_f64_arg(&pair[0]), parse_f64_arg(&pair[1])) else {
                    eprintln!("bad numeric argument");
                    return ExitCode::from(2);
                };
                let r = bem_elem::pow_f64(x, y);
                println!("{:016x} {:016x} {}", x.to_bits(), r.to_bits(), r);
            }
        }
        return ExitCode::SUCCESS;
    }
    let is_f32 = name.ends_with("_f32") || !name.ends_with("_f64");
    if is_f32 {
        // Probe whether the name is a valid f32 function.
        if eval_f32(name, 0.0).is_none() && eval_f64(name, 0.0).is_some() {
            // fall through to f64 below
        } else {
            for s in values {
                let Ok(x) = parse_f32_arg(s) else {
                    eprintln!("bad f32 argument: {s}");
                    return ExitCode::from(2);
                };
                let r = eval_f32(name, x).unwrap();
                println!("{:08x} {:08x} {}", x.to_bits(), r.to_bits(), r);
            }
            return ExitCode::SUCCESS;
        }
    }
    for s in values {
        let Ok(x) = parse_f64_arg(s) else {
            eprintln!("bad f64 argument: {s}");
            return ExitCode::from(2);
        };
        let Some(r) = eval_f64(name, x) else {
            eprintln!("unknown function: {name}");
            return ExitCode::from(2);
        };
        println!("{:016x} {:016x} {}", x.to_bits(), r.to_bits(), r);
    }
    ExitCode::SUCCESS
}

fn cmd_generate(args: &[String]) -> ExitCode {
    if args.len() != 2 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let Ok(seed) = args[0].parse::<u64>() else {
        eprintln!("seed must be an integer");
        return ExitCode::from(2);
    };
    let Ok(count) = args[1].parse::<usize>() else {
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
    let (Ok(a), Ok(b)) = (read_bits_file(&args[0]), read_bits_file(&args[1])) else {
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

fn std_f32(name: &str, x: f32) -> f32 {
    match name {
        "exp" | "exp_f32" => x.exp(),
        "exp2" | "exp2_f32" => x.exp2(),
        "expm1" | "expm1_f32" => x.exp_m1(),
        "ln" | "ln_f32" => x.ln(),
        "log2" | "log2_f32" => x.log2(),
        "sin" | "sin_f32" => x.sin(),
        "cos" | "cos_f32" => x.cos(),
        "tanh" | "tanh_f32" => x.tanh(),
        "sqrt" | "sqrt_f32" => x.sqrt(),
        _ => f32::NAN,
    }
}

fn std_f64(name: &str, x: f64) -> f64 {
    match name {
        "exp" | "exp_f64" => x.exp(),
        "exp2" | "exp2_f64" => x.exp2(),
        "expm1" | "expm1_f64" => x.exp_m1(),
        "ln" | "ln_f64" => x.ln(),
        "log2" | "log2_f64" => x.log2(),
        "sin" | "sin_f64" => x.sin(),
        "cos" | "cos_f64" => x.cos(),
        "tanh" | "tanh_f64" => x.tanh(),
        "sqrt" | "sqrt_f64" => x.sqrt(),
        _ => f64::NAN,
    }
}

/// Stage-2 exhaustive sweep: evaluate `fn` (f32) on all 2^32 bit
/// patterns and compare against (a) the same function computed in f64
/// (bem-elem) and cast down, (b) the platform std f32 function, and
/// (c) the platform std f64 function cast down. Route (a) mismatches
/// indicate double-rounding/DD-boundary cases worth checking against a
/// high-precision oracle; routes (b)/(c) additionally include legitimate
/// libm inaccuracies of the host.
fn cmd_exhaustive(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("usage: bem exhaustive <fn_f32> [threads]");
        return ExitCode::from(2);
    }
    let name = args[0].as_str();
    if eval_f32(name, 0.0).is_none() {
        eprintln!("unknown or unsupported f32 function: {name}");
        return ExitCode::from(2);
    }
    let threads: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    let threads = threads.max(1);
    // f64 evaluator keyed by the base name ("tanh_f32" -> "tanh").
    let base_name: &str = name.strip_suffix("_f32").unwrap_or(name);
    let examples = std::sync::Mutex::new(Vec::<(u32, u32, u32, u32, u32)>::new());
    let mismatch_f64 = std::sync::atomic::AtomicU64::new(0);
    let mismatch_std = std::sync::atomic::AtomicU64::new(0);
    let mismatch_std64 = std::sync::atomic::AtomicU64::new(0);
    // 256 chunks by top byte, grouped across workers.
    let chunks: Vec<u32> = (0..256).collect();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for worker in 0..threads {
            let examples = &examples;
            let mismatch_f64 = &mismatch_f64;
            let mismatch_std = &mismatch_std;
            let mismatch_std64 = &mismatch_std64;
            let my_chunks: Vec<u32> = chunks
                .iter()
                .copied()
                .filter(|c| (*c as usize) % threads == worker)
                .collect();
            handles.push(scope.spawn(move || {
                for top in my_chunks {
                    let base = top << 24;
                    for i in 0..(1u32 << 24) {
                        let bits = base | i;
                        let x = f32::from_bits(bits);
                        let got = eval_f32(name, x).unwrap();
                        let via_f64 = eval_f64(base_name, f64::from(x)).unwrap_or(f64::NAN) as f32;
                        let via_std = std_f32(name, x);
                        let via_std64 = std_f64(base_name, f64::from(x)) as f32;
                        let same = |a: f32, b: f32| {
                            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
                        };
                        let a_bad = !same(got, via_f64);
                        let b_bad = !same(got, via_std);
                        let c_bad = !same(got, via_std64);
                        if a_bad {
                            mismatch_f64.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if b_bad {
                            mismatch_std.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if c_bad {
                            mismatch_std64.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if a_bad || b_bad || c_bad {
                            let mut ex = examples.lock().unwrap();
                            if ex.len() < 8 {
                                ex.push((
                                    bits,
                                    got.to_bits(),
                                    via_f64.to_bits(),
                                    via_std.to_bits(),
                                    via_std64.to_bits(),
                                ));
                            }
                        }
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
    let a = mismatch_f64.load(std::sync::atomic::Ordering::Relaxed);
    let b = mismatch_std.load(std::sync::atomic::Ordering::Relaxed);
    let c = mismatch_std64.load(std::sync::atomic::Ordering::Relaxed);
    println!("exhaustive {name}: 4294967296 inputs, threads={threads}");
    println!("  mismatches vs bem f64-route: {a}");
    println!("  mismatches vs std f32:       {b}");
    println!("  mismatches vs std f64 cast:  {c}");
    for (input, got, via_f64, via_std, via_std64) in examples.lock().unwrap().iter() {
        println!("  example in={input:08x} bem={got:08x} f64route={via_f64:08x} std={via_std:08x} std64={via_std64:08x}");
    }
    if a == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn cmd_audit(args: &[String]) -> ExitCode {
    if args.len() != 1 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let path = &args[0];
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
    match args.first().map(String::as_str) {
        Some("eval") => cmd_eval(&args[1..]),
        Some("generate") => cmd_generate(&args[1..]),
        Some("ulp-diff") => cmd_ulp_diff(&args[1..]),
        Some("audit") => cmd_audit(&args[1..]),
        Some("exhaustive") => cmd_exhaustive(&args[1..]),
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
