//! `eval` subcommand: evaluate bem-elem functions, print bit patterns.

use crate::USAGE;
use std::process::ExitCode;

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
        "log1p" | "log1p_f32" => bem_elem::log1p_f32(x),
        "sigmoid" | "sigmoid_f32" => bem_elem::sigmoid_f32(x),
        "log_sigmoid" | "log_sigmoid_f32" => bem_elem::log_sigmoid_f32(x),
        "softplus" | "softplus_f32" => bem_elem::softplus_f32(x),
        "silu" | "silu_f32" => bem_elem::silu_f32(x),
        "gelu" | "gelu_f32" => bem_elem::gelu_f32(x),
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
        "log1p" | "log1p_f64" => bem_elem::log1p_f64(x),
        "sigmoid" | "sigmoid_f64" => bem_elem::sigmoid_f64(x),
        "log_sigmoid" | "log_sigmoid_f64" => bem_elem::log_sigmoid_f64(x),
        "softplus" | "softplus_f64" => bem_elem::softplus_f64(x),
        "silu" | "silu_f64" => bem_elem::silu_f64(x),
        "gelu" | "gelu_f64" => bem_elem::gelu_f64(x),
        _ => return None,
    })
}

pub(crate) fn cmd_eval(args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let Some((name_ref, values)) = args.split_first() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let name = name_ref.as_str();
    // pow consumes pairs.
    if name == "pow" || name == "pow_f32" || name == "pow_f64" {
        if !values.len().is_multiple_of(2) {
            eprintln!("pow requires an even number of values");
            return ExitCode::from(2);
        }
        if name.ends_with("32") {
            for pair in values.as_chunks::<2>().0.iter() {
                let (Some(xs), Some(ys)) = (pair.first(), pair.get(1)) else {
                    return ExitCode::from(2);
                };
                let (Ok(x), Ok(y)) = (parse_f32_arg(xs), parse_f32_arg(ys)) else {
                    eprintln!("bad numeric argument");
                    return ExitCode::from(2);
                };
                let r = bem_elem::pow_f32(x, y);
                println!("{:08x} {:08x} {}", x.to_bits(), r.to_bits(), r);
            }
        } else {
            for pair in values.as_chunks::<2>().0.iter() {
                let (Some(xs), Some(ys)) = (pair.first(), pair.get(1)) else {
                    return ExitCode::from(2);
                };
                let (Ok(x), Ok(y)) = (parse_f64_arg(xs), parse_f64_arg(ys)) else {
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
