//! Golden-vector tests: every line of `tests/vectors/*.txt` (generated
//! at 80-digit precision by `tests/differential/generate_vectors.py`)
//! must match bit-for-bit.

use bem_elem::*;
use std::collections::HashMap;
use std::path::PathBuf;

fn eval_f32(name: &str, x: f32) -> f32 {
    match name {
        "exp" => exp_f32(x),
        "exp2" => exp2_f32(x),
        "expm1" => expm1_f32(x),
        "ln" => ln_f32(x),
        "log2" => log2_f32(x),
        "sin" => sin_f32(x),
        "cos" => cos_f32(x),
        "tanh" => tanh_f32(x),
        "erf" => erf_f32(x),
        "sqrt" => sqrt_f32(x),
        "log1p" => log1p_f32(x),
        "sigmoid" => sigmoid_f32(x),
        "log_sigmoid" => log_sigmoid_f32(x),
        "softplus" => softplus_f32(x),
        "silu" => silu_f32(x),
        "gelu" => gelu_f32(x),
        other => panic!("unknown f32 function {other}"),
    }
}

fn eval_f64(name: &str, x: f64) -> f64 {
    match name {
        "exp" => exp_f64(x),
        "exp2" => exp2_f64(x),
        "expm1" => expm1_f64(x),
        "ln" => ln_f64(x),
        "log2" => log2_f64(x),
        "sin" => sin_f64(x),
        "cos" => cos_f64(x),
        "tanh" => tanh_f64(x),
        "erf" => erf_f64(x),
        "sqrt" => sqrt_f64(x),
        "log1p" => log1p_f64(x),
        "sigmoid" => sigmoid_f64(x),
        "log_sigmoid" => log_sigmoid_f64(x),
        "softplus" => softplus_f64(x),
        "silu" => silu_f64(x),
        "gelu" => gelu_f64(x),
        other => panic!("unknown f64 function {other}"),
    }
}

fn vectors_path(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/vectors")
        .join(file)
}

#[test]
fn f32_golden_vectors() {
    let text = std::fs::read_to_string(vectors_path("f32_vectors.txt"))
        .expect("f32_vectors.txt missing (regenerate with tests/differential/generate_vectors.py)");
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut checked = 0;
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let name = it.next().unwrap();
        let in_bits = u32::from_str_radix(it.next().unwrap(), 16).unwrap();
        let exp_bits = u32::from_str_radix(it.next().unwrap(), 16).unwrap();
        let got = eval_f32(name, f32::from_bits(in_bits));
        assert_eq!(
            got.to_bits(),
            exp_bits,
            "f32 {name}({:08x}) line {}: got {:08x} ({got}), want {:08x}",
            in_bits,
            i + 1,
            got.to_bits(),
            exp_bits
        );
        *counts.entry(name.to_string()).or_default() += 1;
        checked += 1;
    }
    assert!(checked > 400, "only {checked} f32 vectors checked");
    for name in [
        "exp",
        "exp2",
        "expm1",
        "ln",
        "log2",
        "sin",
        "cos",
        "tanh",
        "erf",
        "sqrt",
        "log1p",
        "sigmoid",
        "log_sigmoid",
        "softplus",
        "silu",
        "gelu",
    ] {
        assert!(
            counts.get(name).copied().unwrap_or(0) >= 20,
            "few vectors for {name}"
        );
    }
}

#[test]
fn f64_golden_vectors() {
    let text = std::fs::read_to_string(vectors_path("f64_vectors.txt"))
        .expect("f64_vectors.txt missing (regenerate with tests/differential/generate_vectors.py)");
    let mut checked = 0;
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let raw = it.next().unwrap();
        let name = raw.strip_suffix("_f64").unwrap_or(raw);
        let in_bits = u64::from_str_radix(it.next().unwrap(), 16).unwrap();
        let exp_bits = u64::from_str_radix(it.next().unwrap(), 16).unwrap();
        let got = eval_f64(name, f64::from_bits(in_bits));
        assert_eq!(
            got.to_bits(),
            exp_bits,
            "f64 {name}({:016x}) line {}: got {:016x} ({got}), want {:016x}",
            in_bits,
            i + 1,
            got.to_bits(),
            exp_bits
        );
        checked += 1;
    }
    assert!(checked > 400, "only {checked} f64 vectors checked");
}
