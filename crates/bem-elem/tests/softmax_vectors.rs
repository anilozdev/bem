//! Golden vectors for logsumexp / softmax / log_softmax.
//!
//! `tests/vectors/softmax_f{32,64}.txt` are generated at 80-digit
//! precision by `tests/differential/generate_vectors.py`. The unary
//! files are not part of this test.

use bem_elem::{
    log_softmax_f32, log_softmax_f64, logsumexp_f32, logsumexp_f64, softmax_f32, softmax_f64,
};
use std::path::PathBuf;

fn vectors_path(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/vectors")
        .join(file)
}

fn n_out(name: &str, n: usize) -> usize {
    if name == "logsumexp" {
        1
    } else {
        n
    }
}

fn check_f64(line_no: usize, name: &str, inputs: &[f64], expected: &[u64]) {
    match name {
        "logsumexp" => {
            let got = logsumexp_f64(inputs);
            assert_eq!(
                got.to_bits(),
                expected[0],
                "f64 logsumexp line {line_no}: got {:016x} ({got})",
                got.to_bits()
            );
        }
        "softmax" => {
            let mut out = vec![0.0; inputs.len()];
            softmax_f64(inputs, &mut out);
            for (i, (got, want)) in out.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    *want,
                    "f64 softmax line {line_no} [{i}]: got {:016x} ({got})",
                    got.to_bits()
                );
            }
        }
        "log_softmax" => {
            let mut out = vec![0.0; inputs.len()];
            log_softmax_f64(inputs, &mut out);
            for (i, (got, want)) in out.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    *want,
                    "f64 log_softmax line {line_no} [{i}]: got {:016x} ({got})",
                    got.to_bits()
                );
            }
        }
        other => panic!("unknown f64 slice function {other}"),
    }
}

fn check_f32(line_no: usize, name: &str, inputs: &[f32], expected: &[u32]) {
    match name {
        "logsumexp" => {
            let got = logsumexp_f32(inputs);
            assert_eq!(
                got.to_bits(),
                expected[0],
                "f32 logsumexp line {line_no}: got {:08x} ({got})",
                got.to_bits()
            );
        }
        "softmax" => {
            let mut out = vec![0.0; inputs.len()];
            softmax_f32(inputs, &mut out);
            for (i, (got, want)) in out.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    *want,
                    "f32 softmax line {line_no} [{i}]: got {:08x} ({got})",
                    got.to_bits()
                );
            }
        }
        "log_softmax" => {
            let mut out = vec![0.0; inputs.len()];
            log_softmax_f32(inputs, &mut out);
            for (i, (got, want)) in out.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    *want,
                    "f32 log_softmax line {line_no} [{i}]: got {:08x} ({got})",
                    got.to_bits()
                );
            }
        }
        other => panic!("unknown f32 slice function {other}"),
    }
}

#[test]
fn f64_softmax_golden_vectors() {
    let text = std::fs::read_to_string(vectors_path("softmax_f64.txt"))
        .expect("softmax_f64.txt missing (regenerate with tests/differential/generate_vectors.py)");
    let mut checked = 0usize;
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let name = it.next().unwrap();
        let n: usize = it.next().unwrap().parse().unwrap();
        let inputs: Vec<f64> = (0..n)
            .map(|_| f64::from_bits(u64::from_str_radix(it.next().unwrap(), 16).unwrap()))
            .collect();
        let nout = n_out(name, n);
        let expected: Vec<u64> = (0..nout)
            .map(|_| u64::from_str_radix(it.next().unwrap(), 16).unwrap())
            .collect();
        assert!(it.next().is_none(), "trailing tokens on line {}", i + 1);
        check_f64(i + 1, name, &inputs, &expected);
        checked += 1;
    }
    assert!(checked >= 60, "only {checked} f64 slice vectors");
}

#[test]
fn f32_softmax_golden_vectors() {
    let text = std::fs::read_to_string(vectors_path("softmax_f32.txt"))
        .expect("softmax_f32.txt missing (regenerate with tests/differential/generate_vectors.py)");
    let mut checked = 0usize;
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let name = it.next().unwrap();
        let n: usize = it.next().unwrap().parse().unwrap();
        let inputs: Vec<f32> = (0..n)
            .map(|_| f32::from_bits(u32::from_str_radix(it.next().unwrap(), 16).unwrap()))
            .collect();
        let nout = n_out(name, n);
        let expected: Vec<u32> = (0..nout)
            .map(|_| u32::from_str_radix(it.next().unwrap(), 16).unwrap())
            .collect();
        assert!(it.next().is_none(), "trailing tokens on line {}", i + 1);
        check_f32(i + 1, name, &inputs, &expected);
        checked += 1;
    }
    assert!(checked >= 60, "only {checked} f32 slice vectors");
}
