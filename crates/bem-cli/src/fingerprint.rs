//! Canonical bit-determinism fingerprint (`bem fingerprint`).
//!
//! Emits an LF-only (`\n`) key-value manifest of SHA-256 digests over
//! raw little-endian IEEE-754 bit patterns from deterministic
//! workloads spanning `bem-core` (dot/sum/GEMV/GEMM, both modes and
//! precisions), `bem-elem` (all elementary functions plus
//! large-magnitude sin/cos), and the chained-drift workloads
//! (Lorenz 10k steps, STFT→Mel→Conv1D→iSTFT). The manifest contains
//! no timestamps, hostnames, paths, or OS-specific formatting, so
//! identical computations produce byte-for-byte identical files on
//! every platform and optimisation profile — the CI parity gate
//! compares these files directly.

use crate::fingerprint_chain;
use crate::sha256::Sha256;
use crate::USAGE;
use bem_core::{
    dot_product_f32, dot_product_f64, gemm_f32_mode, gemm_f64_mode, gemv_f32_mode, gemv_f64_mode,
    sum_f64, ReductionMode,
};
use bem_elem::{
    exp2_f64, log_softmax_f32, log_softmax_f64, logsumexp_f32, logsumexp_f64, softmax_f32,
    softmax_f64,
};
use std::process::ExitCode;

/// Deterministic splitmix64 generator (integer-only, platform-stable).
pub(crate) struct Gen(pub(crate) u64);

impl Gen {
    pub(crate) fn new(seed: u64) -> Gen {
        Gen(seed)
    }
    pub(crate) fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }
    pub(crate) fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
    pub(crate) fn vec_f64(&mut self, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|_| self.range(lo, hi)).collect()
    }
    pub(crate) fn loguniform(&mut self, n: usize, lo_exp: f64, hi_exp: f64) -> Vec<f64> {
        (0..n)
            .map(|_| exp2_f64(self.range(lo_exp, hi_exp)))
            .collect()
    }
}

pub(crate) fn to_f32s(values: &[f64]) -> Vec<f32> {
    values.iter().map(|v| *v as f32).collect()
}

pub(crate) struct DigestWriter(pub(crate) Sha256);

impl DigestWriter {
    pub(crate) fn new() -> DigestWriter {
        DigestWriter(Sha256::new())
    }
    pub(crate) fn add_f32(&mut self, v: f32) {
        self.0.update(&v.to_bits().to_le_bytes());
    }
    pub(crate) fn add_f64(&mut self, v: f64) {
        self.0.update(&v.to_bits().to_le_bytes());
    }
    pub(crate) fn finish(self) -> String {
        self.0.finalize_hex()
    }
}

pub(crate) fn push_line(out: &mut String, key: &str, digest: &str) {
    out.push_str(key);
    out.push('=');
    out.push_str(digest);
    out.push('\n');
}

const MODES: [ReductionMode; 2] = [ReductionMode::StrictSep, ReductionMode::StrictFma];

fn mode_suffix(mode: ReductionMode) -> &'static str {
    match mode {
        ReductionMode::StrictSep => "strictsep",
        ReductionMode::StrictFma => "strictfma",
    }
}

fn dot_digest_f32(mode: ReductionMode) -> String {
    let mut gen = Gen::new(0xD070);
    let mut h = DigestWriter::new();
    for n in [0usize, 63, 64, 65, 1024, 4097] {
        let a = to_f32s(&gen.vec_f64(n, -2.0, 2.0));
        let b = to_f32s(&gen.vec_f64(n, -2.0, 2.0));
        h.add_f32(dot_product_f32(&a, &b, mode));
    }
    h.finish()
}

fn dot_digest_f64(mode: ReductionMode) -> String {
    let mut gen = Gen::new(0xD071);
    let mut h = DigestWriter::new();
    for n in [63usize, 64, 65, 1024, 4097] {
        let a = gen.vec_f64(n, -2.0, 2.0);
        let b = gen.vec_f64(n, -2.0, 2.0);
        h.add_f64(dot_product_f64(&a, &b, mode));
    }
    h.finish()
}

fn sum_digest_f64(mode: ReductionMode) -> String {
    let mut gen = Gen::new(0x5050);
    let mut h = DigestWriter::new();
    for n in [64usize, 4096, 65_536] {
        let a = gen.vec_f64(n, -1.0, 1.0);
        h.add_f64(sum_f64(&a, mode));
    }
    h.finish()
}

fn gemv_digest_f32(mode: ReductionMode) -> String {
    let mut gen = Gen::new(0x6E70);
    let mut h = DigestWriter::new();
    for (rows, cols) in [(63usize, 65usize), (128, 128), (3, 0)] {
        let a = to_f32s(&gen.vec_f64(rows * cols, -0.5, 0.5));
        let x = to_f32s(&gen.vec_f64(cols, -0.5, 0.5));
        for v in gemv_f32_mode(&a, &x, rows, cols, mode) {
            h.add_f32(v);
        }
    }
    h.finish()
}

fn gemv_digest_f64(mode: ReductionMode) -> String {
    let mut gen = Gen::new(0x6E71);
    let mut h = DigestWriter::new();
    for (rows, cols) in [(63usize, 65usize), (128, 128), (3, 0)] {
        let a = gen.vec_f64(rows * cols, -0.5, 0.5);
        let x = gen.vec_f64(cols, -0.5, 0.5);
        for v in gemv_f64_mode(&a, &x, rows, cols, mode) {
            h.add_f64(v);
        }
    }
    h.finish()
}

fn gemm_digest_f32(mode: ReductionMode) -> String {
    let mut gen = Gen::new(0x6E72);
    let mut h = DigestWriter::new();
    for (m, k, n) in [(7usize, 13usize, 5usize), (32, 32, 32), (64, 65, 63)] {
        let a = to_f32s(&gen.vec_f64(m * k, -2.0, 2.0));
        let b = to_f32s(&gen.vec_f64(k * n, -2.0, 2.0));
        for v in gemm_f32_mode(&a, &b, m, k, n, mode) {
            h.add_f32(v);
        }
    }
    // Mixed-sign cancellation shape.
    let a: Vec<f32> = vec![1e20, 1.0, -1e20, 1e-30, 2.0, -1e-30];
    let b: Vec<f32> = vec![1.0, 1.0, 1.0, -1.0, -0.0, 1e-30];
    for v in gemm_f32_mode(&a, &b, 2, 3, 2, mode) {
        h.add_f32(v);
    }
    h.finish()
}

fn gemm_digest_f64(mode: ReductionMode) -> String {
    let mut gen = Gen::new(0x6E73);
    let mut h = DigestWriter::new();
    for (m, k, n) in [(7usize, 13usize, 5usize), (32, 32, 32), (64, 65, 63)] {
        let a = gen.vec_f64(m * k, -2.0, 2.0);
        let b = gen.vec_f64(k * n, -2.0, 2.0);
        for v in gemm_f64_mode(&a, &b, m, k, n, mode) {
            h.add_f64(v);
        }
    }
    let a: Vec<f64> = vec![1e300, 1.0, -1e300, 1e-300, 2.0, -1e-300];
    let b: Vec<f64> = vec![1.0, 1.0, 1.0, -1.0, -0.0, 1e-300];
    for v in gemm_f64_mode(&a, &b, 2, 3, 2, mode) {
        h.add_f64(v);
    }
    h.finish()
}

/// Build the canonical fingerprint manifest (LF-only, fixed key order).
pub(crate) fn generate_manifest() -> String {
    let mut out = String::new();
    for mode in MODES {
        push_line(
            &mut out,
            &format!("dot_f32_{}", mode_suffix(mode)),
            &dot_digest_f32(mode),
        );
        push_line(
            &mut out,
            &format!("dot_f64_{}", mode_suffix(mode)),
            &dot_digest_f64(mode),
        );
        push_line(
            &mut out,
            &format!("sum_f64_{}", mode_suffix(mode)),
            &sum_digest_f64(mode),
        );
        push_line(
            &mut out,
            &format!("gemv_f32_{}", mode_suffix(mode)),
            &gemv_digest_f32(mode),
        );
        push_line(
            &mut out,
            &format!("gemv_f64_{}", mode_suffix(mode)),
            &gemv_digest_f64(mode),
        );
        push_line(
            &mut out,
            &format!("gemm_f32_{}", mode_suffix(mode)),
            &gemm_digest_f32(mode),
        );
        push_line(
            &mut out,
            &format!("gemm_f64_{}", mode_suffix(mode)),
            &gemm_digest_f64(mode),
        );
    }
    crate::fingerprint_elem::append_elem_digests(&mut out);
    // Chained drift.
    {
        let mut h = DigestWriter::new();
        fingerprint_chain::for_each_lorenz_state(|x, y, z| {
            h.add_f32(x);
            h.add_f32(y);
            h.add_f32(z);
        });
        push_line(&mut out, "lorenz_10000_f32", &h.finish());
        let mut h = DigestWriter::new();
        for v in fingerprint_chain::mel_chain_waveform() {
            h.add_f32(v);
        }
        push_line(&mut out, "stft_mel_conv_istft_f32", &h.finish());
    }
    // Activations are appended after the historical manifest so every
    // pre-existing line stays a byte-identical prefix.
    crate::fingerprint_elem::append_activation_digests(&mut out);
    // Slice reductions are appended after the activation lines. Seeds
    // start at 0x50F7_0001 and are not used by the elementary digests.
    append_softmax_digests(&mut out);
    out
}

fn append_softmax_digests(out: &mut String) {
    // Lengths sit on the 64-element leaf boundaries. One generator per
    // function; the f32 digest casts that same f64 draw.
    let lengths = [63usize, 64, 65, 256, 257, 4097];
    hash_scalar(
        out,
        "logsumexp",
        0x50F7_0001,
        &lengths,
        logsumexp_f64,
        logsumexp_f32,
    );
    hash_buffer(
        out,
        "softmax",
        0x50F7_0002,
        &lengths,
        softmax_f64,
        softmax_f32,
    );
    hash_buffer(
        out,
        "log_softmax",
        0x50F7_0003,
        &lengths,
        log_softmax_f64,
        log_softmax_f32,
    );
}

fn slice_inputs(seed: u64, lengths: &[usize]) -> Vec<Vec<f64>> {
    let mut gen = Gen::new(seed);
    lengths.iter().map(|&n| gen.vec_f64(n, -4.0, 4.0)).collect()
}

fn hash_scalar(
    out: &mut String,
    name: &str,
    seed: u64,
    lengths: &[usize],
    f64_fn: fn(&[f64]) -> f64,
    f32_fn: fn(&[f32]) -> f32,
) {
    let inputs = slice_inputs(seed, lengths);
    let mut h64 = DigestWriter::new();
    for row in &inputs {
        h64.add_f64(f64_fn(row));
    }
    push_line(out, &format!("{name}_f64"), &h64.finish());
    let mut h32 = DigestWriter::new();
    for row in &inputs {
        let row32 = to_f32s(row);
        h32.add_f32(f32_fn(&row32));
    }
    push_line(out, &format!("{name}_f32"), &h32.finish());
}

fn hash_buffer(
    out: &mut String,
    name: &str,
    seed: u64,
    lengths: &[usize],
    f64_fn: fn(&[f64], &mut [f64]),
    f32_fn: fn(&[f32], &mut [f32]),
) {
    let inputs = slice_inputs(seed, lengths);
    let mut h64 = DigestWriter::new();
    for row in &inputs {
        let mut buf = vec![0.0; row.len()];
        f64_fn(row, &mut buf);
        for v in buf {
            h64.add_f64(v);
        }
    }
    push_line(out, &format!("{name}_f64"), &h64.finish());
    let mut h32 = DigestWriter::new();
    for row in &inputs {
        let row32 = to_f32s(row);
        let mut buf = vec![0.0; row32.len()];
        f32_fn(&row32, &mut buf);
        for v in buf {
            h32.add_f32(v);
        }
    }
    push_line(out, &format!("{name}_f32"), &h32.finish());
}

/// `bem fingerprint [--out <path>]` subcommand handler.
pub(crate) fn cmd_fingerprint(args: &[String]) -> ExitCode {
    let mut out_path: Option<String> = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => match it.next() {
                Some(path) => out_path = Some(path.clone()),
                None => {
                    eprintln!("error: --out requires a value\n{USAGE}");
                    return ExitCode::from(2);
                }
            },
            other => {
                eprintln!("error: unknown argument: {other}\n{USAGE}");
                return ExitCode::from(2);
            }
        }
    }
    let manifest = generate_manifest();
    match out_path {
        Some(path) => match std::fs::write(&path, manifest.as_bytes()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: cannot write {path}: {e}");
                ExitCode::from(1)
            }
        },
        None => {
            print!("{manifest}");
            ExitCode::SUCCESS
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_format_and_determinism() {
        let m1 = generate_manifest();
        let m2 = generate_manifest();
        assert_eq!(m1, m2, "manifest must be deterministic across runs");
        assert!(!m1.contains('\r'), "manifest must be LF-only");
        assert!(m1.ends_with('\n'));
        let mut line_count = 0usize;
        for line in m1.lines() {
            line_count += 1;
            let (key, digest) = line.split_once('=').expect("key=value line");
            assert!(!key.is_empty());
            assert_eq!(digest.len(), 64, "digest for {key} must be 64 hex chars");
            assert!(
                digest
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "digest for {key} must be lowercase hex: {digest}"
            );
        }
        assert!(line_count >= 58, "expected >=58 keys, got {line_count}");
        // The 52 lines that existed before slice reductions (through
        // `gelu_f32`) stay a byte-identical prefix of this manifest.
        let mut prefix = String::new();
        for (i, line) in m1.lines().enumerate() {
            if i == 52 {
                break;
            }
            prefix.push_str(line);
            prefix.push('\n');
        }
        assert_eq!(prefix.lines().count(), 52);
        let mut hasher = crate::sha256::Sha256::new();
        hasher.update(prefix.as_bytes());
        assert_eq!(
            hasher.finalize_hex(),
            "fa79b69dbe5c273a6d6cf195417488c8d8b95a796aefd473016f2e55ff8c0353",
            "existing fingerprint lines changed"
        );
        for expected in [
            "dot_f32_strictsep=",
            "dot_f64_strictfma=",
            "sum_f64_strictsep=",
            "gemv_f32_strictfma=",
            "gemm_f64_strictsep=",
            "exp_f32=",
            "sin_f64=",
            "erf_f32=",
            "pow_f64=",
            "sqrt_f32=",
            "sin_large_1e30_f64=",
            "cos_large_1e30_f64=",
            "lorenz_10000_f32=",
            "stft_mel_conv_istft_f32=",
            "log1p_f64=",
            "log1p_f32=",
            "sigmoid_f64=",
            "gelu_f32=",
            "silu_f64=",
            "logsumexp_f64=",
            "logsumexp_f32=",
            "softmax_f64=",
            "softmax_f32=",
            "log_softmax_f64=",
            "log_softmax_f32=",
        ] {
            assert!(m1.contains(expected), "missing key {expected}");
        }
    }

    #[test]
    fn cmd_writes_out_file_byte_identical() {
        let path =
            std::env::temp_dir().join(format!("bem-fingerprint-test-{}.txt", std::process::id()));
        let path_str = path.to_string_lossy().into_owned();
        let code = cmd_fingerprint(&["--out".to_string(), path_str]);
        assert_eq!(code, ExitCode::SUCCESS);
        let written = std::fs::read(&path).expect("read back fingerprint file");
        assert_eq!(written, generate_manifest().into_bytes());
        assert!(!written.contains(&b'\r'));
        let _ = std::fs::remove_file(&path);
    }

    fn manifest_sha(manifest: &str) -> String {
        let mut hasher = crate::sha256::Sha256::new();
        hasher.update(manifest.as_bytes());
        hasher.finalize_hex()
    }

    /// v0.3.0 canonical manifest. Every runtime tier must reproduce it.
    const V030_MANIFEST_SHA256: &str =
        "0a848b14f3b3a87091c4bed86ceabc6edf05b6691befcefa8e2da4658703d498";

    #[test]
    fn fingerprint_matches_v030_across_tiers() {
        if !bem_core::dispatch_is_runtime_selectable() {
            let digest = manifest_sha(&generate_manifest());
            assert_eq!(
                digest, V030_MANIFEST_SHA256,
                "folded-tier manifest diverged from v0.3.0"
            );
            return;
        }
        let mut reference: Option<String> = None;
        for tier in [
            bem_core::DispatchTier::Generic,
            bem_core::DispatchTier::Fma,
            bem_core::DispatchTier::Avx2,
            bem_core::DispatchTier::Avx512,
            bem_core::DispatchTier::Neon,
        ] {
            if !bem_core::tier_supported_by_cpu(tier) {
                continue;
            }
            let _guard = bem_core::force_tier_for_tests(tier).expect("supported tier");
            let manifest = generate_manifest();
            let digest = manifest_sha(&manifest);
            assert_eq!(digest, V030_MANIFEST_SHA256, "{tier:?} fingerprint");
            match &reference {
                None => reference = Some(manifest),
                Some(expect) => assert_eq!(expect, &manifest, "{tier:?} manifest bytes"),
            }
        }
    }
}
