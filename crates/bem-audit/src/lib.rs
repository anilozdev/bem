//! `bem-audit`: static analyzer for non-deterministic floating-point
//! patterns in Python/PyTorch source (layer 4).
//!
//! The scan is a line-oriented heuristic (the crate is `std`-only, with
//! no Python parser dependency): it flags
//!
//! * calls into host `libm` / BLAS-backed transcendentals,
//! * activation functions that route through host `libm`,
//! * reductions (`sum`/`mean`/matmul) whose order is unspecified,
//! * `a * b + c`-shaped lines that a compiler/BLAS may contract to FMA.
//!
//! Findings are advisory: every hit needs human review, which is the
//! point — these are exactly the sites where bits can silently diverge.

#![forbid(unsafe_code)]

/// Analyzer version (printed by the `bem` CLI).
pub fn version() -> u32 {
    1
}

/// Category of a [`Finding`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FindingKind {
    /// A call to a host-libm transcendental (`math.exp`, `np.sin`, ...).
    HostLibmCall,
    /// A `**` / `.pow(` power operation routed through host libm.
    HostPow,
    /// An activation (`gelu`, `silu`, `sigmoid`, `softmax`) implemented via host libm.
    LibmActivation,
    /// A reduction or matmul whose accumulation order is unspecified.
    UnspecifiedReduction,
    /// A line shaped like `x = a * b + c` that may be FMA-contracted.
    ImplicitFmaCandidate,
}

impl FindingKind {
    pub fn as_str(self) -> &'static str {
        match self {
            FindingKind::HostLibmCall => "HOST_LIBM",
            FindingKind::HostPow => "HOST_POW",
            FindingKind::LibmActivation => "LIBM_ACTIVATION",
            FindingKind::UnspecifiedReduction => "UNSPECIFIED_REDUCTION",
            FindingKind::ImplicitFmaCandidate => "IMPLICIT_FMA",
        }
    }
}

/// One flagged site.
#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    /// 1-based line number.
    pub line: usize,
    /// 1-based byte column of the match within the line.
    pub column: usize,
    pub kind: FindingKind,
    /// The full source line (trimmed).
    pub snippet: String,
    /// What to do instead.
    pub message: String,
}

const HOST_LIBM: &[(&str, &str)] = &[
    ("np.exp", "NumPy exp routes to platform SIMD/libm"),
    ("numpy.exp", "NumPy exp routes to platform SIMD/libm"),
    ("math.exp", "math.exp routes to platform libm"),
    ("torch.exp", "torch.exp routes to platform vector libm"),
    ("np.sin", "NumPy sin routes to platform SIMD/libm"),
    ("numpy.sin", "NumPy sin routes to platform SIMD/libm"),
    ("math.sin", "math.sin routes to platform libm"),
    ("torch.sin", "torch.sin routes to platform vector libm"),
    ("np.cos", "NumPy cos routes to platform SIMD/libm"),
    ("numpy.cos", "NumPy cos routes to platform SIMD/libm"),
    ("math.cos", "math.cos routes to platform libm"),
    ("torch.cos", "torch.cos routes to platform vector libm"),
    ("np.tanh", "NumPy tanh routes to platform SIMD/libm"),
    ("numpy.tanh", "NumPy tanh routes to platform SIMD/libm"),
    ("math.tanh", "math.tanh routes to platform libm"),
    ("torch.tanh", "torch.tanh routes to platform vector libm"),
    ("np.log", "NumPy log routes to platform SIMD/libm"),
    ("numpy.log", "NumPy log routes to platform SIMD/libm"),
    ("math.log", "math.log routes to platform libm"),
    ("torch.log", "torch.log routes to platform vector libm"),
    ("np.exp2", "NumPy exp2 routes to platform SIMD/libm"),
    ("math.exp2", "math.exp2 routes to platform libm"),
    ("np.expm1", "NumPy expm1 routes to platform SIMD/libm"),
    ("math.expm1", "math.expm1 routes to platform libm"),
    ("scipy.special.erf", "SciPy erf routes to platform libm"),
    ("np.erf", "NumPy/SciPy erf routes to platform libm"),
];

const ACTIVATIONS: &[&str] = &[
    "gelu",
    "silu",
    "sigmoid",
    "softplus",
    "mish",
    "F.gelu",
    "F.silu",
    "F.sigmoid",
    "F.softplus",
    "F.mish",
    "nn.GELU",
    "nn.SiLU",
    "nn.Sigmoid",
];

/// `(pattern, replacement, kind)`. Longer qualified names come first so a
/// `torch.nn.functional.softmax` hit is the functional spelling; shorter
/// names do not match inside those strings (`torch.softmax` is not a
/// substring of `torch.nn.functional.softmax`).
const SLICE_FNS: &[(&str, &str, FindingKind)] = &[
    (
        "scipy.special.log_softmax",
        "bem_py.log_softmax_f32 or bem_py.log_softmax_f64",
        FindingKind::LibmActivation,
    ),
    (
        "scipy.special.logsumexp",
        "bem_py.logsumexp_f32 or bem_py.logsumexp_f64",
        FindingKind::UnspecifiedReduction,
    ),
    (
        "scipy.special.softmax",
        "bem_py.softmax_f32 or bem_py.softmax_f64",
        FindingKind::LibmActivation,
    ),
    (
        "torch.nn.functional.log_softmax",
        "bem_py.log_softmax_f32 or bem_py.log_softmax_f64",
        FindingKind::LibmActivation,
    ),
    (
        "torch.nn.functional.softmax",
        "bem_py.softmax_f32 or bem_py.softmax_f64",
        FindingKind::LibmActivation,
    ),
    (
        "torch.special.log_softmax",
        "bem_py.log_softmax_f32 or bem_py.log_softmax_f64",
        FindingKind::LibmActivation,
    ),
    (
        "torch.special.logsumexp",
        "bem_py.logsumexp_f32 or bem_py.logsumexp_f64",
        FindingKind::UnspecifiedReduction,
    ),
    (
        "torch.special.softmax",
        "bem_py.softmax_f32 or bem_py.softmax_f64",
        FindingKind::LibmActivation,
    ),
    (
        "torch.log_softmax",
        "bem_py.log_softmax_f32 or bem_py.log_softmax_f64",
        FindingKind::LibmActivation,
    ),
    (
        "torch.logsumexp",
        "bem_py.logsumexp_f32 or bem_py.logsumexp_f64",
        FindingKind::UnspecifiedReduction,
    ),
    (
        "torch.softmax",
        "bem_py.softmax_f32 or bem_py.softmax_f64",
        FindingKind::LibmActivation,
    ),
    (
        "numpy.logsumexp",
        "bem_py.logsumexp_f32 or bem_py.logsumexp_f64",
        FindingKind::UnspecifiedReduction,
    ),
    (
        "np.logsumexp",
        "bem_py.logsumexp_f32 or bem_py.logsumexp_f64",
        FindingKind::UnspecifiedReduction,
    ),
    (
        "f.log_softmax",
        "bem_py.log_softmax_f32 or bem_py.log_softmax_f64",
        FindingKind::LibmActivation,
    ),
    (
        "f.softmax",
        "bem_py.softmax_f32 or bem_py.softmax_f64",
        FindingKind::LibmActivation,
    ),
    (
        "nn.logsoftmax",
        "bem_py.log_softmax_f32 or bem_py.log_softmax_f64",
        FindingKind::LibmActivation,
    ),
    (
        "nn.softmax",
        "bem_py.softmax_f32 or bem_py.softmax_f64",
        FindingKind::LibmActivation,
    ),
];

const REDUCTIONS: &[(&str, &str)] = &[
    (".sum(", "method sum order depends on backend/SIMD width"),
    ("np.sum", "NumPy sum uses pairwise summation"),
    ("numpy.sum", "NumPy sum uses pairwise summation"),
    ("torch.sum", "torch.sum order depends on device/backend"),
    (
        ".mean(",
        "mean reduction order depends on backend/SIMD width",
    ),
    ("np.mean", "NumPy mean uses pairwise summation"),
    ("torch.mean", "torch.mean order depends on device/backend"),
    ("matmul", "matmul delegates accumulation order to BLAS"),
    ("einsum", "einsum delegates accumulation order to BLAS"),
    ("@", "the @ operator delegates accumulation order to BLAS"),
    ("dot(", "dot delegates accumulation order to BLAS"),
];

/// Analyze Python source text and return findings sorted by position.
pub fn analyze_python(source: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let lower = line.to_lowercase();
        for (pat, why) in HOST_LIBM {
            if let Some(pos) = lower.find(pat) {
                findings.push(Finding {
                    line: line_no,
                    column: pos + 1,
                    kind: FindingKind::HostLibmCall,
                    snippet: trimmed.to_string(),
                    message: format!("{why}; use the bit-exact bem_py equivalent instead"),
                });
            }
        }
        for pat in ACTIVATIONS {
            let needle = pat.to_lowercase();
            if let Some(pos) = lower.find(&needle) {
                findings.push(Finding {
                    line: line_no,
                    column: pos + 1,
                    kind: FindingKind::LibmActivation,
                    snippet: trimmed.to_string(),
                    message: format!(
                        "activation `{pat}` is evaluated through host libm; \
                         evaluate it from bem_elem primitives (tanh/erf) instead"
                    ),
                });
            }
        }
        for (pat, repl, kind) in SLICE_FNS {
            if let Some(pos) = lower.find(pat) {
                findings.push(Finding {
                    line: line_no,
                    column: pos + 1,
                    kind: *kind,
                    snippet: trimmed.to_string(),
                    message: format!(
                        "`{pat}` follows a backend-defined reduction order; use {repl} instead"
                    ),
                });
            }
        }
        for (pat, why) in REDUCTIONS {
            if let Some(pos) = lower.find(pat) {
                findings.push(Finding {
                    line: line_no,
                    column: pos + 1,
                    kind: FindingKind::UnspecifiedReduction,
                    snippet: trimmed.to_string(),
                    message: format!("{why}; use bem_core fixed-topology reduction instead"),
                });
            }
        }
        if let Some(pos) = lower.find("**") {
            findings.push(Finding {
                line: line_no,
                column: pos + 1,
                kind: FindingKind::HostPow,
                snippet: trimmed.to_string(),
                message: "the ** operator routes pow to platform libm; use bem_py.pow instead"
                    .to_string(),
            });
        } else if let Some(pos) = lower.find(".pow(") {
            findings.push(Finding {
                line: line_no,
                column: pos + 1,
                kind: FindingKind::HostPow,
                snippet: trimmed.to_string(),
                message: ".pow( routes pow to platform libm; use bem_py.pow instead".to_string(),
            });
        }
        // Implicit FMA candidate: an assignment containing `*` before `+`.
        if trimmed.contains('=') {
            if let (Some(star), Some(plus)) = (line.find('*'), line.find('+')) {
                // Exclude `**` (pow) and `+=` lines from this heuristic.
                let is_pow = line.contains("**");
                let is_augassign = trimmed.contains("+=");
                if !is_pow && !is_augassign && star < plus {
                    findings.push(Finding {
                        line: line_no,
                        column: star + 1,
                        kind: FindingKind::ImplicitFmaCandidate,
                        snippet: trimmed.to_string(),
                        message:
                            "this `a * b + c` shape may be contracted into an FMA by the compiler/BLAS; \
                             pick StrictSep or StrictFma through bem_core explicitly"
                                .to_string(),
                    });
                }
            }
        }
    }
    findings.sort_by_key(|f| (f.line, f.column));
    findings.dedup_by(|a, b| a.line == b.line && a.column == b.column && a.kind == b.kind);
    findings
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\
import numpy as np
import torch
import math

def f(x, w, b):
    y = np.tanh(x * w + b)
    z = x ** 2
    s = torch.sum(y)
    return math.exp(z) + F.gelu(s)
";

    #[test]
    fn flags_all_categories() {
        let findings = analyze_python(SAMPLE);
        let kinds: Vec<FindingKind> = findings.iter().map(|f| f.kind).collect();
        assert!(kinds.contains(&FindingKind::HostLibmCall), "{findings:?}");
        assert!(kinds.contains(&FindingKind::HostPow));
        assert!(kinds.contains(&FindingKind::LibmActivation));
        assert!(kinds.contains(&FindingKind::UnspecifiedReduction));
        assert!(kinds.contains(&FindingKind::ImplicitFmaCandidate));
        // Sorted by line.
        let lines: Vec<usize> = findings.iter().map(|f| f.line).collect();
        let mut sorted = lines.clone();
        sorted.sort_unstable();
        assert_eq!(lines, sorted);
    }

    #[test]
    fn bem_code_is_clean() {
        let src = "import bem_py\nout = bem_py.deterministic_layer(w, x, bias=0.125)\n\
                   probs = bem_py.softmax_f32(logits)\n\
                   lse = bem_py.logsumexp_f64(logits)\n";
        assert!(analyze_python(src).is_empty(), "{:?}", analyze_python(src));
    }

    #[test]
    fn flags_softmax_family() {
        let src = "\
y = scipy.special.softmax(x)
z = torch.log_softmax(x, dim=-1)
w = torch.logsumexp(x, dim=-1)
u = F.softmax(x, dim=-1)
v = np.logsumexp(x)
";
        let findings = analyze_python(src);
        let msgs: Vec<&str> = findings.iter().map(|f| f.message.as_str()).collect();
        assert!(
            msgs.iter().any(|m| m.contains("bem_py.softmax_f32")),
            "{msgs:?}"
        );
        assert!(msgs.iter().any(|m| m.contains("bem_py.log_softmax_f64")));
        assert!(msgs.iter().any(|m| m.contains("bem_py.logsumexp_f64")));
        assert!(findings
            .iter()
            .any(|f| f.kind == FindingKind::LibmActivation));
        assert!(findings
            .iter()
            .any(|f| f.kind == FindingKind::UnspecifiedReduction));
    }

    #[test]
    fn comments_are_skipped() {
        let src = "# do not use np.exp here\nx = 1\n";
        assert!(analyze_python(src).is_empty());
    }
}
