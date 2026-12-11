//! Elementary-function digest section of the fingerprint manifest.

use crate::fingerprint::{push_line, to_f32s, DigestWriter, Gen};
use bem_elem::{
    cos_f32, cos_f64, erf_f32, erf_f64, exp2_f32, exp2_f64, exp_f32, exp_f64, expm1_f32, expm1_f64,
    gelu_f32, gelu_f64, ln_f32, ln_f64, log1p_f32, log1p_f64, log2_f32, log2_f64, log_sigmoid_f32,
    log_sigmoid_f64, pow_f32, pow_f64, sigmoid_f32, sigmoid_f64, silu_f32, silu_f64, sin_f32,
    sin_f64, softplus_f32, softplus_f64, sqrt_f32, sqrt_f64, tanh_f32, tanh_f64,
};

#[derive(Clone, Copy, PartialEq)]
enum Domain {
    Range(f64, f64),
    LogUniform(f64, f64),
}

struct ElemCase {
    name: &'static str,
    domain: Domain,
    f32_fn: fn(f32) -> f32,
    f64_fn: fn(f64) -> f64,
}

const ELEM_CASES: &[ElemCase] = &[
    ElemCase {
        name: "exp",
        domain: Domain::Range(-50.0, 50.0),
        f32_fn: exp_f32,
        f64_fn: exp_f64,
    },
    ElemCase {
        name: "exp2",
        domain: Domain::Range(-100.0, 100.0),
        f32_fn: exp2_f32,
        f64_fn: exp2_f64,
    },
    ElemCase {
        name: "expm1",
        domain: Domain::Range(-20.0, 20.0),
        f32_fn: expm1_f32,
        f64_fn: expm1_f64,
    },
    ElemCase {
        name: "ln",
        domain: Domain::LogUniform(-30.0, 30.0),
        f32_fn: ln_f32,
        f64_fn: ln_f64,
    },
    ElemCase {
        name: "log2",
        domain: Domain::LogUniform(-30.0, 30.0),
        f32_fn: log2_f32,
        f64_fn: log2_f64,
    },
    ElemCase {
        name: "sin",
        domain: Domain::Range(-1000.0, 1000.0),
        f32_fn: sin_f32,
        f64_fn: sin_f64,
    },
    ElemCase {
        name: "cos",
        domain: Domain::Range(-1000.0, 1000.0),
        f32_fn: cos_f32,
        f64_fn: cos_f64,
    },
    ElemCase {
        name: "tanh",
        domain: Domain::Range(-20.0, 20.0),
        f32_fn: tanh_f32,
        f64_fn: tanh_f64,
    },
    ElemCase {
        name: "erf",
        domain: Domain::Range(-6.0, 6.0),
        f32_fn: erf_f32,
        f64_fn: erf_f64,
    },
    ElemCase {
        name: "sqrt",
        domain: Domain::LogUniform(-30.0, 30.0),
        f32_fn: sqrt_f32,
        f64_fn: sqrt_f64,
    },
];

fn case_inputs(gen: &mut Gen, domain: Domain, n: usize) -> Vec<f64> {
    match domain {
        Domain::Range(lo, hi) => gen.vec_f64(n, lo, hi),
        Domain::LogUniform(lo, hi) => gen.loguniform(n, lo, hi),
    }
}

/// Append all `bem-elem` digest lines (elementary functions, pow,
/// and large-magnitude sin/cos) to the manifest.
pub(crate) fn append_elem_digests(out: &mut String) {
    for (idx, case) in ELEM_CASES.iter().enumerate() {
        let mut gen = Gen::new(0xE1E0 + idx as u64);
        let inputs64 = case_inputs(&mut gen, case.domain, 4096);
        let mut h64 = DigestWriter::new();
        for v in inputs64.iter().map(|x| (case.f64_fn)(*x)) {
            h64.add_f64(v);
        }
        push_line(out, &format!("{}_f64", case.name), &h64.finish());
        let inputs32 = to_f32s(&inputs64);
        let mut h32 = DigestWriter::new();
        for v in inputs32.iter().map(|x| (case.f32_fn)(*x)) {
            h32.add_f32(v);
        }
        push_line(out, &format!("{}_f32", case.name), &h32.finish());
    }
    // pow: positive bases × mixed exponents.
    {
        let mut gen = Gen::new(0x90F0);
        let bases = gen.loguniform(4096, -10.0, 10.0);
        let exps = gen.vec_f64(4096, -5.0, 5.0);
        let mut h64 = DigestWriter::new();
        for (x, y) in bases.iter().zip(exps.iter()) {
            h64.add_f64(pow_f64(*x, *y));
        }
        push_line(out, "pow_f64", &h64.finish());
        let mut h32 = DigestWriter::new();
        for (x, y) in to_f32s(&bases).iter().zip(to_f32s(&exps).iter()) {
            h32.add_f32(pow_f32(*x, *y));
        }
        push_line(out, "pow_f32", &h32.finish());
    }
    // Large-magnitude sin/cos (Payne-Hanek path), ~1e30 range.
    {
        let mut gen = Gen::new(0x1E30);
        let inputs: Vec<f64> = (0..4096)
            .map(|_| {
                let mag = gen.range(0.5, 1.5) * 1e30;
                if gen.unit() < 0.5 {
                    -mag
                } else {
                    mag
                }
            })
            .collect();
        let mut hs = DigestWriter::new();
        let mut hc = DigestWriter::new();
        for v in inputs.iter().map(|x| sin_f64(*x)) {
            hs.add_f64(v);
        }
        for v in inputs.iter().map(|x| cos_f64(*x)) {
            hc.add_f64(v);
        }
        push_line(out, "sin_large_1e30_f64", &hs.finish());
        push_line(out, "cos_large_1e30_f64", &hc.finish());
    }
}

/// Append `log1p` and the scalar activations. Called after the historical
/// manifest (including the STFT line) so existing lines stay a prefix.
/// Seeds start at `0xA710` and are not reused by `ELEM_CASES`.
pub(crate) fn append_activation_digests(out: &mut String) {
    const CASES: &[ElemCase] = &[
        ElemCase {
            name: "log1p",
            domain: Domain::Range(-0.99, 30.0),
            f32_fn: log1p_f32,
            f64_fn: log1p_f64,
        },
        ElemCase {
            name: "sigmoid",
            domain: Domain::Range(-80.0, 80.0),
            f32_fn: sigmoid_f32,
            f64_fn: sigmoid_f64,
        },
        ElemCase {
            name: "log_sigmoid",
            domain: Domain::Range(-80.0, 80.0),
            f32_fn: log_sigmoid_f32,
            f64_fn: log_sigmoid_f64,
        },
        ElemCase {
            name: "softplus",
            domain: Domain::Range(-80.0, 80.0),
            f32_fn: softplus_f32,
            f64_fn: softplus_f64,
        },
        ElemCase {
            name: "silu",
            domain: Domain::Range(-80.0, 80.0),
            f32_fn: silu_f32,
            f64_fn: silu_f64,
        },
        ElemCase {
            name: "gelu",
            domain: Domain::Range(-40.0, 20.0),
            f32_fn: gelu_f32,
            f64_fn: gelu_f64,
        },
    ];
    for (idx, case) in CASES.iter().enumerate() {
        let mut gen = Gen::new(0xA710 + idx as u64);
        let inputs64 = case_inputs(&mut gen, case.domain, 4096);
        let mut h64 = DigestWriter::new();
        for v in inputs64.iter().map(|x| (case.f64_fn)(*x)) {
            h64.add_f64(v);
        }
        push_line(out, &format!("{}_f64", case.name), &h64.finish());
        let inputs32 = to_f32s(&inputs64);
        let mut h32 = DigestWriter::new();
        for v in inputs32.iter().map(|x| (case.f32_fn)(*x)) {
            h32.add_f32(v);
        }
        push_line(out, &format!("{}_f32", case.name), &h32.finish());
    }
}
