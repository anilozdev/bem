//! Chained-drift workloads for the fingerprint manifest: the
//! 10,000-step Lorenz integration (same constants/step as
//! `bem-core/tests/lorenz.rs`) and an STFT→Mel→Conv1D→iSTFT audio
//! chain mirroring `tests/differential/chained_drift.py`, evaluated
//! with `bem-elem` transcendentals and stepwise f32 arithmetic.
//! Deterministic across platforms: every transcendental goes through
//! the DD engine, every other operation is a single IEEE rounding.

use bem_elem::{cos_f32, ln_f64, pow_f64, sin_f32, sin_f64, sqrt_f32};

const SIGMA: f32 = 10.0;
const RHO: f32 = 28.0;
const BETA: f32 = 8.0 / 3.0;
const DT: f32 = 0.001;

/// Invoke `f` with the Lorenz state after each of 10,000 Euler steps,
/// starting from `(1, 1, 1)` with stepwise f32 rounding.
pub(crate) fn for_each_lorenz_state(mut f: impl FnMut(f32, f32, f32)) {
    let (mut x, mut y, mut z) = (1.0f32, 1.0f32, 1.0f32);
    for _ in 0..10_000 {
        let dx = SIGMA * (y - x);
        let dy = x * (RHO - z) - y;
        let dz = x * y - BETA * z;
        x += DT * dx;
        y += DT * dy;
        z += DT * dz;
        f(x, y, z);
    }
}

fn hz_to_mel(f: f64) -> f64 {
    2595.0 * (ln_f64(1.0 + f / 700.0) / std::f64::consts::LN_10)
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (pow_f64(10.0, mel / 2595.0) - 1.0)
}

/// The full STFT→Mel→Conv1D→iSTFT chain (128-sample frame), returning
/// the reconstructed waveform. Mirrors the Python chained-drift chain
/// operation-for-operation in f32.
pub(crate) fn mel_chain_waveform() -> Vec<f32> {
    const N: usize = 128;
    let signal: Vec<f32> = (0..N)
        .map(|t| {
            let tf = t as f64;
            let v = sin_f64(0.21 * tf) + 0.5 * sin_f64(1.3 * tf) + 0.2 * sin_f64(0.017 * tf * tf);
            v as f32
        })
        .collect();
    let window: Vec<f32> = (0..N)
        .map(|t| {
            let phase = (2.0 * std::f64::consts::PI * t as f64 / (N - 1) as f64) as f32;
            0.5f32 - 0.5f32 * cos_f32(phase)
        })
        .collect();
    let frame: Vec<f32> = signal
        .iter()
        .zip(window.iter())
        .map(|(s, w)| *s * *w)
        .collect();
    let cos_t: Vec<f32> = (0..N)
        .map(|m| cos_f32((2.0 * std::f64::consts::PI * m as f64 / N as f64) as f32))
        .collect();
    let sin_t: Vec<f32> = (0..N)
        .map(|m| sin_f32((2.0 * std::f64::consts::PI * m as f64 / N as f64) as f32))
        .collect();
    let get = |v: &[f32], idx: usize| v.get(idx).copied().unwrap_or(0.0);
    let mut re = vec![0.0f32; N];
    let mut im = vec![0.0f32; N];
    for k in 0..N {
        let mut sr = 0.0f32;
        let mut si = 0.0f32;
        for t in 0..N {
            let m = (k * t) % N;
            sr += get(&frame, t) * get(&cos_t, m);
            si -= get(&frame, t) * get(&sin_t, m);
        }
        if let Some(slot) = re.get_mut(k) {
            *slot = sr;
        }
        if let Some(slot) = im.get_mut(k) {
            *slot = si;
        }
    }
    let mags: Vec<f32> = (0..=N / 2)
        .map(|k| sqrt_f32(get(&re, k) * get(&re, k) + get(&im, k) * get(&im, k)))
        .collect();
    // Mel filterbank: 8 triangular filters over bins 0..=64.
    let sr_hz = 8000.0f64;
    let points: Vec<f64> = (0..10)
        .map(|i| {
            mel_to_hz(hz_to_mel(0.0) + (hz_to_mel(sr_hz / 2.0) - hz_to_mel(0.0)) * i as f64 / 9.0)
        })
        .collect();
    let bin_hz: Vec<f64> = (0..=N / 2).map(|k| k as f64 * sr_hz / N as f64).collect();
    let mut bands: Vec<f32> = Vec::with_capacity(8);
    for slot in 0..8 {
        let lo = points.get(slot).copied().unwrap_or(0.0);
        let ctr = points.get(slot + 1).copied().unwrap_or(0.0);
        let hi = points.get(slot + 2).copied().unwrap_or(0.0);
        let mut energy = 0.0f32;
        for (f, mag) in bin_hz.iter().zip(mags.iter()) {
            let w = if (lo..=ctr).contains(f) {
                if ctr > lo {
                    ((f - lo) / (ctr - lo)) as f32
                } else {
                    0.0
                }
            } else if (ctr..=hi).contains(f) {
                if hi > ctr {
                    ((hi - f) / (hi - ctr)) as f32
                } else {
                    0.0
                }
            } else {
                0.0
            };
            energy += w * *mag;
        }
        bands.push(energy);
    }
    // Conv1D over the mel sequence (kernel length 5, zero padding).
    let kernel: [f32; 5] = [0.2, -0.1, 0.5, 0.3, -0.1];
    let conv: Vec<f32> = (0..8)
        .map(|i| {
            let mut acc = 0.0f32;
            for (j, kv) in kernel.iter().enumerate() {
                let src = i as i64 + j as i64 - 2;
                let v = if src >= 0 {
                    bands.get(src as usize).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                acc += kv * v;
            }
            acc
        })
        .collect();
    let gains: Vec<f32> = conv
        .iter()
        .zip(bands.iter())
        .map(|(c, b)| if *b != 0.0 { c / b } else { 0.0 })
        .collect();
    let gain_for_bin = |k: usize| -> f32 {
        let f = bin_hz.get(k).copied().unwrap_or(0.0);
        let mut best = 0usize;
        let mut best_d = f64::INFINITY;
        for b in 0..8 {
            let d = (f - points.get(b + 1).copied().unwrap_or(0.0)).abs();
            if d < best_d {
                best = b;
                best_d = d;
            }
        }
        gains.get(best).copied().unwrap_or(0.0)
    };
    let mut re2 = vec![0.0f32; N];
    let mut im2 = vec![0.0f32; N];
    for k in 0..=N / 2 {
        let g = gain_for_bin(k);
        if let Some(slot) = re2.get_mut(k) {
            *slot = get(&re, k) * g;
        }
        if let Some(slot) = im2.get_mut(k) {
            *slot = get(&im, k) * g;
        }
    }
    for k in 1..N / 2 {
        let rv = get(&re2, k);
        let iv = get(&im2, k);
        if let Some(slot) = re2.get_mut(N - k) {
            *slot = rv;
        }
        if let Some(slot) = im2.get_mut(N - k) {
            *slot = -iv;
        }
    }
    (0..N)
        .map(|t| {
            let mut acc = 0.0f32;
            for k in 0..N {
                let m = (k * t) % N;
                acc += get(&re2, k) * get(&cos_t, m) - get(&im2, k) * get(&sin_t, m);
            }
            acc / N as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lorenz_final_state_matches_recorded_bits() {
        // Same recorded constants as bem-core/tests/lorenz.rs.
        let mut last = (0.0f32, 0.0f32, 0.0f32);
        let mut at_1000 = (0.0f32, 0.0f32, 0.0f32);
        let mut count = 0usize;
        for_each_lorenz_state(|x, y, z| {
            count += 1;
            if count == 1000 {
                at_1000 = (x, y, z);
            }
            last = (x, y, z);
        });
        assert_eq!(count, 10_000);
        assert_eq!(
            (
                at_1000.0.to_bits(),
                at_1000.1.to_bits(),
                at_1000.2.to_bits()
            ),
            (0xC111_BE1D, 0xC106_B9EC, 0x41E5_2FB9)
        );
        assert_eq!(
            (last.0.to_bits(), last.1.to_bits(), last.2.to_bits()),
            (0xC08C_BCCA, 0xC075_D701, 0x41B9_CBCE)
        );
    }

    #[test]
    fn mel_chain_waveform_is_finite_and_nonzero() {
        let wave = mel_chain_waveform();
        assert_eq!(wave.len(), 128);
        assert!(wave.iter().all(|v| v.is_finite()));
        assert!(wave.iter().any(|v| *v != 0.0));
    }
}
