"""Stage-5 chained drift benchmarks (plan §4):

1. 10,000-step Lorenz integration in f32 stepwise arithmetic. The
   Python states must match the constants recorded from the Rust
   implementation in `crates/bem-core/tests/lorenz.rs` (any 1-ULP
   divergence would change the trajectory macroscopically), and must
   match a second Python pass that routes every multiply-accumulate
   through the Rust FFI `mul_add_sep_f32`.
2. Deterministic audio chains (all f32 stepwise), each computed once
   through the Rust FFI elementwise functions and once through the
   pure-Python mirror, with SHA-256 digests compared:
   a. Hann window -> DFT magnitudes.
   b. STFT -> mel filterbank -> Conv1D -> spectral gains -> iSTFT
      waveform (128 reconstructed samples).

Run from the repo root:  python tests/differential/chained_drift.py
"""

import hashlib
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import bem_py  # noqa: E402
import bem_py.reference as ref  # noqa: E402


def r32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bits32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


# --------------------------------------------------------------- Lorenz

SIGMA, RHO = 10.0, 28.0
BETA = r32(8.0 / 3.0)
DT = r32(0.001)
EXPECTED = {
    1000: (0xC111BE1D, 0xC106B9EC, 0x41E52FB9),
    5000: (0xC0DDAA62, 0xC0F19715, 0x41C178F5),
    10000: (0xC08CBCCA, 0xC075D701, 0x41B9CBCE),
}


def lorenz(mac):
    """mac(a, b, c) applies a*b+c with f32 stepwise rounding."""
    x = y = z = 1.0
    seen = {}
    for i in range(1, 10001):
        dx = r32(SIGMA * r32(y - x))
        dy = r32(mac(x, r32(RHO - z), r32(-y))) if mac is not None else r32(r32(x * r32(RHO - z)) - y)
        dz = r32(mac(x, y, r32(-(BETA * z)))) if mac is not None else r32(r32(x * y) - r32(BETA * z))
        x = r32(x + r32(DT * dx))
        y = r32(y + r32(DT * dy))
        z = r32(z + r32(DT * dz))
        if i in EXPECTED:
            seen[i] = (bits32(x), bits32(y), bits32(z))
    return seen


def check_lorenz():
    pure = lorenz(None)
    via_ffi = lorenz(lambda a, b, c: bem_py.mul_add_sep_f32(a, b, c))
    ok = True
    for step, want in EXPECTED.items():
        for label, got in (("pure-python", pure), ("rust-ffi", via_ffi)):
            status = got[step] == want
            ok = ok and status
            print(f"lorenz step {step} [{label}]: {'OK' if status else 'MISMATCH'} "
                  f"{got[step][0]:08x} {got[step][1]:08x} {got[step][2]:08x}")
    return ok


# --------------------------------------------------------------- STFT chain


def stft_chain(sin, cos):
    """Hann-windowed DFT magnitudes, f32 stepwise. `sin`/`cos` are the
    backend transcendental functions (Rust FFI or Python mirror)."""
    n = 64
    signal = [r32(math.sin(0.11 * i) + 0.5 * math.sin(1.7 * i)) for i in range(n)]
    window = []
    for i in range(n):
        phase = r32(2.0 * math.pi * i / (n - 1))
        window.append(r32(r32(0.5) - r32(r32(0.5) * cos(phase))))
    frame = [r32(signal[i] * window[i]) for i in range(n)]
    mags = []
    for k in range(16):
        re = 0.0
        im = 0.0
        for t in range(n):
            ang = r32(2.0 * math.pi * k * t / n)
            re = r32(re + r32(frame[t] * cos(ang)))
            im = r32(im + r32(frame[t] * sin(ang)))
        mags.append(r32(math.sqrt(r32(re * re + r32(im * im)))))
    return mags


def digest(values):
    h = hashlib.sha256()
    for v in values:
        h.update(struct.pack("<f", v))
    return h.hexdigest()


def check_stft():
    via_rust = stft_chain(bem_py.sin_f32, bem_py.cos_f32)
    via_ref = stft_chain(ref.sin_f32, ref.cos_f32)
    d_rust, d_ref = digest(via_rust), digest(via_ref)
    same = [bits32(a) == bits32(b) for a, b in zip(via_rust, via_ref)]
    print(f"stft magnitudes rust sha256: {d_rust}")
    print(f"stft magnitudes ref  sha256: {d_ref}")
    print(f"stft bins bit-identical: {sum(same)}/{len(same)}")
    return d_rust == d_ref and all(same)


def mel_conv_istft_chain(sin, cos):
    """STFT -> mel filterbank -> Conv1D -> iSTFT, f32 stepwise throughout.

    `sin`/`cos` are the backend transcendentals (Rust FFI or mirror);
    every other operation is IEEE f32 arithmetic performed in the same
    order by both backends. Returns the reconstructed waveform.
    """
    n = 128
    signal = [r32(math.sin(0.21 * t) + 0.4 * math.sin(1.3 * t) + 0.2 * math.sin(0.017 * t * t))
              for t in range(n)]
    window = [r32(0.5 - r32(0.5 * cos(r32(2.0 * math.pi * t / (n - 1))))) for t in range(n)]
    frame = [r32(signal[t] * window[t]) for t in range(n)]
    # Trig tables over the 128 distinct angles 2*pi*m/n (backend-specific).
    cos_t = [cos(r32(2.0 * math.pi * m / n)) for m in range(n)]
    sin_t = [sin(r32(2.0 * math.pi * m / n)) for m in range(n)]
    re = [0.0] * n
    im = [0.0] * n
    for k in range(n):
        sr = 0.0
        si = 0.0
        for t in range(n):
            m = (k * t) % n
            sr = r32(sr + r32(frame[t] * cos_t[m]))
            si = r32(si - r32(frame[t] * sin_t[m]))
        re[k], im[k] = sr, si
    mag = [r32(math.sqrt(r32(r32(re[k] * re[k]) + r32(im[k] * im[k])))) for k in range(n // 2 + 1)]
    # Mel filterbank: 8 triangular filters over bins 0..64.
    def hz_to_mel(f):
        return 2595.0 * math.log10(1.0 + f / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10 ** (mel / 2595.0) - 1.0)

    sr_hz = 8000.0
    pts = [mel_to_hz(hz_to_mel(0.0) + (hz_to_mel(sr_hz / 2) - hz_to_mel(0.0)) * i / 9) for i in range(10)]
    bin_hz = [k * sr_hz / n for k in range(n // 2 + 1)]
    bands = []
    for b in range(8):
        lo, ctr, hi = pts[b], pts[b + 1], pts[b + 2]
        w = []
        for f in bin_hz:
            if lo <= f <= ctr:
                w.append(r32((f - lo) / (ctr - lo)) if ctr > lo else 0.0)
            elif ctr <= f <= hi:
                w.append(r32((hi - f) / (hi - ctr)) if hi > ctr else 0.0)
            else:
                w.append(0.0)
        e = 0.0
        for j in range(len(mag)):
            e = r32(e + r32(w[j] * mag[j]))
        bands.append(e)
    # Conv1D over the mel sequence (kernel length 5, zero padding).
    kernel = [r32(0.2), r32(-0.1), r32(0.5), r32(0.3), r32(-0.1)]
    conv = []
    for i in range(8):
        acc = 0.0
        for j, kv in enumerate(kernel):
            src = i + j - 2
            v = bands[src] if 0 <= src < 8 else 0.0
            acc = r32(acc + r32(kv * v))
        conv.append(acc)
    # Apply per-band gains back to the spectrum, then inverse DFT.
    gains = [r32(conv[b] / bands[b]) if bands[b] != 0.0 else 0.0 for b in range(8)]

    def gain_for_bin(k):
        f = bin_hz[k]
        best, best_d = 0, None
        for b in range(8):
            d = abs(f - pts[b + 1])
            if best_d is None or d < best_d:
                best, best_d = b, d
        return gains[best]

    re2 = [0.0] * n
    im2 = [0.0] * n
    for k in range(n // 2 + 1):
        g = gain_for_bin(k)
        re2[k] = r32(re[k] * g)
        im2[k] = r32(im[k] * g)
    for k in range(1, n // 2):
        re2[n - k] = re2[k]
        im2[n - k] = r32(-im2[k])
    out = []
    for t in range(n):
        acc = 0.0
        for k in range(n):
            m = (k * t) % n
            acc = r32(acc + r32(r32(re2[k] * cos_t[m]) - r32(im2[k] * sin_t[m])))
        out.append(r32(acc / n))
    return out


def check_mel_chain():
    via_rust = mel_conv_istft_chain(bem_py.sin_f32, bem_py.cos_f32)
    via_ref = mel_conv_istft_chain(ref.sin_f32, ref.cos_f32)
    d_rust, d_ref = digest(via_rust), digest(via_ref)
    same = [bits32(a) == bits32(b) for a, b in zip(via_rust, via_ref)]
    print(f"mel-chain waveform rust sha256: {d_rust}")
    print(f"mel-chain waveform ref  sha256: {d_ref}")
    print(f"mel-chain samples bit-identical: {sum(same)}/{len(same)}")
    return d_rust == d_ref and all(same)


def main():
    ok1 = check_lorenz()
    ok2 = check_stft()
    ok3 = check_mel_chain()
    if ok1 and ok2 and ok3:
        print("PASS: chained drift benchmarks bit-identical")
        return 0
    print("FAIL: chained drift mismatch")
    return 1


if __name__ == "__main__":
    sys.exit(main())
