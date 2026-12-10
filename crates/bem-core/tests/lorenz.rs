//! Stage-5 chained drift: 10,000-step Lorenz integration with f32
//! stepwise-rounded arithmetic. Any 1-ULP divergence would change the
//! trajectory macroscopically within a few hundred steps, so matching
//! the recorded state bits at steps 1000/5000/10000 (also asserted by
//! `tests/differential/chained_drift.py` in Python) is a strong
//! cross-language bit-exactness check.

const SIGMA: f32 = 10.0;
const RHO: f32 = 28.0;
const BETA: f32 = 8.0 / 3.0;
const DT: f32 = 0.001;
const STEPS: usize = 10_000;

// Recorded from a reference run (cargo test -- --nocapture); the Python
// mirror in tests/differential/chained_drift.py must reproduce these.
const STEP_1000: (u32, u32, u32) = (0xc111_be1d, 0xc106_b9ec, 0x41e5_2fb9);
const STEP_5000: (u32, u32, u32) = (0xc0dd_aa62, 0xc0f1_9715, 0x41c1_78f5);
const STEP_10000: (u32, u32, u32) = (0xc08c_bcca, 0xc075_d701, 0x41b9_cbce);

fn step(state: &mut [f32; 3]) {
    let (x, y, z) = (state[0], state[1], state[2]);
    let dx = SIGMA * (y - x);
    let dy = x * (RHO - z) - y;
    let dz = x * y - BETA * z;
    state[0] = x + DT * dx;
    state[1] = y + DT * dy;
    state[2] = z + DT * dz;
}

#[test]
fn lorenz_10000_steps() {
    let mut s = [1.0f32, 1.0, 1.0];
    let mut at_1000 = [0.0f32; 3];
    let mut at_5000 = [0.0f32; 3];
    for i in 1..=STEPS {
        step(&mut s);
        if i == 1000 {
            at_1000 = s;
        }
        if i == 5000 {
            at_5000 = s;
        }
    }
    let bits = |s: [f32; 3]| (s[0].to_bits(), s[1].to_bits(), s[2].to_bits());
    println!(
        "step1000 {:08x} {:08x} {:08x}",
        at_1000[0].to_bits(),
        at_1000[1].to_bits(),
        at_1000[2].to_bits()
    );
    println!(
        "step5000 {:08x} {:08x} {:08x}",
        at_5000[0].to_bits(),
        at_5000[1].to_bits(),
        at_5000[2].to_bits()
    );
    println!(
        "step10000 {:08x} {:08x} {:08x}",
        s[0].to_bits(),
        s[1].to_bits(),
        s[2].to_bits()
    );
    assert_eq!(bits(at_1000), STEP_1000, "step 1000");
    assert_eq!(bits(at_5000), STEP_5000, "step 5000");
    assert_eq!(bits(s), STEP_10000, "step 10000");
    assert!(s.iter().all(|v| v.is_finite()));
}
