//! Runnable example (plan §5) using bem-core + bem-elem directly.
//!
//! `cargo run -p bem-elem --example deterministic_layer`

use bem_core::{dot_product_f32, ReductionMode};
use bem_elem::tanh_f32;

fn deterministic_layer(weights: &[f32], input: &[f32], bias: f32) -> f32 {
    let acc = dot_product_f32(weights, input, ReductionMode::StrictSep);
    tanh_f32(acc + bias)
}

fn main() {
    let weights: Vec<f32> = (0..4096)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.001)
        .collect();
    let input: Vec<f32> = (0..4096)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.002)
        .collect();
    let out = deterministic_layer(&weights, &input, 0.125);
    println!("deterministic_layer = {out} (bits {:08x})", out.to_bits());
    assert_eq!(
        out.to_bits(),
        deterministic_layer(&weights, &input, 0.125).to_bits()
    );
}
