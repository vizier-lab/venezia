//! Times the GPU's matrix multiplication on its own, with and without matrix
//! hardware.

use std::sync::Arc;

use testkit::random::Random;
use venezia_core::{Backend, DType, GraphBuilder, Limits, StepInput, WeightId, WeightInfo, quant};
use venezia_vulkan::{MatrixPath, MatrixPrecision, Testing, VulkanBackend, VulkanOptions};

use crate::Result;

/// The feed-forward size of the 9B.
const COLS: usize = 4096;
const ROWS: usize = 12_288;
const TOKENS: usize = 512;
const RUNS: usize = 20;
/// The exact ways calculate in 32 bits or very close to it.
const LIMIT: f64 = 2e-6;
/// 16-bit numbers keep about 3 digits, and a row adds up thousands of products.
const HALF_LIMIT: f64 = 1e-2;

pub fn run() -> Result {
    let mut random = Random::new(7);
    let inputs = random.floats(COLS * TOKENS, -1.0, 1.0);
    let stored = random.stored(DType::Q4K, COLS * ROWS, 0.1);
    let mut plain = vec![0.0; COLS * ROWS];
    quant::unpack(DType::Q4K, &stored, &mut plain)?;
    let table: Vec<u8> = inputs.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut graph = GraphBuilder::default();
    let info = |name: &str, dtype, rows: usize| WeightInfo {
        name: name.into(),
        dtype,
        shape: vec![COLS as u64, rows as u64],
    };
    let table_id = graph.weight(info("inputs", DType::F32, TOKENS));
    let weight = graph.weight(info("weight", DType::Q4K, ROWS));
    let x = graph.embed(table_id);
    let y = graph.mat_mul(weight, x)?;
    let y = graph.select_rows(y)?;
    let graph = Arc::new(graph.finish(y)?);

    println!("Q4_K, {COLS} x {ROWS}, median of {RUNS} runs");
    for (name, matrix, precision, limit) in [
        ("matrix hardware", MatrixPath::Best, MatrixPrecision::Exact, LIMIT),
        ("matrix hardware in 16 bits", MatrixPath::Best, MatrixPrecision::Half, HALF_LIMIT),
        ("shared memory", MatrixPath::SharedMemory, MatrixPrecision::Exact, LIMIT),
        ("vectors", MatrixPath::Vectors, MatrixPrecision::Exact, LIMIT),
    ] {
        let testing = Testing { matrix, profile: true };
        let options = VulkanOptions { precision, ..VulkanOptions::default() };
        let gpu = VulkanBackend::for_testing(options, testing)?;
        if matrix == MatrixPath::Best && !gpu.has_matrix_hardware() {
            println!("  this GPU has no matrix hardware that we can use");
            continue;
        }
        let mut weights = gpu.allocate_weights(&graph)?;
        weights.write(WeightId(0), 0, &table)?;
        weights.write(WeightId(1), 0, &stored)?;
        weights.finish()?;
        let limits = Limits { context: TOKENS, batch: TOKENS, outputs: 4 };
        let mut plan = gpu.prepare(Arc::clone(&graph), Arc::from(weights), limits)?;
        // Single tokens always use the vector shader.
        let counts: &[usize] = if matrix == MatrixPath::Vectors { &[1, TOKENS] } else { &[TOKENS] };
        for &count in counts {
            let tokens: Vec<u32> = (0..count as u32).collect();
            let outputs = count.min(4);
            let mut times = Vec::with_capacity(RUNS);
            for run in 0..=RUNS {
                plan.run(&StepInput { tokens: &tokens, position: 0, outputs })?;
                let all = gpu.profile().take();
                let time = all.iter().find(|(k, ..)| k.starts_with("mul_")).map(|t| t.1);
                // The first run warms up.
                if run > 0 {
                    times.push(time.ok_or("nothing was measured")?);
                }
            }
            let error = worst(&plan.scores()[..outputs * ROWS], &inputs, &plain, count - outputs);
            if error > limit {
                return Err(format!("{name}: error {error:.2e} is above {limit:.0e}").into());
            }
            times.sort_by(f64::total_cmp);
            let time = times[RUNS / 2];
            println!(
                "  {name}, {count} tokens: {:.3} ms, {:.0} billion multiplications per second, error {error:.1e}",
                time * 1e3,
                (COLS * ROWS * count) as f64 / time * 1e-9
            );
        }
    }
    Ok(())
}

/// The largest error of a row, compared with a plain multiplication.
fn worst(ours: &[f32], inputs: &[f32], plain: &[f32], first: usize) -> f64 {
    let mut worst: f64 = 0.0;
    for (ours, x) in ours.as_chunks::<ROWS>().0.iter().zip(&inputs.as_chunks::<COLS>().0[first..]) {
        let (mut distance, mut length) = (0.0, 0.0);
        for (&y, w) in ours.iter().zip(plain.as_chunks::<COLS>().0) {
            let expected: f64 = x.iter().zip(w).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
            distance += (f64::from(y) - expected).powi(2);
            length += expected * expected;
        }
        let error = (distance / length).sqrt();
        // `max` would leave out results that are not numbers.
        worst = if error.is_nan() { f64::INFINITY } else { worst.max(error) };
    }
    worst
}
