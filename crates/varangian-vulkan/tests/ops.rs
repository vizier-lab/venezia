//! The shared backend tests on a GPU.
#![allow(clippy::unwrap_used, reason = "this file is a test")]

use testkit::ops;
use varangian_cpu::{CpuBackend, CpuOptions};
use varangian_vulkan::{MatrixPath, Testing, VulkanBackend, VulkanOptions};

fn gpu(matrix: MatrixPath) -> VulkanBackend {
    let testing = Testing { matrix, profile: false };
    VulkanBackend::for_testing(VulkanOptions::default(), testing).unwrap()
}

/// Matrix shaders round weights and inputs to 16 bits, and the attention cache
/// rounds keys and values. Each rounding changes a number by up to 2^-11,
/// which is 4.9e-4 of its size, so two of them give at most 1e-3.
const ROUNDED: f64 = 1e-3;
/// Everything else is in 32 bits.
const FULL: f64 = 2e-6;

#[test]
#[ignore = "needs a Vulkan GPU"]
fn known_answers() {
    ops::known_answers(&gpu(MatrixPath::Best), FULL);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn weight_types() {
    ops::weight_types(&gpu(MatrixPath::Best), ROUNDED);
    ops::weight_types(&gpu(MatrixPath::SharedMemory), ROUNDED);
    ops::weight_types(&gpu(MatrixPath::Vectors), FULL);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn states_and_limits() {
    ops::states_and_limits(&gpu(MatrixPath::Best));
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn same_as_the_reference() {
    let cpu = CpuBackend::new(CpuOptions::default()).unwrap();
    ops::same_as(&gpu(MatrixPath::Best), &cpu, ROUNDED);
}
