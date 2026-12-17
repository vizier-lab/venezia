//! The shared backend tests on a GPU.
#![allow(clippy::unwrap_used, reason = "this file is a test")]

use testkit::ops;
use varangian_cpu::{CpuBackend, CpuOptions};
use varangian_vulkan::{MatrixPath, Testing, VulkanBackend, VulkanOptions};

fn gpu(matrix: MatrixPath) -> VulkanBackend {
    let testing = Testing { matrix, profile: false };
    VulkanBackend::for_testing(VulkanOptions::default(), testing).unwrap()
}

/// Everything is calculated in 32 bits or very close to it, whatever the way
/// matrices are multiplied.
const LIMIT: f64 = 2e-6;

#[test]
#[ignore = "needs a Vulkan GPU"]
fn known_answers() {
    ops::known_answers(&gpu(MatrixPath::Best), LIMIT);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn weight_types() {
    ops::weight_types(&gpu(MatrixPath::Best), LIMIT);
    ops::weight_types(&gpu(MatrixPath::SharedMemory), LIMIT);
    ops::weight_types(&gpu(MatrixPath::Vectors), LIMIT);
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
    ops::same_as(&gpu(MatrixPath::Best), &cpu, LIMIT);
}
