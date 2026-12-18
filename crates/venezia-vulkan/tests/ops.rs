//! The shared backend tests on a GPU.
#![allow(clippy::unwrap_used, reason = "this file is a test")]

use testkit::ops;
use venezia_cpu::{CpuBackend, CpuOptions};
use venezia_vulkan::{MatrixPath, MatrixPrecision, Testing, VulkanBackend, VulkanOptions};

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

/// The 16-bit mode keeps about 3 digits of each weight and input, so it is only
/// checked to be close, including at the edges of the tiles.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn half_precision() {
    let options = VulkanOptions { precision: MatrixPrecision::Half, ..VulkanOptions::default() };
    let testing = Testing { matrix: MatrixPath::Best, profile: false };
    let gpu = VulkanBackend::for_testing(options, testing).unwrap();
    let cpu = CpuBackend::new(CpuOptions::default()).unwrap();
    ops::weight_types(&gpu, 1e-2);
    ops::same_as(&gpu, &cpu, 1e-2);
}
