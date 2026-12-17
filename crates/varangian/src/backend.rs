//! Choosing the hardware.

use std::sync::Arc;

use varangian_core::{MemoryInfo, Result};

/// The hardware that runs a model. Only its constructors differ between kinds
/// of hardware. Copies share the same device and memory limit.
#[derive(Clone)]
pub struct Backend(pub(crate) Arc<dyn varangian_core::Backend>);

impl Backend {
    /// Runs on the CPU. This backend is made to be easy to check, so it is
    /// slow.
    #[cfg(feature = "cpu")]
    pub fn cpu(options: varangian_cpu::CpuOptions) -> Result<Self> {
        Ok(Self(Arc::new(varangian_cpu::CpuBackend::new(options)?)))
    }

    /// Its name, for display.
    pub fn name(&self) -> String {
        self.0.name()
    }

    /// The memory of its device now: GPU memory, or RAM for the CPU.
    pub fn memory(&self) -> Result<MemoryInfo> {
        self.0.memory()
    }
}

impl std::fmt::Debug for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Backend").field(&self.name()).finish()
    }
}
