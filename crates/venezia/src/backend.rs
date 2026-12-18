//! Choosing the hardware.

use std::sync::Arc;

use venezia_core::{MemoryInfo, Result};

/// The hardware that runs a model. Only its constructors differ between kinds
/// of hardware. Copies share the same device and memory limit.
#[derive(Clone)]
pub struct Backend(pub(crate) Arc<dyn venezia_core::Backend>);

impl Backend {
    /// Runs on the CPU. This backend is made to be easy to check, so it is
    /// slow.
    #[cfg(feature = "cpu")]
    pub fn cpu(options: venezia_cpu::CpuOptions) -> Result<Self> {
        Ok(Self(Arc::new(venezia_cpu::CpuBackend::new(options)?)))
    }

    /// Runs on a GPU through Vulkan 1.3. Fails with
    /// [`Error::Unsupported`](crate::Error::Unsupported) if there is no
    /// suitable GPU or no Vulkan on this system.
    ///
    /// ```no_run
    /// use venezia::{Backend, CpuOptions, VulkanOptions};
    ///
    /// // At most 8 GiB of the first suitable GPU, or else the CPU.
    /// let options = VulkanOptions { memory_limit: Some(8 << 30), ..VulkanOptions::default() };
    /// let backend = Backend::vulkan(options)
    ///     .or_else(|_| Backend::cpu(CpuOptions::default()))?;
    /// println!("{}: {} bytes free", backend.name(), backend.memory()?.available);
    /// # Ok::<(), venezia::Error>(())
    /// ```
    #[cfg(feature = "vulkan")]
    pub fn vulkan(options: venezia_vulkan::VulkanOptions) -> Result<Self> {
        Ok(Self(Arc::new(venezia_vulkan::VulkanBackend::new(options)?)))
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
