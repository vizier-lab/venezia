//! The Vulkan backend of Venezia.
//!
//! It needs Vulkan 1.3 and uses matrix hardware through
//! `VK_KHR_cooperative_matrix` where it exists. Vulkan is loaded when a backend
//! is created, so a program still starts on a system without it.

mod commands;
mod device;
mod memory;
mod pipeline;
mod plan;
mod profile;

use std::any::Any;
use std::sync::Arc;

use venezia_core::{
    Backend, Budget, Capabilities, DType, Error, Graph, Limits, MemoryEstimate, MemoryInfo, OpKind,
    Plan, Reservation, Result, WeightId, WeightStore,
};

use device::Gpu;
use memory::{Blocks, Copier, Tensors};
pub use profile::Profile;

/// Settings for [`VulkanBackend`].
#[derive(Clone, Copy, Debug, Default)]
pub struct VulkanOptions {
    /// The GPU's position in the driver's list. `None` takes the first
    /// suitable one, preferring discrete GPUs. If there is none, the error
    /// shows the list.
    pub device: Option<usize>,
    /// The most GPU memory to use, in bytes. `None` means that only the free
    /// memory counts.
    pub memory_limit: Option<u64>,
    /// How exactly weights are multiplied by many tokens at once, as when a
    /// prompt is read. [`MatrixPrecision::Half`] changes the model's scores.
    pub precision: MatrixPrecision,
}

/// How exactly weights are multiplied by many tokens at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MatrixPrecision {
    /// Exact to about 32 bits, like the CPU backend.
    #[default]
    Exact,
    /// Weights and inputs rounded to 16 bits before they are multiplied, which
    /// reads prompts several times faster on GPUs with matrix hardware.
    ///
    /// **This changes the output.** Rounding to 16 bits loses about three of
    /// the seven digits of a 32-bit number, and at a few positions a model
    /// magnifies that error a hundred times or more, so scores can differ
    /// clearly from [`MatrixPrecision::Exact`] and the chosen tokens can
    /// change. Single tokens, as in writing a reply, are always multiplied
    /// exactly. Without matrix hardware, this is the same as `Exact`.
    Half,
}

/// Settings for tests and measurements. They are not part of the public
/// interface of Venezia.
#[derive(Clone, Copy, Debug, Default)]
pub struct Testing {
    /// How to multiply matrices.
    pub matrix: MatrixPath,
    /// Measure the time of every operation. See [`VulkanBackend::profile`].
    pub profile: bool,
}

/// Ways to multiply weights by many tokens at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MatrixPath {
    /// Matrix hardware if there is any, or else shared memory.
    #[default]
    Best,
    /// Without matrix hardware.
    SharedMemory,
    /// One token at a time.
    Vectors,
}

/// Runs models on a GPU.
pub struct VulkanBackend {
    gpu: Arc<Gpu>,
    precision: MatrixPrecision,
    budget: Arc<Budget>,
    capabilities: Capabilities,
    testing: Testing,
    profile: Arc<Profile>,
}

impl VulkanBackend {
    /// Opens a GPU.
    pub fn new(options: VulkanOptions) -> Result<Self> {
        Self::for_testing(options, Testing::default())
    }

    /// Opens a GPU with settings for tests and measurements.
    pub fn for_testing(options: VulkanOptions, testing: Testing) -> Result<Self> {
        let gpu = Gpu::open(options.device)?;
        // Without matrix hardware, a large batch late in a long conversation
        // could take longer than the system lets a GPU work without a break.
        let fast = gpu.matrix.is_some() && testing.matrix == MatrixPath::Best;
        let batch = if fast { 512 } else { 128 };
        Ok(Self {
            gpu: Arc::new(gpu),
            precision: options.precision,
            budget: Budget::new(options.memory_limit),
            capabilities: Capabilities {
                dtypes: DType::ALL.to_vec(),
                ops: OpKind::ALL.to_vec(),
                batch,
                uses_ram: false,
            },
            testing,
            profile: Arc::default(),
        })
    }

    /// The times measured so far, if [`Testing::profile`] is on.
    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    /// The GPU memory this process uses now, as the driver reports it.
    pub fn used_memory(&self) -> u64 {
        self.gpu.memory_state().used
    }

    /// The driver's name and version.
    pub fn driver(&self) -> &str {
        &self.gpu.driver
    }

    /// Whether matrix hardware is used.
    pub fn has_matrix_hardware(&self) -> bool {
        self.gpu.matrix.is_some() && self.testing.matrix == MatrixPath::Best
    }

    fn weight_blocks(&self, graph: &Graph) -> Result<Blocks> {
        let sizes = graph.weights().iter().map(|w| w.bytes()).collect::<Result<Vec<_>>>()?;
        Blocks::new(sizes.into_iter(), self.gpu.max_allocation)
    }
}

impl Backend for VulkanBackend {
    fn name(&self) -> String {
        self.gpu.name.clone()
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn memory(&self) -> Result<MemoryInfo> {
        let state = self.gpu.memory_state();
        Ok(MemoryInfo { total: state.total, available: self.budget.available(state.free) })
    }

    fn measure(&self, graph: &Graph, limits: &Limits) -> Result<MemoryEstimate> {
        let sizes = plan::Sizes::new(graph, limits, self.gpu.max_allocation)?;
        Ok(MemoryEstimate {
            weights: self.weight_blocks(graph)?.bytes(),
            session: sizes.states.bytes(),
            working: sizes.working_bytes(),
            overhead: memory::OVERHEAD,
        })
    }

    fn allocate_weights(&self, graph: &Graph) -> Result<Box<dyn WeightStore>> {
        self.capabilities.check(graph)?;
        let blocks = self.weight_blocks(graph)?;
        let free = self.gpu.memory_state().free;
        let reservation = self.budget.reserve(blocks.bytes() + memory::OVERHEAD, free)?;
        let sizes = graph.weights().iter().map(|w| w.bytes()).collect::<Result<_>>()?;
        Ok(Box::new(VulkanWeights {
            copier: Some(Copier::new(&self.gpu)?),
            tensors: Tensors::new(&self.gpu, blocks)?,
            sizes,
            gpu: Arc::clone(&self.gpu),
            _reservation: reservation,
        }))
    }

    fn reserve(&self, bytes: u64) -> Result<Reservation> {
        self.budget.reserve(bytes, self.gpu.memory_state().free)
    }

    fn prepare(
        &self,
        graph: Arc<Graph>,
        weights: Arc<dyn WeightStore>,
        limits: Limits,
    ) -> Result<Box<dyn Plan>> {
        self.capabilities.check(&graph)?;
        let weights: Arc<dyn Any + Send + Sync> = weights;
        let weights = weights
            .downcast::<VulkanWeights>()
            .ok()
            .filter(|w| Arc::ptr_eq(&w.gpu, &self.gpu))
            .ok_or_else(|| Error::Backend("the weights belong to another backend".into()))?;
        let sizes = plan::Sizes::new(&graph, &limits, self.gpu.max_allocation)?;
        let need = sizes.states.bytes() + sizes.working_bytes();
        let reservation = self.budget.reserve(need, self.gpu.memory_state().free)?;
        let profile = self.testing.profile.then(|| Arc::clone(&self.profile));
        let matrix = self.testing.matrix;
        let gpu = Arc::clone(&self.gpu);
        let plan = plan::VulkanPlan::new(
            gpu,
            graph,
            weights,
            limits,
            sizes,
            matrix,
            self.precision == MatrixPrecision::Half,
            profile,
            reservation,
        )?;
        Ok(Box::new(plan))
    }
}

/// Weights in GPU memory, as stored in the file.
struct VulkanWeights {
    /// Only until loading is finished.
    copier: Option<Copier>,
    tensors: Tensors,
    sizes: Vec<u64>,
    gpu: Arc<Gpu>,
    _reservation: Reservation,
}

impl WeightStore for VulkanWeights {
    fn write(&mut self, weight: WeightId, offset: u64, data: &[u8]) -> Result<()> {
        let end = offset.checked_add(data.len() as u64);
        let size = self.sizes.get(weight.0);
        let Some(copier) =
            self.copier.as_mut().filter(|_| end.zip(size).is_some_and(|(e, s)| e <= *s))
        else {
            return Err(Error::Backend("a write outside a weight".into()));
        };
        copier.write(self.tensors.region(weight.0), offset, data)
    }

    fn finish(&mut self) -> Result<()> {
        match self.copier.take() {
            Some(mut copier) => copier.flush(),
            None => Ok(()),
        }
    }
}
