//! The plain CPU reference backend of Varangian.
//!
//! It exists to be easy to check, not to be fast: weights are unpacked to
//! 32-bit floats row by row, and every operation is a plain loop. Other
//! backends are compared with it.
#![forbid(unsafe_code)]

mod ops;
mod plan;

use std::any::Any;
use std::sync::Arc;

use rayon::ThreadPool;
use sysinfo::{MemoryRefreshKind, System};
use varangian_core::{
    Backend, Budget, Capabilities, DType, Error, Graph, Limits, MemoryEstimate, MemoryInfo, OpKind,
    Plan, Reservation, Result, WeightId, WeightStore,
};

/// Settings for [`CpuBackend`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuOptions {
    /// Number of threads. `None` uses one per logical processor. The results
    /// do not depend on it.
    pub threads: Option<usize>,
    /// The most RAM to use, in bytes. `None` means that only the free RAM
    /// counts.
    pub memory_limit: Option<u64>,
}

/// Runs models on the CPU, with its own threads.
pub struct CpuBackend {
    pool: Arc<ThreadPool>,
    budget: Arc<Budget>,
    capabilities: Capabilities,
}

impl CpuBackend {
    /// Starts the threads.
    pub fn new(options: CpuOptions) -> Result<Self> {
        let threads = match options.threads {
            Some(0) => return Err(Error::InvalidInput("the number of threads is 0".into())),
            Some(n) => n,
            None => std::thread::available_parallelism().map_or(1, usize::from),
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("varangian-{i}"))
            .build()
            .map_err(|e| Error::Backend(format!("could not start threads: {e}")))?;
        Ok(Self {
            pool: Arc::new(pool),
            budget: Budget::new(options.memory_limit),
            capabilities: Capabilities {
                dtypes: DType::ALL.to_vec(),
                ops: OpKind::ALL.to_vec(),
                batch: 64,
                uses_ram: true,
            },
        })
    }
}

/// Total and available RAM. Available includes what the system can free at
/// once, such as file cache, but not swap space.
fn ram() -> Result<(u64, u64)> {
    let mut system =
        System::new().map_err(|e| Error::Backend(format!("could not read the free RAM: {e}")))?;
    system.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
    Ok((system.total_memory(), system.available_memory()))
}

impl Backend for CpuBackend {
    fn name(&self) -> String {
        format!("CPU, {} threads", self.pool.current_num_threads())
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    fn memory(&self) -> Result<MemoryInfo> {
        let (total, free) = ram()?;
        Ok(MemoryInfo { total, available: self.budget.available(free) })
    }

    fn measure(&self, graph: &Graph, limits: &Limits) -> Result<MemoryEstimate> {
        Ok(MemoryEstimate {
            weights: graph.weight_bytes(1)?,
            session: graph.state_bytes(limits.context, 1),
            working: plan::Sizes::new(graph, limits, self.pool.current_num_threads()).bytes(),
            overhead: 0,
        })
    }

    fn allocate_weights(&self, graph: &Graph) -> Result<Box<dyn WeightStore>> {
        self.capabilities.check(graph)?;
        let reservation = self.budget.reserve(graph.weight_bytes(1)?, ram()?.1)?;
        let data = graph
            .weights()
            .iter()
            .map(|w| zeros::<u8>(w.bytes()? as usize))
            .collect::<Result<Vec<_>>>()?;
        Ok(Box::new(CpuWeights { data, _reservation: reservation }))
    }

    fn reserve(&self, bytes: u64) -> Result<Reservation> {
        self.budget.reserve(bytes, ram()?.1)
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
            .downcast::<CpuWeights>()
            .map_err(|_| Error::Backend("the weights belong to another backend".into()))?;
        let need = self.measure(&graph, &limits)?;
        let reservation = self.budget.reserve(need.session + need.working, ram()?.1)?;
        let plan = plan::CpuPlan::new(Arc::clone(&self.pool), graph, weights, limits, reservation)?;
        Ok(Box::new(plan))
    }
}

/// Weights as stored in the file.
struct CpuWeights {
    data: Vec<Vec<u8>>,
    _reservation: Reservation,
}

impl WeightStore for CpuWeights {
    fn write(&mut self, weight: WeightId, offset: u64, data: &[u8]) -> Result<()> {
        let start = offset as usize;
        self.data
            .get_mut(weight.0)
            .and_then(|w| w.get_mut(start..start.checked_add(data.len())?))
            .ok_or_else(|| Error::Backend("a write outside a weight".into()))?
            .copy_from_slice(data);
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Allocates zeros. The free RAM was checked before, but another program may
/// have taken it since, so this can still fail.
fn zeros<T: Clone + Default>(len: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| Error::OutOfMemory {
        needed: (len * size_of::<T>()) as u64,
        available: ram().map_or(0, |(_, free)| free),
    })?;
    data.resize(len, T::default());
    Ok(data)
}
