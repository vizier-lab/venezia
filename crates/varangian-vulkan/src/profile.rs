//! Time per kind of operation, measured by the GPU.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use ash::vk;
use varangian_core::Result;

use crate::device::{Gpu, failed};

/// Total time and number of runs, by kind of operation.
///
/// Measuring keeps operations from overlapping, so the sum is a little higher
/// than without it.
#[derive(Debug, Default)]
pub struct Profile(Mutex<BTreeMap<String, (f64, u64)>>);

impl Profile {
    /// Takes all times measured so far: the kind, seconds and runs, longest
    /// first.
    pub fn take(&self) -> Vec<(String, f64, u64)> {
        let all = std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner));
        let mut all: Vec<_> = all.into_iter().map(|(k, (s, n))| (k, s, n)).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all
    }
}

/// Times one recorded list of commands.
pub struct Clock {
    gpu: Arc<Gpu>,
    pool: vk::QueryPool,
    labels: Vec<String>,
    profile: Arc<Profile>,
}

impl Clock {
    pub fn new(gpu: &Arc<Gpu>, profile: &Arc<Profile>, steps: usize) -> Result<Self> {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(steps as u32 + 1);
        // SAFETY: the GPU is open and the structure is complete.
        let pool =
            unsafe { gpu.device.create_query_pool(&info, None) }.map_err(failed("a clock"))?;
        let profile = Arc::clone(profile);
        Ok(Self { gpu: Arc::clone(gpu), pool, labels: Vec::with_capacity(steps), profile })
    }

    pub fn start(&self, commands: vk::CommandBuffer) {
        // SAFETY: the commands are being recorded, and the pool has at least
        // one query.
        unsafe {
            let count = self.labels.capacity() as u32 + 1;
            self.gpu.device.cmd_reset_query_pool(commands, self.pool, 0, count);
            self.mark(commands, 0);
        }
    }

    /// Ends a step and starts the next.
    pub fn step(&mut self, commands: vk::CommandBuffer, label: String) {
        self.labels.push(label);
        // SAFETY: as in `start`. There is one query per step.
        unsafe { self.mark(commands, self.labels.len() as u32) };
    }

    /// # Safety
    /// `commands` must be recording, and the query must exist.
    unsafe fn mark(&self, commands: vk::CommandBuffer, query: u32) {
        // SAFETY: the caller's conditions.
        unsafe {
            let stage = vk::PipelineStageFlags2::ALL_COMMANDS;
            self.gpu.device.cmd_write_timestamp2(commands, stage, self.pool, query);
        }
    }

    /// Adds the times of a finished run to the profile.
    pub fn collect(&self) -> Result<()> {
        let mut times = vec![0u64; self.labels.len() + 1];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        // SAFETY: the run wrote all these queries and has finished.
        unsafe { self.gpu.device.get_query_pool_results(self.pool, 0, &mut times, flags) }
            .map_err(failed("reading the clock"))?;
        let mut all = self.profile.0.lock().unwrap_or_else(PoisonError::into_inner);
        for (label, t) in self.labels.iter().zip(times.windows(2)) {
            let entry = all.entry(label.clone()).or_default();
            entry.0 += t[1].wrapping_sub(t[0]) as f64 * f64::from(self.gpu.clock_step) * 1e-9;
            entry.1 += 1;
        }
        Ok(())
    }
}

impl Drop for Clock {
    fn drop(&mut self) {
        // SAFETY: the owner waits for the commands before it drops the clock.
        unsafe { self.gpu.device.destroy_query_pool(self.pool, None) };
    }
}
