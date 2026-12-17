//! Recording work, running it and waiting for it.

use std::sync::Arc;

use ash::vk;
use varangian_core::{Error, Result};

use crate::device::{Gpu, failed};

/// Commands that are recorded once and can be run again.
pub struct Commands {
    gpu: Arc<Gpu>,
    pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    /// Set from start until the end was seen. Only a lost device leaves it set.
    running: bool,
}

impl Commands {
    pub fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(gpu.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let device = &gpu.device;
        // SAFETY: the GPU is open. Dropping `result` cleans up what was made
        // if a later call fails. Destroying a null handle does nothing.
        unsafe {
            let pool = device.create_command_pool(&info, None).map_err(failed("a pool"))?;
            let mut result = Self {
                gpu: Arc::clone(gpu),
                pool,
                commands: vk::CommandBuffer::null(),
                fence: vk::Fence::null(),
                running: false,
            };
            let info =
                vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
            let made = device.allocate_command_buffers(&info).map_err(failed("a command list"))?;
            result.commands = made.first().copied().unwrap_or_default();
            result.fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(failed("a fence"))?;
            Ok(result)
        }
    }

    /// Replaces the recorded work.
    pub fn record(&mut self, work: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        if self.running {
            return Err(Error::DeviceLost("earlier work never finished".into()));
        }
        let device = &self.gpu.device;
        let info = vk::CommandBufferBeginInfo::default();
        // SAFETY: the commands are not running, and beginning resets them.
        unsafe { device.begin_command_buffer(self.commands, &info) }
            .map_err(failed("recording"))?;
        work(device, self.commands);
        // Whatever the work wrote can be read afterwards, by the next work and
        // by the CPU.
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER,
            )
            .src_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
            )
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(
                vk::AccessFlags2::MEMORY_READ
                    | vk::AccessFlags2::MEMORY_WRITE
                    | vk::AccessFlags2::HOST_READ,
            )];
        let barrier = vk::DependencyInfo::default().memory_barriers(&barrier);
        // SAFETY: recording was begun above.
        unsafe {
            device.cmd_pipeline_barrier2(self.commands, &barrier);
            device.end_command_buffer(self.commands).map_err(failed("recording"))
        }
    }

    /// Runs the recorded work and waits for its end.
    pub fn play(&mut self) -> Result<()> {
        if self.running {
            return Err(Error::DeviceLost("earlier work never finished".into()));
        }
        let fences = [self.fence];
        // SAFETY: the commands are recorded and not running, and the fence is
        // reset after every successful wait.
        unsafe {
            self.gpu.submit(self.commands, self.fence)?;
            self.running = true;
            self.gpu
                .device
                .wait_for_fences(&fences, true, u64::MAX)
                .map_err(failed("waiting for the GPU"))?;
            self.gpu.device.reset_fences(&fences).map_err(failed("a fence"))?;
        }
        self.running = false;
        Ok(())
    }

    pub fn run(&mut self, work: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        self.record(work)?;
        self.play()
    }
}

impl Drop for Commands {
    fn drop(&mut self) {
        // SAFETY: if work is still marked as running, the device was lost, and
        // waiting returns at once. Otherwise nothing is running.
        unsafe {
            if self.running {
                let _ = self.gpu.device.device_wait_idle();
            }
            self.gpu.device.destroy_fence(self.fence, None);
            self.gpu.device.destroy_command_pool(self.pool, None);
        }
    }
}
