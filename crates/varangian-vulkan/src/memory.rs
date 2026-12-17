//! GPU memory: a few large blocks that we divide ourselves, and copies to and
//! from them.

use std::sync::Arc;

use ash::vk;
use varangian_core::{Error, Result, align_up};

use crate::commands::Commands;
use crate::device::{Gpu, failed};

/// Every tensor starts at a multiple of this.
pub const ALIGN: u64 = 256;
/// Memory is allocated in blocks of up to this size.
const BLOCK: u64 = 1 << 30;
/// Size of the buffer that copies go through.
const STAGING: u64 = 16 << 20;

/// What the driver adds to our own allocations: its state for the open device,
/// pipelines, and rounding. See `docs/reports/001-memory.md` for the
/// measurement.
pub const OVERHEAD: u64 = 64 << 20;

pub struct Buffer {
    gpu: Arc<Gpu>,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub address: u64,
    pub size: u64,
    mapped: *mut u8,
}

// SAFETY: `mapped` belongs to this buffer alone and is only used through
// `&self` for reading and `&mut self` for writing.
unsafe impl Send for Buffer {}
// SAFETY: as above.
unsafe impl Sync for Buffer {}

/// Where a buffer lives.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// The GPU's own memory. Nothing else will do, because falling back to
    /// system memory would be slow without anyone noticing.
    Gpu,
    /// System memory that both can reach.
    Host,
}

impl Buffer {
    pub fn new(gpu: &Arc<Gpu>, size: u64, place: Place) -> Result<Self> {
        use vk::MemoryPropertyFlags as Flags;
        let size = size.max(16);
        let info = vk::BufferCreateInfo::default().size(size).usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        );
        let device = &gpu.device;
        // SAFETY: the GPU is open and `info` is complete.
        let buffer = unsafe { device.create_buffer(&info, None) }.map_err(failed("a buffer"))?;
        // From here, dropping `result` cleans up.
        let mut result = Self {
            gpu: Arc::clone(gpu),
            buffer,
            memory: vk::DeviceMemory::null(),
            address: 0,
            size,
            mapped: std::ptr::null_mut(),
        };
        // SAFETY: the buffer was just created.
        let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let visible = Flags::HOST_VISIBLE | Flags::HOST_COHERENT;
        let wanted = match place {
            Place::Gpu => vec![Flags::DEVICE_LOCAL],
            Place::Host => vec![visible | Flags::HOST_CACHED, visible],
        };
        let types = gpu.memory.memory_types_as_slice();
        let kind = wanted.iter().find_map(|&flags| {
            types.iter().enumerate().position(|(i, t)| {
                needs.memory_type_bits & (1 << i) != 0 && t.property_flags.contains(flags)
            })
        });
        let kind = kind.ok_or_else(|| Error::Backend("no suitable kind of memory".into()))?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(kind as u32)
            .push_next(&mut flags);
        // SAFETY: the type and size come from the driver. The memory is bound
        // once, and mapped only if the type allows it.
        unsafe {
            result.memory = device.allocate_memory(&info, None).map_err(|e| match e {
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
                    Error::OutOfMemory { needed: size, available: gpu.memory_state().free }
                }
                e => failed("reserving memory")(e),
            })?;
            device
                .bind_buffer_memory(buffer, result.memory, 0)
                .map_err(failed("binding memory"))?;
            if place == Place::Host {
                let all = vk::WHOLE_SIZE;
                result.mapped = device
                    .map_memory(result.memory, 0, all, vk::MemoryMapFlags::empty())
                    .map_err(failed("reaching memory"))?
                    .cast();
            }
            let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            result.address = device.get_buffer_device_address(&info);
        }
        Ok(result)
    }

    /// The contents of a buffer in system memory. The GPU must not be writing
    /// to it.
    pub fn bytes(&self) -> &[u8] {
        if self.mapped.is_null() {
            return &[];
        }
        // SAFETY: the whole buffer is mapped until it is dropped, and our
        // callers wait for the GPU first.
        unsafe { std::slice::from_raw_parts(self.mapped, self.size as usize) }
    }

    /// Like [`bytes`](Self::bytes), for writing. The GPU must not be using it.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        if self.mapped.is_null() {
            return &mut [];
        }
        // SAFETY: as in `bytes`, and `&mut self` makes it the only access.
        unsafe { std::slice::from_raw_parts_mut(self.mapped, self.size as usize) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: whoever owns a buffer waits for the GPU before dropping it.
        // Freeing the memory also ends the mapping.
        unsafe {
            self.gpu.device.destroy_buffer(self.buffer, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}

/// How tensors are spread over blocks. The estimate and the allocation both
/// use this.
#[derive(Debug, PartialEq, Eq)]
pub struct Blocks {
    pub sizes: Vec<u64>,
    /// Block and offset of each tensor.
    places: Vec<(usize, u64)>,
}

impl Blocks {
    pub fn new(tensors: impl Iterator<Item = u64>, max_allocation: u64) -> Result<Self> {
        let mut result = Self { sizes: Vec::new(), places: Vec::new() };
        for bytes in tensors {
            let bytes = align_up(bytes, ALIGN);
            if bytes > max_allocation {
                return Err(Error::Unsupported(format!(
                    "a tensor of {bytes} bytes, on a GPU that allows {max_allocation} at once"
                )));
            }
            match result.sizes.last_mut() {
                Some(last) if *last + bytes <= BLOCK.min(max_allocation) => {
                    result.places.push((result.sizes.len() - 1, 0));
                    if let (Some(place), Some(last)) =
                        (result.places.last_mut(), result.sizes.last_mut())
                    {
                        place.1 = *last;
                        *last += bytes;
                    }
                }
                _ => {
                    result.places.push((result.sizes.len(), 0));
                    result.sizes.push(bytes);
                }
            }
        }
        Ok(result)
    }

    pub fn bytes(&self) -> u64 {
        self.sizes.iter().sum()
    }
}

/// A place in a buffer.
#[derive(Clone, Copy)]
pub struct Region {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub address: u64,
}

/// Allocated blocks.
pub struct Tensors {
    blocks: Blocks,
    pub buffers: Vec<Buffer>,
}

impl Tensors {
    pub fn new(gpu: &Arc<Gpu>, blocks: Blocks) -> Result<Self> {
        let buffers = blocks
            .sizes
            .iter()
            .map(|&size| Buffer::new(gpu, size, Place::Gpu))
            .collect::<Result<_>>()?;
        Ok(Self { blocks, buffers })
    }

    pub fn region(&self, tensor: usize) -> Region {
        let (block, offset) = self.blocks.places[tensor];
        let buffer = &self.buffers[block];
        Region { buffer: buffer.buffer, offset, address: buffer.address + offset }
    }
}

/// Copies between system memory and the GPU, in pieces.
pub struct Copier {
    staging: Buffer,
    commands: Commands,
    /// Copies to the GPU that are in `staging` but not started.
    waiting: Vec<(Region, vk::BufferCopy)>,
    filled: u64,
}

impl Copier {
    pub fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        Ok(Self {
            staging: Buffer::new(gpu, STAGING, Place::Host)?,
            commands: Commands::new(gpu)?,
            waiting: Vec::new(),
            filled: 0,
        })
    }

    /// Copies to the GPU. It may not happen before [`flush`](Self::flush).
    pub fn write(&mut self, to: Region, mut offset: u64, mut data: &[u8]) -> Result<()> {
        while !data.is_empty() {
            if self.filled == STAGING {
                self.flush()?;
            }
            let n = (data.len() as u64).min(STAGING - self.filled);
            let (piece, rest) = data.split_at(n as usize);
            self.staging.bytes_mut()[self.filled as usize..][..piece.len()].copy_from_slice(piece);
            let copy = vk::BufferCopy::default()
                .src_offset(self.filled)
                .dst_offset(to.offset + offset)
                .size(n);
            self.waiting.push((to, copy));
            // Copies must start at a multiple of 4.
            self.filled = align_up(self.filled + n, 4).min(STAGING);
            offset += n;
            data = rest;
        }
        Ok(())
    }

    /// Finishes all copies to the GPU.
    pub fn flush(&mut self) -> Result<()> {
        let copies = std::mem::take(&mut self.waiting);
        self.filled = 0;
        if copies.is_empty() {
            return Ok(());
        }
        let from = self.staging.buffer;
        self.commands.run(|device, commands| {
            for (to, copy) in &copies {
                // SAFETY: `write` kept every copy inside the staging buffer,
                // and its callers keep them inside their tensors.
                unsafe { device.cmd_copy_buffer(commands, from, to.buffer, &[*copy]) };
            }
        })
    }

    /// Copies from the GPU.
    pub fn read(&mut self, from: Region, out: &mut [u8]) -> Result<()> {
        self.flush()?;
        let to = self.staging.buffer;
        for (i, piece) in out.chunks_mut(STAGING as usize).enumerate() {
            let copy = vk::BufferCopy::default()
                .src_offset(from.offset + i as u64 * STAGING)
                .size(piece.len() as u64);
            self.commands.run(|device, commands| {
                // SAFETY: a piece fits in the staging buffer, and our callers
                // keep the copy inside its tensor.
                unsafe { device.cmd_copy_buffer(commands, from.buffer, to, &[copy]) };
            })?;
            piece.copy_from_slice(&self.staging.bytes()[..piece.len()]);
        }
        Ok(())
    }

    /// Sets whole buffers to zero.
    pub fn clear(&mut self, buffers: &[Buffer]) -> Result<()> {
        self.commands.run(|device, commands| {
            for b in buffers {
                // SAFETY: the buffer is ours and can be a copy target.
                unsafe { device.cmd_fill_buffer(commands, b.buffer, 0, vk::WHOLE_SIZE, 0) };
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensors_fill_blocks() {
        let b = Blocks::new([100, 300, BLOCK - 512, 1, 10].into_iter(), 2 * BLOCK).unwrap();
        assert_eq!(b.places, [(0, 0), (0, 256), (1, 0), (1, BLOCK - 512), (1, BLOCK - 256)]);
        assert_eq!(b.sizes, [768, BLOCK]);
        assert_eq!(b.bytes(), BLOCK + 768);
        // One large tensor gets its own block, unless the GPU cannot do that.
        let large = Blocks::new([10, 3 * BLOCK, 10].into_iter(), 4 * BLOCK).unwrap();
        assert_eq!(large.sizes, [256, 3 * BLOCK, 256]);
        assert!(Blocks::new([3 * BLOCK].into_iter(), 2 * BLOCK).is_err());
    }
}
