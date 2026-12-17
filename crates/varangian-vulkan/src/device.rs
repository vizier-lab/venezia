//! Finding a GPU and opening it.

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::{Mutex, PoisonError};

use ash::vk;
use varangian_core::{Error, Result};

/// The size of one hardware matrix multiplication: `m x k` times `k x n`, with
/// 16-bit floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixSize {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

/// An open GPU. Everything made from it holds an `Arc` to it, so it is
/// destroyed last.
pub struct Gpu {
    pub device: ash::Device,
    instance: ash::Instance,
    /// Keeps the Vulkan library loaded.
    _entry: ash::Entry,
    physical: vk::PhysicalDevice,
    pub name: String,
    pub driver: String,
    pub family: u32,
    queue: Mutex<vk::Queue>,
    pub subgroup_size: u32,
    /// Whether shaders can ask for that size. Otherwise there is only one.
    pub sets_subgroup_size: bool,
    /// `None` without matrix hardware that fits our shader.
    pub matrix: Option<MatrixSize>,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    /// The largest piece of memory that can be allocated at once.
    pub max_allocation: u64,
    /// Nanoseconds per step of the GPU's clock.
    pub clock_step: f32,
    pub pipelines: Mutex<HashMap<crate::pipeline::Key, crate::pipeline::Pipeline>>,
}

/// Turns a driver error into one of ours.
pub fn failed(what: &str) -> impl Fn(vk::Result) -> Error + '_ {
    move |e| match e {
        vk::Result::ERROR_DEVICE_LOST => Error::DeviceLost(format!("{what}: {e}")),
        _ => Error::Backend(format!("{what}: {e}")),
    }
}

const EXTENSION_BUDGET: &CStr = ash::ext::memory_budget::NAME;
const EXTENSION_MATRIX: &CStr = ash::khr::cooperative_matrix::NAME;

/// Shared memory that the shaders for matrix hardware need, in bytes.
const MATRIX_SHARED: u32 = 40_960;

struct Candidate {
    physical: vk::PhysicalDevice,
    name: String,
    discrete: bool,
    /// Why it cannot be used.
    problem: Option<String>,
    has_matrix: bool,
}

fn has_extension(list: &[vk::ExtensionProperties], name: &CStr) -> bool {
    list.iter().any(|e| e.extension_name_as_c_str() == Ok(name))
}

/// Looks at what one device offers.
///
/// # Safety
/// `physical` must come from `instance`.
unsafe fn examine(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<Candidate> {
    // SAFETY: the caller passes a valid device, and all structures live until
    // the calls return.
    unsafe {
        let properties = instance.get_physical_device_properties(physical);
        let name = properties
            .device_name_as_c_str()
            .map_or_else(|_| "unknown".into(), |n| n.to_string_lossy().into_owned());
        let mut candidate = Candidate {
            physical,
            name,
            discrete: properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
            problem: None,
            has_matrix: false,
        };
        if properties.api_version < vk::API_VERSION_1_3 {
            candidate.problem = Some("it does not support Vulkan 1.3".into());
            return Ok(candidate);
        }
        let extensions = instance
            .enumerate_device_extension_properties(physical)
            .map_err(failed("listing device extensions"))?;
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13);
        let matrix_extension = has_extension(&extensions, EXTENSION_MATRIX);
        if matrix_extension {
            features = features.push_next(&mut matrix);
        }
        instance.get_physical_device_features2(physical, &mut features);
        let shader_int16 = features.features.shader_int16;
        let shader_int64 = features.features.shader_int64;
        let mut v11p = vk::PhysicalDeviceVulkan11Properties::default();
        let mut properties2 = vk::PhysicalDeviceProperties2::default().push_next(&mut v11p);
        instance.get_physical_device_properties2(physical, &mut properties2);

        let needs = [
            (v11.storage_buffer16_bit_access, "16-bit storage"),
            (v12.shader_float16, "16-bit floats"),
            (shader_int16, "16-bit integers"),
            (shader_int64, "64-bit integers"),
            (v12.buffer_device_address, "buffer addresses"),
            (v13.synchronization2, "synchronization2"),
            (v13.subgroup_size_control, "subgroup size control"),
            (v13.compute_full_subgroups, "full subgroups"),
            (
                v11p.subgroup_supported_operations.contains(vk::SubgroupFeatureFlags::ARITHMETIC)
                    as u32,
                "subgroup arithmetic",
            ),
            (has_extension(&extensions, EXTENSION_BUDGET) as u32, "memory budget reports"),
        ];
        let missing: Vec<&str> =
            needs.iter().filter(|(has, _)| *has == vk::FALSE).map(|(_, name)| *name).collect();
        if !missing.is_empty() {
            candidate.problem = Some(format!("it lacks {}", missing.join(", ")));
        } else if properties.limits.max_compute_shared_memory_size < 32_768
            || properties.limits.max_compute_work_group_invocations < 256
        {
            candidate.problem = Some("its limits for compute work are too low".into());
        }
        candidate.has_matrix = matrix_extension
            && properties.limits.max_compute_shared_memory_size >= MATRIX_SHARED
            && matrix.cooperative_matrix == vk::TRUE
            && v12.vulkan_memory_model == vk::TRUE;
        Ok(candidate)
    }
}

impl Gpu {
    /// Opens the device at `index` in the driver's list, or the first suitable
    /// one, preferring discrete GPUs.
    pub fn open(index: Option<usize>) -> Result<Self> {
        let missing = |e: &dyn std::fmt::Display| {
            Error::Unsupported(format!("this system has no working Vulkan: {e}"))
        };
        // SAFETY: loading the system's Vulkan library runs its start-up code,
        // which we have to trust like any driver.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| missing(&e))?;
        let application = vk::ApplicationInfo::default()
            .engine_name(c"varangian")
            .api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&application);
        // SAFETY: `info` is complete and lives until the call returns.
        let instance = unsafe { entry.create_instance(&info, None) }.map_err(|e| missing(&e))?;
        // SAFETY: the instance is valid. If opening fails, nothing made from it
        // is left, so it can be destroyed.
        unsafe {
            match Self::choose(&instance, index) {
                Ok(candidate) => Self::create(entry, instance, candidate),
                Err(e) => {
                    instance.destroy_instance(None);
                    Err(e)
                }
            }
        }
    }

    /// # Safety
    /// `instance` must be valid.
    unsafe fn choose(instance: &ash::Instance, index: Option<usize>) -> Result<Candidate> {
        // SAFETY: the caller passes a valid instance, and devices come from it.
        let mut all = unsafe {
            instance
                .enumerate_physical_devices()
                .map_err(failed("listing GPUs"))?
                .into_iter()
                .map(|p| examine(instance, p))
                .collect::<Result<Vec<_>>>()?
        };
        let listed: Vec<String> = all
            .iter()
            .enumerate()
            .map(|(i, c)| match &c.problem {
                Some(p) => format!("{i}: {} cannot be used, because {p}", c.name),
                None => format!("{i}: {}", c.name),
            })
            .collect();
        let listed = if listed.is_empty() { "no GPU was found".into() } else { listed.join("; ") };
        let usable = |c: &Candidate| c.problem.is_none();
        let found = match index {
            Some(i) => Some(i).filter(|&i| all.get(i).is_some_and(usable)),
            None => all
                .iter()
                .position(|c| usable(c) && c.discrete)
                .or_else(|| all.iter().position(usable)),
        };
        match found {
            Some(i) => Ok(all.swap_remove(i)),
            None => Err(Error::Unsupported(format!("there is no such GPU to use ({listed})"))),
        }
    }

    /// Opens a device that was found to be suitable.
    ///
    /// # Safety
    /// `candidate` must come from `instance`.
    unsafe fn create(
        entry: ash::Entry,
        instance: ash::Instance,
        candidate: Candidate,
    ) -> Result<Self> {
        let Candidate { physical, name, has_matrix, .. } = candidate;
        // SAFETY: the device comes from the instance, every feature that is
        // turned on was checked, and all structures live until the calls return.
        unsafe {
            let families = instance.get_physical_device_queue_family_properties(physical);
            let can = |f: &vk::QueueFamilyProperties, flags| f.queue_flags.contains(flags);
            // A queue without graphics does not compete with the screen.
            let family = families
                .iter()
                .position(|f| can(f, vk::QueueFlags::COMPUTE) && !can(f, vk::QueueFlags::GRAPHICS))
                .or_else(|| families.iter().position(|f| can(f, vk::QueueFlags::COMPUTE)));
            let Some(family) = family else {
                instance.destroy_instance(None);
                return Err(Error::Unsupported(format!("{name} has no queue for compute work")));
            };
            let matrix = if has_matrix { matrix_size(&entry, &instance, physical) } else { None };

            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family as u32)
                .queue_priorities(&priorities)];
            let mut extensions = vec![EXTENSION_BUDGET.as_ptr()];
            let mut v11 =
                vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_float16(true)
                .buffer_device_address(true)
                .vulkan_memory_model(matrix.is_some());
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
                .synchronization2(true)
                .subgroup_size_control(true)
                .compute_full_subgroups(true);
            let mut matrix_features =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut info = vk::DeviceCreateInfo::default();
            if matrix.is_some() {
                extensions.push(EXTENSION_MATRIX.as_ptr());
                info = info.push_next(&mut matrix_features);
            }
            let features =
                vk::PhysicalDeviceFeatures::default().shader_int16(true).shader_int64(true);
            let info = info
                .queue_create_infos(&queues)
                .enabled_extension_names(&extensions)
                .enabled_features(&features)
                .push_next(&mut v11)
                .push_next(&mut v12)
                .push_next(&mut v13);
            let device = match instance.create_device(physical, &info, None) {
                Ok(device) => device,
                Err(e) => {
                    instance.destroy_instance(None);
                    return Err(failed("opening the GPU")(e));
                }
            };
            let queue = device.get_device_queue(family as u32, 0);

            let mut v11 = vk::PhysicalDeviceVulkan11Properties::default();
            let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
            let mut properties = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut v11)
                .push_next(&mut v12)
                .push_next(&mut v13);
            instance.get_physical_device_properties2(physical, &mut properties);
            let clock_step = properties.properties.limits.timestamp_period;
            let sets_subgroup_size =
                v13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
            let subgroup_size = v11.subgroup_size;
            let max_allocation = v11.max_memory_allocation_size.min(v13.max_buffer_size);
            let memory = instance.get_physical_device_memory_properties(physical);
            let text = |t: Option<&CStr>| t.unwrap_or_default().to_string_lossy().into_owned();
            let driver = format!(
                "{} {}",
                text(v12.driver_name_as_c_str().ok()),
                text(v12.driver_info_as_c_str().ok())
            );
            tracing::debug!(name, ?matrix, subgroup_size, "opened a GPU");
            Ok(Self {
                device,
                instance,
                _entry: entry,
                physical,
                name,
                driver,
                family: family as u32,
                queue: Mutex::new(queue),
                subgroup_size,
                sets_subgroup_size,
                matrix,
                memory,
                max_allocation,
                clock_step,
                pipelines: Mutex::default(),
            })
        }
    }

    /// GPU memory: all of it, what this process may still take, and what it
    /// uses.
    pub fn memory_state(&self) -> MemoryState {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: the device is open and supports the budget extension.
        unsafe {
            self.instance.get_physical_device_memory_properties2(self.physical, &mut properties);
        }
        let heap = self.local_heap();
        let (free, used) = (budget.heap_budget[heap], budget.heap_usage[heap]);
        MemoryState {
            total: self.memory.memory_heaps[heap].size,
            free: free.saturating_sub(used),
            used,
        }
    }

    /// The largest heap of the GPU's own memory.
    fn local_heap(&self) -> usize {
        let heaps = self.memory.memory_heaps_as_slice().iter().enumerate();
        heaps
            .filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|(_, h)| h.size)
            .map_or(0, |(i, _)| i)
    }

    /// Hands commands to the GPU.
    ///
    /// # Safety
    /// `commands` must be recorded and not in use, and `fence` must be unused.
    pub unsafe fn submit(&self, commands: vk::CommandBuffer, fence: vk::Fence) -> Result<()> {
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(commands)];
        let info = [vk::SubmitInfo2::default().command_buffer_infos(&commands)];
        let queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: the caller's conditions, and the lock keeps the queue to one
        // thread at a time.
        unsafe { self.device.queue_submit2(*queue, &info, fence) }
            .map_err(failed("starting work on the GPU"))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryState {
    pub total: u64,
    pub free: u64,
    pub used: u64,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let pipelines = self.pipelines.get_mut().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: everything that uses the GPU holds an `Arc` to it, and each
        // waits for its own work before it goes. So nothing is running, and
        // only the pipelines are left.
        unsafe {
            for pipeline in pipelines.values() {
                self.device.destroy_pipeline(pipeline.pipeline, None);
                self.device.destroy_pipeline_layout(pipeline.layout, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Picks a multiplication of 16-bit floats that divides our tiles of 64.
///
/// # Safety
/// `physical` must come from `instance` and support the extension.
unsafe fn matrix_size(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> Option<MatrixSize> {
    let functions = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    // SAFETY: the caller's conditions.
    let all =
        unsafe { functions.get_physical_device_cooperative_matrix_properties(physical) }.ok()?;
    let half = vk::ComponentTypeKHR::FLOAT16;
    // Added up in 32 bits, because sums of thousands of products would lose
    // too much in 16.
    let full = vk::ComponentTypeKHR::FLOAT32;
    all.iter()
        .filter(|p| {
            [p.a_type, p.b_type, p.c_type, p.result_type] == [half, half, full, full]
                && p.scope == vk::ScopeKHR::SUBGROUP
                && [p.m_size, p.n_size, p.k_size].iter().all(|&s| s >= 4 && 64 % s == 0)
        })
        .max_by_key(|p| p.m_size * p.n_size * p.k_size)
        .map(|p| MatrixSize { m: p.m_size, n: p.n_size, k: p.k_size })
}
