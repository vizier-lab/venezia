//! Compiled shaders and their settings.

use std::collections::hash_map::Entry;
use std::sync::PoisonError;

use ash::vk;
use venezia_core::{DType, Error, Result};

use crate::device::{Gpu, failed};

/// The least that every device allows.
const PUSH_BYTES: u32 = 128;

macro_rules! shaders {
    ($($name:literal),* $(,)?) => {
        /// The compiled code of a shader. See `cargo xtask shaders`.
        fn code(name: &str) -> Option<&'static [u8]> {
            match name {
                $($name => Some(include_bytes!(concat!("../shaders/compiled/", $name, ".spv"))),)*
                _ => None,
            }
        }

        #[cfg(test)]
        const ALL: &[&str] = &[$($name),*];
    };
}

shaders!(
    "mul_vec_f32",
    "mul_vec_q4k",
    "mul_vec_q5k",
    "mul_vec_q6k",
    "mul_vec_q8_0",
    "mul_mat_shared_q4k",
    "mul_mat_shared_q5k",
    "mul_mat_shared_q6k",
    "mul_mat_shared_q8_0",
    "mul_mat_coop_q4k",
    "mul_mat_coop_q5k",
    "mul_mat_coop_q6k",
    "mul_mat_coop_q8_0",
    "mul_mat_half_q4k",
    "mul_mat_half_q5k",
    "mul_mat_half_q6k",
    "mul_mat_half_q8_0",
    "embed_f32",
    "embed_q4k",
    "embed_q5k",
    "embed_q6k",
    "embed_q8_0",
    "basic_norm",
    "basic_each",
    "basic_slice",
    "attention_rope",
    "attention_store",
    "attention_split",
    "attention_coop",
    "attention_each",
    "attention_merge",
    "linear_attention_conv",
    "linear_attention_delta",
);

/// The ending of a shader's name for one type of weights.
pub fn suffix(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::Q4K => "q4k",
        DType::Q5K => "q5k",
        DType::Q6K => "q6k",
        DType::Q8_0 => "q8_0",
    }
}

/// A shader and the values of its constants, in the order of their ids.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub shader: String,
    pub constants: Vec<u32>,
}

#[derive(Clone, Copy)]
pub struct Pipeline {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
}

impl Gpu {
    /// Builds a pipeline, or returns the one built before.
    pub fn pipeline(&self, key: &Key) -> Result<Pipeline> {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(PoisonError::into_inner);
        match pipelines.entry(key.clone()) {
            Entry::Occupied(e) => Ok(*e.get()),
            Entry::Vacant(e) => Ok(*e.insert(self.build(key)?)),
        }
    }

    fn build(&self, key: &Key) -> Result<Pipeline> {
        let code = code(&key.shader)
            .ok_or_else(|| Error::Backend(format!("there is no shader {}", key.shader)))?;
        let code: Vec<u32> =
            code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        let entries: Vec<_> = (0..key.constants.len() as u32)
            .map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(4 * i).size(4))
            .collect();
        let constants = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(bytemuck::cast_slice(&key.constants));
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(PUSH_BYTES)];
        let layout = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push);
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(self.subgroup_size);
        let device = &self.device;
        // SAFETY: the code was compiled for Vulkan 1.3 from our sources, uses
        // only features that were checked, and reads only these constants. The
        // layout covers its push constants. Failures destroy what was made.
        unsafe {
            let layout =
                device.create_pipeline_layout(&layout, None).map_err(failed("a pipeline"))?;
            let info = vk::ShaderModuleCreateInfo::default().code(&code);
            let module = match device.create_shader_module(&info, None) {
                Ok(module) => module,
                Err(e) => {
                    device.destroy_pipeline_layout(layout, None);
                    return Err(failed(&key.shader)(e));
                }
            };
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .module(module)
                .name(c"main")
                .specialization_info(&constants);
            if self.sets_subgroup_size {
                stage = stage.push_next(&mut size);
            }
            let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            let made = device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            device.destroy_shader_module(module, None);
            match made {
                Ok(made) => Ok(Pipeline { pipeline: made[0], layout }),
                Err((_, e)) => {
                    device.destroy_pipeline_layout(layout, None);
                    Err(failed(&key.shader)(e))
                }
            }
        }
    }
}

/// Push constants: addresses first, then numbers.
#[derive(Clone, Default)]
pub struct Push(Vec<u8>);

impl Push {
    pub fn new(addresses: &[u64], numbers: &[u32]) -> Self {
        let mut bytes = Vec::with_capacity(PUSH_BYTES as usize);
        bytes.extend(addresses.iter().flat_map(|a| a.to_le_bytes()));
        bytes.extend(numbers.iter().flat_map(|n| n.to_le_bytes()));
        debug_assert!(bytes.len() <= PUSH_BYTES as usize);
        Self(bytes)
    }

    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_listed_shader_is_there() {
        let list = include_str!("../shaders/variants.toml");
        for name in ALL {
            let code = code(name).unwrap();
            assert_eq!(code[..4], 0x0723_0203u32.to_le_bytes(), "{name}");
            let source = name.trim_end_matches(|c: char| c.is_ascii_digit() || c == 'k');
            let source = source.trim_end_matches(['_', 'q', 'f']).trim_end_matches("_q8");
            assert!(list.contains(source), "{name}");
        }
        for dtype in DType::ALL {
            assert!(code(&format!("mul_vec_{}", suffix(dtype))).is_some());
        }
    }
}
