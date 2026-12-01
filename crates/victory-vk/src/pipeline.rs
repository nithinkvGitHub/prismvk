//! SPIR-V 1.6 Compute Pipeline using Push-Constant 64-bit `VkDeviceAddress` pointers.
//!
//! Zero descriptor sets needed for buffer bindings: shaders receive 64-bit ReBAR GPU
//! pointers directly via Push Constants (`maxPushConstantsSize = 256` bytes on RTX 5070).

use std::ffi::CString;

use ash::vk;

use crate::device::{VkContext, VkError};

/// Push-constant root arguments passed to translated RDNA2 compute shaders:
/// direct 64-bit `VkDeviceAddress` pointers into ReBAR VRAM + element count.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ComputePushArgs {
    pub src_va: u64,
    pub dst_va: u64,
    pub count: u32,
    pub flags: u32,
}

/// Compiled Vulkan compute pipeline with push-constant `VkDeviceAddress` root layout.
pub struct ComputePipeline {
    device: ash::Device,
    pub set_layout: Option<vk::DescriptorSetLayout>,
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
}

impl ComputePipeline {
    /// Compiles a SPIR-V word stream (`Vec<u32>` from `victory-spirv`) into a native
    /// NVIDIA Warp32 Vulkan compute pipeline.
    pub fn from_spirv(
        ctx: &VkContext,
        spirv_words: &[u32],
        entry_point: &str,
        push_constant_bytes: u32,
    ) -> Result<Self, VkError> {
        Self::from_spirv_internal(
            ctx,
            spirv_words,
            entry_point,
            push_constant_bytes,
            false,
            vk::PipelineCache::null(),
        )
    }

    /// Compiles a SPIR-V compute pipeline using a shared persistent `VkPipelineCache`.
    pub fn from_spirv_cached(
        ctx: &VkContext,
        spirv_words: &[u32],
        entry_point: &str,
        push_constant_bytes: u32,
        cache: vk::PipelineCache,
    ) -> Result<Self, VkError> {
        Self::from_spirv_internal(ctx, spirv_words, entry_point, push_constant_bytes, false, cache)
    }

    /// Compiles a `SPV_KHR_ray_query` SPIR-V compute pipeline with a `VK_EXT_descriptor_buffer`
    /// `ACCELERATION_STRUCTURE_KHR` binding at `set = 0, binding = 0`.
    pub fn from_spirv_with_tlas_desc_buf(
        ctx: &VkContext,
        spirv_words: &[u32],
        entry_point: &str,
        push_constant_bytes: u32,
    ) -> Result<Self, VkError> {
        Self::from_spirv_internal(
            ctx,
            spirv_words,
            entry_point,
            push_constant_bytes,
            true,
            vk::PipelineCache::null(),
        )
    }

    fn from_spirv_internal(
        ctx: &VkContext,
        spirv_words: &[u32],
        entry_point: &str,
        push_constant_bytes: u32,
        with_tlas_desc_buf: bool,
        cache: vk::PipelineCache,
    ) -> Result<Self, VkError> {
        let module_info = vk::ShaderModuleCreateInfo::default().code(spirv_words);
        let module = unsafe { ctx.device.create_shader_module(&module_info, None)? };

        let set_layout = if with_tlas_desc_buf {
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let dsl_info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                .bindings(&bindings);
            Some(unsafe { ctx.device.create_descriptor_set_layout(&dsl_info, None)? })
        } else {
            None
        };

        let push_ranges = if push_constant_bytes > 0 {
            vec![vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(push_constant_bytes)]
        } else {
            Vec::new()
        };

        let set_layouts: Vec<vk::DescriptorSetLayout> = set_layout.into_iter().collect();
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        let layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None)? };

        let entry_c = CString::new(entry_point).map_err(|e| VkError::Shader(e.to_string()))?;

        // Request native Warp32 (32-lane subgroup) on NVIDIA hardware!
        let mut subgroup_size_info =
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(ctx.caps.subgroup_size.min(32));

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry_c)
            .push_next(&mut subgroup_size_info);

        let create_info = [vk::ComputePipelineCreateInfo::default()
            .flags(if with_tlas_desc_buf {
                vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
            } else {
                vk::PipelineCreateFlags::empty()
            })
            .stage(stage)
            .layout(layout)];

        let result = unsafe {
            ctx.device
                .create_compute_pipelines(cache, &create_info, None)
        };
        unsafe { ctx.device.destroy_shader_module(module, None) };

        let pipeline = match result {
            Ok(mut pipes) => pipes.remove(0),
            Err((_, err)) => {
                unsafe {
                    ctx.device.destroy_pipeline_layout(layout, None);
                    if let Some(sl) = set_layout {
                        ctx.device.destroy_descriptor_set_layout(sl, None);
                    }
                }
                return Err(VkError::Vk(err));
            }
        };

        Ok(Self {
            device: ctx.device.clone(),
            set_layout,
            layout,
            pipeline,
        })
    }

    /// Binds this pipeline, uploads push constants, and records a compute dispatch.
    pub fn record_dispatch<T: Copy>(
        &self,
        cmd: vk::CommandBuffer,
        push_args: &T,
        group_x: u32,
        group_y: u32,
        group_z: u32,
    ) {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (push_args as *const T).cast::<u8>(),
                std::mem::size_of::<T>(),
            )
        };
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.device.cmd_push_constants(
                cmd,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes,
            );
            self.device.cmd_dispatch(cmd, group_x, group_y, group_z);
        }
    }
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            if let Some(sl) = self.set_layout {
                self.device.destroy_descriptor_set_layout(sl, None);
            }
        }
    }
}
