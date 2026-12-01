//! `VK_KHR_dynamic_rendering` Color Render Target + `Synchronization2` Transitions.
//!
//! Zero `VkRenderPass` and zero `VkFramebuffer` object churn — renders directly into
//! `DEVICE_LOCAL` color/depth attachments using Vulkan 1.3/1.4 `vkCmdBeginRendering`.

use ash::vk;

use crate::device::{VkContext, VkError};

/// A `DEVICE_LOCAL` 2D color render target compatible with `VK_KHR_dynamic_rendering`.
pub struct DynamicRenderTarget {
    device: ash::Device,
    pub image: vk::Image,
    pub view: vk::ImageView,
    memory: vk::DeviceMemory,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
}

impl DynamicRenderTarget {
    pub fn new(
        ctx: &VkContext,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<Self, VkError> {
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::SAMPLED,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = unsafe { ctx.device.create_image(&img_info, None)? };
        let reqs = unsafe { ctx.device.get_image_memory_requirements(image) };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(ctx.memory.device_local_type_index);
        let memory = unsafe { ctx.device.allocate_memory(&alloc_info, None)? };
        unsafe { ctx.device.bind_image_memory(image, memory, 0)? };

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { ctx.device.create_image_view(&view_info, None)? };

        Ok(Self {
            device: ctx.device.clone(),
            image,
            view,
            memory,
            width,
            height,
            format,
        })
    }

    /// Transitions the render target layout using `Synchronization2` (`vkCmdPipelineBarrier2`).
    pub fn cmd_transition(
        &self,
        cmd: vk::CommandBuffer,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let barrier = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .image(self.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&barrier);
        unsafe { self.device.cmd_pipeline_barrier2(cmd, &dep) };
    }

    /// Begins a `VK_KHR_dynamic_rendering` pass clearing this target to `clear_rgba`.
    pub fn cmd_begin_clear_rendering(&self, cmd: vk::CommandBuffer, clear_rgba: [f32; 4]) {
        let color_att = [vk::RenderingAttachmentInfo::default()
            .image_view(self.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: clear_rgba,
                },
            })];
        let render_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: self.width,
                    height: self.height,
                },
            })
            .layer_count(1)
            .color_attachments(&color_att);
        unsafe { self.device.cmd_begin_rendering(cmd, &render_info) };
    }

    pub fn cmd_end_rendering(&self, cmd: vk::CommandBuffer) {
        unsafe { self.device.cmd_end_rendering(cmd) };
    }

    /// Copies the rendered image directly into a ReBAR VRAM buffer for zero-staging readback.
    pub fn cmd_copy_to_buffer(&self, cmd: vk::CommandBuffer, dst_buffer: vk::Buffer, dst_offset: u64) {
        let region = [vk::BufferImageCopy::default()
            .buffer_offset(dst_offset)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: self.width,
                height: self.height,
                depth: 1,
            })];
        unsafe {
            self.device.cmd_copy_image_to_buffer(
                cmd,
                self.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst_buffer,
                &region,
            );
        }
    }
}

impl Drop for DynamicRenderTarget {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_image_view(self.view, None);
            self.device.destroy_image(self.image, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// `VK_KHR_dynamic_rendering` Graphics or `VK_EXT_mesh_shader` Pipeline (zero `VkRenderPass`).
pub struct GraphicsPipeline {
    device: ash::Device,
    mesh_ext: Option<ash::ext::mesh_shader::Device>,
    pub set_layout: Option<vk::DescriptorSetLayout>,
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
}

impl GraphicsPipeline {
    /// Creates a traditional Vertex + Fragment pipeline targeting `color_format`.
    pub fn from_vert_frag(
        ctx: &VkContext,
        vert_spv: &[u32],
        frag_spv: &[u32],
        color_format: vk::Format,
    ) -> Result<Self, VkError> {
        Self::create_internal(
            ctx,
            vert_spv,
            vk::ShaderStageFlags::VERTEX,
            frag_spv,
            color_format,
            false,
            false,
        )
    }

    /// Creates a `VK_EXT_descriptor_buffer` textured Vertex + Fragment pipeline
    /// (`set = 0, binding = 0`: `SAMPLED_IMAGE`, `set = 0, binding = 1`: `SAMPLER`).
    pub fn from_vert_frag_textured_desc_buf(
        ctx: &VkContext,
        vert_spv: &[u32],
        frag_spv: &[u32],
        color_format: vk::Format,
    ) -> Result<Self, VkError> {
        Self::create_internal(
            ctx,
            vert_spv,
            vk::ShaderStageFlags::VERTEX,
            frag_spv,
            color_format,
            false,
            true,
        )
    }

    /// Creates a native `VK_EXT_mesh_shader` Mesh + Fragment pipeline targeting `color_format`.
    pub fn from_mesh_frag(
        ctx: &VkContext,
        mesh_spv: &[u32],
        frag_spv: &[u32],
        color_format: vk::Format,
    ) -> Result<Self, VkError> {
        Self::create_internal(
            ctx,
            mesh_spv,
            vk::ShaderStageFlags::MESH_EXT,
            frag_spv,
            color_format,
            true,
            false,
        )
    }

    fn create_internal(
        ctx: &VkContext,
        geo_spv: &[u32],
        geo_stage: vk::ShaderStageFlags,
        frag_spv: &[u32],
        color_format: vk::Format,
        is_mesh: bool,
        use_desc_buf: bool,
    ) -> Result<Self, VkError> {
        let geo_mod = unsafe {
            ctx.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(geo_spv), None)?
        };
        let frag_mod = unsafe {
            ctx.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(frag_spv), None)?
        };

        let set_layout = if use_desc_buf {
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            let dsl_info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                .bindings(&bindings);
            Some(unsafe { ctx.device.create_descriptor_set_layout(&dsl_info, None)? })
        } else {
            None
        };

        let set_layouts: Vec<vk::DescriptorSetLayout> = set_layout.into_iter().collect();
        let layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                None,
            )?
        };

        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(geo_stage)
                .module(geo_mod)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_mod)
                .name(entry),
        ];

        let vert_in = vk::PipelineVertexInputStateCreateInfo::default();
        let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let msaa = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let formats = [color_format];
        let mut rendering_info =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);

        let mut gp_info = vk::GraphicsPipelineCreateInfo::default()
            .flags(if use_desc_buf {
                vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
            } else {
                vk::PipelineCreateFlags::empty()
            })
            .stages(&stages)
            .viewport_state(&viewport_state)
            .rasterization_state(&raster)
            .multisample_state(&msaa)
            .color_blend_state(&blend)
            .dynamic_state(&dyn_state)
            .layout(layout)
            .push_next(&mut rendering_info);
        if !is_mesh {
            gp_info = gp_info
                .vertex_input_state(&vert_in)
                .input_assembly_state(&input_asm);
        }

        let res = unsafe {
            ctx.device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
        };
        unsafe {
            ctx.device.destroy_shader_module(geo_mod, None);
            ctx.device.destroy_shader_module(frag_mod, None);
        }

        let pipeline = match res {
            Ok(mut p) => p.remove(0),
            Err((_, e)) => {
                unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
                return Err(VkError::Vk(e));
            }
        };

        let mesh_ext = if is_mesh {
            Some(ash::ext::mesh_shader::Device::new(&ctx.instance, &ctx.device))
        } else {
            None
        };

        Ok(Self {
            device: ctx.device.clone(),
            mesh_ext,
            set_layout,
            layout,
            pipeline,
        })
    }

    pub fn cmd_bind_and_set_viewport(&self, cmd: vk::CommandBuffer, width: u32, height: u32) {
        let vp = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let sc = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        }];
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            self.device.cmd_set_viewport(cmd, 0, &vp);
            self.device.cmd_set_scissor(cmd, 0, &sc);
        }
    }

    pub fn cmd_draw(&self, cmd: vk::CommandBuffer, vertex_count: u32) {
        unsafe { self.device.cmd_draw(cmd, vertex_count, 1, 0, 0) };
    }

    pub fn cmd_draw_mesh_tasks(&self, cmd: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        if let Some(ext) = &self.mesh_ext {
            unsafe { ext.cmd_draw_mesh_tasks(cmd, x, y, z) };
        }
    }
}

impl Drop for GraphicsPipeline {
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
