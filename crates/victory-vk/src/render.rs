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
