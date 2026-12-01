//! `VK_EXT_descriptor_buffer` ReBAR Descriptor Heap (`victory-vk::desc`).
//!
//! Replaces D3D12's `3–15 ms/frame` descriptor heap scanning & CPU copying with a
//! single persistently mapped ReBAR VRAM buffer (`sampledImageDescriptorSize = 4 bytes`
//! on RTX 5070!).

use std::ptr::NonNull;

use ash::vk;

use crate::device::{VkContext, VkError};

/// Queried `VK_EXT_descriptor_buffer` hardware descriptor byte sizes.
#[derive(Debug, Clone, Copy)]
pub struct DescriptorSizes {
    pub sampled_image: usize,
    pub storage_image: usize,
    pub uniform_buffer: usize,
    pub storage_buffer: usize,
    pub sampler: usize,
    pub acceleration_structure: usize,
    pub alignment: u64,
}

/// Persistently mapped ReBAR VRAM descriptor buffer (`VK_EXT_descriptor_buffer`).
pub struct DescriptorBufferHeap {
    device: ash::Device,
    ext: ash::ext::descriptor_buffer::Device,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub gpu_va: u64,
    pub capacity: u64,
    base_cpu: NonNull<u8>,
    pub sizes: DescriptorSizes,
}

// SAFETY: `DescriptorBufferHeap` holds a persistently mapped coherent ReBAR pointer;
// callers synchronize concurrent writes via external locking (`Mutex<VkHost>`).
unsafe impl Send for DescriptorBufferHeap {}

impl DescriptorBufferHeap {
    /// Allocates a `capacity_bytes` persistently mapped ReBAR descriptor buffer in VRAM.
    pub fn new(ctx: &VkContext, capacity_bytes: u64) -> Result<Self, VkError> {
        let mut db_props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut db_props);
        unsafe {
            ctx.instance
                .get_physical_device_properties2(ctx.physical_device, &mut props2);
        }

        let sizes = DescriptorSizes {
            sampled_image: db_props.sampled_image_descriptor_size,
            storage_image: db_props.storage_image_descriptor_size,
            uniform_buffer: db_props.uniform_buffer_descriptor_size,
            storage_buffer: db_props.storage_buffer_descriptor_size,
            sampler: db_props.sampler_descriptor_size,
            acceleration_structure: db_props.acceleration_structure_descriptor_size,
            alignment: db_props.descriptor_buffer_offset_alignment.max(16),
        };

        let buf_info = vk::BufferCreateInfo::default()
            .size(capacity_bytes)
            .usage(
                vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                    | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { ctx.device.create_buffer(&buf_info, None)? };
        let reqs = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };

        let mut flags_info = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(ctx.memory.rebar_type_index)
            .push_next(&mut flags_info);
        let memory = unsafe { ctx.device.allocate_memory(&alloc_info, None)? };
        unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0)? };

        let mapped = unsafe {
            ctx.device
                .map_memory(memory, 0, capacity_bytes, vk::MemoryMapFlags::empty())?
        };
        let base_cpu = NonNull::new(mapped.cast::<u8>()).ok_or(VkError::NoRebarMemory)?;

        let va_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let gpu_va = unsafe { ctx.device.get_buffer_device_address(&va_info) };

        let ext = ash::ext::descriptor_buffer::Device::new(&ctx.instance, &ctx.device);

        Ok(Self {
            device: ctx.device.clone(),
            ext,
            buffer,
            memory,
            gpu_va,
            capacity: capacity_bytes,
            base_cpu,
            sizes,
        })
    }

    /// Writes a raw storage buffer descriptor directly into ReBAR VRAM at `byte_offset`.
    pub fn write_storage_buffer_descriptor(
        &self,
        byte_offset: usize,
        buffer_gpu_va: u64,
        range_bytes: u64,
    ) {
        let len = self.sizes.storage_buffer;
        assert!(byte_offset + len <= self.capacity as usize);
        let addr_info = vk::DescriptorAddressInfoEXT::default()
            .address(buffer_gpu_va)
            .range(range_bytes);
        let get_info = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .data(vk::DescriptorDataEXT {
                p_storage_buffer: &addr_info,
            });
        let dst = unsafe {
            std::slice::from_raw_parts_mut(self.base_cpu.as_ptr().add(byte_offset), len)
        };
        unsafe { self.ext.get_descriptor(&get_info, dst) };
    }

    /// Writes a `SAMPLED_IMAGE` descriptor (`4` bytes on RTX 5070) directly into ReBAR VRAM.
    pub fn write_sampled_image_descriptor(
        &self,
        byte_offset: usize,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    ) {
        let len = self.sizes.sampled_image;
        assert!(byte_offset + len <= self.capacity as usize);
        let img_info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(layout);
        let get_info = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .data(vk::DescriptorDataEXT {
                p_sampled_image: &img_info,
            });
        let dst = unsafe {
            std::slice::from_raw_parts_mut(self.base_cpu.as_ptr().add(byte_offset), len)
        };
        unsafe { self.ext.get_descriptor(&get_info, dst) };
    }

    /// Writes a `SAMPLER` descriptor (`4` bytes on RTX 5070) directly into ReBAR VRAM.
    pub fn write_sampler_descriptor(&self, byte_offset: usize, sampler: vk::Sampler) {
        let len = self.sizes.sampler;
        assert!(byte_offset + len <= self.capacity as usize);
        let get_info = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::SAMPLER)
            .data(vk::DescriptorDataEXT {
                p_sampler: &sampler,
            });
        let dst = unsafe {
            std::slice::from_raw_parts_mut(self.base_cpu.as_ptr().add(byte_offset), len)
        };
        unsafe { self.ext.get_descriptor(&get_info, dst) };
    }

    /// Writes an `ACCELERATION_STRUCTURE_KHR` descriptor (`8` bytes on RTX 5070) directly into ReBAR VRAM.
    pub fn write_acceleration_structure_descriptor(&self, byte_offset: usize, tlas_gpu_va: u64) {
        let len = self.sizes.acceleration_structure;
        assert!(byte_offset + len <= self.capacity as usize);
        let get_info = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .data(vk::DescriptorDataEXT {
                acceleration_structure: tlas_gpu_va,
            });
        let dst = unsafe {
            std::slice::from_raw_parts_mut(self.base_cpu.as_ptr().add(byte_offset), len)
        };
        unsafe { self.ext.get_descriptor(&get_info, dst) };
    }

    /// Creates a bindless `VK_EXT_descriptor_buffer` layout holding `texture_count`
    /// (e.g. `65,536`) sampled images in a single ReBAR array (`256 KB` on RTX 5070!).
    pub fn create_bindless_image_layout(
        &self,
        texture_count: u32,
    ) -> Result<(vk::DescriptorSetLayout, u64), VkError> {
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(texture_count)
            .stage_flags(vk::ShaderStageFlags::ALL)];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .bindings(&bindings);
        let layout = unsafe { self.device.create_descriptor_set_layout(&dsl_info, None)? };
        let size = unsafe { self.ext.get_descriptor_set_layout_size(layout) };
        Ok((layout, size))
    }

    /// Queries the driver's exact byte offset for `binding` within a descriptor-buffer set layout.
    pub fn binding_offset(&self, set_layout: vk::DescriptorSetLayout, binding: u32) -> u64 {
        unsafe { self.ext.get_descriptor_set_layout_binding_offset(set_layout, binding) }
    }

    /// Binds this ReBAR descriptor buffer on `cmd` via `vkCmdBindDescriptorBuffersEXT`.
    pub fn cmd_bind(&self, cmd: vk::CommandBuffer) {
        let binding = [vk::DescriptorBufferBindingInfoEXT::default()
            .address(self.gpu_va)
            .usage(
                vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                    | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
            )];
        unsafe { self.ext.cmd_bind_descriptor_buffers(cmd, &binding) };
    }

    /// Points descriptor set `first_set` at `byte_offset` inside this ReBAR descriptor buffer.
    pub fn cmd_set_offset(
        &self,
        cmd: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        pipeline_layout: vk::PipelineLayout,
        first_set: u32,
        byte_offset: u64,
    ) {
        let buf_indices = [0u32];
        let offsets = [byte_offset];
        unsafe {
            self.ext.cmd_set_descriptor_buffer_offsets(
                cmd,
                bind_point,
                pipeline_layout,
                first_set,
                &buf_indices,
                &offsets,
            );
        }
    }
}

impl Drop for DescriptorBufferHeap {
    fn drop(&mut self) {
        unsafe {
            self.device.unmap_memory(self.memory);
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}
