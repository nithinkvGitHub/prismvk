//! Phase 23: Zero-Copy D3D12 ↔ Vulkan 1.4 Interop (`VK_KHR_external_memory_win32`
//! & `VK_KHR_external_semaphore_win32`).
//!
//! Imports D3D12 shared NT resource handles (`D3D12_HEAP_FLAG_SHARED`) directly
//! into Vulkan `VkBuffer`s with 64-bit `VkDeviceAddress`, and imports D3D12 shared
//! `ID3D12Fence` handles directly into Vulkan Timeline `VkSemaphore`s.
//!
//! Zero PCIe copies, zero host shadow buffers: D3D12 graphics and PrismVK native
//! Warp32 async compute operate on the exact same physical VRAM pages with
//! hardware GPU-to-GPU timeline synchronization.

#[cfg(windows)]
use std::ffi::c_void;

use ash::vk;

use crate::device::{VkContext, VkError};

/// A Vulkan `VkBuffer` backed by a zero-copy imported Win32 NT handle
/// (e.g. a D3D12 `CreateSharedHandle` resource or exported Vulkan buffer).
pub struct SharedWin32Buffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub device_address: u64,
    pub size: u64,
}

impl SharedWin32Buffer {
    /// Imports a D3D12 shared resource NT `HANDLE` (`D3D12_HEAP_FLAG_SHARED`)
    /// as a zero-copy Vulkan storage buffer with 64-bit `VkDeviceAddress`.
    ///
    /// `handle_type` is typically `vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE`
    /// (for committed D3D12 resources) or `OPAQUE_WIN32` (for Vulkan-exported buffers).
    ///
    /// # Safety
    /// `nt_handle` must be a valid Win32 NT handle matching `handle_type` and at
    /// least `size` bytes large. Vulkan duplicates/retains its reference as needed;
    /// the caller retains ownership of closing `nt_handle` when done.
    #[cfg(windows)]
    pub unsafe fn import_win32_handle(
        ctx: &VkContext,
        nt_handle: *mut c_void,
        size: u64,
        handle_type: vk::ExternalMemoryHandleTypeFlags,
        dedicated: bool,
    ) -> Result<Self, VkError> {
        if !ctx.caps.has_external_memory_win32 {
            return Err(VkError::Vk(vk::Result::ERROR_EXTENSION_NOT_PRESENT));
        }

        let ext_mem = ash::khr::external_memory_win32::Device::new(&ctx.instance, &ctx.device);

        // 1. Create the external VkBuffer with BDA + Storage + Transfer usage.
        let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(handle_type);
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buf_info);

        let buffer = unsafe { ctx.device.create_buffer(&buf_info, None)? };

        let reqs = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };

        // 2. Query compatible memory types for this Win32 NT handle.
        let mut handle_props = vk::MemoryWin32HandlePropertiesKHR::default();
        if let Err(e) = unsafe {
            ext_mem.get_memory_win32_handle_properties(handle_type, nt_handle as vk::HANDLE, &mut handle_props)
        } {
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            return Err(VkError::Vk(e));
        }

        let valid_bits = reqs.memory_type_bits & handle_props.memory_type_bits;
        let mem_props = unsafe { ctx.instance.get_physical_device_memory_properties(ctx.physical_device) };
        let memory_type_index = (0..mem_props.memory_type_count)
            .find(|&i| {
                (valid_bits & (1u32 << i)) != 0
                    && mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .or_else(|| (0..mem_props.memory_type_count).find(|&i| (valid_bits & (1u32 << i)) != 0))
            .ok_or_else(|| {
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                VkError::Vk(vk::Result::ERROR_FEATURE_NOT_PRESENT)
            })?;

        // 3. Import memory with DEVICE_ADDRESS (+ dedicated allocation for D3D12_RESOURCE).
        let mut import_info = vk::ImportMemoryWin32HandleInfoKHR::default()
            .handle_type(handle_type)
            .handle(nt_handle as vk::HANDLE);
        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);

        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size.max(size))
            .memory_type_index(memory_type_index)
            .push_next(&mut import_info)
            .push_next(&mut alloc_flags);
        if dedicated {
            alloc_info = alloc_info.push_next(&mut dedicated_info);
        }

        let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(VkError::Vk(e));
            }
        };

        if let Err(e) = unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                ctx.device.free_memory(memory, None);
                ctx.device.destroy_buffer(buffer, None);
            }
            return Err(VkError::Vk(e));
        }

        let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let device_address = unsafe { ctx.device.get_buffer_device_address(&bda_info) };

        Ok(Self {
            buffer,
            memory,
            device_address,
            size,
        })
    }

    /// Destroys the imported `VkBuffer` and frees its imported `VkDeviceMemory` handle.
    pub fn destroy(&mut self, ctx: &VkContext) {
        if self.buffer != vk::Buffer::null() {
            unsafe { ctx.device.destroy_buffer(self.buffer, None) };
            self.buffer = vk::Buffer::null();
        }
        if self.memory != vk::DeviceMemory::null() {
            unsafe { ctx.device.free_memory(self.memory, None) };
            self.memory = vk::DeviceMemory::null();
        }
    }
}

/// A Vulkan `VkImage` + `VkImageView` backed by a zero-copy imported Win32 NT
/// D3D12 2D texture handle (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT`).
pub struct SharedWin32Image2D {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub memory: vk::DeviceMemory,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
}

impl SharedWin32Image2D {
    /// Imports a D3D12 shared 2D texture NT `HANDLE` (`D3D12_HEAP_FLAG_SHARED`)
    /// directly as a zero-copy Vulkan `VkImage` + `VkImageView` (STORAGE + SAMPLED + TRANSFER).
    ///
    /// # Safety
    /// `nt_handle` must be a valid Win32 NT handle from `ID3D12Device::CreateSharedHandle`
    /// matching `width`, `height`, and `format`.
    #[cfg(windows)]
    pub unsafe fn import_d3d12_texture2d(
        ctx: &VkContext,
        nt_handle: *mut c_void,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<Self, VkError> {
        if !ctx.caps.has_external_memory_win32 {
            return Err(VkError::Vk(vk::Result::ERROR_EXTENSION_NOT_PRESENT));
        }
        let ext_mem = ash::khr::external_memory_win32::Device::new(&ctx.instance, &ctx.device);
        let handle_type = vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE;

        let mut ext_img_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(handle_type);
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_img_info);

        let image = unsafe { ctx.device.create_image(&img_info, None)? };
        let reqs = unsafe { ctx.device.get_image_memory_requirements(image) };

        let mut handle_props = vk::MemoryWin32HandlePropertiesKHR::default();
        if let Err(e) = unsafe {
            ext_mem.get_memory_win32_handle_properties(handle_type, nt_handle as vk::HANDLE, &mut handle_props)
        } {
            unsafe { ctx.device.destroy_image(image, None) };
            return Err(VkError::Vk(e));
        }

        let valid_bits = reqs.memory_type_bits & handle_props.memory_type_bits;
        let mem_props = unsafe { ctx.instance.get_physical_device_memory_properties(ctx.physical_device) };
        let memory_type_index = (0..mem_props.memory_type_count)
            .find(|&i| {
                (valid_bits & (1u32 << i)) != 0
                    && mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .or_else(|| (0..mem_props.memory_type_count).find(|&i| (valid_bits & (1u32 << i)) != 0))
            .ok_or_else(|| {
                unsafe { ctx.device.destroy_image(image, None) };
                VkError::Vk(vk::Result::ERROR_FEATURE_NOT_PRESENT)
            })?;

        let mut import_info = vk::ImportMemoryWin32HandleInfoKHR::default()
            .handle_type(handle_type)
            .handle(nt_handle as vk::HANDLE);
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(memory_type_index)
            .push_next(&mut import_info)
            .push_next(&mut dedicated_info);

        let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(VkError::Vk(e));
            }
        };

        if let Err(e) = unsafe { ctx.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                ctx.device.free_memory(memory, None);
                ctx.device.destroy_image(image, None);
            }
            return Err(VkError::Vk(e));
        }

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
        let view = match unsafe { ctx.device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    ctx.device.free_memory(memory, None);
                    ctx.device.destroy_image(image, None);
                }
                return Err(VkError::Vk(e));
            }
        };

        Ok(Self {
            image,
            view,
            memory,
            width,
            height,
            format,
        })
    }

    pub fn destroy(&mut self, ctx: &VkContext) {
        if self.view != vk::ImageView::null() {
            unsafe { ctx.device.destroy_image_view(self.view, None) };
            self.view = vk::ImageView::null();
        }
        if self.image != vk::Image::null() {
            unsafe { ctx.device.destroy_image(self.image, None) };
            self.image = vk::Image::null();
        }
        if self.memory != vk::DeviceMemory::null() {
            unsafe { ctx.device.free_memory(self.memory, None) };
            self.memory = vk::DeviceMemory::null();
        }
    }
}

/// A Vulkan Timeline `VkSemaphore` backed by a zero-copy imported Win32 NT
/// `ID3D12Fence` handle (`VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT`).
pub struct SharedWin32Timeline {
    pub semaphore: vk::Semaphore,
}

impl SharedWin32Timeline {
    /// Imports a D3D12 shared `ID3D12Fence` NT handle as a Vulkan Timeline semaphore.
    ///
    /// # Safety
    /// `nt_handle` must be a valid Win32 NT handle created from `ID3D12Device::CreateSharedHandle`
    /// on an `ID3D12Fence` (or `OPAQUE_WIN32` exported timeline semaphore).
    #[cfg(windows)]
    pub unsafe fn import_d3d12_fence(
        ctx: &VkContext,
        nt_handle: *mut c_void,
        initial_value: u64,
    ) -> Result<Self, VkError> {
        if !ctx.caps.has_external_semaphore_win32 {
            return Err(VkError::Vk(vk::Result::ERROR_EXTENSION_NOT_PRESENT));
        }

        let ext_sem = ash::khr::external_semaphore_win32::Device::new(&ctx.instance, &ctx.device);

        let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial_value);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
        let semaphore = unsafe { ctx.device.create_semaphore(&sem_info, None)? };

        let import_info = vk::ImportSemaphoreWin32HandleInfoKHR::default()
            .semaphore(semaphore)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE)
            .handle(nt_handle as vk::HANDLE);

        if let Err(e) = unsafe { ext_sem.import_semaphore_win32_handle(&import_info) } {
            unsafe { ctx.device.destroy_semaphore(semaphore, None) };
            return Err(VkError::Vk(e));
        }

        Ok(Self { semaphore })
    }

    /// Reads the current timeline counter value from the shared GPU fence.
    pub fn current_value(&self, ctx: &VkContext) -> Result<u64, VkError> {
        Ok(unsafe { ctx.device.get_semaphore_counter_value(self.semaphore)? })
    }

    /// Signals the shared timeline fence from the CPU host.
    pub fn signal_host(&self, ctx: &VkContext, value: u64) -> Result<(), VkError> {
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.semaphore)
            .value(value);
        Ok(unsafe { ctx.device.signal_semaphore(&info)? })
    }

    /// Blocks the CPU host until the shared timeline fence reaches `value`.
    pub fn wait_host(&self, ctx: &VkContext, value: u64, timeout_ns: u64) -> Result<(), VkError> {
        let sems = [self.semaphore];
        let vals = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        Ok(unsafe { ctx.device.wait_semaphores(&info, timeout_ns)? })
    }

    /// Destroys the imported timeline semaphore.
    pub fn destroy(&mut self, ctx: &VkContext) {
        if self.semaphore != vk::Semaphore::null() {
            unsafe { ctx.device.destroy_semaphore(self.semaphore, None) };
            self.semaphore = vk::Semaphore::null();
        }
    }

    /// Submits a native Warp32 compute dispatch on `ctx.compute_queue` that
    /// **GPU-waits** on `self.semaphore >= wait_value` (signaled by D3D12),
    /// executes `pipeline` with `push_bytes` directly on shared D3D12 VRAM via
    /// 64-bit `VkDeviceAddress`, and **GPU-signals** `self.semaphore = signal_value`
    /// for D3D12 to consume — **zero CPU stalls, zero PCIe copies**.
    pub fn dispatch_bda_compute(
        &self,
        ctx: &VkContext,
        pool: vk::CommandPool,
        cmd: vk::CommandBuffer,
        pipeline: &crate::pipeline::ComputePipeline,
        push_bytes: &[u8],
        groups: [u32; 3],
        wait_value: u64,
        signal_value: u64,
    ) -> Result<(), VkError> {
        unsafe {
            ctx.device.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            ctx.device.begin_command_buffer(cmd, &begin)?;

            ctx.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            if !push_bytes.is_empty() {
                ctx.device.cmd_push_constants(
                    cmd,
                    pipeline.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_bytes,
                );
            }
            ctx.device
                .cmd_dispatch(cmd, groups[0].max(1), groups[1].max(1), groups[2].max(1));

            // Phase 3: narrow synchronization2 scope (no ALL_COMMANDS / MEMORY_READ|WRITE
            // L2 flush) — make compute UAV writes visible to compute/transfer consumers.
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER,
                )
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE
                        | vk::AccessFlags2::TRANSFER_READ,
                )];
            let dep = vk::DependencyInfo::default().memory_barriers(&barrier);
            ctx.device.cmd_pipeline_barrier2(cmd, &dep);

            ctx.device.end_command_buffer(cmd)?;

            let wait_info = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.semaphore)
                .value(wait_value)
                .stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)];
            let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let signal_info = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.semaphore)
                .value(signal_value)
                .stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)];
            let submit = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&wait_info)
                .command_buffer_infos(&cmd_info)
                .signal_semaphore_infos(&signal_info);

            // Phase 1: submit on the primary graphics queue by default to prevent
            // cross-queue races on shared memory; opt-in async compute via
            // `VICTORY_VK_ASYNC_COMPUTE=1`.
            let use_async = std::env::var_os("VICTORY_VK_ASYNC_COMPUTE").is_some_and(|v| v == "1");
            let queue = if use_async {
                ctx.compute_queue
            } else {
                ctx.graphics_queue
            };
            ctx.device
                .queue_submit2(queue, &[submit], vk::Fence::null())?;
        }
        Ok(())
    }
}
