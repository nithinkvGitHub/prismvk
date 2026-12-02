//! Vulkan 1.4 instance, discrete GPU selection, multi-queue setup, and timeline semaphores.

use std::ffi::{CStr, CString};

use ash::vk;
use thiserror::Error;
use tracing::info;

#[derive(Debug, Error)]
pub enum VkError {
    #[error("failed to load vulkan-1.dll: {0}")]
    Load(#[from] ash::LoadingError),
    #[error("Vulkan API error: {0}")]
    Vk(#[from] vk::Result),
    #[error("no suitable Vulkan 1.3+ discrete GPU found")]
    NoDevice,
    #[error("device has no ReBAR (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT) memory type")]
    NoRebarMemory,
    #[error("ReBAR arena out of memory: requested {requested} bytes (align {align}), {available} remaining")]
    OutOfRebarMemory {
        requested: u64,
        align: u64,
        available: u64,
    },
    #[error("shader SPIR-V compilation failed: {0}")]
    Shader(String),
}

/// Hardware queue family indices discovered on the physical device.
#[derive(Debug, Clone, Copy)]
pub struct QueueFamilies {
    pub graphics: u32,
    pub async_compute: u32,
    pub transfer: u32,
    pub has_dedicated_compute: bool,
    pub has_dedicated_transfer: bool,
}

/// Detected ReBAR + VRAM memory type indices and heap sizes.
#[derive(Debug, Clone, Copy)]
pub struct MemoryTopology {
    /// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (ReBAR direct-mapped VRAM).
    pub rebar_type_index: u32,
    pub rebar_heap_bytes: u64,
    /// Pure `DEVICE_LOCAL` VRAM (for optimal-tiling render targets & sparse textures).
    pub device_local_type_index: u32,
    pub device_local_heap_bytes: u64,
    /// `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` (fast CPU readback if ever needed).
    pub host_cached_type_index: Option<u32>,
}

/// Detected key Vulkan 1.3 / 1.4 capabilities of the selected GPU.
#[derive(Debug, Clone)]
pub struct DeviceCaps {
    pub device_name: String,
    pub api_version: u32,
    pub subgroup_size: u32,
    pub sparse_address_space_size: u64,
    pub has_descriptor_buffer: bool,
    pub has_mesh_shader: bool,
    pub has_ray_query: bool,
    pub has_external_memory_win32: bool,
    pub has_external_semaphore_win32: bool,
}

/// Owned Vulkan 1.4 context with Graphics, Async Compute, and DMA/Sparse queues.
pub struct VkContext {
    pub _entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queues: QueueFamilies,
    pub graphics_queue: vk::Queue,
    pub compute_queue: vk::Queue,
    pub transfer_queue: vk::Queue,
    pub timeline_semaphore: vk::Semaphore,
    pub memory: MemoryTopology,
    pub caps: DeviceCaps,
}

impl VkContext {
    /// Creates a Vulkan 1.4 context targeting the strongest discrete GPU (e.g. RTX 5070)
    /// with `bufferDeviceAddress`, `timelineSemaphore`, `synchronization2`, and
    /// `dynamicRendering` enabled.
    pub fn new(app_name: &str) -> Result<Self, VkError> {
        let entry = unsafe { ash::Entry::load()? };

        let app_c = CString::new(app_name).unwrap_or_else(|_| CString::new("victory-vk").unwrap());
        let engine_c = CString::new("victory-vk").unwrap();

        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_c)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(&engine_c)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);

        let instance_exts = [
            ash::khr::surface::NAME.as_ptr(),
            ash::khr::win32_surface::NAME.as_ptr(),
        ];
        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&instance_exts);
        let instance = unsafe { entry.create_instance(&create_info, None)? };

        let physical_devices = unsafe { instance.enumerate_physical_devices()? };
        let (physical_device, props) = physical_devices
            .into_iter()
            .map(|pd| (pd, unsafe { instance.get_physical_device_properties(pd) }))
            .max_by_key(|(_, p)| {
                let discrete = u32::from(p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU);
                (discrete, p.api_version)
            })
            .ok_or(VkError::NoDevice)?;

        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        // Discover queue families (Graphics, dedicated Async Compute, dedicated DMA Transfer).
        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let graphics = qf_props
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
            .ok_or(VkError::NoDevice)? as u32;

        let dedicated_compute = qf_props.iter().position(|q| {
            q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
        });
        let dedicated_transfer = qf_props.iter().position(|q| {
            q.queue_flags.contains(vk::QueueFlags::TRANSFER)
                && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                && !q.queue_flags.contains(vk::QueueFlags::COMPUTE)
        });

        let queues = QueueFamilies {
            graphics,
            async_compute: dedicated_compute.map(|i| i as u32).unwrap_or(graphics),
            transfer: dedicated_transfer.map(|i| i as u32).unwrap_or(graphics),
            has_dedicated_compute: dedicated_compute.is_some(),
            has_dedicated_transfer: dedicated_transfer.is_some(),
        };

        // Discover ReBAR + Device-Local + Host-Cached memory types.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let mut rebar_type = None;
        let mut device_local_type = None;
        let mut host_cached_type = None;

        for i in 0..mem_props.memory_type_count {
            let mt = mem_props.memory_types[i as usize];
            let f = mt.property_flags;
            let heap_size = mem_props.memory_heaps[mt.heap_index as usize].size;

            if f.contains(
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
            ) {
                // Prefer the largest ReBAR heap (e.g. 11.66 GiB full VRAM on RTX 5070).
                if rebar_type.is_none_or(|(_, sz)| heap_size > sz) {
                    rebar_type = Some((i, heap_size));
                }
            }
            if f == vk::MemoryPropertyFlags::DEVICE_LOCAL
                && device_local_type.is_none_or(|(_, sz)| heap_size > sz)
            {
                device_local_type = Some((i, heap_size));
            }
            if f.contains(
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
            ) && host_cached_type.is_none()
            {
                host_cached_type = Some(i);
            }
        }

        let (rebar_type_index, rebar_heap_bytes) = rebar_type.ok_or(VkError::NoRebarMemory)?;
        let (device_local_type_index, device_local_heap_bytes) = match device_local_type {
            Some(pure) => pure,
            None => {
                tracing::warn!(
                    "no pure DEVICE_LOCAL (non-HOST_VISIBLE) memory type found; falling back to ReBAR heap (DCC may be disabled)"
                );
                (rebar_type_index, rebar_heap_bytes)
            }
        };

        let memory = MemoryTopology {
            rebar_type_index,
            rebar_heap_bytes,
            device_local_type_index,
            device_local_heap_bytes,
            host_cached_type_index: host_cached_type,
        };

        // Query subgroup size & optional extensions.
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

        let exts = unsafe { instance.enumerate_device_extension_properties(physical_device)? };
        let has_ext = |name: &str| {
            exts.iter().any(|e| {
                unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }
                    .to_str()
                    .is_ok_and(|s| s == name)
            })
        };

        let caps = DeviceCaps {
            device_name: device_name.clone(),
            api_version: props.api_version,
            subgroup_size: subgroup_props.subgroup_size,
            sparse_address_space_size: props.limits.sparse_address_space_size,
            has_descriptor_buffer: has_ext("VK_EXT_descriptor_buffer"),
            has_mesh_shader: has_ext("VK_EXT_mesh_shader"),
            has_ray_query: has_ext("VK_KHR_ray_query"),
            has_external_memory_win32: has_ext("VK_KHR_external_memory_win32"),
            has_external_semaphore_win32: has_ext("VK_KHR_external_semaphore_win32"),
        };

        // Build unique queue create infos.
        let mut unique_families = vec![queues.graphics];
        if !unique_families.contains(&queues.async_compute) {
            unique_families.push(queues.async_compute);
        }
        if !unique_families.contains(&queues.transfer) {
            unique_families.push(queues.transfer);
        }
        let priorities = [1.0f32];
        let queue_infos: Vec<vk::DeviceQueueCreateInfo> = unique_families
            .iter()
            .map(|&family| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities)
            })
            .collect();

        // Enable core Vulkan 1.2 + 1.3 features for our zero-copy ReBAR architecture.
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .timeline_semaphore(true)
            .scalar_block_layout(true)
            .shader_int8(true)
            .storage_buffer8_bit_access(true);
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .dynamic_rendering(true)
            .maintenance4(true)
            .subgroup_size_control(true)
            .compute_full_subgroups(true);
        let core_features = vk::PhysicalDeviceFeatures::default()
            .shader_int64(true)
            .sparse_binding(true)
            .sparse_residency_image2_d(true);

        let mut enabled_exts: Vec<*const i8> = vec![ash::khr::swapchain::NAME.as_ptr()];
        let mut desc_buf_features =
            vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
        let mut mesh_features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
            .mesh_shader(true)
            .task_shader(true);
        let mut accel_features =
            vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
        let mut ray_query_features =
            vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        if caps.has_descriptor_buffer {
            enabled_exts.push(ash::ext::descriptor_buffer::NAME.as_ptr());
        }
        if caps.has_mesh_shader {
            enabled_exts.push(ash::ext::mesh_shader::NAME.as_ptr());
        }
        if caps.has_ray_query {
            enabled_exts.push(ash::khr::deferred_host_operations::NAME.as_ptr());
            enabled_exts.push(ash::khr::acceleration_structure::NAME.as_ptr());
            enabled_exts.push(ash::khr::ray_query::NAME.as_ptr());
        }
        #[cfg(windows)]
        {
            if caps.has_external_memory_win32 {
                enabled_exts.push(ash::khr::external_memory_win32::NAME.as_ptr());
            }
            if caps.has_external_semaphore_win32 {
                enabled_exts.push(ash::khr::external_semaphore_win32::NAME.as_ptr());
            }
        }

        let mut device_create = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&enabled_exts)
            .enabled_features(&core_features)
            .push_next(&mut features12)
            .push_next(&mut features13);
        if caps.has_descriptor_buffer {
            device_create = device_create.push_next(&mut desc_buf_features);
        }
        if caps.has_mesh_shader {
            device_create = device_create.push_next(&mut mesh_features);
        }
        if caps.has_ray_query {
            device_create = device_create
                .push_next(&mut accel_features)
                .push_next(&mut ray_query_features);
        }

        let device = unsafe { instance.create_device(physical_device, &device_create, None)? };

        let graphics_queue = unsafe { device.get_device_queue(queues.graphics, 0) };
        let compute_queue = unsafe { device.get_device_queue(queues.async_compute, 0) };
        let transfer_queue = unsafe { device.get_device_queue(queues.transfer, 0) };

        // Create master timeline semaphore (value starts at 0).
        let mut timeline_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut timeline_type);
        let timeline_semaphore = unsafe { device.create_semaphore(&sem_info, None)? };

        info!(
            device = %caps.device_name,
            api_major = vk::api_version_major(caps.api_version),
            api_minor = vk::api_version_minor(caps.api_version),
            warp_size = caps.subgroup_size,
            rebar_mb = memory.rebar_heap_bytes / (1024 * 1024),
            dedicated_compute = queues.has_dedicated_compute,
            dedicated_transfer = queues.has_dedicated_transfer,
            descriptor_buffer = caps.has_descriptor_buffer,
            mesh_shader = caps.has_mesh_shader,
            ray_query = caps.has_ray_query,
            "victory-vk initialized"
        );

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            queues,
            graphics_queue,
            compute_queue,
            transfer_queue,
            timeline_semaphore,
            memory,
            caps,
        })
    }

    /// Blocks CPU until the master timeline semaphore reaches `target_value`.
    pub fn wait_timeline(&self, target_value: u64, timeout_ns: u64) -> Result<(), VkError> {
        let sems = [self.timeline_semaphore];
        let vals = [target_value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        unsafe { self.device.wait_semaphores(&wait_info, timeout_ns)? };
        Ok(())
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_semaphore(self.timeline_semaphore, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
