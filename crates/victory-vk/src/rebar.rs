//! Direct ReBAR Unified Memory Arena (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`).
//!
//! On RTX 5070 with 16 GiB Resizable BAR enabled, the entire 11.66 GiB VRAM heap is
//! directly CPU-mappable. Every allocation returns:
//! - A persistent CPU pointer (`*mut u8`) for direct zero-copy CPU writes/reads.
//! - A 64-bit GPU `VkDeviceAddress` (`u64`) for direct `PhysicalStorageBuffer` shader access.
//!
//! No shadow buffers, no `GetWriteWatch`, and no staging copy lists.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::device::{VkContext, VkError};

/// A sub-allocation inside the ReBAR unified VRAM arena.
#[derive(Debug, Clone, Copy)]
pub struct RebarAllocation {
    pub offset: u64,
    pub size: u64,
    pub cpu_ptr: NonNull<u8>,
    pub gpu_va: u64,
}

// SAFETY: `RebarAllocation` is a descriptor into persistently mapped coherent ReBAR VRAM;
// callers synchronize GPU/CPU access via timeline semaphores and external locks.
unsafe impl Send for RebarAllocation {}
unsafe impl Sync for RebarAllocation {}

impl RebarAllocation {
    /// Returns a typed slice view over the persistently mapped ReBAR VRAM.
    ///
    /// # Safety
    /// Caller must ensure no concurrent GPU writes overlap with this slice
    /// (synchronized via timeline semaphore) and `T` is plain-old-data aligned.
    pub unsafe fn as_slice_mut<T>(&mut self, count: usize) -> &mut [T] {
        debug_assert!((count * std::mem::size_of::<T>()) as u64 <= self.size);
        unsafe { std::slice::from_raw_parts_mut(self.cpu_ptr.as_ptr().cast::<T>(), count) }
    }

    /// Returns a typed read-only slice view over the persistently mapped ReBAR VRAM.
    ///
    /// # Safety
    /// Caller must ensure GPU writes to this region have completed via timeline semaphore.
    pub unsafe fn as_slice<T>(&self, count: usize) -> &[T] {
        debug_assert!((count * std::mem::size_of::<T>()) as u64 <= self.size);
        unsafe { std::slice::from_raw_parts(self.cpu_ptr.as_ptr().cast::<T>(), count) }
    }
}

/// Large persistently mapped ReBAR VRAM arena backed by a single `VkBuffer` with
/// `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`.
pub struct RebarArena {
    device: ash::Device,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub capacity: u64,
    base_cpu: NonNull<u8>,
    pub base_gpu_va: u64,
    cursor: AtomicU64,
}

// SAFETY: `RebarArena` uses atomic bump allocation over persistently mapped coherent VRAM;
// callers synchronize GPU visibility via Vulkan timeline semaphores.
unsafe impl Send for RebarArena {}
unsafe impl Sync for RebarArena {}

impl RebarArena {
    /// Allocates a `capacity_bytes` persistently mapped ReBAR buffer in VRAM.
    pub fn new(ctx: &VkContext, capacity_bytes: u64) -> Result<Self, VkError> {
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        if ctx.caps.has_ray_query {
            usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        let buffer_info = vk::BufferCreateInfo::default()
            .size(capacity_bytes)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe { ctx.device.create_buffer(&buffer_info, None)? };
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
        let base_gpu_va = unsafe { ctx.device.get_buffer_device_address(&va_info) };

        Ok(Self {
            device: ctx.device.clone(),
            buffer,
            memory,
            capacity: capacity_bytes,
            base_cpu,
            base_gpu_va,
            cursor: AtomicU64::new(0),
        })
    }

    /// Lock-free aligned sub-allocation from the ReBAR VRAM arena.
    pub fn alloc(&self, size: u64, align: u64) -> Result<RebarAllocation, VkError> {
        let align = align.max(16).next_power_of_two();
        loop {
            let cur = self.cursor.load(Ordering::Relaxed);
            let aligned = (cur + (align - 1)) & !(align - 1);
            let end = aligned.saturating_add(size);
            if end > self.capacity {
                return Err(VkError::OutOfRebarMemory {
                    requested: size,
                    align,
                    available: self.capacity.saturating_sub(cur),
                });
            }
            if self
                .cursor
                .compare_exchange_weak(cur, end, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                let cpu_ptr = unsafe { NonNull::new_unchecked(self.base_cpu.as_ptr().add(aligned as usize)) };
                return Ok(RebarAllocation {
                    offset: aligned,
                    size,
                    cpu_ptr,
                    gpu_va: self.base_gpu_va + aligned,
                });
            }
        }
    }

    /// Resets the bump cursor (caller must ensure prior GPU flights have completed).
    pub fn reset(&self) {
        self.cursor.store(0, Ordering::Release);
    }

    pub fn used_bytes(&self) -> u64 {
        self.cursor.load(Ordering::Relaxed)
    }
}

impl Drop for RebarArena {
    fn drop(&mut self) {
        unsafe {
            self.device.unmap_memory(self.memory);
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}
