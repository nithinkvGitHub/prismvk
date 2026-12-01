//! 64 KB Sparse Virtual Texture Pool (`VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT`).
//!
//! Matches Xbox Series X's `64KB_D` hardware tile granularity 1-to-1 so textures can
//! stream and evict at 64 KB page granularity instead of whole-texture eviction,
//! preventing both WDDM freezes and foliage blinking.

use ash::vk;

use crate::device::{VkContext, VkError};

/// Standard Xbox / Vulkan sparse texture page size (64 KiB).
pub const SPARSE_TILE_BYTES: u64 = 64 * 1024;

/// A sparse-resident 2D texture whose 64 KB tiles can be bound/unbound independently.
pub struct SparseImage2D {
    device: ash::Device,
    pub image: vk::Image,
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub format: vk::Format,
    pub memory_requirements: vk::MemoryRequirements,
}

impl Drop for SparseImage2D {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_image(self.image, None);
        }
    }
}

/// Manages a pure `DEVICE_LOCAL` physical tile pool (64 KB pages) for sparse textures.
pub struct SparseTexturePool {
    device: ash::Device,
    memory: vk::DeviceMemory,
    pub tile_count: usize,
    free_tiles: Vec<u32>,
}

impl SparseTexturePool {
    /// Allocates `pool_mb` MiB of pure `DEVICE_LOCAL` VRAM sliced into 64 KB sparse tiles.
    pub fn new(ctx: &VkContext, pool_mb: u64) -> Result<Self, VkError> {
        let total_bytes = pool_mb * 1024 * 1024;
        let tile_count = (total_bytes / SPARSE_TILE_BYTES) as usize;
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(total_bytes)
            .memory_type_index(ctx.memory.device_local_type_index);
        let memory = unsafe { ctx.device.allocate_memory(&alloc_info, None)? };
        let free_tiles = (0..tile_count as u32).rev().collect();
        Ok(Self {
            device: ctx.device.clone(),
            memory,
            tile_count,
            free_tiles,
        })
    }

    /// Creates a sparse-resident 2D image backed by no physical tiles yet (0 bytes VRAM).
    pub fn create_sparse_image(
        &self,
        width: u32,
        height: u32,
        mip_levels: u32,
        format: vk::Format,
    ) -> Result<SparseImage2D, VkError> {
        let info = vk::ImageCreateInfo::default()
            .flags(
                vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY,
            )
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = unsafe { self.device.create_image(&info, None)? };
        let memory_requirements = unsafe { self.device.get_image_memory_requirements(image) };
        Ok(SparseImage2D {
            device: self.device.clone(),
            image,
            width,
            height,
            mip_levels,
            format,
            memory_requirements,
        })
    }

    /// Allocates one 64 KB tile index from the pool.
    pub fn alloc_tile(&mut self) -> Option<u32> {
        self.free_tiles.pop()
    }

    /// Returns a 64 KB tile index back to the pool.
    pub fn free_tile(&mut self, tile: u32) {
        self.free_tiles.push(tile);
    }

    pub fn free_tile_count(&self) -> usize {
        self.free_tiles.len()
    }

    /// Binds `tile_index` to a byte offset in `image`'s opaque sparse memory range.
    pub fn bind_opaque_tile(
        &self,
        sparse_queue: vk::Queue,
        image: &SparseImage2D,
        resource_offset: u64,
        tile_index: u32,
    ) -> Result<(), VkError> {
        let mem_bind = [vk::SparseMemoryBind::default()
            .resource_offset(resource_offset)
            .size(SPARSE_TILE_BYTES)
            .memory(self.memory)
            .memory_offset(u64::from(tile_index) * SPARSE_TILE_BYTES)];
        let img_bind = [vk::SparseImageOpaqueMemoryBindInfo::default()
            .image(image.image)
            .binds(&mem_bind)];
        let bind_info = [vk::BindSparseInfo::default().image_opaque_binds(&img_bind)];
        unsafe {
            self.device
                .queue_bind_sparse(sparse_queue, &bind_info, vk::Fence::null())?;
        }
        Ok(())
    }
}

impl Drop for SparseTexturePool {
    fn drop(&mut self) {
        unsafe {
            self.device.free_memory(self.memory, None);
        }
    }
}
