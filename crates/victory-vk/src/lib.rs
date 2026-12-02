//! Clean-slate Vulkan 1.4 + ReBAR + Async Compute GPU backend (`victory-vk`).
//!
//! Designed specifically for modern discrete GPUs with Resizable BAR (e.g. RTX 5070
//! 11.66 GiB `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` VRAM):
//! - Direct ReBAR unified memory with 64-bit `VkDeviceAddress` (zero shadow copies).
//! - Dedicated Graphics, Async Compute, and DMA/Sparse queues with Timeline Semaphores.
//! - Persistent `VkCommandBuffer` rings with `Synchronization2` barrier coalescing.
//! - `VK_EXT_descriptor_buffer` ReBAR descriptor heap (zero D3D12 heap sync).
//! - `VK_KHR_dynamic_rendering` render targets + 64 KB sparse virtual texture pool.

pub mod cache;
pub mod cmd;
pub mod desc;
pub mod device;
pub mod host;
pub mod interop;
pub mod pipeline;
pub mod profiler;
pub mod rebar;
pub mod render;
pub mod rt;
pub mod sparse;
pub mod swapchain;
pub mod texture;
pub mod translate;

pub use ash;
pub use victory_spirv;
pub use cache::PipelineDiskCache;
pub use cmd::{BarrierBatch, CommandRing};
pub use desc::{BindlessDescriptorTable, DescriptorBufferHeap, DescriptorSizes};
pub use device::{QueueFamilies, VkContext, VkError};
pub use host::{ComputeDispatchJob, VkHost};
pub use interop::{SharedWin32Buffer, SharedWin32Image2D, SharedWin32Timeline};
pub use pipeline::ComputePipeline;
pub use profiler::GpuProfiler;
pub use rebar::{RebarAllocation, RebarArena};
pub use render::{DynamicRenderTarget, GraphicsPipeline};
pub use rt::AccelerationStructure;
pub use sparse::SparseTexturePool;
pub use swapchain::VkSwapchain;
pub use texture::SampledTexture2D;
pub use translate::{GuestCommand, VkCommandStream};

/// Returns `true` when the user opted into the hybrid Vulkan 1.4 backend via
/// `VICTORY_BACKEND=vk` (or `vulkan`).
pub fn backend_selected() -> bool {
    std::env::var("VICTORY_BACKEND")
        .map(|v| v.eq_ignore_ascii_case("vk") || v.eq_ignore_ascii_case("vulkan"))
        .unwrap_or(false)
}
