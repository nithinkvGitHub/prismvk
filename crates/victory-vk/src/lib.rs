//! Clean-slate Vulkan 1.4 + ReBAR + Async Compute GPU backend (`victory-vk`).
//!
//! Designed specifically for modern discrete GPUs with Resizable BAR (e.g. RTX 5070
//! 11.66 GiB `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` VRAM):
//! - Direct ReBAR unified memory with 64-bit `VkDeviceAddress` (zero shadow copies).
//! - Dedicated Graphics, Async Compute, and DMA/Sparse queues with Timeline Semaphores.
//! - Persistent `VkCommandBuffer` rings with `Synchronization2` barrier coalescing.
//! - 64 KB sparse virtual texture pool foundation.

pub mod cmd;
pub mod device;
pub mod pipeline;
pub mod rebar;
pub mod sparse;

pub use cmd::{BarrierBatch, CommandRing};
pub use device::{QueueFamilies, VkContext, VkError};
pub use pipeline::ComputePipeline;
pub use rebar::{RebarAllocation, RebarArena};
pub use sparse::SparseTexturePool;
