//! Persistent Vulkan command buffer ring + `Synchronization2` barrier coalescer.
//!
//! Replaces D3D12's 238-list-per-frame reset/allocator churn (`8.0 ms/frame` CPU) with
//! a fixed N-frame ring of reusable `VkCommandPool`s and coalesced `vkCmdPipelineBarrier2`.

use ash::vk;

use crate::device::{VkContext, VkError};

/// Accumulates memory/image barriers and flushes them in a single `vkCmdPipelineBarrier2`
/// call, eliminating redundant pipeline bubbles between adjacent passes.
#[derive(Default)]
pub struct BarrierBatch {
    memory_barriers: Vec<vk::MemoryBarrier2<'static>>,
    buffer_barriers: Vec<vk::BufferMemoryBarrier2<'static>>,
    image_barriers: Vec<vk::ImageMemoryBarrier2<'static>>,
}

impl BarrierBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_compute_rw_barrier(&mut self) {
        self.memory_barriers.push(
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                ),
        );
    }

    pub fn push_compute_to_host_barrier(&mut self) {
        self.memory_barriers.push(
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ),
        );
    }

    pub fn push_image_barrier(&mut self, barrier: vk::ImageMemoryBarrier2<'static>) {
        self.image_barriers.push(barrier);
    }

    pub fn push_buffer_barrier(&mut self, barrier: vk::BufferMemoryBarrier2<'static>) {
        self.buffer_barriers.push(barrier);
    }

    /// Intra-frame GPU-to-GPU barrier from compute writes to vertex/fragment reads
    /// (zero `HOST` visibility bits, zero `ALL_COMMANDS` L2 flush).
    pub fn push_compute_to_graphics_barrier(&mut self) {
        self.memory_barriers.push(
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT
                        | vk::PipelineStageFlags2::VERTEX_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                )
                .dst_access_mask(
                    vk::AccessFlags2::VERTEX_ATTRIBUTE_READ | vk::AccessFlags2::SHADER_READ,
                ),
        );
    }

    /// Intra-frame GPU-to-GPU barrier from transfer writes to shader reads.
    pub fn push_transfer_to_shader_barrier(&mut self) {
        self.memory_barriers.push(
            vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                )
                .dst_access_mask(vk::AccessFlags2::SHADER_READ),
        );
    }

    pub fn is_empty(&self) -> bool {
        self.memory_barriers.is_empty()
            && self.buffer_barriers.is_empty()
            && self.image_barriers.is_empty()
    }

    /// Flushes all accumulated barriers in one `vkCmdPipelineBarrier2` call and clears the batch.
    pub fn flush(&mut self, device: &ash::Device, cmd: vk::CommandBuffer) {
        if self.is_empty() {
            return;
        }
        let dep = vk::DependencyInfo::default()
            .memory_barriers(&self.memory_barriers)
            .buffer_memory_barriers(&self.buffer_barriers)
            .image_memory_barriers(&self.image_barriers);
        unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
        self.memory_barriers.clear();
        self.buffer_barriers.clear();
        self.image_barriers.clear();
    }
}

/// Per-subresource `VkImageLayout` tracker that skips redundant no-op layout transitions
/// and pushes only real transitions into a coalesced [`BarrierBatch`].
#[derive(Default)]
pub struct ImageLayoutTracker {
    layouts: std::collections::HashMap<(u64, u32, u32), vk::ImageLayout>,
}

impl ImageLayoutTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a layout transition into `batch` only if `new_layout` differs from the
    /// tracked layout for `(image, subresource)`. Returns `true` if a barrier was queued.
    #[allow(clippy::too_many_arguments)]
    pub fn transition(
        &mut self,
        batch: &mut BarrierBatch,
        image: vk::Image,
        subresource: vk::ImageSubresourceRange,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
        new_layout: vk::ImageLayout,
    ) -> bool {
        let key = (
            vk::Handle::as_raw(image),
            subresource.base_mip_level,
            subresource.base_array_layer,
        );
        let old_layout = self
            .layouts
            .get(&key)
            .copied()
            .unwrap_or(vk::ImageLayout::UNDEFINED);
        if old_layout == new_layout {
            return false;
        }
        self.layouts.insert(key, new_layout);
        batch.push_image_barrier(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
                .old_layout(old_layout)
                .new_layout(new_layout)
                .image(image)
                .subresource_range(subresource),
        );
        true
    }

    pub fn forget(&mut self, image: vk::Image) {
        let raw = vk::Handle::as_raw(image);
        self.layouts.retain(|&(img, _, _), _| img != raw);
    }
}

struct FrameSlot {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    last_timeline: u64,
}

/// Multi-frame persistent command buffer ring for one queue family.
pub struct CommandRing {
    device: ash::Device,
    queue: vk::Queue,
    timeline_semaphore: vk::Semaphore,
    owns_timeline: bool,
    slots: Vec<FrameSlot>,
    next_slot: usize,
    next_timeline: u64,
}

impl CommandRing {
    pub fn new(ctx: &VkContext, queue_family: u32, queue: vk::Queue, frames_in_flight: usize) -> Result<Self, VkError> {
        Self::new_inner(ctx, queue_family, queue, frames_in_flight, ctx.timeline_semaphore, false)
    }

    pub fn new_with_own_timeline(
        ctx: &VkContext,
        queue_family: u32,
        queue: vk::Queue,
        frames_in_flight: usize,
    ) -> Result<Self, VkError> {
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        let sem = unsafe { ctx.device.create_semaphore(&sem_info, None)? };
        Self::new_inner(ctx, queue_family, queue, frames_in_flight, sem, true)
    }

    fn new_inner(
        ctx: &VkContext,
        queue_family: u32,
        queue: vk::Queue,
        frames_in_flight: usize,
        timeline_semaphore: vk::Semaphore,
        owns_timeline: bool,
    ) -> Result<Self, VkError> {
        let count = frames_in_flight.max(2);
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::TRANSIENT);
            let pool = unsafe { ctx.device.create_command_pool(&pool_info, None)? };

            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = unsafe { ctx.device.allocate_command_buffers(&alloc_info)?[0] };
            slots.push(FrameSlot {
                pool,
                cmd,
                last_timeline: 0,
            });
        }

        Ok(Self {
            device: ctx.device.clone(),
            queue,
            timeline_semaphore,
            owns_timeline,
            slots,
            next_slot: 0,
            next_timeline: 1,
        })
    }

    pub fn wait(&self, value: u64, timeout_ns: u64) -> Result<(), VkError> {
        let sems = [self.timeline_semaphore];
        let vals = [value];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        unsafe { self.device.wait_semaphores(&wait, timeout_ns)? };
        Ok(())
    }

    /// Acquires the next slot in the ring, waits only if that specific slot is still in flight,
    /// resets its pool in O(1), and begins recording.
    pub fn begin(&mut self) -> Result<vk::CommandBuffer, VkError> {
        let slot = &mut self.slots[self.next_slot];
        if slot.last_timeline > 0 {
            let sems = [self.timeline_semaphore];
            let vals = [slot.last_timeline];
            let wait = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            unsafe { self.device.wait_semaphores(&wait, u64::MAX)? };
        }
        unsafe {
            self.device
                .reset_command_pool(slot.pool, vk::CommandPoolResetFlags::empty())?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(slot.cmd, &begin)?;
        }
        Ok(slot.cmd)
    }

    /// Ends recording and submits via `vkQueueSubmit2` with narrow stage scopes
    /// (avoiding `ALL_COMMANDS` full pipeline stalls), returning the timeline value signaled
    /// when the GPU completes this command buffer.
    pub fn submit(&mut self, wait_timeline: Option<u64>) -> Result<u64, VkError> {
        let narrow_stages = vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::ALL_TRANSFER;
        self.submit_with_stages(wait_timeline, narrow_stages, narrow_stages)
    }

    /// Ends recording and submits via `vkQueueSubmit2` with explicit producer/consumer
    /// timeline semaphore stages.
    pub fn submit_with_stages(
        &mut self,
        wait_timeline: Option<u64>,
        wait_stage: vk::PipelineStageFlags2,
        signal_stage: vk::PipelineStageFlags2,
    ) -> Result<u64, VkError> {
        let slot = &mut self.slots[self.next_slot];
        let signal_val = self.next_timeline;
        self.next_timeline += 1;
        slot.last_timeline = signal_val;

        unsafe { self.device.end_command_buffer(slot.cmd)? };

        let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(slot.cmd)];
        let signal_info = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.timeline_semaphore)
            .value(signal_val)
            .stage_mask(signal_stage)];

        let wait_storage;
        let mut submit = vk::SubmitInfo2::default()
            .command_buffer_infos(&cmd_info)
            .signal_semaphore_infos(&signal_info);
        if let Some(wait_val) = wait_timeline {
            wait_storage = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline_semaphore)
                .value(wait_val)
                .stage_mask(wait_stage)];
            submit = submit.wait_semaphore_infos(&wait_storage);
        }

        unsafe {
            self.device
                .queue_submit2(self.queue, &[submit], vk::Fence::null())?;
        }

        self.next_slot = (self.next_slot + 1) % self.slots.len();
        Ok(signal_val)
    }

    /// Coalesces multiple already-ended command buffers into a single `vkQueueSubmit2`
    /// submission to reduce driver overhead and GPU pipeline bubbles.
    pub fn submit_batch(
        &mut self,
        cmds: &[vk::CommandBuffer],
        wait_timeline: Option<u64>,
    ) -> Result<u64, VkError> {
        let signal_val = self.next_timeline;
        self.next_timeline += 1;
        let stages = vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::ALL_TRANSFER;
        let cmd_infos: Vec<vk::CommandBufferSubmitInfo> = cmds
            .iter()
            .map(|&cmd| vk::CommandBufferSubmitInfo::default().command_buffer(cmd))
            .collect();
        let signal_info = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.timeline_semaphore)
            .value(signal_val)
            .stage_mask(stages)];
        let wait_storage;
        let mut submit = vk::SubmitInfo2::default()
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&signal_info);
        if let Some(wait_val) = wait_timeline {
            wait_storage = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline_semaphore)
                .value(wait_val)
                .stage_mask(stages)];
            submit = submit.wait_semaphore_infos(&wait_storage);
        }
        unsafe {
            self.device
                .queue_submit2(self.queue, &[submit], vk::Fence::null())?;
        }
        Ok(signal_val)
    }
}

impl Drop for CommandRing {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.queue_wait_idle(self.queue);
            for slot in &self.slots {
                self.device.destroy_command_pool(slot.pool, None);
            }
            if self.owns_timeline {
                self.device.destroy_semaphore(self.timeline_semaphore, None);
            }
        }
    }
}
