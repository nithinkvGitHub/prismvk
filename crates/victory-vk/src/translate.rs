//! D3D12.X → Vulkan 1.4 Command-List Translator & Barrier Coalescer (`victory-vk::translate`).
//!
//! Translates recorded Xbox D3D12.X command-list steps (`Dispatch`, `DrawInstanced`,
//! `DispatchMesh`, `ClearRenderTarget`, `CopyBuffer`, `UavBarrier`) into a single
//! fused Vulkan 1.4 `CommandRing` submission with `Synchronization2` barrier coalescing,
//! eliminating D3D12's 220+ command-list/frame churn and `8–12 ms/frame` list-reset tax.

use std::collections::HashMap;

use ash::vk;

use crate::cmd::{BarrierBatch, CommandRing};
use crate::device::{VkContext, VkError};
use crate::pipeline::{ComputePipeline, ComputePushArgs};
use crate::rebar::RebarAllocation;
use crate::render::{DynamicRenderTarget, GraphicsPipeline};

/// High-level Xbox D3D12.X command recorded before Vulkan replay/fusion.
#[derive(Debug, Clone)]
pub enum GuestCommand {
    /// `ID3D12GraphicsCommandList::Dispatch(x, y, z)`
    Dispatch {
        pipeline_hash: u64,
        src_va: u64,
        dst_va: u64,
        count: u32,
        groups: [u32; 3],
    },
    /// `ID3D12GraphicsCommandList::ResourceBarrier` (UAV / compute RW)
    UavBarrier,
    /// `ID3D12GraphicsCommandList::ClearRenderTargetView` + begin dynamic rendering
    BeginRenderClear {
        target_id: u64,
        clear_rgba: [f32; 4],
    },
    /// `ID3D12GraphicsCommandList::DrawInstanced`
    DrawInstanced {
        pipeline_hash: u64,
        vertex_count: u32,
        width: u32,
        height: u32,
    },
    /// `ID3D12GraphicsCommandList6::DispatchMesh` (`VK_EXT_mesh_shader`)
    DispatchMesh {
        pipeline_hash: u64,
        groups: [u32; 3],
        width: u32,
        height: u32,
    },
    /// End current dynamic rendering pass
    EndRender,
    /// `ID3D12GraphicsCommandList::CopyBufferRegion` inside ReBAR VRAM
    CopyBuffer {
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    },
}

/// Accumulates recorded D3D12.X commands across multiple title command lists and
/// replays them as ONE fused Vulkan 1.4 command buffer with coalesced barriers.
#[derive(Default)]
pub struct VkCommandStream {
    commands: Vec<GuestCommand>,
    pub stats_dispatches: usize,
    pub stats_draws: usize,
    pub stats_mesh_dispatches: usize,
    pub stats_barriers_coalesced: usize,
}

impl VkCommandStream {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, cmd: GuestCommand) {
        // Coalesce consecutive duplicate UAV barriers automatically!
        if matches!(cmd, GuestCommand::UavBarrier)
            && matches!(self.commands.last(), Some(GuestCommand::UavBarrier))
        {
            self.stats_barriers_coalesced += 1;
            return;
        }
        self.commands.push(cmd);
    }

    pub fn len(&self) -> usize {
        self.commands.len()
    }

    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    pub fn clear(&mut self) {
        self.commands.clear();
    }

    /// Replays the entire recorded stream into a single Vulkan 1.4 `CommandRing` buffer
    /// on `ctx` and submits via `vkQueueSubmit2`, returning the signaled Timeline value.
    #[allow(clippy::too_many_arguments)]
    pub fn replay_and_submit(
        &mut self,
        ctx: &VkContext,
        ring: &mut CommandRing,
        rebar_buffer: vk::Buffer,
        guest_buffers: &HashMap<u64, RebarAllocation>,
        compute_pipes: &HashMap<u64, ComputePipeline>,
        graphics_pipes: &HashMap<u64, GraphicsPipeline>,
        targets: &HashMap<u64, DynamicRenderTarget>,
    ) -> Result<u64, VkError> {
        let cmd = ring.begin()?;
        let mut barriers = BarrierBatch::new();
        let mut active_rt: Option<&DynamicRenderTarget> = None;

        for op in &self.commands {
            match *op {
                GuestCommand::Dispatch {
                    pipeline_hash,
                    src_va,
                    dst_va,
                    count,
                    groups,
                } => {
                    let pipe = compute_pipes.get(&pipeline_hash).ok_or_else(|| {
                        VkError::Shader(format!("missing compute pipeline {pipeline_hash:#x}"))
                    })?;
                    let src = guest_buffers.get(&src_va).ok_or_else(|| {
                        VkError::Shader(format!("unmapped src guest VA {src_va:#x}"))
                    })?;
                    let dst = guest_buffers.get(&dst_va).ok_or_else(|| {
                        VkError::Shader(format!("unmapped dst guest VA {dst_va:#x}"))
                    })?;
                    let args = ComputePushArgs {
                        src_va: src.gpu_va,
                        dst_va: dst.gpu_va,
                        count,
                        flags: 0,
                    };
                    pipe.record_dispatch(cmd, &args, groups[0], groups[1], groups[2]);
                    self.stats_dispatches += 1;
                }
                GuestCommand::UavBarrier => {
                    barriers.push_compute_rw_barrier();
                    barriers.flush(&ctx.device, cmd);
                }
                GuestCommand::BeginRenderClear {
                    target_id,
                    clear_rgba,
                } => {
                    let rt = targets.get(&target_id).ok_or_else(|| {
                        VkError::Shader(format!("missing render target {target_id:#x}"))
                    })?;
                    rt.cmd_transition(
                        cmd,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::PipelineStageFlags2::TOP_OF_PIPE,
                        vk::AccessFlags2::NONE,
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    );
                    rt.cmd_begin_clear_rendering(cmd, clear_rgba);
                    active_rt = Some(rt);
                }
                GuestCommand::DrawInstanced {
                    pipeline_hash,
                    vertex_count,
                    width,
                    height,
                } => {
                    let pipe = graphics_pipes.get(&pipeline_hash).ok_or_else(|| {
                        VkError::Shader(format!("missing graphics pipeline {pipeline_hash:#x}"))
                    })?;
                    pipe.cmd_bind_and_set_viewport(cmd, width, height);
                    pipe.cmd_draw(cmd, vertex_count);
                    self.stats_draws += 1;
                }
                GuestCommand::DispatchMesh {
                    pipeline_hash,
                    groups,
                    width,
                    height,
                } => {
                    let pipe = graphics_pipes.get(&pipeline_hash).ok_or_else(|| {
                        VkError::Shader(format!("missing mesh pipeline {pipeline_hash:#x}"))
                    })?;
                    pipe.cmd_bind_and_set_viewport(cmd, width, height);
                    pipe.cmd_draw_mesh_tasks(cmd, groups[0], groups[1], groups[2]);
                    self.stats_mesh_dispatches += 1;
                }
                GuestCommand::EndRender => {
                    if let Some(rt) = active_rt.take() {
                        rt.cmd_end_rendering(cmd);
                    }
                }
                GuestCommand::CopyBuffer {
                    src_offset,
                    dst_offset,
                    size,
                } => {
                    let region = [vk::BufferCopy {
                        src_offset,
                        dst_offset,
                        size,
                    }];
                    unsafe {
                        ctx.device
                            .cmd_copy_buffer(cmd, rebar_buffer, rebar_buffer, &region);
                    }
                }
            }
        }

        if let Some(rt) = active_rt.take() {
            rt.cmd_end_rendering(cmd);
        }
        barriers.push_compute_to_host_barrier();
        barriers.flush(&ctx.device, cmd);
        self.commands.clear();
        ring.submit(None)
    }
}
