//! `VkHost` — Unified Vulkan 1.4 + ReBAR + Async Compute Runtime Session (`victory-vk::host`).
//!
//! Clean-slate replacement for D3D12's monolithic host layer:
//! - Maps Xbox guest virtual addresses directly into persistently mapped ReBAR VRAM.
//! - Compiles & caches RDNA2 shaders directly via `victory-spirv` (no DXIL).
//! - Batches dispatches into a single persistent `CommandRing` with coalesced
//!   `Synchronization2` barriers on the dedicated Async Compute queue.
//! - Detiles Xbox `64KB_D` textures asynchronously on the GPU.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use ash::vk;
use tracing::info;
use victory_spirv::{
    ComputeKernelConfig, DetilePushArgs, XBOX_64KB_D_32BPP_EQ, compile_rdna2_compute,
    emit_detile_2d_u32_kernel,
};

use crate::cache::PipelineDiskCache;
use crate::cmd::{BarrierBatch, CommandRing};
use crate::desc::{BindlessDescriptorTable, DescriptorBufferHeap};
use crate::device::{VkContext, VkError};
use crate::pipeline::{ComputePipeline, ComputePushArgs};
use crate::profiler::GpuProfiler;
use crate::render::GraphicsPipeline;
use crate::rebar::{RebarAllocation, RebarArena};
use crate::sparse::SparseTexturePool;
use crate::swapchain::VkSwapchain;

/// A single compute dispatch queued into a coalesced `VkHost` submission batch.
#[derive(Debug, Clone, Copy)]
pub struct ComputeDispatchJob {
    pub shader_hash: u64,
    pub src_guest_va: u64,
    pub dst_guest_va: u64,
    pub count: u32,
    pub group_x: u32,
    pub group_y: u32,
    pub group_z: u32,
    /// Insert a coalesced compute RW barrier after this dispatch before the next job.
    pub barrier_after: bool,
}

/// Complete Vulkan 1.4 ReBAR + Async Compute GPU Host session.
///
/// Field drop order matters in Rust: all child Vulkan resources (`compute_pipelines`,
/// `detile_64kb_d`, command rings, pools, arenas) MUST be declared before `ctx` so
/// they are destroyed before `VkContext::drop` destroys `VkDevice` and `VkInstance`.
pub struct VkHost {
    graphics_pipelines: HashMap<u64, GraphicsPipeline>,
    compute_pipelines: HashMap<u64, ComputePipeline>,
    guest_buffers: HashMap<u64, RebarAllocation>,
    pub swapchain: Option<VkSwapchain>,
    pub detile_64kb_d: ComputePipeline,
    pub profiler: GpuProfiler,
    pub disk_cache: PipelineDiskCache,
    cache_path: Option<PathBuf>,
    pub compute_ring: CommandRing,
    pub gfx_ring: CommandRing,
    pub sparse_pool: SparseTexturePool,
    pub desc_heap: Option<DescriptorBufferHeap>,
    pub rebar: RebarArena,
    pub ctx: VkContext,
}

impl VkHost {
    /// Initializes the complete Vulkan 1.4 hybrid host (`rebar_mb` MiB ReBAR arena,
    /// `sparse_mb` MiB 64 KB sparse texture tile pool).
    pub fn new(rebar_mb: u64, sparse_mb: u64) -> Result<Self, VkError> {
        let ctx = VkContext::new("victory-vk-host")?;
        let rebar = RebarArena::new(&ctx, rebar_mb * 1024 * 1024)?;
        let desc_heap = if ctx.caps.has_descriptor_buffer {
            Some(DescriptorBufferHeap::new(&ctx, 4 * 1024 * 1024)?)
        } else {
            None
        };
        let sparse_pool = SparseTexturePool::new(&ctx, sparse_mb)?;
        let gfx_ring =
            CommandRing::new_with_own_timeline(&ctx, ctx.queues.graphics, ctx.graphics_queue, 3)?;
        let compute_ring = CommandRing::new_with_own_timeline(
            &ctx,
            ctx.queues.async_compute,
            ctx.compute_queue,
            3,
        )?;

        let cache_path = std::env::var_os("LOCALAPPDATA")
            .map(|p| PathBuf::from(p).join("victory").join("cache").join("prismvk_runtime.vkcache"));
        let disk_cache = PipelineDiskCache::load_or_create(&ctx, cache_path.as_deref())?;
        let profiler = GpuProfiler::new(&ctx, 4)?;

        let detile_spv = emit_detile_2d_u32_kernel(&XBOX_64KB_D_32BPP_EQ, 7, 7, 16);
        let detile_64kb_d = ComputePipeline::from_spirv_cached(
            &ctx,
            &detile_spv,
            "main",
            std::mem::size_of::<DetilePushArgs>() as u32,
            disk_cache.handle,
        )?;

        info!(
            device = %ctx.caps.device_name,
            rebar_mb,
            sparse_mb,
            desc_buffer = desc_heap.is_some(),
            pipeline_cache = ?cache_path,
            "VkHost ready (Vulkan 1.4 ReBAR + Async Compute + GPU Detiler + VkPipelineCache + GpuProfiler)"
        );

        Ok(Self {
            ctx,
            rebar,
            desc_heap,
            sparse_pool,
            gfx_ring,
            compute_ring,
            disk_cache,
            cache_path,
            profiler,
            detile_64kb_d,
            swapchain: None,
            guest_buffers: HashMap::new(),
            compute_pipelines: HashMap::new(),
            graphics_pipelines: HashMap::new(),
        })
    }

    /// Saves the NVIDIA Blackwell `VkPipelineCache` to disk, returning the persisted byte count.
    pub fn save_pipeline_cache(&self) -> Result<usize, VkError> {
        match &self.cache_path {
            Some(p) => self.disk_cache.save_to_disk(p),
            None => Ok(0),
        }
    }

    /// Returns `true` if `shader_hash` is already compiled as a native Vulkan compute pipeline.
    pub fn has_compute_pipeline(&self, shader_hash: u64) -> bool {
        self.compute_pipelines.contains_key(&shader_hash)
    }

    /// Returns the disk path of the persistent `VkPipelineCache`, if configured.
    pub fn pipeline_cache_path(&self) -> Option<&Path> {
        self.cache_path.as_deref()
    }

    /// Phase 26: creates a `max_slots` O(1) bindless image descriptor table inside
    /// `self.desc_heap` (`VK_EXT_descriptor_buffer` in ReBAR VRAM).
    pub fn create_bindless_image_table(
        &self,
        base_offset: usize,
        max_slots: u32,
    ) -> Result<BindlessDescriptorTable, VkError> {
        let heap = self.desc_heap.as_ref().ok_or(VkError::NoRebarMemory)?;
        BindlessDescriptorTable::new_sampled_images(heap, base_offset, max_slots)
    }

    /// Attaches a Win32 `VK_KHR_swapchain` (`HWND`) to this `VkHost` for direct Vulkan presentation.
    ///
    /// # Safety
    /// `hinstance` and `hwnd` must be valid Win32 handles that outlive `self.swapchain`.
    pub unsafe fn attach_swapchain_win32(
        &mut self,
        hinstance: *const std::ffi::c_void,
        hwnd: *const std::ffi::c_void,
        width: u32,
        height: u32,
        vsync: bool,
    ) -> Result<(), VkError> {
        self.swapchain = None;
        let sc = unsafe { VkSwapchain::new_win32(&self.ctx, hinstance, hwnd, width, height, vsync)? };
        self.swapchain = Some(sc);
        Ok(())
    }

    /// Maps an Xbox guest GPU virtual address directly into persistently mapped ReBAR VRAM.
    pub fn map_guest_buffer(
        &mut self,
        guest_va: u64,
        size_bytes: u64,
        align: u64,
    ) -> Result<RebarAllocation, VkError> {
        let alloc = self.rebar.alloc(size_bytes, align)?;
        self.guest_buffers.insert(guest_va, alloc);
        Ok(alloc)
    }

    pub fn lookup_guest_buffer(&self, guest_va: u64) -> Option<RebarAllocation> {
        self.guest_buffers.get(&guest_va).copied()
    }

    /// Compiles raw RDNA2 GFX10 machine code directly to Warp32 SPIR-V 1.5 and caches
    /// the resulting `VkPipeline` under `shader_hash`.
    pub fn compile_rdna2_compute(
        &mut self,
        shader_hash: u64,
        rdna2_code: &[u8],
        wave64: bool,
        vgprs: u16,
        cfg: ComputeKernelConfig,
    ) -> Result<(), VkError> {
        if self.compute_pipelines.contains_key(&shader_hash) {
            return Ok(());
        }
        let prog = victory_shader::ir::build(rdna2_code, wave64, vgprs)
            .map_err(|e| VkError::Shader(e.to_string()))?;
        let spirv =
            compile_rdna2_compute(&prog, cfg).map_err(|e| VkError::Shader(e.to_string()))?;
        let pipe = ComputePipeline::from_spirv(
            &self.ctx,
            &spirv,
            "main",
            std::mem::size_of::<ComputePushArgs>() as u32,
        )?;
        self.compute_pipelines.insert(shader_hash, pipe);
        Ok(())
    }

    /// Compiles pre-lowered SPIR-V 1.5 compute words into a live RTX 5070 `VkPipeline`
    /// (`vkCreateComputePipelines`) and caches it under `shader_hash`.
    /// Returns `Ok(true)` if newly compiled, `Ok(false)` if already cached.
    pub fn cache_compute_spirv(
        &mut self,
        shader_hash: u64,
        spirv: &[u32],
    ) -> Result<bool, VkError> {
        if self.compute_pipelines.contains_key(&shader_hash) {
            return Ok(false);
        }
        let pipe = ComputePipeline::from_spirv_cached(
            &self.ctx,
            spirv,
            "main",
            std::mem::size_of::<ComputePushArgs>() as u32,
            self.disk_cache.handle,
        )?;
        self.compute_pipelines.insert(shader_hash, pipe);
        Ok(true)
    }

    /// Number of native Vulkan compute `VkPipeline`s compiled and resident on the GPU.
    pub fn compiled_pipeline_count(&self) -> usize {
        self.compute_pipelines.len()
    }

    /// Compiles pre-lowered SPIR-V 1.5 Vertex + Fragment shaders into a live RTX 5070
    /// `VK_KHR_dynamic_rendering` graphics `VkPipeline` cached under `pipeline_hash`.
    pub fn cache_graphics_vs_ps(
        &mut self,
        pipeline_hash: u64,
        vert_spv: &[u32],
        frag_spv: &[u32],
        color_format: vk::Format,
    ) -> Result<bool, VkError> {
        if self.graphics_pipelines.contains_key(&pipeline_hash) {
            return Ok(false);
        }
        let pipe = GraphicsPipeline::from_vert_frag(&self.ctx, vert_spv, frag_spv, color_format)?;
        self.graphics_pipelines.insert(pipeline_hash, pipe);
        Ok(true)
    }

    /// Compiles pre-lowered SPIR-V 1.5 Mesh (`SPV_EXT_mesh_shader`) + Fragment shaders into
    /// a live RTX 5070 `VK_EXT_mesh_shader` + `VK_KHR_dynamic_rendering` `VkPipeline`.
    pub fn cache_graphics_ms_ps(
        &mut self,
        pipeline_hash: u64,
        mesh_spv: &[u32],
        frag_spv: &[u32],
        color_format: vk::Format,
    ) -> Result<bool, VkError> {
        if self.graphics_pipelines.contains_key(&pipeline_hash) {
            return Ok(false);
        }
        let pipe = GraphicsPipeline::from_mesh_frag(&self.ctx, mesh_spv, frag_spv, color_format)?;
        self.graphics_pipelines.insert(pipeline_hash, pipe);
        Ok(true)
    }

    /// Number of native Vulkan graphics/mesh `VkPipeline`s compiled and resident on the GPU.
    pub fn compiled_graphics_pipeline_count(&self) -> usize {
        self.graphics_pipelines.len()
    }

    /// Convenience wrapper compiling a Vertex + Fragment pipeline targeting `R8G8B8A8_UNORM`.
    pub fn cache_graphics_vs_ps_rgba8(
        &mut self,
        pipeline_hash: u64,
        vert_spv: &[u32],
        frag_spv: &[u32],
    ) -> Result<bool, VkError> {
        self.cache_graphics_vs_ps(pipeline_hash, vert_spv, frag_spv, vk::Format::R8G8B8A8_UNORM)
    }

    /// Convenience wrapper compiling a Mesh (`VK_EXT_mesh_shader`) + Fragment pipeline targeting `R8G8B8A8_UNORM`.
    pub fn cache_graphics_ms_ps_rgba8(
        &mut self,
        pipeline_hash: u64,
        mesh_spv: &[u32],
        frag_spv: &[u32],
    ) -> Result<bool, VkError> {
        self.cache_graphics_ms_ps(pipeline_hash, mesh_spv, frag_spv, vk::Format::R8G8B8A8_UNORM)
    }

    /// Records and submits a fused batch of compute dispatches in a **single** command
    /// buffer on the dedicated Async Compute queue, with coalesced `Synchronization2` barriers.
    pub fn submit_async_compute_batch(
        &mut self,
        jobs: &[ComputeDispatchJob],
        wait_timeline: Option<u64>,
    ) -> Result<u64, VkError> {
        let cmd = self.compute_ring.begin()?;
        let mut barriers = BarrierBatch::new();

        for job in jobs {
            let pipe = self.compute_pipelines.get(&job.shader_hash).ok_or_else(|| {
                VkError::Shader(format!("shader {:#x} not compiled", job.shader_hash))
            })?;
            let src = self
                .guest_buffers
                .get(&job.src_guest_va)
                .ok_or_else(|| VkError::Shader(format!("unmapped src VA {:#x}", job.src_guest_va)))?;
            let dst = self
                .guest_buffers
                .get(&job.dst_guest_va)
                .ok_or_else(|| VkError::Shader(format!("unmapped dst VA {:#x}", job.dst_guest_va)))?;

            let args = ComputePushArgs {
                src_va: src.gpu_va,
                dst_va: dst.gpu_va,
                count: job.count,
                flags: 0,
            };
            pipe.record_dispatch(cmd, &args, job.group_x, job.group_y, job.group_z);

            if job.barrier_after {
                barriers.push_compute_rw_barrier();
                barriers.flush(&self.ctx.device, cmd);
            }
        }

        barriers.push_compute_to_host_barrier();
        barriers.flush(&self.ctx.device, cmd);
        self.compute_ring.submit(wait_timeline)
    }

    /// Dispatches the GPU Async-Compute `64KB_D` texture detiler on Queue Family 2.
    pub fn detile_64kb_d_async(
        &mut self,
        src_guest_va: u64,
        dst_guest_va: u64,
        width: u32,
        height: u32,
    ) -> Result<u64, VkError> {
        let src = self
            .guest_buffers
            .get(&src_guest_va)
            .ok_or_else(|| VkError::Shader(format!("unmapped src VA {:#x}", src_guest_va)))?;
        let dst = self
            .guest_buffers
            .get(&dst_guest_va)
            .ok_or_else(|| VkError::Shader(format!("unmapped dst VA {:#x}", dst_guest_va)))?;

        let cmd = self.compute_ring.begin()?;
        let args = DetilePushArgs {
            src_va: src.gpu_va,
            dst_va: dst.gpu_va,
            width,
            height,
            tiles_per_row: (width + 127) / 128,
            _pad: 0,
        };
        self.detile_64kb_d
            .record_dispatch(cmd, &args, (width + 15) / 16, (height + 15) / 16, 1);
        let mut barriers = BarrierBatch::new();
        barriers.push_compute_to_host_barrier();
        barriers.flush(&self.ctx.device, cmd);
        self.compute_ring.submit(None)
    }

    pub fn wait(&self, timeline_val: u64) -> Result<(), VkError> {
        self.compute_ring.wait(timeline_val, u64::MAX)
    }

    /// Detiles an Xbox `64KB_D` 32bpp (`width × height`) texture directly on the RTX 5070
    /// Async Compute queue using ReBAR VRAM (zero staging heaps).
    ///
    /// Returns `Ok(true)` if detiled on the GPU, or `Ok(false)` if the texture exceeds
    /// the current ReBAR scratch budget (caller falls back to CPU).
    pub fn detile_64kb_d_32bpp(
        &mut self,
        swizzled_src: &[u8],
        linear_dst: &mut [u8],
        width: u32,
        height: u32,
    ) -> Result<bool, VkError> {
        let bytes = (width as usize * height as usize * 4) as u64;
        if swizzled_src.len() as u64 != bytes
            || linear_dst.len() as u64 != bytes
            || bytes * 2 + 4096 > self.rebar.capacity
        {
            return Ok(false);
        }

        // Reuse ReBAR scratch arena from offset 0 (synchronized via timeline semaphore below).
        self.rebar.reset();
        let mut src = self.rebar.alloc(bytes, 4096)?;
        let dst = self.rebar.alloc(bytes, 4096)?;
        unsafe {
            src.as_slice_mut::<u8>(swizzled_src.len())
                .copy_from_slice(swizzled_src);
        }

        let cmd = self.compute_ring.begin()?;
        let args = DetilePushArgs {
            src_va: src.gpu_va,
            dst_va: dst.gpu_va,
            width,
            height,
            tiles_per_row: (width + 127) / 128,
            _pad: 0,
        };
        self.detile_64kb_d
            .record_dispatch(cmd, &args, (width + 15) / 16, (height + 15) / 16, 1);
        let mut barriers = BarrierBatch::new();
        barriers.push_compute_to_host_barrier();
        barriers.flush(&self.ctx.device, cmd);
        let done = self.compute_ring.submit(None)?;
        self.wait(done)?;

        unsafe {
            linear_dst.copy_from_slice(dst.as_slice::<u8>(linear_dst.len()));
        }
        Ok(true)
    }
}
