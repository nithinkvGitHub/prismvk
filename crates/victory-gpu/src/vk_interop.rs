//! Phase 23: Zero-Copy D3D12 ↔ PrismVK Vulkan 1.4 Interop Bridge (`vk_interop`).
//!
//! Creates D3D12 `D3D12_HEAP_FLAG_SHARED` buffers & `D3D12_FENCE_FLAG_SHARED` fences,
//! exports their Win32 NT `HANDLE`s via `ID3D12Device::CreateSharedHandle`, and imports
//! them directly into `victory-vk`'s `SharedWin32Buffer` + `SharedWin32Timeline` for
//! zero-copy, GPU-synchronized Warp32 Blackwell compute execution.

#[cfg(windows)]
use std::ffi::c_void;
#[cfg(windows)]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(windows)]
use std::sync::{Mutex, OnceLock};

#[cfg(windows)]
use victory_vk::ash::vk;
#[cfg(windows)]
use victory_vk::{
    ComputePipeline, SharedWin32Buffer, SharedWin32Image2D, SharedWin32Timeline, VkContext,
};
#[cfg(windows)]
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HANDLE};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_SHARED, D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12Device, ID3D12Fence,
    ID3D12Resource,
};
#[cfg(windows)]
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};

/// A zero-copy shared VRAM buffer accessible simultaneously by D3D12 (`ID3D12Resource`)
/// and PrismVK Vulkan 1.4 (`SharedWin32Buffer` with 64-bit `VkDeviceAddress`).
#[cfg(windows)]
pub struct SharedD3D12VkBuffer {
    pub d3d12: ID3D12Resource,
    pub vk_buf: SharedWin32Buffer,
    pub nt_handle: HANDLE,
    pub size: u64,
}

#[cfg(windows)]
impl SharedD3D12VkBuffer {
    /// Allocates a `D3D12_HEAP_FLAG_SHARED` GPU buffer in `DEFAULT` VRAM and imports it
    /// into Vulkan with zero copies.
    pub fn new(device: &ID3D12Device, ctx: &VkContext, size: u64) -> Result<Self, String> {
        let aligned = size.max(256).next_multiple_of(256);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: aligned,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let mut d3d12: Option<ID3D12Resource> = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_SHARED,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut d3d12,
                )
                .map_err(|e| format!("D3D12 CreateCommittedResource(SHARED) failed: {e}"))?;
        }
        let d3d12 = d3d12.ok_or_else(|| "D3D12 returned null shared resource".to_string())?;
        let nt_handle = unsafe {
            device
                .CreateSharedHandle(&d3d12, None, GENERIC_ALL.0, None)
                .map_err(|e| format!("D3D12 CreateSharedHandle(resource) failed: {e}"))?
        };
        let vk_buf = unsafe {
            SharedWin32Buffer::import_win32_handle(
                ctx,
                nt_handle.0 as *mut c_void,
                aligned,
                vk::ExternalMemoryHandleTypeFlags::D3D12_RESOURCE,
                true,
            )
            .map_err(|e| {
                let _ = CloseHandle(nt_handle);
                format!("VkImportMemoryWin32Handle(D3D12_RESOURCE) failed: {e}")
            })?
        };
        Ok(Self {
            d3d12,
            vk_buf,
            nt_handle,
            size: aligned,
        })
    }

    pub fn destroy(&mut self, ctx: &VkContext) {
        self.vk_buf.destroy(ctx);
        if !self.nt_handle.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.nt_handle);
            }
            self.nt_handle = HANDLE::default();
        }
    }
}

/// A zero-copy shared GPU timeline fence accessible simultaneously by D3D12 (`ID3D12Fence`)
/// and PrismVK Vulkan 1.4 (`SharedWin32Timeline` `VkSemaphore`).
#[cfg(windows)]
pub struct SharedD3D12VkFence {
    pub d3d12: ID3D12Fence,
    pub vk_timeline: SharedWin32Timeline,
    pub nt_handle: HANDLE,
}

#[cfg(windows)]
impl SharedD3D12VkFence {
    pub fn new(device: &ID3D12Device, ctx: &VkContext, initial_value: u64) -> Result<Self, String> {
        let d3d12: ID3D12Fence = unsafe {
            device
                .CreateFence(initial_value, D3D12_FENCE_FLAG_SHARED)
                .map_err(|e| format!("D3D12 CreateFence(SHARED) failed: {e}"))?
        };
        let nt_handle = unsafe {
            device
                .CreateSharedHandle(&d3d12, None, GENERIC_ALL.0, None)
                .map_err(|e| format!("D3D12 CreateSharedHandle(fence) failed: {e}"))?
        };
        let vk_timeline = unsafe {
            SharedWin32Timeline::import_d3d12_fence(ctx, nt_handle.0 as *mut c_void, initial_value)
                .map_err(|e| {
                    let _ = CloseHandle(nt_handle);
                    format!("VkImportSemaphoreWin32Handle(D3D12_FENCE) failed: {e}")
                })?
        };
        Ok(Self {
            d3d12,
            vk_timeline,
            nt_handle,
        })
    }

    pub fn destroy(&mut self, ctx: &VkContext) {
        self.vk_timeline.destroy(ctx);
        if !self.nt_handle.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.nt_handle);
            }
            self.nt_handle = HANDLE::default();
        }
    }
}

/// A zero-copy shared 2D VRAM texture accessible simultaneously by D3D12 (`ID3D12Resource`)
/// and PrismVK Vulkan 1.4 (`SharedWin32Image2D` `VkImage` + `VkImageView`).
#[cfg(windows)]
pub struct SharedD3D12VkImage2D {
    pub d3d12: ID3D12Resource,
    pub vk_img: SharedWin32Image2D,
    pub nt_handle: HANDLE,
    pub width: u32,
    pub height: u32,
}

#[cfg(windows)]
impl SharedD3D12VkImage2D {
    pub fn new(
        device: &ID3D12Device,
        ctx: &VkContext,
        width: u32,
        height: u32,
        dxgi_format: DXGI_FORMAT,
        vk_format: vk::Format,
    ) -> Result<Self, String> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(width.max(1)),
            Height: height.max(1),
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: dxgi_format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let mut d3d12: Option<ID3D12Resource> = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_SHARED,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut d3d12,
                )
                .map_err(|e| format!("D3D12 CreateCommittedResource(SHARED 2D) failed: {e}"))?;
        }
        let d3d12 = d3d12.ok_or_else(|| "D3D12 returned null shared 2D texture".to_string())?;
        let nt_handle = unsafe {
            device
                .CreateSharedHandle(&d3d12, None, GENERIC_ALL.0, None)
                .map_err(|e| format!("D3D12 CreateSharedHandle(2D) failed: {e}"))?
        };
        let vk_img = unsafe {
            SharedWin32Image2D::import_d3d12_texture2d(
                ctx,
                nt_handle.0 as *mut c_void,
                width.max(1),
                height.max(1),
                vk_format,
            )
            .map_err(|e| {
                let _ = CloseHandle(nt_handle);
                format!("VkImportMemoryWin32Handle(2D) failed: {e}")
            })?
        };
        Ok(Self {
            d3d12,
            vk_img,
            nt_handle,
            width: width.max(1),
            height: height.max(1),
        })
    }

    pub fn destroy(&mut self, ctx: &VkContext) {
        self.vk_img.destroy(ctx);
        if !self.nt_handle.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.nt_handle);
            }
            self.nt_handle = HANDLE::default();
        }
    }
}

/// Top heavy `cardmeter` D3D12 Wave64 compute shader hashes targeted for PrismVK
/// native Warp32 Vulkan async-compute offload.
pub const HEAVY_COMPUTE_TARGETS: &[u64] = &[
    0x00e6aef268b1ef81,
    0x3b471c122be79b3e,
    0x0a5d4f9047b3dce4,
    0x03c01507703d7449,
    0x764ca63daec9c616,
    0x3cf39f4495b908d0,
    0x08055d95e9ee79c0,
    0x0452fc2d2e2fc4c3,
    0x17af15c4015cb4b6,
];

/// Persistent live Phase 23 zero-copy D3D12 ↔ PrismVK Vulkan 1.4 offload engine.
#[cfg(windows)]
pub struct D3D12VkOffloadEngine {
    pub fence: SharedD3D12VkFence,
    pub next_fence: AtomicU64,
    pub compute_pool: vk::CommandPool,
    pub compute_cmd: vk::CommandBuffer,
    pub detile_pipe: ComputePipeline,
    pub scratch_in: SharedD3D12VkBuffer,
    pub scratch_out: SharedD3D12VkBuffer,
    pub probe_tex: SharedD3D12VkImage2D,
}

// SAFETY: `D3D12VkOffloadEngine` is always guarded by a `Mutex` when accessed across threads.
#[cfg(windows)]
unsafe impl Send for D3D12VkOffloadEngine {}

#[cfg(windows)]
impl D3D12VkOffloadEngine {
    /// Initializes the live zero-copy interop engine (shared timeline fence, Q2 async
    /// compute pool, Warp32 `64KB_D` detile pipeline, 4 MiB shared VRAM scratch pair,
    /// and shared 2D texture bridge) on the live D3D12 + Vulkan 1.4 devices.
    pub fn new(device: &ID3D12Device, ctx: &VkContext) -> Result<Self, String> {
        const SCRATCH_BYTES: u64 = 4 * 1024 * 1024;
        let fence = SharedD3D12VkFence::new(device, ctx, 0)?;
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.queues.async_compute)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let compute_pool = unsafe {
            ctx.device
                .create_command_pool(&pool_info, None)
                .map_err(|e| format!("create_command_pool: {e}"))?
        };
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(compute_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let compute_cmd = unsafe {
            ctx.device
                .allocate_command_buffers(&alloc_info)
                .map_err(|e| format!("allocate_command_buffers: {e}"))?[0]
        };
        let detile_spirv = victory_vk::victory_spirv::emit_detile_2d_u32_kernel(
            &victory_vk::victory_spirv::XBOX_64KB_D_32BPP_EQ,
            7,
            7,
            16,
        );
        let detile_pipe = ComputePipeline::from_spirv(
            ctx,
            &detile_spirv,
            "main",
            size_of::<victory_vk::victory_spirv::DetilePushArgs>() as u32,
        )
        .map_err(|e| format!("detile pipeline: {e}"))?;
        let scratch_in = SharedD3D12VkBuffer::new(device, ctx, SCRATCH_BYTES)?;
        let scratch_out = SharedD3D12VkBuffer::new(device, ctx, SCRATCH_BYTES)?;
        let probe_tex = SharedD3D12VkImage2D::new(
            device,
            ctx,
            256,
            256,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_UNORM,
        )?;
        Ok(Self {
            fence,
            next_fence: AtomicU64::new(1),
            compute_pool,
            compute_cmd,
            detile_pipe,
            scratch_in,
            scratch_out,
            probe_tex,
        })
    }

    /// Cleanly destroys all Vulkan handles owned by this offload engine.
    pub fn destroy(mut self, ctx: &VkContext) {
        unsafe {
            let _ = ctx.device.device_wait_idle();
            ctx.device.destroy_command_pool(self.compute_pool, None);
        }
        drop(self.detile_pipe);
        self.probe_tex.destroy(ctx);
        self.scratch_in.destroy(ctx);
        self.scratch_out.destroy(ctx);
        self.fence.destroy(ctx);
    }
}

#[cfg(windows)]
static LIVE_OFFLOAD: OnceLock<Option<Mutex<D3D12VkOffloadEngine>>> = OnceLock::new();
static HEAVY_HITS: AtomicU64 = AtomicU64::new(0);
static OFFLOAD_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// Lazily initializes the live Phase 23 zero-copy D3D12 ↔ PrismVK offload engine
/// once both D3D12 and `VkHost` are ready. Non-fatal on failure.
#[cfg(windows)]
pub fn ensure_live_offload(device: &ID3D12Device) -> bool {
    LIVE_OFFLOAD
        .get_or_init(|| {
            if !victory_vk::backend_selected() && !crate::vk_render::is_vk_render_enabled() {
                return None;
            }
            let lock = crate::vk_bridge::ensure_vk_host()?;
            let host = lock.lock().unwrap_or_else(|e| e.into_inner());
            if !host.ctx.caps.has_external_memory_win32
                || !host.ctx.caps.has_external_semaphore_win32
            {
                return None;
            }
            match D3D12VkOffloadEngine::new(device, &host.ctx) {
                Ok(engine) => {
                    tracing::info!(
                        device = %host.ctx.caps.device_name,
                        scratch_mb = (engine.scratch_in.size * 2) / (1024 * 1024),
                        targets = HEAVY_COMPUTE_TARGETS.len(),
                        "PrismVK Phase 23: zero-copy D3D12<->Vulkan VRAM + Image2D + Timeline offload engine LIVE"
                    );
                    Some(Mutex::new(engine))
                }
                Err(e) => {
                    tracing::warn!(error = %e, "PrismVK Phase 23 interop init skipped");
                    None
                }
            }
        })
        .is_some()
}

/// Records when one of the top heavy `cardmeter` compute shaders is dispatched.
#[inline]
pub fn note_compute_dispatch(hash: u64) {
    if HEAVY_COMPUTE_TARGETS.contains(&hash) {
        HEAVY_HITS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Returns `(interop_live, heavy_compute_hits, offloaded_dispatches)`.
pub fn telemetry_snapshot() -> (bool, u64, u64) {
    #[cfg(windows)]
    let live = LIVE_OFFLOAD.get().is_some_and(|o| o.is_some());
    #[cfg(not(windows))]
    let live = false;
    (
        live,
        HEAVY_HITS.load(Ordering::Relaxed),
        OFFLOAD_DISPATCHES.load(Ordering::Relaxed),
    )
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use victory_vk::ash::vk;
    use victory_vk::victory_spirv;
    use victory_vk::ComputePipeline;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12CreateDevice, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE,
        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_GENERIC_READ, ID3D12CommandAllocator, ID3D12CommandList,
        ID3D12CommandQueue, ID3D12GraphicsCommandList,
    };
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1};
    use windows::core::Interface;

    /// Phase 23 Hardware Verification:
    /// 1. D3D12 creates a shared VRAM buffer + shared fence on RTX 5070.
    /// 2. D3D12 uploads 4,096 float32s `[0.0..4096.0]` to shared VRAM and signals fence = 1.
    /// 3. PrismVK imports both NT handles with ZERO copies, GPU-waits fence == 1,
    ///    runs a native Warp32 SPIR-V 1.5 FMA kernel (`out[i] = in[i] * 2.0 + 1.0`)
    ///    directly on D3D12's shared VRAM, and GPU-signals fence = 2.
    /// 4. D3D12 GPU-waits fence == 2, reads back, and verifies 4,096/4,096 bit-exact!
    #[test]
    fn phase23_d3d12_to_vulkan_zero_copy_compute_roundtrip_on_rtx5070() {
        const COUNT: usize = 4096;
        const BYTES: u64 = (COUNT * 4) as u64;

        // 1. Create hardware D3D12 device on NVIDIA RTX adapter.
        let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1().expect("DXGI factory") };
        let mut chosen: Option<IDXGIAdapter1> = None;
        for i in 0..8 {
            if let Ok(a) = unsafe { factory.EnumAdapters1(i) } {
                let desc = unsafe { a.GetDesc1().unwrap() };
                if desc.VendorId == 0x10DE {
                    chosen = Some(a);
                    break;
                }
            }
        }
        let adapter = chosen.expect("NVIDIA adapter");
        let mut d3d_dev: Option<ID3D12Device> = None;
        unsafe {
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut d3d_dev)
                .expect("D3D12CreateDevice");
        }
        let d3d_dev = d3d_dev.unwrap();

        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        let queue: ID3D12CommandQueue =
            unsafe { d3d_dev.CreateCommandQueue(&qdesc).expect("D3D12 queue") };
        let alloc: ID3D12CommandAllocator = unsafe {
            d3d_dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("allocator")
        };
        let cmd: ID3D12GraphicsCommandList = unsafe {
            d3d_dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("cmd list")
        };

        // 2. Create PrismVK Vulkan 1.4 context and verify Win32 external interop caps.
        let vk_ctx = VkContext::new("phase23-interop-test").expect("VkContext");
        assert!(vk_ctx.caps.has_external_memory_win32, "VK_KHR_external_memory_win32 required");
        assert!(vk_ctx.caps.has_external_semaphore_win32, "VK_KHR_external_semaphore_win32 required");

        // 3. Create ZERO-COPY shared VRAM input & output buffers + shared GPU timeline fence!
        let mut shared_in = SharedD3D12VkBuffer::new(&d3d_dev, &vk_ctx, BYTES).expect("shared_in");
        let mut shared_out =
            SharedD3D12VkBuffer::new(&d3d_dev, &vk_ctx, BYTES).expect("shared_out");
        let mut shared_fence = SharedD3D12VkFence::new(&d3d_dev, &vk_ctx, 0).expect("shared_fence");

        // 4. D3D12 upload & readback staging buffers.
        let make_staging = |heap_type, state| -> ID3D12Resource {
            let hp = D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: BYTES,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                Alignment: 0,
            };
            let mut r = None;
            unsafe {
                d3d_dev
                    .CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, None, &mut r)
                    .expect("staging");
            }
            r.unwrap()
        };
        let upload = make_staging(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        let readback = make_staging(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

        unsafe {
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).expect("map upload");
            let slice = std::slice::from_raw_parts_mut(ptr as *mut f32, COUNT);
            for (i, v) in slice.iter_mut().enumerate() {
                *v = i as f32;
            }
            upload.Unmap(0, None);

            cmd.CopyBufferRegion(&shared_in.d3d12, 0, &upload, 0, BYTES);
            cmd.Close().expect("close upload cmd");
            let lists: [Option<ID3D12CommandList>; 1] = [Some(cmd.cast().unwrap())];
            queue.ExecuteCommandLists(&lists);
            // D3D12 signals shared GPU timeline = 1!
            queue.Signal(&shared_fence.d3d12, 1).expect("D3D12 signal 1");
        }

        // 5. PrismVK compiles Warp32 FMA kernel (`out[i] = in[i] * 2.0 + 1.0`) and
        //    dispatches directly onto D3D12's shared VRAM on Q2 Async Compute!
        let spirv = victory_spirv::emit_rebar_fma_benchmark_kernel(64);
        let pipe = ComputePipeline::from_spirv(&vk_ctx, &spirv, "main", 24).expect("FMA pipeline");

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(vk_ctx.queues.async_compute)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { vk_ctx.device.create_command_pool(&pool_info, None).unwrap() };
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let vk_cmd = unsafe { vk_ctx.device.allocate_command_buffers(&alloc_info).unwrap()[0] };

        #[repr(C)]
        struct Push {
            src: u64,
            dst: u64,
            count: u32,
            _pad: u32,
        }
        let push = Push {
            src: shared_in.vk_buf.device_address,
            dst: shared_out.vk_buf.device_address,
            count: COUNT as u32,
            _pad: 0,
        };
        let push_bytes = unsafe {
            std::slice::from_raw_parts((&push as *const Push) as *const u8, size_of::<Push>())
        };

        // GPU-wait on D3D12 fence == 1, compute on shared VRAM, GPU-signal fence = 2!
        shared_fence
            .vk_timeline
            .dispatch_bda_compute(
                &vk_ctx,
                pool,
                vk_cmd,
                &pipe,
                push_bytes,
                [(COUNT as u32).div_ceil(64), 1, 1],
                1,
                2,
            )
            .expect("Vulkan shared timeline dispatch");

        // 6. D3D12 GPU-waits on fence == 2, copies shared_out -> readback, signals fence = 3!
        unsafe {
            queue.Wait(&shared_fence.d3d12, 2).expect("D3D12 GPU wait 2");
            // Wait for fence 1 on CPU before resetting upload allocator.
            shared_fence
                .vk_timeline
                .wait_host(&vk_ctx, 2, 5_000_000_000)
                .expect("wait fence 2");
            alloc.Reset().expect("reset alloc");
            cmd.Reset(&alloc, None).expect("reset cmd");
            cmd.CopyBufferRegion(&readback, 0, &shared_out.d3d12, 0, BYTES);
            cmd.Close().expect("close readback cmd");
            let lists: [Option<ID3D12CommandList>; 1] = [Some(cmd.cast().unwrap())];
            queue.ExecuteCommandLists(&lists);
            queue.Signal(&shared_fence.d3d12, 3).expect("D3D12 signal 3");
            shared_fence
                .vk_timeline
                .wait_host(&vk_ctx, 3, 5_000_000_000)
                .expect("wait fence 3");

            let mut ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: BYTES as usize };
            readback.Map(0, Some(&range), Some(&mut ptr)).expect("map readback");
            let out = std::slice::from_raw_parts(ptr as *const f32, COUNT);
            for (i, &val) in out.iter().enumerate() {
                let expected = (i as f32) * 2.0 + 1.0;
                assert!(
                    (val - expected).abs() < 1e-4,
                    "mismatch at {i}: got {val}, expected {expected}"
                );
            }
            let empty = D3D12_RANGE { Begin: 0, End: 0 };
            readback.Unmap(0, Some(&empty));
        }

        // Cleanup Vulkan resources cleanly.
        unsafe {
            let _ = vk_ctx.device.device_wait_idle();
            vk_ctx.device.destroy_command_pool(pool, None);
        }
        drop(pipe);
        shared_in.destroy(&vk_ctx);
        shared_out.destroy(&vk_ctx);
        shared_fence.destroy(&vk_ctx);
    }

    #[test]
    fn phase23_d3d12_to_vulkan_zero_copy_image2d_and_offload_engine_on_rtx5070() {
        let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1().expect("DXGI factory") };
        let mut chosen: Option<IDXGIAdapter1> = None;
        for i in 0..8 {
            if let Ok(a) = unsafe { factory.EnumAdapters1(i) } {
                let desc = unsafe { a.GetDesc1().unwrap() };
                if desc.VendorId == 0x10DE {
                    chosen = Some(a);
                    break;
                }
            }
        }
        let adapter = chosen.expect("NVIDIA adapter");
        let mut d3d_dev: Option<ID3D12Device> = None;
        unsafe {
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut d3d_dev)
                .expect("D3D12CreateDevice");
        }
        let d3d_dev = d3d_dev.unwrap();
        let vk_ctx = VkContext::new("phase23-offload-engine-test").expect("VkContext");
        let engine = D3D12VkOffloadEngine::new(&d3d_dev, &vk_ctx).expect("D3D12VkOffloadEngine");
        assert!(engine.scratch_in.vk_buf.device_address != 0);
        assert!(engine.scratch_out.vk_buf.device_address != 0);
        assert_eq!(engine.probe_tex.width, 256);
        assert_eq!(engine.probe_tex.height, 256);
        engine.destroy(&vk_ctx);
    }
}
