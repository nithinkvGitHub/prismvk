//! Phase 23: Zero-Copy D3D12 ↔ PrismVK Vulkan 1.4 Interop Bridge (`vk_interop`).
//!
//! Creates D3D12 `D3D12_HEAP_FLAG_SHARED` buffers & `D3D12_FENCE_FLAG_SHARED` fences,
//! exports their Win32 NT `HANDLE`s via `ID3D12Device::CreateSharedHandle`, and imports
//! them directly into `victory-vk`'s `SharedWin32Buffer` + `SharedWin32Timeline` for
//! zero-copy, GPU-synchronized Warp32 Blackwell compute execution.

#[cfg(windows)]
use std::ffi::c_void;

#[cfg(windows)]
use victory_vk::ash::vk;
#[cfg(windows)]
use victory_vk::{SharedWin32Buffer, SharedWin32Timeline, VkContext};
#[cfg(windows)]
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HANDLE};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_SHARED, D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12Fence,
    ID3D12Resource,
};
#[cfg(windows)]
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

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
}
