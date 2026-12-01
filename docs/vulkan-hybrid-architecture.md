# Hybrid Vulkan 1.4 + Direct RDNA2→SPIR-V Architecture

This document defines the clean-slate GPU and shader engine (`victory-vk` + `victory-spirv`) built on branch `vk-hybrid` to replace the D3D12 + DXIL + shadow-copy bottleneck while reusing the existing OS, PE loader, XMem, audio, and input crates.

## Measured Baseline Bottlenecks (D3D12 on RTX 5070 + i5-13600KF)
- **GPU**: `39.7–46.7 ms` in city driving across `216–238` separate D3D12 command lists/frame (`18–25 FPS`), even with RT off.
- **CPU**: `24.6–31.8 ms` submit prep (`10.9 ms` shadow refreshes, `4.1 ms` `GetWriteWatch`, `2.9 ms` descriptor heap sync) + `8.0–8.8 ms` resetting D3D12 lists post-submit.
- **Memory**: `9.3–10.8 GB` VRAM + `6.0 GB` shared system RAM due to duplicate host/GPU shadow copies.

## Five Architectural Pillars

1. **Direct ReBAR Unified Memory (`victory-vk::rebar`)**
   - Uses Vulkan 1.4 `MEMORY_PROPERTY_DEVICE_LOCAL_BIT | HOST_VISIBLE_BIT | HOST_COHERENT_BIT` (full `11.66 GiB` ReBAR VRAM heap on RTX 5070) with `VK_KHR_buffer_device_address` (`u64` GPU pointers).
   - Eliminates host shadow copies, `GetWriteWatch`, and staging upload lists.

2. **Direct RDNA2 SSA IR → Native Warp32 SPIR-V 1.6 (`victory-spirv`)**
   - Consumes `victory_shader::ir::Program` directly, bypassing DXIL.
   - Emits SPIR-V 1.6 with `PhysicalStorageBuffer64`, `SubgroupSize 32` (native NVIDIA Warp32), and `Restrict`/`NonWritable` alias decorations so `ptxas` keeps L1 hot.
   - Zero per-sample UAV instrumentation writes.

3. **Multi-Queue Async Compute + Barrier Coalescer (`victory-vk::queues`, `victory-vk::cmd`)**
   - Dedicated Graphics (Family 0), Async Compute (Family 2), and DMA/Sparse Transfer (Family 1) queues synchronized with `VkSemaphore` timelines.
   - Persistent command buffer rings + `VK_KHR_synchronization2` hazard-coalescing barriers eliminate D3D12's `8 ms/frame` list-reset overhead.

4. **64 KB Sparse Virtual Texture Pool (`victory-vk::sparse`)**
   - `VK_IMAGE_CREATE_SPARSE_BINDING_BIT | SPARSE_RESIDENCY_BIT` mapped at `64 KB` tile granularity (1-to-1 with Xbox `64KB_D` swizzle tiles), with GPU async-compute detiling.

5. **Native `VK_KHR_ray_query` + Persistent BLAS Cache (Phase 3)**
   - Once raster/compute frame time drops below `20 ms`, lifts ray queries directly to `SPV_KHR_ray_query` on the RTX 5070 RT cores.
