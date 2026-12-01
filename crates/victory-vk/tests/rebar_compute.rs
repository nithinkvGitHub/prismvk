//! End-to-end hardware verification tests for `victory-vk` + `victory-spirv` on RTX 5070.

use std::time::Instant;

use ash::vk;
use victory_spirv::{
    ComputeKernelConfig, compile_rdna2_compute, emit_rebar_fma_benchmark_kernel,
};
use victory_vk::pipeline::ComputePushArgs;
use victory_vk::{BarrierBatch, CommandRing, ComputePipeline, RebarArena, SparseTexturePool, VkContext};

#[test]
fn rtx5070_rebar_async_compute_fma_1m_elements() {
    let ctx = VkContext::new("victory-vk-rebar-test").expect("Vulkan 1.4 context");
    println!(
        "GPU: {} | Warp={} | ReBAR={} MiB | DedicatedCompute={} | DedicatedTransfer={} | DescBuf={} | Mesh={} | RayQuery={}",
        ctx.caps.device_name,
        ctx.caps.subgroup_size,
        ctx.memory.rebar_heap_bytes / (1024 * 1024),
        ctx.queues.has_dedicated_compute,
        ctx.queues.has_dedicated_transfer,
        ctx.caps.has_descriptor_buffer,
        ctx.caps.has_mesh_shader,
        ctx.caps.has_ray_query,
    );

    assert!(ctx.memory.rebar_heap_bytes >= 256 * 1024 * 1024);

    // 1. Allocate 32 MiB directly in ReBAR VRAM (zero shadow copies).
    let arena = RebarArena::new(&ctx, 32 * 1024 * 1024).expect("ReBAR arena");
    let count: usize = 1_048_576; // 4 MiB of f32
    let bytes = (count * std::mem::size_of::<f32>()) as u64;
    let mut src = arena.alloc(bytes, 256).expect("src alloc");
    let dst = arena.alloc(bytes, 256).expect("dst alloc");

    unsafe {
        let s = src.as_slice_mut::<f32>(count);
        for (i, slot) in s.iter_mut().enumerate() {
            *slot = (i as f32) * 0.25;
        }
    }

    // 2. Compile Warp32 PhysicalStorageBuffer64 SPIR-V kernel.
    let spirv = emit_rebar_fma_benchmark_kernel(64);
    let pipe = ComputePipeline::from_spirv(
        &ctx,
        &spirv,
        "main",
        std::mem::size_of::<ComputePushArgs>() as u32,
    )
    .expect("compile SPIR-V pipeline");

    // 3. Dispatch on dedicated Async Compute queue with Timeline Semaphore.
    let mut ring = CommandRing::new(&ctx, ctx.queues.async_compute, ctx.compute_queue, 3)
        .expect("async compute command ring");

    let t0 = Instant::now();
    let cmd = ring.begin().expect("begin cmd");
    let args = ComputePushArgs {
        src_va: src.gpu_va,
        dst_va: dst.gpu_va,
        count: count as u32,
        flags: 0,
    };
    pipe.record_dispatch(cmd, &args, (count as u32 + 63) / 64, 1, 1);
    let mut barriers = BarrierBatch::new();
    barriers.push_compute_to_host_barrier();
    barriers.flush(&ctx.device, cmd);

    let done_val = ring.submit(None).expect("submit async compute");
    ctx.wait_timeline(done_val, u64::MAX).expect("wait timeline");
    let elapsed_us = t0.elapsed().as_micros();
    println!("ReBAR zero-copy Async Compute 1M FMA: {elapsed_us} us");

    // 4. Verify directly from ReBAR VRAM (zero readback copy!).
    unsafe {
        let out = dst.as_slice::<f32>(count);
        for i in [0usize, 1, 31, 32, 1023, 65535, count - 1] {
            let expected = (i as f32) * 0.25 * 2.0 + 1.0;
            assert!(
                (out[i] - expected).abs() < 1e-5,
                "mismatch at {i}: got {}, expected {expected}",
                out[i]
            );
        }
    }
}

#[test]
fn rdna2_isa_to_spirv_executes_on_rtx5070_async_compute() {
    let ctx = VkContext::new("victory-vk-rdna2-test").expect("Vulkan 1.4 context");
    let arena = RebarArena::new(&ctx, 4 * 1024 * 1024).expect("ReBAR arena");

    // Real GFX10 RDNA2 machine code:
    //   v_add_f32_e32 v0, v0, v0   -> v0 = 2.0 * x
    //   v_add_f32_e32 v0, 1.0, v0  -> v0 = 2.0 * x + 1.0
    //   s_endpgm
    let add_self: u32 = (0x03 << 25) | (0 << 17) | (0 << 9) | 256;
    let add_one: u32 = (0x03 << 25) | (0 << 17) | (0 << 9) | 242;
    let endpgm: u32 = 0xbf81_0000;
    let mut rdna2_code = Vec::new();
    rdna2_code.extend_from_slice(&add_self.to_le_bytes());
    rdna2_code.extend_from_slice(&add_one.to_le_bytes());
    rdna2_code.extend_from_slice(&endpgm.to_le_bytes());

    let prog = victory_shader::ir::build(&rdna2_code, false, 4).expect("RDNA2 decode -> IR");
    let spirv = compile_rdna2_compute(&prog, ComputeKernelConfig::default())
        .expect("RDNA2 IR -> SPIR-V 1.5");

    let pipe = ComputePipeline::from_spirv(
        &ctx,
        &spirv,
        "main",
        std::mem::size_of::<ComputePushArgs>() as u32,
    )
    .expect("RTX 5070 SPIR-V pipeline creation");

    let count = 4096usize;
    let bytes = (count * 4) as u64;
    let mut src = arena.alloc(bytes, 256).expect("src");
    let dst = arena.alloc(bytes, 256).expect("dst");
    unsafe {
        let s = src.as_slice_mut::<f32>(count);
        for (i, v) in s.iter_mut().enumerate() {
            *v = (i as f32) - 100.0;
        }
    }

    let mut ring = CommandRing::new(&ctx, ctx.queues.async_compute, ctx.compute_queue, 2)
        .expect("ring");
    let cmd = ring.begin().expect("begin");
    let args = ComputePushArgs {
        src_va: src.gpu_va,
        dst_va: dst.gpu_va,
        count: count as u32,
        flags: 0,
    };
    pipe.record_dispatch(cmd, &args, (count as u32 + 63) / 64, 1, 1);
    let mut barriers = BarrierBatch::new();
    barriers.push_compute_to_host_barrier();
    barriers.flush(&ctx.device, cmd);
    let done = ring.submit(None).expect("submit");
    ctx.wait_timeline(done, u64::MAX).expect("wait");

    unsafe {
        let out = dst.as_slice::<f32>(count);
        for i in 0..count {
            let x = (i as f32) - 100.0;
            let expected = x + x + 1.0;
            assert_eq!(out[i].to_bits(), expected.to_bits(), "bit-exact mismatch at {i}");
        }
    }
    println!("RDNA2 ISA -> SPIR-V 1.5 -> RTX 5070 Async Compute: 4096/4096 bit-exact PASS!");
}

#[test]
fn sparse_64kb_virtual_texture_pool_binds_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-sparse-test").expect("Vulkan 1.4 context");
    let mut pool = SparseTexturePool::new(&ctx, 16).expect("16 MiB sparse tile pool");
    assert_eq!(pool.tile_count, 256);

    // Create a 4096x4096 sparse texture (0 bytes VRAM committed until tiles are bound!).
    let img = pool
        .create_sparse_image(4096, 4096, 1, vk::Format::R8G8B8A8_UNORM)
        .expect("4K sparse image");
    assert!(img.memory_requirements.size >= 64 * 1024 * 1024);

    let tile0 = pool.alloc_tile().expect("tile0");
    pool.bind_opaque_tile(ctx.transfer_queue, &img, 0, tile0)
        .expect("vkQueueBindSparse 64 KB tile");
    unsafe { ctx.device.queue_wait_idle(ctx.transfer_queue).expect("idle") };
    pool.free_tile(tile0);
    assert_eq!(pool.free_tile_count(), 256);
    println!("Sparse 64 KB virtual texture pool (4096x4096) bind PASS!");
}
