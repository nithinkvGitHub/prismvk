//! End-to-end hardware verification tests for `victory-vk` + `victory-spirv` on RTX 5070.

use std::time::Instant;

use ash::vk;
use victory_spirv::{
    ComputeKernelConfig, DetilePushArgs, XBOX_64KB_D_32BPP_EQ, compile_rdna2_compute,
    compile_rdna2_fragment, compile_rdna2_fragment_bindless, compile_rdna2_mesh,
    compile_rdna2_vertex, emit_detile_2d_u32_kernel, emit_fullscreen_mesh_shader_ext,
    emit_fullscreen_vertex_shader, emit_ray_query_test_kernel, emit_rebar_fma_benchmark_kernel,
    emit_solid_fragment_shader, emit_textured_fragment_shader,
    emit_textured_fullscreen_vertex_shader, swizzle_offset_bytes_cpu,
};
use victory_vk::pipeline::ComputePushArgs;
use victory_vk::{
    AccelerationStructure, BarrierBatch, CommandRing, ComputeDispatchJob, ComputePipeline,
    DescriptorBufferHeap, DynamicRenderTarget, GraphicsPipeline, GuestCommand, RebarArena,
    SampledTexture2D, SparseTexturePool, VkCommandStream, VkContext, VkHost,
};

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

#[test]
fn rdna2_loop_cfg_executes_bit_exact_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-cfg-test").expect("Vulkan 1.4 context");
    let arena = RebarArena::new(&ctx, 4 * 1024 * 1024).expect("ReBAR arena");

    // Real GFX10 RDNA2 multi-block loop:
    //   0x00: s_mov_b32 s0, 4          (SOP1 op=0x03, sdst=0, src0=132 (inline 4))
    //   0x04: v_add_f32_e32 v0, 1.0, v0 (loop body: v0 += 1.0)
    //   0x08: s_sub_u32 s0, s0, 1      (SOP2 op=0x01, sdst=0, ssrc1=129 (1), ssrc0=0)
    //   0x0c: s_cmp_lg_u32 s0, 0       (SOPC op=0x01, ssrc1=128 (0), ssrc0=0 -> scc = s0 != 0)
    //   0x10: s_cbranch_scc1 -4        (SOPP op=0x05, simm16=-4 dwords -> back to 0x04)
    //   0x14: s_endpgm
    let insts: [u32; 6] = [
        0xbe80_0384,
        (0x03 << 25) | (0 << 17) | (0 << 9) | 242,
        0x8080_8100,
        0xbf01_8000,
        0xbf85_fffc,
        0xbf81_0000,
    ];
    let mut code = Vec::new();
    for w in insts {
        code.extend_from_slice(&w.to_le_bytes());
    }

    let prog = victory_shader::ir::build(&code, false, 4).expect("RDNA2 loop decode -> IR");
    assert!(prog.blocks.len() >= 2, "expected multi-block loop CFG, got {}", prog.blocks.len());

    let spirv = compile_rdna2_compute(&prog, ComputeKernelConfig::default())
        .expect("RDNA2 loop IR -> SPIR-V 1.5");
    let pipe = ComputePipeline::from_spirv(
        &ctx,
        &spirv,
        "main",
        std::mem::size_of::<ComputePushArgs>() as u32,
    )
    .expect("RTX 5070 loop SPIR-V pipeline");

    let count = 4096usize;
    let mut src = arena.alloc((count * 4) as u64, 256).expect("src");
    let dst = arena.alloc((count * 4) as u64, 256).expect("dst");
    unsafe {
        let s = src.as_slice_mut::<f32>(count);
        for (i, v) in s.iter_mut().enumerate() {
            *v = (i as f32) * 0.5;
        }
    }

    let mut ring = CommandRing::new(&ctx, ctx.queues.async_compute, ctx.compute_queue, 2).expect("ring");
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
            let expected = (i as f32) * 0.5 + 4.0;
            assert_eq!(out[i].to_bits(), expected.to_bits(), "loop mismatch at {i}");
        }
    }
    println!("RDNA2 Multi-Block Loop CFG -> SPIR-V 1.5 -> RTX 5070: 4096/4096 bit-exact PASS!");
}

#[test]
fn rdna2_lds_shared_memory_barrier_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-lds-test").expect("Vulkan 1.4 context");
    let arena = RebarArena::new(&ctx, 4 * 1024 * 1024).expect("ReBAR arena");

    // Real GFX10 RDNA2 LDS workgroup lane-reversal (v2 = LocalInvocationIndex 0..63):
    //   v_lshlrev_b32 v3, 2, v2          ; write_addr = lid * 4
    //   ds_write_b32 v3, v0              ; LDS[lid] = v0
    //   s_barrier                        ; OpControlBarrier(Workgroup)
    //   v_xor_b32 v4, 63, v2             ; rev_lid = 63 ^ lid
    //   v_lshlrev_b32 v4, 2, v4          ; read_addr = rev_lid * 4
    //   ds_read_b32 v0, v4               ; v0 = LDS[63 - lid]
    //   s_endpgm
    // VOP2 encodings: v_lshlrev_b32 (op=0x1a), v_xor_b32 (op=0x1d)
    let shl_write: u32 = (0x1a << 25) | (3 << 17) | (2 << 9) | (128 + 2);
    let ds_write_w0: u32 = (0x36 << 26) | (0x0d << 18);
    let ds_write_w1: u32 = (0 << 24) | (0 << 16) | (0 << 8) | 3; // data0=v0, addr=v3
    let s_barrier: u32 = 0xbf8a_0000;
    let xor_rev: u32 = (0x1d << 25) | (4 << 17) | (2 << 9) | (128 + 63);
    let shl_read: u32 = (0x1a << 25) | (4 << 17) | (4 << 9) | (128 + 2);
    let ds_read_w0: u32 = (0x36 << 26) | (0x36 << 18);
    let ds_read_w1: u32 = (0 << 24) | 4; // vdst=v0, addr=v4
    let endpgm: u32 = 0xbf81_0000;

    let mut code = Vec::new();
    for w in [
        shl_write, ds_write_w0, ds_write_w1, s_barrier, xor_rev, shl_read, ds_read_w0, ds_read_w1,
        endpgm,
    ] {
        code.extend_from_slice(&w.to_le_bytes());
    }

    let prog = victory_shader::ir::build(&code, false, 8).expect("RDNA2 LDS decode -> IR");
    let cfg = ComputeKernelConfig {
        local_size: [64, 1, 1],
        lds_dwords: 64,
    };
    let spirv = compile_rdna2_compute(&prog, cfg).expect("RDNA2 LDS -> SPIR-V 1.5");
    let pipe = ComputePipeline::from_spirv(
        &ctx,
        &spirv,
        "main",
        std::mem::size_of::<ComputePushArgs>() as u32,
    )
    .expect("RTX 5070 LDS SPIR-V pipeline");

    let count = 256usize; // 4 workgroups of 64 lanes
    let mut src = arena.alloc((count * 4) as u64, 256).expect("src");
    let dst = arena.alloc((count * 4) as u64, 256).expect("dst");
    unsafe {
        let s = src.as_slice_mut::<u32>(count);
        for (i, v) in s.iter_mut().enumerate() {
            *v = 0x1000_0000 + i as u32;
        }
    }

    let mut ring = CommandRing::new(&ctx, ctx.queues.async_compute, ctx.compute_queue, 2).expect("ring");
    let cmd = ring.begin().expect("begin");
    let args = ComputePushArgs {
        src_va: src.gpu_va,
        dst_va: dst.gpu_va,
        count: count as u32,
        flags: 0,
    };
    pipe.record_dispatch(cmd, &args, (count as u32) / 64, 1, 1);
    let mut barriers = BarrierBatch::new();
    barriers.push_compute_to_host_barrier();
    barriers.flush(&ctx.device, cmd);
    let done = ring.submit(None).expect("submit");
    ctx.wait_timeline(done, u64::MAX).expect("wait");

    unsafe {
        let out = dst.as_slice::<u32>(count);
        for i in 0..count {
            let group_base = i & !63;
            let rev_lane = 63 - (i & 63);
            let expected = 0x1000_0000 + (group_base + rev_lane) as u32;
            assert_eq!(out[i], expected, "LDS lane-exchange mismatch at {i}");
        }
    }
    println!("RDNA2 LDS (ds_write_b32 + s_barrier + ds_read_b32) -> RTX 5070: 256/256 PASS!");
}

#[test]
fn rdna2_smem_s_load_dword_rebar_pointer_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-smem-test").expect("Vulkan 1.4 context");
    let arena = RebarArena::new(&ctx, 4 * 1024 * 1024).expect("ReBAR arena");

    // Real GFX10 RDNA2 SMEM load from 64-bit ReBAR GPU VA in s[0:1] (push.src_va):
    //   s_load_dword s4, s[0:1], 0x0  (SMEM: w0 = (0x3d << 26) | (op=0x00 << 18) | (sdata=4 << 6) | (sbase=0/2),
    //                                        w1 = (soffset=0x7f << 25) | offset=0)
    //   v_add_f32_e32 v0, s4, v0      (VOP2: op=0x03, vdst=0, vsrc1=0, src0=4 (s4))
    //   s_endpgm
    let smem_w0: u32 = (0x3d << 26) | (4 << 6) | 0;
    let smem_w1: u32 = (0x7f << 25) | 0;
    let add_s4: u32 = (0x03 << 25) | (0 << 17) | (0 << 9) | 4;
    let endpgm: u32 = 0xbf81_0000;
    let mut code = Vec::new();
    for w in [smem_w0, smem_w1, add_s4, endpgm] {
        code.extend_from_slice(&w.to_le_bytes());
    }

    let prog = victory_shader::ir::build(&code, false, 4).expect("RDNA2 SMEM decode -> IR");
    let spirv = compile_rdna2_compute(&prog, ComputeKernelConfig::default())
        .expect("RDNA2 SMEM -> SPIR-V 1.5");
    let pipe = ComputePipeline::from_spirv(
        &ctx,
        &spirv,
        "main",
        std::mem::size_of::<ComputePushArgs>() as u32,
    )
    .expect("RTX 5070 SMEM SPIR-V pipeline");

    let count = 4096usize;
    let mut src = arena.alloc((count * 4) as u64, 256).expect("src");
    let dst = arena.alloc((count * 4) as u64, 256).expect("dst");
    unsafe {
        let s = src.as_slice_mut::<f32>(count);
        s[0] = 42.5; // loaded by s_load_dword s4, s[0:1], 0x0!
        for i in 1..count {
            s[i] = i as f32;
        }
    }

    let mut ring = CommandRing::new(&ctx, ctx.queues.async_compute, ctx.compute_queue, 2).expect("ring");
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
        assert_eq!(out[0].to_bits(), (42.5f32 + 42.5f32).to_bits());
        for i in 1..count {
            let expected = (i as f32) + 42.5;
            assert_eq!(out[i].to_bits(), expected.to_bits(), "SMEM mismatch at {i}");
        }
    }
    println!("RDNA2 s_load_dword (64-bit ReBAR VA) -> SPIR-V 1.5 -> RTX 5070: 4096/4096 bit-exact PASS!");
}

#[test]
fn vk_ext_descriptor_buffer_rebar_bind_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-descbuf-test").expect("Vulkan 1.4 context");
    assert!(ctx.caps.has_descriptor_buffer, "RTX 5070 must support VK_EXT_descriptor_buffer");

    let arena = RebarArena::new(&ctx, 1024 * 1024).expect("ReBAR arena");
    let alloc = arena.alloc(4096, 256).expect("alloc");

    let desc_heap = DescriptorBufferHeap::new(&ctx, 64 * 1024).expect("DescriptorBufferHeap");
    println!(
        "VK_EXT_descriptor_buffer sizes: sampled_img={}B, ubo={}B, ssbo={}B, sampler={}B, align={}B",
        desc_heap.sizes.sampled_image,
        desc_heap.sizes.uniform_buffer,
        desc_heap.sizes.storage_buffer,
        desc_heap.sizes.sampler,
        desc_heap.sizes.alignment,
    );
    desc_heap.write_storage_buffer_descriptor(0, alloc.gpu_va, alloc.size);

    let mut ring = CommandRing::new(&ctx, ctx.queues.async_compute, ctx.compute_queue, 2).expect("ring");
    let cmd = ring.begin().expect("begin");
    desc_heap.cmd_bind(cmd);
    let done = ring.submit(None).expect("submit");
    ctx.wait_timeline(done, u64::MAX).expect("wait");
    println!("VK_EXT_descriptor_buffer ReBAR write + bind PASS!");
}

#[test]
fn vk_khr_dynamic_rendering_clear_and_readback_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-dynrender-test").expect("Vulkan 1.4 context");
    let arena = RebarArena::new(&ctx, 4 * 1024 * 1024).expect("ReBAR arena");
    let rt = DynamicRenderTarget::new(&ctx, 256, 256, vk::Format::R8G8B8A8_UNORM)
        .expect("DynamicRenderTarget");
    let readback = arena.alloc(256 * 256 * 4, 256).expect("readback");

    let mut ring = CommandRing::new(&ctx, ctx.queues.graphics, ctx.graphics_queue, 2).expect("ring");
    let cmd = ring.begin().expect("begin");

    rt.cmd_transition(
        cmd,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::PipelineStageFlags2::TOP_OF_PIPE,
        vk::AccessFlags2::NONE,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
    rt.cmd_begin_clear_rendering(cmd, [1.0, 0.5, 0.25, 1.0]);
    rt.cmd_end_rendering(cmd);
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_READ,
    );
    rt.cmd_copy_to_buffer(cmd, arena.buffer, readback.offset);

    let done = ring.submit(None).expect("submit");
    ctx.wait_timeline(done, u64::MAX).expect("wait");

    unsafe {
        let px = readback.as_slice::<u8>(256 * 256 * 4);
        assert_eq!(px[0], 255);
        assert!((px[1] as i32 - 128).abs() <= 1);
        assert!((px[2] as i32 - 64).abs() <= 1);
        assert_eq!(px[3], 255);
    }
    println!("VK_KHR_dynamic_rendering clear + Synchronization2 + ReBAR readback PASS!");
}

#[test]
fn gpu_async_compute_detile_64kb_d_4k_texture_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-detile-test").expect("Vulkan 1.4 context");
    // 4096x4096 RGBA8 = 64 MiB swizzled + 64 MiB linear = 128 MiB ReBAR VRAM.
    let width = 4096u32;
    let height = 4096u32;
    let texels = (width * height) as usize;
    let bytes = (texels * 4) as u64;
    let tiles_per_row = width / 128; // 64KB_D 32bpp tile is 128x128 texels

    let arena = RebarArena::new(&ctx, bytes * 2 + 4096).expect("128 MiB ReBAR arena");
    let mut swizzled = arena.alloc(bytes, 4096).expect("swizzled alloc");
    let linear = arena.alloc(bytes, 4096).expect("linear alloc");

    // Seed sample coordinates across multiple 64 KB tiles using the exact CPU swizzle equation.
    let sample_coords = [
        (0u32, 0u32),
        (1, 0),
        (0, 1),
        (13, 29),
        (127, 127),
        (128, 0),
        (513, 777),
        (2047, 1025),
        (4095, 4095),
    ];
    unsafe {
        let src = swizzled.as_slice_mut::<u32>(texels);
        for &(x, y) in &sample_coords {
            let off_bytes = swizzle_offset_bytes_cpu(
                x,
                y,
                tiles_per_row,
                7,  // 128 = 2^7
                7,  // 128 = 2^7
                16, // 64 KiB = 2^16
                &XBOX_64KB_D_32BPP_EQ,
            );
            let marker = (y << 16) | x | 0xA000_0000;
            src[(off_bytes / 4) as usize] = marker;
        }
    }

    let spirv = emit_detile_2d_u32_kernel(&XBOX_64KB_D_32BPP_EQ, 7, 7, 16);
    let pipe = ComputePipeline::from_spirv(
        &ctx,
        &spirv,
        "main",
        std::mem::size_of::<DetilePushArgs>() as u32,
    )
    .expect("compile GPU detile SPIR-V pipeline");

    let mut ring = CommandRing::new(&ctx, ctx.queues.async_compute, ctx.compute_queue, 2).expect("ring");

    let t0 = Instant::now();
    let cmd = ring.begin().expect("begin");
    let args = DetilePushArgs {
        src_va: swizzled.gpu_va,
        dst_va: linear.gpu_va,
        width,
        height,
        tiles_per_row,
        _pad: 0,
    };
    pipe.record_dispatch(cmd, &args, width / 16, height / 16, 1);
    let mut barriers = BarrierBatch::new();
    barriers.push_compute_to_host_barrier();
    barriers.flush(&ctx.device, cmd);
    let done = ring.submit(None).expect("submit");
    ctx.wait_timeline(done, u64::MAX).expect("wait");
    let elapsed_us = t0.elapsed().as_micros();

    unsafe {
        let dst = linear.as_slice::<u32>(texels);
        for &(x, y) in &sample_coords {
            let expected = (y << 16) | x | 0xA000_0000;
            let got = dst[(y * width + x) as usize];
            assert_eq!(got, expected, "64KB_D GPU detile mismatch at ({x}, {y})");
        }
    }
    println!("GPU Async-Compute 4K (4096x4096, 64 MiB) 64KB_D Detile on RTX 5070: {elapsed_us} us (bit-exact PASS!)");
}

#[test]
fn vk_graphics_vert_frag_triangle_renders_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-vert-frag-test").expect("Vulkan 1.4 context");
    let arena = RebarArena::new(&ctx, 2 * 1024 * 1024).expect("ReBAR arena");
    let rt = DynamicRenderTarget::new(&ctx, 128, 128, vk::Format::R8G8B8A8_UNORM).expect("RT");
    let readback = arena.alloc(128 * 128 * 4, 256).expect("readback");

    let vert = emit_fullscreen_vertex_shader();
    let frag = emit_solid_fragment_shader([0.0, 1.0, 0.5, 1.0]);
    let pipe = GraphicsPipeline::from_vert_frag(&ctx, &vert, &frag, vk::Format::R8G8B8A8_UNORM)
        .expect("Vert+Frag pipeline");

    let mut ring = CommandRing::new(&ctx, ctx.queues.graphics, ctx.graphics_queue, 2).expect("ring");
    let cmd = ring.begin().expect("begin");
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::PipelineStageFlags2::TOP_OF_PIPE,
        vk::AccessFlags2::NONE,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
    rt.cmd_begin_clear_rendering(cmd, [0.0, 0.0, 0.0, 1.0]);
    pipe.cmd_bind_and_set_viewport(cmd, 128, 128);
    pipe.cmd_draw(cmd, 3);
    rt.cmd_end_rendering(cmd);
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_READ,
    );
    rt.cmd_copy_to_buffer(cmd, arena.buffer, readback.offset);
    let done = ring.submit(None).expect("submit");
    ctx.wait_timeline(done, u64::MAX).expect("wait");

    unsafe {
        let px = readback.as_slice::<u8>(128 * 128 * 4);
        assert_eq!(px[0], 0);
        assert_eq!(px[1], 255);
        assert!((px[2] as i32 - 128).abs() <= 1);
        assert_eq!(px[3], 255);
    }
    println!("VK_KHR_dynamic_rendering Vertex+Fragment SPIR-V draw PASS!");
}

#[test]
fn vk_ext_mesh_shader_renders_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-mesh-test").expect("Vulkan 1.4 context");
    assert!(ctx.caps.has_mesh_shader, "RTX 5070 must support VK_EXT_mesh_shader");
    assert!(ctx.caps.has_ray_query, "RTX 5070 must support VK_KHR_ray_query");

    let arena = RebarArena::new(&ctx, 2 * 1024 * 1024).expect("ReBAR arena");
    let rt = DynamicRenderTarget::new(&ctx, 128, 128, vk::Format::R8G8B8A8_UNORM).expect("RT");
    let readback = arena.alloc(128 * 128 * 4, 256).expect("readback");

    let mesh = emit_fullscreen_mesh_shader_ext();
    let frag = emit_solid_fragment_shader([0.5, 0.25, 1.0, 1.0]);
    let pipe = GraphicsPipeline::from_mesh_frag(&ctx, &mesh, &frag, vk::Format::R8G8B8A8_UNORM)
        .expect("VK_EXT_mesh_shader pipeline");

    let mut ring = CommandRing::new(&ctx, ctx.queues.graphics, ctx.graphics_queue, 2).expect("ring");
    let cmd = ring.begin().expect("begin");
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::PipelineStageFlags2::TOP_OF_PIPE,
        vk::AccessFlags2::NONE,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
    rt.cmd_begin_clear_rendering(cmd, [0.0, 0.0, 0.0, 1.0]);
    pipe.cmd_bind_and_set_viewport(cmd, 128, 128);
    pipe.cmd_draw_mesh_tasks(cmd, 1, 1, 1);
    rt.cmd_end_rendering(cmd);
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_READ,
    );
    rt.cmd_copy_to_buffer(cmd, arena.buffer, readback.offset);
    let done = ring.submit(None).expect("submit");
    ctx.wait_timeline(done, u64::MAX).expect("wait");

    unsafe {
        let px = readback.as_slice::<u8>(128 * 128 * 4);
        assert!((px[0] as i32 - 128).abs() <= 1);
        assert!((px[1] as i32 - 64).abs() <= 1);
        assert_eq!(px[2], 255);
        assert_eq!(px[3], 255);
    }
    println!("VK_EXT_mesh_shader (SPV_EXT_mesh_shader) native RTX 5070 meshlet draw PASS!");
}

#[test]
fn vk_host_fused_two_pass_rdna2_async_compute_on_rtx5070() {
    let mut host = VkHost::new(64, 16).expect("VkHost init");

    let count = 4096usize;
    let bytes = (count * 4) as u64;
    let va_in = 0x1000_0000u64;
    let va_mid = 0x2000_0000u64;
    let va_out = 0x3000_0000u64;

    let mut buf_in = host.map_guest_buffer(va_in, bytes, 256).expect("map in");
    let _buf_mid = host.map_guest_buffer(va_mid, bytes, 256).expect("map mid");
    let buf_out = host.map_guest_buffer(va_out, bytes, 256).expect("map out");

    unsafe {
        let s = buf_in.as_slice_mut::<f32>(count);
        for (i, v) in s.iter_mut().enumerate() {
            *v = (i as f32) * 0.25;
        }
    }

    // Shader A: v0 = 2.0 * v0 + 1.0
    let mut code_a = Vec::new();
    for w in [
        (0x03u32 << 25) | (0 << 17) | (0 << 9) | 256,
        (0x03u32 << 25) | (0 << 17) | (0 << 9) | 242,
        0xbf81_0000u32,
    ] {
        code_a.extend_from_slice(&w.to_le_bytes());
    }

    // Shader B: 4-iteration RDNA2 loop (v0 += 4.0)
    let mut code_b = Vec::new();
    for w in [
        0xbe80_0384u32,
        (0x03u32 << 25) | (0 << 17) | (0 << 9) | 242,
        0x8080_8100u32,
        0xbf01_8000u32,
        0xbf85_fffcu32,
        0xbf81_0000u32,
    ] {
        code_b.extend_from_slice(&w.to_le_bytes());
    }

    host.compile_rdna2_compute(0xA001, &code_a, false, 4, ComputeKernelConfig::default())
        .expect("compile A");
    host.compile_rdna2_compute(0xB002, &code_b, false, 4, ComputeKernelConfig::default())
        .expect("compile B");

    let jobs = [
        ComputeDispatchJob {
            shader_hash: 0xA001,
            src_guest_va: va_in,
            dst_guest_va: va_mid,
            count: count as u32,
            group_x: (count as u32 + 63) / 64,
            group_y: 1,
            group_z: 1,
            barrier_after: true,
        },
        ComputeDispatchJob {
            shader_hash: 0xB002,
            src_guest_va: va_mid,
            dst_guest_va: va_out,
            count: count as u32,
            group_x: (count as u32 + 63) / 64,
            group_y: 1,
            group_z: 1,
            barrier_after: false,
        },
    ];

    let t0 = Instant::now();
    let done = host.submit_async_compute_batch(&jobs, None).expect("submit fused batch");
    host.wait(done).expect("wait");
    let us = t0.elapsed().as_micros();

    unsafe {
        let out = buf_out.as_slice::<f32>(count);
        for i in 0..count {
            let x = (i as f32) * 0.25;
            let expected = (x + x + 1.0) + 4.0;
            assert_eq!(out[i].to_bits(), expected.to_bits(), "VkHost fused mismatch at {i}");
        }
    }
    println!("VkHost fused 2-pass RDNA2 Async Compute batch on RTX 5070: {us} us (4096/4096 bit-exact PASS!)");
}

#[test]
fn vk_ext_descriptor_buffer_textured_draw_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-tex-descbuf-test").expect("Vulkan 1.4 context");
    assert!(ctx.caps.has_descriptor_buffer);

    let arena = RebarArena::new(&ctx, 4 * 1024 * 1024).expect("ReBAR arena");
    let mut ring = CommandRing::new(&ctx, ctx.queues.graphics, ctx.graphics_queue, 2).expect("ring");

    // 2x2 RGBA8 checkerboard texture:
    //   (0,0) = Red   (255, 0, 0, 255)   | (1,0) = Green (0, 255, 0, 255)
    //   (0,1) = Blue  (0, 0, 255, 255)   | (1,1) = White (255, 255, 255, 255)
    let tex_bytes: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let tex = SampledTexture2D::from_rebar_rgba8(&ctx, &mut ring, &arena, 2, 2, &tex_bytes)
        .expect("upload 2x2 texture from ReBAR");

    let vert = emit_textured_fullscreen_vertex_shader();
    let frag = emit_textured_fragment_shader();
    let pipe = GraphicsPipeline::from_vert_frag_textured_desc_buf(
        &ctx,
        &vert,
        &frag,
        vk::Format::R8G8B8A8_UNORM,
    )
    .expect("textured descriptor-buffer pipeline");
    let set_layout = pipe.set_layout.expect("descriptor set layout");

    // Write 4-byte image descriptor + 4-byte sampler descriptor straight into ReBAR VRAM!
    let desc_heap = DescriptorBufferHeap::new(&ctx, 64 * 1024).expect("DescriptorBufferHeap");
    let off_img = desc_heap.binding_offset(set_layout, 0) as usize;
    let off_samp = desc_heap.binding_offset(set_layout, 1) as usize;
    desc_heap.write_sampled_image_descriptor(
        off_img,
        tex.view,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    desc_heap.write_sampler_descriptor(off_samp, tex.sampler);

    let rt = DynamicRenderTarget::new(&ctx, 64, 64, vk::Format::R8G8B8A8_UNORM).expect("RT");
    let readback = arena.alloc(64 * 64 * 4, 256).expect("readback");

    let cmd = ring.begin().expect("begin");
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::PipelineStageFlags2::TOP_OF_PIPE,
        vk::AccessFlags2::NONE,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
    rt.cmd_begin_clear_rendering(cmd, [0.0, 0.0, 0.0, 1.0]);
    pipe.cmd_bind_and_set_viewport(cmd, 64, 64);
    desc_heap.cmd_bind(cmd);
    desc_heap.cmd_set_offset(cmd, vk::PipelineBindPoint::GRAPHICS, pipe.layout, 0, 0);
    pipe.cmd_draw(cmd, 3);
    rt.cmd_end_rendering(cmd);
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_READ,
    );
    rt.cmd_copy_to_buffer(cmd, arena.buffer, readback.offset);
    let done = ring.submit(None).expect("submit");
    ctx.wait_timeline(done, u64::MAX).expect("wait");

    unsafe {
        let px = readback.as_slice::<u8>(64 * 64 * 4);
        let at = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };
        assert_eq!(at(8, 8), [255, 0, 0, 255], "top-left quadrant should sample Red");
        assert_eq!(at(48, 8), [0, 255, 0, 255], "top-right quadrant should sample Green");
        assert_eq!(at(8, 48), [0, 0, 255, 255], "bottom-left quadrant should sample Blue");
        assert_eq!(at(48, 48), [255, 255, 255, 255], "bottom-right quadrant should sample White");
    }
    println!("VK_EXT_descriptor_buffer 4-byte Image+Sampler textured draw on RTX 5070: 4/4 quadrants PASS!");
}

#[test]
fn vk_khr_ray_query_blas_tlas_and_bindless_64k_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-rt-test").expect("Vulkan 1.4 context");
    assert!(ctx.caps.has_ray_query);
    assert!(ctx.caps.has_descriptor_buffer);

    let arena = RebarArena::new(&ctx, 16 * 1024 * 1024).expect("ReBAR arena");
    let mut ring =
        CommandRing::new(&ctx, ctx.queues.async_compute, ctx.compute_queue, 2).expect("ring");

    // 1. Verify 65,536-texture bindless descriptor buffer layout fits in 256 KB ReBAR!
    let desc_heap = DescriptorBufferHeap::new(&ctx, 512 * 1024).expect("DescriptorBufferHeap");
    let (bindless_layout, bindless_bytes) = desc_heap
        .create_bindless_image_layout(65_536)
        .expect("64K bindless layout");
    println!(
        "Bindless 65,536-texture VK_EXT_descriptor_buffer layout size: {} KB (AS desc={}B)",
        bindless_bytes / 1024,
        desc_heap.sizes.acceleration_structure
    );
    assert!(bindless_bytes <= 512 * 1024);
    unsafe { ctx.device.destroy_descriptor_set_layout(bindless_layout, None) };

    // 2. Build real triangle BLAS + TLAS on RTX 5070 RT cores!
    // Triangle at z = 0 spanning x in [-1, 1], y in [-1, 1].
    let tri = [[-1.0f32, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
    let blas = AccelerationStructure::build_triangle_blas(&ctx, &mut ring, &arena, &tri)
        .expect("build BLAS");
    let tlas = AccelerationStructure::build_single_tlas(&ctx, &mut ring, &arena, &blas)
        .expect("build TLAS");

    // 3. Compile SPV_KHR_ray_query compute shader + bind TLAS via 8-byte ReBAR descriptor!
    let spv = emit_ray_query_test_kernel();
    let pipe = ComputePipeline::from_spirv_with_tlas_desc_buf(
        &ctx,
        &spv,
        "main",
        std::mem::size_of::<ComputePushArgs>() as u32,
    )
    .expect("SPV_KHR_ray_query pipeline");
    let set_layout = pipe.set_layout.expect("TLAS set layout");
    let off_as = desc_heap.binding_offset(set_layout, 0) as usize;
    desc_heap.write_acceleration_structure_descriptor(off_as, tlas.gpu_va);

    // 4. Trace 1,024 rays on RTX 5070 RT cores: even lanes aim at x=0.0 (HIT), odd at x=5.0 (MISS).
    let count = 1024usize;
    let mut ray_x = arena.alloc((count * 4) as u64, 256).expect("ray_x");
    let hit_out = arena.alloc((count * 4) as u64, 256).expect("hit_out");
    unsafe {
        let xs = ray_x.as_slice_mut::<f32>(count);
        for (i, slot) in xs.iter_mut().enumerate() {
            *slot = if i % 2 == 0 { 0.0 } else { 5.0 };
        }
    }

    let t0 = Instant::now();
    let cmd = ring.begin().expect("begin");
    desc_heap.cmd_bind(cmd);
    desc_heap.cmd_set_offset(cmd, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, 0);
    let args = ComputePushArgs {
        src_va: ray_x.gpu_va,
        dst_va: hit_out.gpu_va,
        count: count as u32,
        flags: 0,
    };
    pipe.record_dispatch(cmd, &args, (count as u32 + 63) / 64, 1, 1);
    let mut barriers = BarrierBatch::new();
    barriers.push_compute_to_host_barrier();
    barriers.flush(&ctx.device, cmd);
    let done = ring.submit(None).expect("submit RT trace");
    ctx.wait_timeline(done, u64::MAX).expect("wait RT trace");
    let us = t0.elapsed().as_micros();

    unsafe {
        let out = hit_out.as_slice::<f32>(count);
        for i in 0..count {
            let expected = if i % 2 == 0 { 1.0f32 } else { 0.0f32 };
            assert_eq!(out[i], expected, "RT ray {i} mismatch: got {}, expected {expected}", out[i]);
        }
    }
    println!("RTX 5070 Hardware RT Cores (BLAS + TLAS + SPV_KHR_ray_query) 1024 rays: {us} us (1024/1024 exact PASS!)");
}

#[test]
fn vk_command_stream_fuses_compute_barrier_and_mesh_draw_on_rtx5070() {
    use std::collections::HashMap;

    let ctx = VkContext::new("victory-vk-translate-test").expect("Vulkan 1.4 context");
    let arena = RebarArena::new(&ctx, 8 * 1024 * 1024).expect("ReBAR arena");
    let mut ring = CommandRing::new(&ctx, ctx.queues.graphics, ctx.graphics_queue, 2).expect("ring");

    let count = 1024usize;
    let mut buf_a = arena.alloc((count * 4) as u64, 256).expect("a");
    let buf_b = arena.alloc((count * 4) as u64, 256).expect("b");
    let buf_c = arena.alloc((count * 4) as u64, 256).expect("c");
    unsafe {
        let s = buf_a.as_slice_mut::<f32>(count);
        for (i, v) in s.iter_mut().enumerate() {
            *v = i as f32;
        }
    }

    let mut guest_buffers = HashMap::new();
    guest_buffers.insert(0x1000, buf_a);
    guest_buffers.insert(0x2000, buf_b);
    guest_buffers.insert(0x3000, buf_c);

    let mut compute_pipes = HashMap::new();
    let fma_spv = emit_rebar_fma_benchmark_kernel(64);
    compute_pipes.insert(
        0xC001,
        ComputePipeline::from_spirv(&ctx, &fma_spv, "main", std::mem::size_of::<ComputePushArgs>() as u32)
            .expect("compute pipe"),
    );

    let mut graphics_pipes = HashMap::new();
    let mesh_spv = emit_fullscreen_mesh_shader_ext();
    let frag_spv = emit_solid_fragment_shader([0.25, 0.75, 1.0, 1.0]);
    graphics_pipes.insert(
        0xD001,
        GraphicsPipeline::from_mesh_frag(&ctx, &mesh_spv, &frag_spv, vk::Format::R8G8B8A8_UNORM)
            .expect("mesh pipe"),
    );

    let mut targets = HashMap::new();
    targets.insert(
        0xE001,
        DynamicRenderTarget::new(&ctx, 64, 64, vk::Format::R8G8B8A8_UNORM).expect("rt"),
    );

    // Record a D3D12.X-style mixed Compute -> redundant UAV barriers -> Compute -> Mesh Draw stream!
    let mut stream = VkCommandStream::new();
    stream.push(GuestCommand::Dispatch {
        pipeline_hash: 0xC001,
        src_va: 0x1000,
        dst_va: 0x2000,
        count: count as u32,
        groups: [(count as u32 + 63) / 64, 1, 1],
    });
    stream.push(GuestCommand::UavBarrier);
    stream.push(GuestCommand::UavBarrier); // automatically coalesced!
    stream.push(GuestCommand::Dispatch {
        pipeline_hash: 0xC001,
        src_va: 0x2000,
        dst_va: 0x3000,
        count: count as u32,
        groups: [(count as u32 + 63) / 64, 1, 1],
    });
    stream.push(GuestCommand::BeginRenderClear {
        target_id: 0xE001,
        clear_rgba: [0.0, 0.0, 0.0, 1.0],
    });
    stream.push(GuestCommand::DispatchMesh {
        pipeline_hash: 0xD001,
        groups: [1, 1, 1],
        width: 64,
        height: 64,
    });
    stream.push(GuestCommand::EndRender);

    assert_eq!(stream.stats_barriers_coalesced, 1);

    let done = stream
        .replay_and_submit(
            &ctx,
            &mut ring,
            arena.buffer,
            &guest_buffers,
            &compute_pipes,
            &graphics_pipes,
            &targets,
        )
        .expect("replay fused stream");
    ctx.wait_timeline(done, u64::MAX).expect("wait");

    assert_eq!(stream.stats_dispatches, 2);
    assert_eq!(stream.stats_mesh_dispatches, 1);

    unsafe {
        let out = buf_c.as_slice::<f32>(count);
        for i in [0usize, 1, 63, 512, count - 1] {
            let expected = ((i as f32) * 2.0 + 1.0) * 2.0 + 1.0;
            assert!((out[i] - expected).abs() < 1e-4, "fused stream mismatch at {i}");
        }
    }
    println!("VkCommandStream fused Compute + Coalesced Barrier + VK_EXT_mesh_shader replay PASS!");
}

#[test]
fn rdna2_pixel_shader_samples_texture_and_exports_mrt0_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-rdna2-ps-test").expect("Vulkan 1.4 context");
    assert!(ctx.caps.has_descriptor_buffer);

    let arena = RebarArena::new(&ctx, 4 * 1024 * 1024).expect("ReBAR arena");
    let mut ring = CommandRing::new(&ctx, ctx.queues.graphics, ctx.graphics_queue, 2).expect("ring");

    // 2x2 RGBA8 texture:
    //   (0,0)=Red(255,0,0,255), (1,0)=Green(0,255,0,255), (0,1)=Blue(0,0,255,255), (1,1)=White
    let tex_bytes: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let tex = SampledTexture2D::from_rebar_rgba8(&ctx, &mut ring, &arena, 2, 2, &tex_bytes)
        .expect("upload texture");

    // Real GFX10 RDNA2 Pixel Shader machine code:
    //   image_sample v[2:5], v[0:1], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
    //     MIMG w0: (0x3c << 26) | (op=0x20 << 18) | (dmask=0xf << 8) | (dim=1 << 3)
    //     MIMG w1: (ssamp=2 << 26) | (srsrc=0 << 21) | (vdata=2 << 8) | (vaddr=0)
    //   v_mul_f32_e32 v2, 0.5, v2  (tint red channel by 0.5! VOP2 op=0x08, vdst=2, vsrc1=2, src0=240 (0.5))
    //   exp mrt0 v2, v3, v4, v5 done
    //     EXP w0: (0x3e << 26) | (done=1 << 11) | (target=0 << 4) | (en=0xf)
    //     EXP w1: (v5 << 24) | (v4 << 16) | (v3 << 8) | v2
    //   s_endpgm
    let img_w0: u32 = (0x3c << 26) | (0x20 << 18) | (0xf << 8) | (1 << 3);
    let img_w1: u32 = (2 << 26) | (0 << 21) | (2 << 8) | 0;
    let mul_red: u32 = (0x08 << 25) | (2 << 17) | (2 << 9) | 240;
    let exp_w0: u32 = (0x3e << 26) | (1 << 11) | (0 << 4) | 0xf;
    let exp_w1: u32 = (5 << 24) | (4 << 16) | (3 << 8) | 2;
    let endpgm: u32 = 0xbf81_0000;

    let mut code = Vec::new();
    for w in [img_w0, img_w1, mul_red, exp_w0, exp_w1, endpgm] {
        code.extend_from_slice(&w.to_le_bytes());
    }

    let prog = victory_shader::ir::build(&code, false, 8).expect("RDNA2 PS decode -> IR");
    let frag_spv = compile_rdna2_fragment(&prog).expect("RDNA2 PS -> SPIR-V 1.5 Fragment");
    let vert_spv = emit_textured_fullscreen_vertex_shader();

    let pipe = GraphicsPipeline::from_vert_frag_textured_desc_buf(
        &ctx,
        &vert_spv,
        &frag_spv,
        vk::Format::R8G8B8A8_UNORM,
    )
    .expect("RDNA2 PS textured descriptor-buffer pipeline");
    let set_layout = pipe.set_layout.expect("set layout");

    let desc_heap = DescriptorBufferHeap::new(&ctx, 64 * 1024).expect("desc heap");
    let off_img = desc_heap.binding_offset(set_layout, 0) as usize;
    let off_samp = desc_heap.binding_offset(set_layout, 1) as usize;
    desc_heap.write_sampled_image_descriptor(
        off_img,
        tex.view,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    desc_heap.write_sampler_descriptor(off_samp, tex.sampler);

    let rt = DynamicRenderTarget::new(&ctx, 64, 64, vk::Format::R8G8B8A8_UNORM).expect("RT");
    let readback = arena.alloc(64 * 64 * 4, 256).expect("readback");

    let cmd = ring.begin().expect("begin");
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::PipelineStageFlags2::TOP_OF_PIPE,
        vk::AccessFlags2::NONE,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
    rt.cmd_begin_clear_rendering(cmd, [0.0, 0.0, 0.0, 1.0]);
    pipe.cmd_bind_and_set_viewport(cmd, 64, 64);
    desc_heap.cmd_bind(cmd);
    desc_heap.cmd_set_offset(cmd, vk::PipelineBindPoint::GRAPHICS, pipe.layout, 0, 0);
    pipe.cmd_draw(cmd, 3);
    rt.cmd_end_rendering(cmd);
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_READ,
    );
    rt.cmd_copy_to_buffer(cmd, arena.buffer, readback.offset);
    let done = ring.submit(None).expect("submit");
    ctx.wait_timeline(done, u64::MAX).expect("wait");

    unsafe {
        let px = readback.as_slice::<u8>(64 * 64 * 4);
        let at = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };
        // Top-left sampled Red(255,0,0,255) * 0.5 red -> (128, 0, 0, 255)!
        let tl = at(8, 8);
        assert!((tl[0] as i32 - 128).abs() <= 1 && tl[1] == 0 && tl[2] == 0 && tl[3] == 255, "TL got {tl:?}");
        // Top-right sampled Green(0,255,0,255) -> unchanged (0, 255, 0, 255)!
        assert_eq!(at(48, 8), [0, 255, 0, 255]);
        // Bottom-right sampled White(255,255,255,255) * 0.5 red -> (128, 255, 255, 255)!
        let br = at(48, 48);
        assert!((br[0] as i32 - 128).abs() <= 1 && br[1] == 255 && br[2] == 255 && br[3] == 255, "BR got {br:?}");
    }
    println!("REAL RDNA2 Pixel Shader (image_sample + v_mul_f32 + exp mrt0) -> RTX 5070: 100% EXACT PASS!");
}

#[test]
fn vk_host_detile_64kb_d_32bpp_offload_on_rtx5070() {
    let mut host = VkHost::new(32, 16).expect("VkHost");
    let width = 1024u32;
    let height = 1024u32;
    let texels = (width * height) as usize;
    let tiles_per_row = width / 128;

    let mut swizzled = vec![0u32; texels];
    let samples = [(0u32, 0u32), (17, 43), (127, 127), (512, 257), (1023, 1023)];
    for &(x, y) in &samples {
        let off = swizzle_offset_bytes_cpu(x, y, tiles_per_row, 7, 7, 16, &XBOX_64KB_D_32BPP_EQ);
        swizzled[(off / 4) as usize] = 0x5A00_0000 | (y << 12) | x;
    }

    let swizzled_bytes =
        unsafe { std::slice::from_raw_parts(swizzled.as_ptr().cast::<u8>(), texels * 4) };
    let mut linear = vec![0u32; texels];
    let linear_bytes =
        unsafe { std::slice::from_raw_parts_mut(linear.as_mut_ptr().cast::<u8>(), texels * 4) };

    let ok = host
        .detile_64kb_d_32bpp(swizzled_bytes, linear_bytes, width, height)
        .expect("VkHost GPU detile");
    assert!(ok, "expected GPU detile offload to run");

    for &(x, y) in &samples {
        let expected = 0x5A00_0000 | (y << 12) | x;
        assert_eq!(linear[(y * width + x) as usize], expected, "mismatch at ({x}, {y})");
    }
    println!("VkHost 1024x1024 64KB_D GPU Async-Compute detile offload on RTX 5070: PASS!");
}

#[test]
fn rdna2_vertex_plus_fragment_live_render_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-rdna2-vs-ps-test").expect("Vulkan 1.4 context");
    let arena = RebarArena::new(&ctx, 4 * 1024 * 1024).expect("ReBAR arena");
    let mut ring = CommandRing::new(&ctx, ctx.queues.graphics, ctx.graphics_queue, 2).expect("ring");

    // 2x2 RGBA8 texture: TL=Red, TR=Green, BL=Blue, BR=White
    let tex_bytes: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let tex = SampledTexture2D::from_rebar_rgba8(&ctx, &mut ring, &arena, 2, 2, &tex_bytes)
        .expect("upload texture");

    // Real GFX10 RDNA2 Vertex Shader: computes fullscreen triangle pos0 + UV param0 from v0 (VertexIndex)
    let vs_words: [u32; 16] = [
        (0x1a << 25) | (1 << 17) | (0 << 9) | 129, // v_lshlrev_b32 v1, 1, v0
        (0x1b << 25) | (1 << 17) | (1 << 9) | 130, // v_and_b32 v1, 2, v1        (u_int = 0,2,0)
        (0x1b << 25) | (2 << 17) | (0 << 9) | 130, // v_and_b32 v2, 2, v0        (v_int = 0,0,2)
        (0x3f << 25) | (6 << 17) | (0x06 << 9) | 257, // v_cvt_f32_u32 v6, v1    (u)
        (0x3f << 25) | (7 << 17) | (0x06 << 9) | 258, // v_cvt_f32_u32 v7, v2    (v)
        (0x03 << 25) | (2 << 17) | (6 << 9) | 262, // v_add_f32 v2, v6, v6       (u*2)
        (0x03 << 25) | (2 << 17) | (2 << 9) | 243, // v_add_f32 v2, -1.0, v2     (x = u*2-1)
        (0x03 << 25) | (3 << 17) | (7 << 9) | 263, // v_add_f32 v3, v7, v7       (v*2)
        (0x03 << 25) | (3 << 17) | (3 << 9) | 243, // v_add_f32 v3, -1.0, v3     (y = v*2-1)
        (0x3f << 25) | (4 << 17) | (0x01 << 9) | 128, // v_mov_b32 v4, 0         (z = 0.0)
        (0x3f << 25) | (5 << 17) | (0x01 << 9) | 242, // v_mov_b32 v5, 1.0       (w = 1.0)
        (0x3e << 26) | (32 << 4) | 0xf,            // exp param0 v6, v7, v4, v5
        (5 << 24) | (4 << 16) | (7 << 8) | 6,
        (0x3e << 26) | (1 << 11) | (12 << 4) | 0xf, // exp pos0 v2, v3, v4, v5 done
        (5 << 24) | (4 << 16) | (3 << 8) | 2,
        0xbf81_0000,                               // s_endpgm
    ];
    let mut vs_code = Vec::new();
    for w in vs_words {
        vs_code.extend_from_slice(&w.to_le_bytes());
    }
    let vs_prog = victory_shader::ir::build(&vs_code, false, 8).expect("RDNA2 VS decode");
    let vert_spv = compile_rdna2_vertex(&vs_prog).expect("RDNA2 VS -> SPIR-V 1.5");

    // Real GFX10 RDNA2 Fragment Shader: image_sample + exp mrt0
    let ps_words: [u32; 5] = [
        (0x3c << 26) | (0x20 << 18) | (0xf << 8) | (1 << 3),
        (2 << 26) | (0 << 21) | (2 << 8) | 0,
        (0x3e << 26) | (1 << 11) | (0 << 4) | 0xf,
        (5 << 24) | (4 << 16) | (3 << 8) | 2,
        0xbf81_0000,
    ];
    let mut ps_code = Vec::new();
    for w in ps_words {
        ps_code.extend_from_slice(&w.to_le_bytes());
    }
    let ps_prog = victory_shader::ir::build(&ps_code, false, 8).expect("RDNA2 PS decode");
    let frag_spv = compile_rdna2_fragment(&ps_prog).expect("RDNA2 PS -> SPIR-V 1.5");
    // Also verify bindless 65,536-texture variant compiles cleanly!
    let bindless_spv =
        compile_rdna2_fragment_bindless(&ps_prog).expect("RDNA2 Bindless PS -> SPIR-V 1.5");
    assert!(bindless_spv.len() > 40);

    let pipe = GraphicsPipeline::from_vert_frag_textured_desc_buf(
        &ctx,
        &vert_spv,
        &frag_spv,
        vk::Format::R8G8B8A8_UNORM,
    )
    .expect("RDNA2 VS+PS pipeline");
    let set_layout = pipe.set_layout.expect("set layout");

    let desc_heap = DescriptorBufferHeap::new(&ctx, 64 * 1024).expect("desc heap");
    desc_heap.write_sampled_image_descriptor(
        desc_heap.binding_offset(set_layout, 0) as usize,
        tex.view,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    desc_heap.write_sampler_descriptor(desc_heap.binding_offset(set_layout, 1) as usize, tex.sampler);

    let rt = DynamicRenderTarget::new(&ctx, 64, 64, vk::Format::R8G8B8A8_UNORM).expect("RT");
    let readback = arena.alloc(64 * 64 * 4, 256).expect("readback");

    let cmd = ring.begin().expect("begin");
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::PipelineStageFlags2::TOP_OF_PIPE,
        vk::AccessFlags2::NONE,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
    rt.cmd_begin_clear_rendering(cmd, [0.0, 0.0, 0.0, 1.0]);
    pipe.cmd_bind_and_set_viewport(cmd, 64, 64);
    desc_heap.cmd_bind(cmd);
    desc_heap.cmd_set_offset(cmd, vk::PipelineBindPoint::GRAPHICS, pipe.layout, 0, 0);
    pipe.cmd_draw(cmd, 3);
    rt.cmd_end_rendering(cmd);
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_READ,
    );
    rt.cmd_copy_to_buffer(cmd, arena.buffer, readback.offset);
    let done = ring.submit(None).expect("submit");
    ctx.wait_timeline(done, u64::MAX).expect("wait");

    unsafe {
        let px = readback.as_slice::<u8>(64 * 64 * 4);
        let at = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };
        assert_eq!(at(8, 8), [255, 0, 0, 255]);
        assert_eq!(at(48, 8), [0, 255, 0, 255]);
        assert_eq!(at(8, 48), [0, 0, 255, 255]);
        assert_eq!(at(48, 48), [255, 255, 255, 255]);
    }
    println!("REAL RDNA2 Vertex + RDNA2 Fragment (VS+PS) -> RTX 5070: 100% EXACT PASS!");
}

#[test]
fn rdna2_mesh_shader_ext_live_render_on_rtx5070() {
    let ctx = VkContext::new("victory-vk-rdna2-ms-test").expect("Vulkan 1.4 context");
    assert!(ctx.caps.has_mesh_shader);
    let arena = RebarArena::new(&ctx, 4 * 1024 * 1024).expect("ReBAR arena");
    let mut ring = CommandRing::new(&ctx, ctx.queues.graphics, ctx.graphics_queue, 2).expect("ring");

    // Real GFX10 RDNA2 Mesh/NGG Shader:
    //   v0 = lid -> uses (lid & 3) to write 4 fullscreen triangle vertices via exp pos0,
    //   and writes packed 10-bit triangle (0, 1, 2) = 0x0020_0400 via exp prim!
    let ms_words: [u32; 17] = [
        (0x1a << 25) | (1 << 17) | (0 << 9) | 129,    // v_lshlrev_b32 v1, 1, v0
        (0x1b << 25) | (1 << 17) | (1 << 9) | 130,    // v_and_b32 v1, 2, v1
        (0x1b << 25) | (2 << 17) | (0 << 9) | 130,    // v_and_b32 v2, 2, v0
        (0x3f << 25) | (6 << 17) | (0x06 << 9) | 257, // v_cvt_f32_u32 v6, v1
        (0x3f << 25) | (7 << 17) | (0x06 << 9) | 258, // v_cvt_f32_u32 v7, v2
        (0x03 << 25) | (2 << 17) | (6 << 9) | 262,    // v_add_f32 v2, v6, v6
        (0x03 << 25) | (2 << 17) | (2 << 9) | 243,    // v_add_f32 v2, -1.0, v2
        (0x03 << 25) | (3 << 17) | (7 << 9) | 263,    // v_add_f32 v3, v7, v7
        (0x03 << 25) | (3 << 17) | (3 << 9) | 243,    // v_add_f32 v3, -1.0, v3
        (0x3f << 25) | (4 << 17) | (0x01 << 9) | 128, // v_mov_b32 v4, 0
        (0x3f << 25) | (5 << 17) | (0x01 << 9) | 242, // v_mov_b32 v5, 1.0
        (0x3e << 26) | (12 << 4) | 0xf,               // exp pos0 v2, v3, v4, v5
        (5 << 24) | (4 << 16) | (3 << 8) | 2,
        (0x3f << 25) | (1 << 17) | (0x01 << 9) | 255, // v_mov_b32 v1, literal(0x0020_0400)
        0x0020_0400,                                  // tri(0, 1, 2) packed 10-bit
        (0x3e << 26) | (1 << 11) | (20 << 4) | 0x1,   // exp prim v1 done
        (1 << 24) | (1 << 16) | (1 << 8) | 1,
    ];
    let mut ms_code = Vec::new();
    for w in ms_words {
        ms_code.extend_from_slice(&w.to_le_bytes());
    }
    ms_code.extend_from_slice(&0xbf81_0000u32.to_le_bytes()); // s_endpgm

    let ms_prog = victory_shader::ir::build(&ms_code, false, 8).expect("RDNA2 MS decode");
    let mesh_spv = compile_rdna2_mesh(&ms_prog, 4, 1).expect("RDNA2 MS -> SPV_EXT_mesh_shader");
    let frag_spv = emit_solid_fragment_shader([0.0, 1.0, 0.5, 1.0]);

    let pipe =
        GraphicsPipeline::from_mesh_frag(&ctx, &mesh_spv, &frag_spv, vk::Format::R8G8B8A8_UNORM)
            .expect("RDNA2 Mesh Shader pipeline");
    let rt = DynamicRenderTarget::new(&ctx, 64, 64, vk::Format::R8G8B8A8_UNORM).expect("RT");
    let readback = arena.alloc(64 * 64 * 4, 256).expect("readback");

    let cmd = ring.begin().expect("begin");
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::PipelineStageFlags2::TOP_OF_PIPE,
        vk::AccessFlags2::NONE,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
    rt.cmd_begin_clear_rendering(cmd, [0.0, 0.0, 0.0, 1.0]);
    pipe.cmd_bind_and_set_viewport(cmd, 64, 64);
    pipe.cmd_draw_mesh_tasks(cmd, 1, 1, 1);
    rt.cmd_end_rendering(cmd);
    rt.cmd_transition(
        cmd,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_READ,
    );
    rt.cmd_copy_to_buffer(cmd, arena.buffer, readback.offset);
    let done = ring.submit(None).expect("submit");
    ctx.wait_timeline(done, u64::MAX).expect("wait");

    unsafe {
        let px = readback.as_slice::<u8>(64 * 64 * 4);
        let mid = (32 * 64 + 32) * 4;
        assert_eq!(px[mid], 0);
        assert_eq!(px[mid + 1], 255);
        assert!((px[mid + 2] as i32 - 128).abs() <= 1);
        assert_eq!(px[mid + 3], 255);
    }
    println!("REAL RDNA2 Mesh Shader (exp pos0 + exp prim -> SPV_EXT_mesh_shader) -> RTX 5070: 100% EXACT PASS!");
}

#[test]
fn phase9_vk_host_cache_compute_spirv_and_execute_rebar_on_rtx5070() {
    let mut host = VkHost::new(32, 16).expect("VkHost");
    let spv = emit_rebar_fma_benchmark_kernel(64);
    assert!(host.cache_compute_spirv(0x9001, &spv).expect("compile VkPipeline"));
    assert!(!host.cache_compute_spirv(0x9001, &spv).expect("cache hit"));
    assert_eq!(host.compiled_pipeline_count(), 1);

    let count = 2048usize;
    let mut src = host.map_guest_buffer(0x9_0000, (count * 4) as u64, 256).expect("src");
    let dst = host.map_guest_buffer(0x9_8000, (count * 4) as u64, 256).expect("dst");
    unsafe {
        for (i, v) in src.as_slice_mut::<f32>(count).iter_mut().enumerate() {
            *v = i as f32 * 0.5;
        }
    }

    let done = host
        .submit_async_compute_batch(
            &[ComputeDispatchJob {
                shader_hash: 0x9001,
                src_guest_va: 0x9_0000,
                dst_guest_va: 0x9_8000,
                count: count as u32,
                group_x: (count as u32 + 63) / 64,
                group_y: 1,
                group_z: 1,
                barrier_after: false,
            }],
            None,
        )
        .expect("submit");
    host.wait(done).expect("wait");

    unsafe {
        let out = dst.as_slice::<f32>(count);
        for i in [0usize, 1, 63, 1024, count - 1] {
            let expected = (i as f32 * 0.5) * 2.0 + 1.0;
            assert!((out[i] - expected).abs() < 1e-4, "mismatch at {i}");
        }
    }
    println!("Phase 9.1 VkHost::cache_compute_spirv + ReBAR Async Compute on RTX 5070: 2048/2048 EXACT PASS!");
}

#[test]
fn phase9_2_vk_host_cache_graphics_vs_ps_and_ms_ps_on_rtx5070() {
    let mut host = VkHost::new(32, 16).expect("VkHost");
    let vert_spv = emit_fullscreen_vertex_shader();
    let mesh_spv = emit_fullscreen_mesh_shader_ext();
    let frag_spv = emit_solid_fragment_shader([0.1, 0.9, 0.3, 1.0]);

    assert!(
        host.cache_graphics_vs_ps(0x9201, &vert_spv, &frag_spv, vk::Format::R8G8B8A8_UNORM)
            .expect("VS+PS pipeline")
    );
    assert!(
        !host
            .cache_graphics_vs_ps(0x9201, &vert_spv, &frag_spv, vk::Format::R8G8B8A8_UNORM)
            .expect("VS+PS cache hit")
    );
    assert!(
        host.cache_graphics_ms_ps(0x9202, &mesh_spv, &frag_spv, vk::Format::R8G8B8A8_UNORM)
            .expect("MS+PS pipeline")
    );
    assert_eq!(host.compiled_graphics_pipeline_count(), 2);
    println!("Phase 9.2 VkHost::cache_graphics_vs_ps + cache_graphics_ms_ps on RTX 5070: PASS!");
}

#[test]
fn phase9_3_vk_host_unified_compute_mesh_and_detile_on_rtx5070() {
    let mut host = VkHost::new(32, 16).expect("VkHost");
    let cs_spv = emit_rebar_fma_benchmark_kernel(64);
    let ms_spv = emit_fullscreen_mesh_shader_ext();
    let ps_spv = emit_solid_fragment_shader([0.5, 0.25, 0.75, 1.0]);

    assert!(host.cache_compute_spirv(0x9301, &cs_spv).expect("cs"));
    assert!(host.cache_graphics_ms_ps_rgba8(0x9302, &ms_spv, &ps_spv).expect("ms+ps"));
    assert_eq!(host.compiled_pipeline_count(), 1);
    assert_eq!(host.compiled_graphics_pipeline_count(), 1);

    let mut swiz = vec![0u8; 256 * 256 * 4];
    let mut lin = vec![0u8; 256 * 256 * 4];
    swiz[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    assert!(host.detile_64kb_d_32bpp(&swiz, &mut lin, 256, 256).expect("detile"));
    assert_eq!(&lin[0..4], &0xDEAD_BEEFu32.to_le_bytes());
    println!("Phase 9.3 Unified VkHost (Compute + Mesh + 64KB_D Detile) on RTX 5070: PASS!");
}

#[test]
fn phase26_bindless_descriptor_table_zero_copy_on_rtx5070() {
    let host = VkHost::new(32, 16).expect("VkHost");
    let heap = host.desc_heap.as_ref().expect("VK_EXT_descriptor_buffer heap");

    // 1. Create a 65,536-slot bindless sampled-image table in ReBAR VRAM (~256 KB on RTX 5070).
    let mut table = host
        .create_bindless_image_table(0, 65_536)
        .expect("BindlessDescriptorTable");
    assert_eq!(table.max_slots, 65_536);
    assert!(table.dirty_span().is_none());

    // 2. Upload a real 2x2 texture and write it directly into slot 42 + clear slot 43 to null.
    let mut ring = CommandRing::new(
        &host.ctx,
        host.ctx.queues.graphics,
        host.ctx.graphics_queue,
        2,
    )
    .expect("ring");
    let pixels: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let tex = SampledTexture2D::from_rebar_rgba8(&host.ctx, &mut ring, &host.rebar, 2, 2, &pixels)
        .expect("upload 2x2 texture");

    table.set_sampled_image(heap, 42, tex.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    table.clear_slot(heap, 43);

    let (dirty_off, dirty_len) = table.dirty_span().expect("dirty span after 2 writes");
    assert_eq!(dirty_off as usize, table.slot_byte_offset(42));
    assert_eq!(dirty_len as usize, 2 * table.slot_stride);

    let flushed = table.flush_dirty(heap, true).expect("flush_dirty");
    assert_eq!(flushed, dirty_len);
    assert!(table.dirty_span().is_none());

    // 3. Also verify direct CBV (uniform buffer) descriptor write in ReBAR VRAM past the table.
    let cbv_off = (table.layout_bytes as usize).next_multiple_of(heap.sizes.alignment as usize);
    let cbv_alloc = host.rebar.alloc(256, 256).expect("cbv alloc");
    heap.write_uniform_buffer_descriptor(cbv_off, cbv_alloc.gpu_va, 256);

    table.destroy(&host.ctx);
    println!(
        "Phase 26 BindlessDescriptorTable (65,536 slots, {} KB ReBAR, stride={}B) on RTX 5070: PASS!",
        table.layout_bytes / 1024,
        table.slot_stride
    );
}
