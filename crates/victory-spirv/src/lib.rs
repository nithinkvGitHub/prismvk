//! Direct RDNA2 SSA IR → Native Warp32 SPIR-V 1.5/1.6 Compiler (`victory-spirv`).
//!
//! Bypasses DXIL completely:
//! - Consumes `victory_shader::ir::Program` (already decoded from GFX10/RDNA2 ISA).
//! - Emits clean SPIR-V binary words (`Vec<u32>`) using `PhysicalStorageBuffer64`
//!   (`VK_KHR_buffer_device_address`) for zero-copy ReBAR VRAM access.
//! - Applies `Restrict` and `NonWritable` decorations so NVIDIA's `ptxas` keeps L1
//!   cache hot instead of emitting conservative memory barriers.

pub mod detile;
pub mod graphics;
pub mod lower;
pub mod rt;
pub mod spv;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SpirvError {
    #[error("unsupported RDNA2 instruction in SPIR-V lowerer: {0}")]
    UnsupportedInst(String),
    #[error("invalid IR: {0}")]
    InvalidIr(&'static str),
}

pub use detile::{
    DetilePushArgs, XBOX_64KB_D_32BPP_EQ, emit_detile_2d_u32_kernel, swizzle_offset_bytes_cpu,
};
pub use graphics::{
    emit_fullscreen_mesh_shader_ext, emit_fullscreen_vertex_shader, emit_solid_fragment_shader,
    emit_textured_fragment_shader, emit_textured_fullscreen_vertex_shader,
};
pub use lower::{
    ComputeKernelConfig, compile_rdna2_compute, compile_rdna2_fragment,
    compile_rdna2_fragment_bindless, compile_rdna2_mesh, compile_rdna2_vertex,
    emit_rebar_fma_benchmark_kernel,
};
pub use rt::emit_ray_query_test_kernel;
pub use spv::ModuleBuilder;
