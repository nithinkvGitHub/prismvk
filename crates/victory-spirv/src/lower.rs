//! RDNA2 SSA IR (`victory_shader::ir::Program`) → Native Warp32 SPIR-V 1.5 Lowerer.
//!
//! Translates GFX10/RDNA2 compute programs into SPIR-V 1.5 using `PhysicalStorageBuffer64`
//! (`VK_KHR_buffer_device_address`) for zero-copy ReBAR VRAM access.

use std::collections::HashMap;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{self, Reg, Value};

use crate::SpirvError;
use crate::spv::{self, ModuleBuilder};

/// Configuration for a compiled RDNA2 compute shader.
#[derive(Debug, Clone, Copy)]
pub struct ComputeKernelConfig {
    pub local_size: [u32; 3],
}

impl Default for ComputeKernelConfig {
    fn default() -> Self {
        // Native NVIDIA Warp32 (or 2×Warp32 = 64 threads/workgroup matching RDNA2 Wave64).
        Self {
            local_size: [64, 1, 1],
        }
    }
}

/// Emits a native Warp32 `PhysicalStorageBuffer64` compute kernel that reads `f32` from
/// `push.src_va[gid]`, computes `fma(x, 2.0, 1.0)`, and writes to `push.dst_va[gid]`.
///
/// Used as a fast zero-copy ReBAR + Async Compute hardware sanity benchmark.
pub fn emit_rebar_fma_benchmark_kernel(local_size_x: u32) -> Vec<u32> {
    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_SHADER);
    b.capability(spv::CAP_INT64);
    b.capability(spv::CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    b.extension("SPV_KHR_physical_storage_buffer");
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spv::ADDR_PHYSICAL_STORAGE_BUFFER_64, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_bool = b.type_bool();
    let ty_u32 = b.type_int(32, 0);
    let ty_u64 = b.type_int(64, 0);
    let ty_f32 = b.type_float(32);
    let ty_uvec3 = b.type_vector(ty_u32, 3);

    // PushConstant block: { u64 src_va; u64 dst_va; u32 count; u32 flags; }
    let ty_push_struct = b.type_struct(&[ty_u64, ty_u64, ty_u32, ty_u32]);
    b.decorate(ty_push_struct, spv::DEC_BLOCK, &[]);
    b.member_decorate(ty_push_struct, 0, spv::DEC_OFFSET, &[0]);
    b.member_decorate(ty_push_struct, 1, spv::DEC_OFFSET, &[8]);
    b.member_decorate(ty_push_struct, 2, spv::DEC_OFFSET, &[16]);
    b.member_decorate(ty_push_struct, 3, spv::DEC_OFFSET, &[20]);

    let ty_ptr_push = b.type_pointer(spv::STORAGE_PUSH_CONSTANT, ty_push_struct);
    let ty_ptr_push_u64 = b.type_pointer(spv::STORAGE_PUSH_CONSTANT, ty_u64);
    let ty_ptr_push_u32 = b.type_pointer(spv::STORAGE_PUSH_CONSTANT, ty_u32);
    let ty_ptr_input_uvec3 = b.type_pointer(spv::STORAGE_INPUT, ty_uvec3);
    let ty_ptr_phys_f32 = b.type_pointer(spv::STORAGE_PHYSICAL_STORAGE_BUFFER, ty_f32);

    let var_push = b.global_variable(ty_ptr_push, spv::STORAGE_PUSH_CONSTANT);
    let var_gid = b.global_variable(ty_ptr_input_uvec3, spv::STORAGE_INPUT);
    b.decorate(var_gid, spv::DEC_BUILTIN, &[spv::BUILTIN_GLOBAL_INVOCATION_ID]);

    let c_0 = b.constant_u32(ty_u32, 0);
    let c_1 = b.constant_u32(ty_u32, 1);
    let c_2 = b.constant_u32(ty_u32, 2);
    let c_4_u64 = b.constant_u64(ty_u64, 4);
    let c_2_f32 = b.constant_f32(ty_f32, 2.0);
    let c_1_f32 = b.constant_f32(ty_f32, 1.0);

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    b.entry_point(spv::EXEC_MODEL_GL_COMPUTE, fn_main, "main", &[var_gid]);
    b.execution_mode(fn_main, spv::EXEC_MODE_LOCAL_SIZE, &[local_size_x, 1, 1]);

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl_entry = b.fresh_id();
    let lbl_body = b.fresh_id();
    let lbl_exit = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl_entry]);

    let gid_vec = b.emit_fn_res(spv::OP_LOAD, ty_uvec3, &[var_gid]);
    let gid_x = b.emit_fn_res(spv::OP_COMPOSITE_EXTRACT, ty_u32, &[gid_vec, 0]);

    let p_count = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c_2]);
    let count = b.emit_fn_res(spv::OP_LOAD, ty_u32, &[p_count]);
    let oob = b.emit_fn_res(spv::OP_U_GREATER_THAN_EQUAL, ty_bool, &[gid_x, count]);
    b.emit_fn(spv::OP_SELECTION_MERGE, &[lbl_exit, spv::SEL_CTRL_NONE]);
    b.emit_fn(spv::OP_BRANCH_CONDITIONAL, &[oob, lbl_exit, lbl_body]);

    b.emit_fn(spv::OP_LABEL, &[lbl_body]);
    let p_src_va = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c_0]);
    let src_va = b.emit_fn_res(spv::OP_LOAD, ty_u64, &[p_src_va]);
    let p_dst_va = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c_1]);
    let dst_va = b.emit_fn_res(spv::OP_LOAD, ty_u64, &[p_dst_va]);

    let gid_u64 = b.emit_fn_res(spv::OP_U_CONVERT, ty_u64, &[gid_x]);
    let byte_off = b.emit_fn_res(spv::OP_I_MUL, ty_u64, &[gid_u64, c_4_u64]);
    let src_addr = b.emit_fn_res(spv::OP_I_ADD, ty_u64, &[src_va, byte_off]);
    let dst_addr = b.emit_fn_res(spv::OP_I_ADD, ty_u64, &[dst_va, byte_off]);

    let src_ptr = b.emit_fn_res(spv::OP_CONVERT_U_TO_PTR, ty_ptr_phys_f32, &[src_addr]);
    let dst_ptr = b.emit_fn_res(spv::OP_CONVERT_U_TO_PTR, ty_ptr_phys_f32, &[dst_addr]);
    let x = b.emit_fn_res(spv::OP_LOAD, ty_f32, &[src_ptr, spv::MEM_ACCESS_ALIGNED, 4]);
    let y = b.emit_fn_res(spv::OP_EXT_INST, ty_f32, &[glsl, spv::GLSL_FMA, x, c_2_f32, c_1_f32]);
    b.emit_fn(spv::OP_STORE, &[dst_ptr, y, spv::MEM_ACCESS_ALIGNED, 4]);
    b.emit_fn(spv::OP_BRANCH, &[lbl_exit]);

    b.emit_fn(spv::OP_LABEL, &[lbl_exit]);
    b.emit_fn(spv::OP_RETURN, &[]);
    b.emit_fn(spv::OP_FUNCTION_END, &[]);
    b.finish()
}

/// Compiles a straight-line RDNA2 (`victory_shader::ir::Program`) compute kernel directly
/// to SPIR-V 1.5 using `PhysicalStorageBuffer64`:
/// - Input `v0` is loaded from `push.src_va[gid]` (as raw `u32` bits, matching RDNA2 untyped VGPRs).
/// - All RDNA2 VALU/SALU instructions execute natively on RTX 5070 Warp32 ALUs.
/// - Final `v0` (the last write to `Reg::V(0)`) is stored to `push.dst_va[gid]`.
///
/// Phase 1 supports core GFX10 VALU/SALU arithmetic, bitwise, shift, FMA, and min/max;
/// Phase 2 extends this to structured control flow, descriptors, and texture/ray queries.
pub fn compile_rdna2_compute(
    program: &ir::Program,
    cfg: ComputeKernelConfig,
) -> Result<Vec<u32>, SpirvError> {
    if program.blocks.is_empty() {
        return Err(SpirvError::InvalidIr("program has no basic blocks"));
    }

    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_SHADER);
    b.capability(spv::CAP_INT64);
    b.capability(spv::CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    b.extension("SPV_KHR_physical_storage_buffer");
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spv::ADDR_PHYSICAL_STORAGE_BUFFER_64, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_bool = b.type_bool();
    let ty_u32 = b.type_int(32, 0);
    let ty_u64 = b.type_int(64, 0);
    let ty_f32 = b.type_float(32);
    let ty_uvec3 = b.type_vector(ty_u32, 3);

    let ty_push_struct = b.type_struct(&[ty_u64, ty_u64, ty_u32, ty_u32]);
    b.decorate(ty_push_struct, spv::DEC_BLOCK, &[]);
    b.member_decorate(ty_push_struct, 0, spv::DEC_OFFSET, &[0]);
    b.member_decorate(ty_push_struct, 1, spv::DEC_OFFSET, &[8]);
    b.member_decorate(ty_push_struct, 2, spv::DEC_OFFSET, &[16]);
    b.member_decorate(ty_push_struct, 3, spv::DEC_OFFSET, &[20]);

    let ty_ptr_push = b.type_pointer(spv::STORAGE_PUSH_CONSTANT, ty_push_struct);
    let ty_ptr_push_u64 = b.type_pointer(spv::STORAGE_PUSH_CONSTANT, ty_u64);
    let ty_ptr_push_u32 = b.type_pointer(spv::STORAGE_PUSH_CONSTANT, ty_u32);
    let ty_ptr_input_uvec3 = b.type_pointer(spv::STORAGE_INPUT, ty_uvec3);
    let ty_ptr_phys_u32 = b.type_pointer(spv::STORAGE_PHYSICAL_STORAGE_BUFFER, ty_u32);

    let var_push = b.global_variable(ty_ptr_push, spv::STORAGE_PUSH_CONSTANT);
    let var_gid = b.global_variable(ty_ptr_input_uvec3, spv::STORAGE_INPUT);
    b.decorate(var_gid, spv::DEC_BUILTIN, &[spv::BUILTIN_GLOBAL_INVOCATION_ID]);

    let c_0 = b.constant_u32(ty_u32, 0);
    let c_1 = b.constant_u32(ty_u32, 1);
    let c_2 = b.constant_u32(ty_u32, 2);
    let c_4_u64 = b.constant_u64(ty_u64, 4);

    // Cache u32 constants so we never emit duplicates.
    let mut u32_consts: HashMap<u32, u32> = HashMap::new();
    u32_consts.insert(0, c_0);
    u32_consts.insert(1, c_1);
    u32_consts.insert(2, c_2);

    let mut get_const_u32 = |b: &mut ModuleBuilder, v: u32| -> u32 {
        *u32_consts
            .entry(v)
            .or_insert_with(|| b.constant_u32(ty_u32, v))
    };

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    b.entry_point(spv::EXEC_MODEL_GL_COMPUTE, fn_main, "main", &[var_gid]);
    b.execution_mode(fn_main, spv::EXEC_MODE_LOCAL_SIZE, &cfg.local_size);

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl_entry = b.fresh_id();
    let lbl_body = b.fresh_id();
    let lbl_exit = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl_entry]);

    let gid_vec = b.emit_fn_res(spv::OP_LOAD, ty_uvec3, &[var_gid]);
    let gid_x = b.emit_fn_res(spv::OP_COMPOSITE_EXTRACT, ty_u32, &[gid_vec, 0]);
    let p_count = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c_2]);
    let count = b.emit_fn_res(spv::OP_LOAD, ty_u32, &[p_count]);
    let oob = b.emit_fn_res(spv::OP_U_GREATER_THAN_EQUAL, ty_bool, &[gid_x, count]);
    b.emit_fn(spv::OP_SELECTION_MERGE, &[lbl_exit, spv::SEL_CTRL_NONE]);
    b.emit_fn(spv::OP_BRANCH_CONDITIONAL, &[oob, lbl_exit, lbl_body]);

    b.emit_fn(spv::OP_LABEL, &[lbl_body]);
    let p_src_va = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c_0]);
    let src_va = b.emit_fn_res(spv::OP_LOAD, ty_u64, &[p_src_va]);
    let p_dst_va = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c_1]);
    let dst_va = b.emit_fn_res(spv::OP_LOAD, ty_u64, &[p_dst_va]);

    let gid_u64 = b.emit_fn_res(spv::OP_U_CONVERT, ty_u64, &[gid_x]);
    let byte_off = b.emit_fn_res(spv::OP_I_MUL, ty_u64, &[gid_u64, c_4_u64]);
    let src_addr = b.emit_fn_res(spv::OP_I_ADD, ty_u64, &[src_va, byte_off]);
    let dst_addr = b.emit_fn_res(spv::OP_I_ADD, ty_u64, &[dst_va, byte_off]);

    let src_ptr = b.emit_fn_res(spv::OP_CONVERT_U_TO_PTR, ty_ptr_phys_u32, &[src_addr]);
    let dst_ptr = b.emit_fn_res(spv::OP_CONVERT_U_TO_PTR, ty_ptr_phys_u32, &[dst_addr]);
    let v0_init = b.emit_fn_res(spv::OP_LOAD, ty_u32, &[src_ptr, spv::MEM_ACCESS_ALIGNED, 4]);

    // Map victory_shader::ir::Value -> SPIR-V u32 SSA ID.
    let mut vals: HashMap<Value, u32> = HashMap::new();
    let mut last_v0 = v0_init;
    for &(reg, val) in &program.inputs {
        let spv_id = match reg {
            Reg::V(0) => v0_init,
            Reg::V(1) => gid_x,
            _ => c_0,
        };
        vals.insert(val, spv_id);
    }

    let inline_const_bits = |code: u8| -> u32 {
        match code {
            128..=192 => u32::from(code - 128),
            193..=208 => (-((code - 192) as i32)) as u32,
            240 => 0.5f32.to_bits(),
            241 => (-0.5f32).to_bits(),
            242 => 1.0f32.to_bits(),
            243 => (-1.0f32).to_bits(),
            244 => 2.0f32.to_bits(),
            245 => (-2.0f32).to_bits(),
            246 => 4.0f32.to_bits(),
            247 => (-4.0f32).to_bits(),
            248 => (1.0f32 / (2.0f32 * std::f32::consts::PI)).to_bits(),
            _ => 0,
        }
    };

    let resolve_op = |op: Operand,
                      inst: &ir::Inst,
                      vals: &HashMap<Value, u32>,
                      b: &mut ModuleBuilder,
                      get_const_u32: &mut dyn FnMut(&mut ModuleBuilder, u32) -> u32|
     -> u32 {
        match op {
            Operand::Vector { reg, .. } => {
                let r = Reg::V(reg);
                inst.reads
                    .iter()
                    .find(|(rd, _)| *rd == r)
                    .and_then(|(_, val)| vals.get(val).copied())
                    .unwrap_or(c_0)
            }
            Operand::Scalar { code, .. } => {
                let r = Reg::S(code);
                inst.reads
                    .iter()
                    .find(|(rd, _)| *rd == r)
                    .and_then(|(_, val)| vals.get(val).copied())
                    .unwrap_or(c_0)
            }
            Operand::Const(code) => get_const_u32(b, inline_const_bits(code)),
            Operand::Literal(lit) => get_const_u32(b, lit),
            Operand::Attr { .. } => c_0,
        }
    };

    // Lower entry block instructions (Phase 1 straight-line VALU/SALU core).
    let block = &program.blocks[0];
    for inst in &block.insts {
        let name = inst.name();
        if name == "s_endpgm" || name == "s_nop" || name.starts_with("s_waitcnt") {
            continue;
        }
        let (srcs, dst_op): (&[Operand], Option<Operand>) = match &inst.fields {
            Fields::Valu(v) => (&v.src, v.dst),
            Fields::Sop { dst, src, .. } => (src, *dst),
            _ => continue,
        };
        let mut op_at = |idx: usize, b: &mut ModuleBuilder| -> u32 {
            srcs.get(idx)
                .copied()
                .map(|o| resolve_op(o, inst, &vals, b, &mut get_const_u32))
                .unwrap_or(c_0)
        };
        let res_u32: u32 = match name {
            "v_mov_b32" | "s_mov_b32" => op_at(0, &mut b),
            "v_add_f32" => {
                let s0 = op_at(0, &mut b);
                let s1 = op_at(1, &mut b);
                let a = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s0]);
                let c = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s1]);
                let r = b.emit_fn_res(spv::OP_F_ADD, ty_f32, &[a, c]);
                b.emit_fn_res(spv::OP_BITCAST, ty_u32, &[r])
            }
            "v_sub_f32" => {
                let s0 = op_at(0, &mut b);
                let s1 = op_at(1, &mut b);
                let a = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s0]);
                let c = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s1]);
                let r = b.emit_fn_res(spv::OP_F_SUB, ty_f32, &[a, c]);
                b.emit_fn_res(spv::OP_BITCAST, ty_u32, &[r])
            }
            "v_mul_f32" | "v_mul_legacy_f32" => {
                let s0 = op_at(0, &mut b);
                let s1 = op_at(1, &mut b);
                let a = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s0]);
                let c = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s1]);
                let r = b.emit_fn_res(spv::OP_F_MUL, ty_f32, &[a, c]);
                b.emit_fn_res(spv::OP_BITCAST, ty_u32, &[r])
            }
            "v_fma_f32" | "v_fmac_f32" | "v_mad_f32" | "v_mac_f32" => {
                let s0 = op_at(0, &mut b);
                let s1 = op_at(1, &mut b);
                let s2 = srcs
                    .get(2)
                    .copied()
                    .or(dst_op)
                    .map(|o| resolve_op(o, inst, &vals, &mut b, &mut get_const_u32))
                    .unwrap_or(c_0);
                let a = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s0]);
                let c = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s1]);
                let d = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s2]);
                let r = b.emit_fn_res(spv::OP_EXT_INST, ty_f32, &[glsl, spv::GLSL_FMA, a, c, d]);
                b.emit_fn_res(spv::OP_BITCAST, ty_u32, &[r])
            }
            "v_min_f32" => {
                let s0 = op_at(0, &mut b);
                let s1 = op_at(1, &mut b);
                let a = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s0]);
                let c = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s1]);
                let r = b.emit_fn_res(spv::OP_EXT_INST, ty_f32, &[glsl, spv::GLSL_FMIN, a, c]);
                b.emit_fn_res(spv::OP_BITCAST, ty_u32, &[r])
            }
            "v_max_f32" => {
                let s0 = op_at(0, &mut b);
                let s1 = op_at(1, &mut b);
                let a = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s0]);
                let c = b.emit_fn_res(spv::OP_BITCAST, ty_f32, &[s1]);
                let r = b.emit_fn_res(spv::OP_EXT_INST, ty_f32, &[glsl, spv::GLSL_FMAX, a, c]);
                b.emit_fn_res(spv::OP_BITCAST, ty_u32, &[r])
            }
            "v_add_nc_u32" | "s_add_u32" | "s_add_i32" => {
                let s0 = op_at(0, &mut b);
                let s1 = op_at(1, &mut b);
                b.emit_fn_res(spv::OP_I_ADD, ty_u32, &[s0, s1])
            }
            "v_sub_nc_u32" | "s_sub_u32" | "s_sub_i32" => {
                let s0 = op_at(0, &mut b);
                let s1 = op_at(1, &mut b);
                b.emit_fn_res(spv::OP_I_SUB, ty_u32, &[s0, s1])
            }
            "v_mul_lo_u32" | "s_mul_i32" => {
                let s0 = op_at(0, &mut b);
                let s1 = op_at(1, &mut b);
                b.emit_fn_res(spv::OP_I_MUL, ty_u32, &[s0, s1])
            }
            "v_and_b32" | "s_and_b32" => {
                let s0 = op_at(0, &mut b);
                let s1 = op_at(1, &mut b);
                b.emit_fn_res(spv::OP_BITWISE_AND, ty_u32, &[s0, s1])
            }
            "v_or_b32" | "s_or_b32" => {
                let s0 = op_at(0, &mut b);
                let s1 = op_at(1, &mut b);
                b.emit_fn_res(spv::OP_BITWISE_OR, ty_u32, &[s0, s1])
            }
            "v_xor_b32" | "s_xor_b32" => {
                let s0 = op_at(0, &mut b);
                let s1 = op_at(1, &mut b);
                b.emit_fn_res(spv::OP_BITWISE_XOR, ty_u32, &[s0, s1])
            }
            "v_lshlrev_b32" => {
                let shift = op_at(0, &mut b);
                let val = op_at(1, &mut b);
                b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, ty_u32, &[val, shift])
            }
            "v_lshrrev_b32" => {
                let shift = op_at(0, &mut b);
                let val = op_at(1, &mut b);
                b.emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, ty_u32, &[val, shift])
            }
            "v_ashrrev_i32" => {
                let shift = op_at(0, &mut b);
                let val = op_at(1, &mut b);
                b.emit_fn_res(spv::OP_SHIFT_RIGHT_ARITHMETIC, ty_u32, &[val, shift])
            }
            other => return Err(SpirvError::UnsupportedInst(other.to_string())),
        };

        for &(reg, val) in &inst.writes {
            vals.insert(val, res_u32);
            if reg == Reg::V(0) {
                last_v0 = res_u32;
            }
        }
    }

    b.emit_fn(spv::OP_STORE, &[dst_ptr, last_v0, spv::MEM_ACCESS_ALIGNED, 4]);
    b.emit_fn(spv::OP_BRANCH, &[lbl_exit]);

    b.emit_fn(spv::OP_LABEL, &[lbl_exit]);
    b.emit_fn(spv::OP_RETURN, &[]);
    b.emit_fn(spv::OP_FUNCTION_END, &[]);
    Ok(b.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_kernel_has_valid_spirv_header() {
        let words = emit_rebar_fma_benchmark_kernel(64);
        assert_eq!(words[0], spv::MAGIC);
        assert_eq!(words[1], spv::VERSION_1_5);
        assert!(words[3] > 10, "ID bound should be populated");
        assert!(words.len() > 60);
    }

    #[test]
    fn compile_real_gfx10_rdna2_bytes_to_spirv() {
        // Real GFX10 RDNA2 machine code:
        //   v_add_f32_e32 v0, v0, v0   (VOP2 opcode 0x03: dst=0, vsrc1=0, src0=256 (v0))
        //   v_add_f32_e32 v0, 1.0, v0  (VOP2 opcode 0x03: dst=0, vsrc1=0, src0=242 (inline +1.0))
        //   s_endpgm                   (0xbf810000)
        let add_self: u32 = (0x03 << 25) | (0 << 17) | (0 << 9) | 256;
        let add_one: u32 = (0x03 << 25) | (0 << 17) | (0 << 9) | 242;
        let endpgm: u32 = 0xbf81_0000;
        let mut code = Vec::new();
        code.extend_from_slice(&add_self.to_le_bytes());
        code.extend_from_slice(&add_one.to_le_bytes());
        code.extend_from_slice(&endpgm.to_le_bytes());

        let prog = victory_shader::ir::build(&code, false, 4).expect("GFX10 decode + SSA IR");
        let spirv = compile_rdna2_compute(&prog, ComputeKernelConfig::default())
            .expect("RDNA2 -> SPIR-V 1.5 compile");
        assert_eq!(spirv[0], spv::MAGIC);
        assert_eq!(spirv[1], spv::VERSION_1_5);
    }
}
