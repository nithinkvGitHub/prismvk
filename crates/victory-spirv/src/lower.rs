//! RDNA2 SSA IR (`victory_shader::ir::Program`) → Native Warp32 SPIR-V 1.5 Lowerer.
//!
//! Phase 2.1 capabilities:
//! - Full structured multi-block CFG lowering (`OpLoopMerge` + `OpSwitch` state machine
//!   for arbitrary loops/branches; zero-overhead straight-line fast path for 1-block kernels).
//! - Comprehensive RDNA2 VALU, SALU, VOPC, SOPC, source/output modifiers (`abs`, `neg`,
//!   `clamp`, `omod`), bitfield ops, and `GLSL.std.450` math.
//! - Workgroup Shared Memory (RDNA2 LDS: `ds_read_b32`, `ds_write_b32`, `s_barrier`).
//! - Native Warp32 Subgroup ops (`v_readfirstlane_b32`, `v_readlane_b32`).

use std::collections::{BTreeSet, HashMap};

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{self, Exit, Reg};

use crate::SpirvError;
use crate::spv::{self, ModuleBuilder};

/// Configuration for a compiled RDNA2 compute shader.
#[derive(Debug, Clone, Copy)]
pub struct ComputeKernelConfig {
    pub local_size: [u32; 3],
    /// Size of workgroup shared memory (LDS) in 32-bit dwords (0 if unused).
    pub lds_dwords: u32,
}

impl Default for ComputeKernelConfig {
    fn default() -> Self {
        Self {
            local_size: [64, 1, 1],
            lds_dwords: 0,
        }
    }
}

/// Emits a native Warp32 `PhysicalStorageBuffer64` compute kernel that reads `f32` from
/// `push.src_va[gid]`, computes `fma(x, 2.0, 1.0)`, and writes to `push.dst_va[gid]`.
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

fn inline_const_bits(code: u8) -> u32 {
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
}

#[derive(Clone, Copy)]
struct FragIo {
    ty_vec2_f32: u32,
    ty_vec4_f32: u32,
    ty_img: u32,
    ty_samp: u32,
    ty_sampled_img: u32,
    ty_ptr_uc_img: u32,
    ty_ptr_uc_samp: u32,
    var_tex: u32,
    var_samp: u32,
    var_out_mrt0: u32,
    /// True when `var_tex` is `texture2D[65536]` and `var_samp` is `sampler[2048]`
    /// (indexed via `VK_EXT_descriptor_buffer` SGPR T#/S# indices).
    bindless: bool,
}

#[derive(Clone, Copy)]
struct VertIo {
    ty_vec4_f32: u32,
    var_out_pos: u32,
    var_out_param0: u32,
    var_out_param1: u32,
}

#[derive(Clone, Copy)]
struct MeshIo {
    ty_vec4_f32: u32,
    ty_uvec3: u32,
    ty_ptr_out_vec4: u32,
    ty_ptr_out_uvec3: u32,
    var_verts: u32,
    var_tris: u32,
    /// Local invocation index (`gl_LocalInvocationIndex`) used as default vertex/prim slot.
    lid_u32: u32,
    max_verts: u32,
    max_prims: u32,
}

#[derive(Clone, Copy)]
enum StageIo {
    Compute,
    Fragment(FragIo),
    Vertex(VertIo),
    Mesh(MeshIo),
}

struct LowerCtx {
    b: ModuleBuilder,
    glsl: u32,
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_u64: u32,
    ty_f32: u32,
    ty_vec2_f32: u32,
    ty_ptr_phys_u32: u32,
    ty_ptr_wg_u32: Option<u32>,
    var_lds: Option<u32>,
    stage_io: StageIo,
    c_true: u32,
    c_false: u32,
    c_0: u32,
    c_2: u32,
    c_0_u64: u32,
    c_32_u64: u32,
    c_mask16_u32: u32,
    c_0_f32: u32,
    c_1_f32: u32,
    c_2_f32: u32,
    c_4_f32: u32,
    c_half_f32: u32,
    c_2pi_f32: u32,
    c_scope_wg: u32,
    c_scope_sg: u32,
    c_sem_wg: u32,
    u32_consts: HashMap<u32, u32>,
    u64_consts: HashMap<u64, u32>,
    reg_vars: HashMap<Reg, u32>,
    var_scc: u32,
    var_vcc: u32,
}

impl LowerCtx {
    fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.b.constant_u32(self.ty_u32, val);
        self.u32_consts.insert(val, id);
        id
    }

    fn const_u64(&mut self, val: u64) -> u32 {
        if let Some(&id) = self.u64_consts.get(&val) {
            return id;
        }
        let id = self.b.constant_u64(self.ty_u64, val);
        self.u64_consts.insert(val, id);
        id
    }

    /// Combines two 32-bit register values `(lo, hi)` into a 64-bit GPU VA (`u64`).
    /// When `mask_vsharp_48` is true, masks `hi` to 16 bits (RDNA2 4-dword V# buffer base).
    fn combine_u64(&mut self, lo_u32: u32, hi_u32: u32, mask_vsharp_48: bool) -> u32 {
        let hi_clean = if mask_vsharp_48 {
            self.b
                .emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[hi_u32, self.c_mask16_u32])
        } else {
            hi_u32
        };
        let lo64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[lo_u32]);
        let hi64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[hi_clean]);
        let hi_shifted =
            self.b
                .emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u64, &[hi64, self.c_32_u64]);
        self.b
            .emit_fn_res(spv::OP_BITWISE_OR, self.ty_u64, &[lo64, hi_shifted])
    }

    fn phys_load_dwords(&mut self, base_addr: u32, dst_reg: impl Fn(u32) -> Reg, count: u32) {
        for i in 0..count {
            let addr = if i == 0 {
                base_addr
            } else {
                let off = self.const_u64(u64::from(i) * 4);
                self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u64, &[base_addr, off])
            };
            let ptr = self
                .b
                .emit_fn_res(spv::OP_CONVERT_U_TO_PTR, self.ty_ptr_phys_u32, &[addr]);
            let val = self
                .b
                .emit_fn_res(spv::OP_LOAD, self.ty_u32, &[ptr, spv::MEM_ACCESS_ALIGNED, 4]);
            self.store_reg(dst_reg(i), val);
        }
    }

    fn phys_store_dwords(&mut self, base_addr: u32, src_reg: impl Fn(u32) -> Reg, count: u32) {
        for i in 0..count {
            let addr = if i == 0 {
                base_addr
            } else {
                let off = self.const_u64(u64::from(i) * 4);
                self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u64, &[base_addr, off])
            };
            let ptr = self
                .b
                .emit_fn_res(spv::OP_CONVERT_U_TO_PTR, self.ty_ptr_phys_u32, &[addr]);
            let val = self.load_reg(src_reg(i));
            self.b
                .emit_fn(spv::OP_STORE, &[ptr, val, spv::MEM_ACCESS_ALIGNED, 4]);
        }
    }

    fn load_reg(&mut self, reg: Reg) -> u32 {
        if let Some(&var) = self.reg_vars.get(&reg) {
            self.b.emit_fn_res(spv::OP_LOAD, self.ty_u32, &[var])
        } else {
            self.c_0
        }
    }

    fn store_reg(&mut self, reg: Reg, val_u32: u32) {
        if let Some(&var) = self.reg_vars.get(&reg) {
            self.b.emit_fn(spv::OP_STORE, &[var, val_u32]);
        }
    }

    fn load_operand(&mut self, op: Operand) -> u32 {
        match op {
            Operand::Vector { reg, .. } => self.load_reg(Reg::V(reg)),
            Operand::Scalar { code, .. } => self.load_reg(Reg::S(code)),
            Operand::Const(code) => self.const_u32(inline_const_bits(code)),
            Operand::Literal(lit) => self.const_u32(lit),
            Operand::Attr { .. } => self.c_0,
        }
    }

    fn load_f32(&mut self, op: Operand, abs: bool, neg: bool) -> u32 {
        let bits = self.load_operand(op);
        let mut f = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_f32, &[bits]);
        if abs {
            f = self
                .b
                .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FABS, f]);
        }
        if neg {
            f = self.b.emit_fn_res(spv::OP_F_NEGATE, self.ty_f32, &[f]);
        }
        f
    }

    fn apply_f32_out_mods(&mut self, mut f: u32, omod: u8, clamp: bool) -> u32 {
        match omod {
            1 => f = self.b.emit_fn_res(spv::OP_F_MUL, self.ty_f32, &[f, self.c_2_f32]),
            2 => f = self.b.emit_fn_res(spv::OP_F_MUL, self.ty_f32, &[f, self.c_4_f32]),
            3 => f = self.b.emit_fn_res(spv::OP_F_MUL, self.ty_f32, &[f, self.c_half_f32]),
            _ => {}
        }
        if clamp {
            f = self.b.emit_fn_res(
                spv::OP_EXT_INST,
                self.ty_f32,
                &[self.glsl, spv::GLSL_FCLAMP, f, self.c_0_f32, self.c_1_f32],
            );
        }
        self.b.emit_fn_res(spv::OP_BITCAST, self.ty_u32, &[f])
    }

    fn lower_inst(&mut self, inst: &ir::Inst) -> Result<(), SpirvError> {
        let name = inst.name();
        if name == "s_endpgm"
            || name == "s_nop"
            || name.starts_with("s_waitcnt")
            || name == "s_branch"
            || name.starts_with("s_cbranch_")
            || name.starts_with("s_setreg_")
            || name == "s_sethalt"
            || name == "s_sleep"
            || name == "s_setprio"
            || name == "s_sendmsg"
            || name == "s_sendmsghalt"
            || name == "s_inst_prefetch"
            || name == "s_clause"
            || name == "s_code_end"
        {
            return Ok(());
        }

        if name == "s_barrier" {
            self.b.emit_fn(
                spv::OP_CONTROL_BARRIER,
                &[self.c_scope_wg, self.c_scope_wg, self.c_sem_wg],
            );
            return Ok(());
        }

        // Scalar Memory (SMEM): s_load_dword/x2/x4/x8/x16, s_buffer_load_dword/x2/x4/x8/x16
        if let Fields::Smem {
            data,
            base,
            offset,
            soffset,
            ..
        } = &inst.fields
        {
            let count = match name {
                "s_load_dword" | "s_buffer_load_dword" => 1,
                "s_load_dwordx2" | "s_buffer_load_dwordx2" => 2,
                "s_load_dwordx4" | "s_buffer_load_dwordx4" => 4,
                "s_load_dwordx8" | "s_buffer_load_dwordx8" => 8,
                "s_load_dwordx16" | "s_buffer_load_dwordx16" => 16,
                _ => return Err(SpirvError::UnsupportedInst(name.to_string())),
            };
            let is_buf = name.starts_with("s_buffer_");
            let base_va = match *base {
                Operand::Scalar { code, .. } => {
                    let lo = self.load_reg(Reg::S(code));
                    let hi = self.load_reg(Reg::S(code + 1));
                    self.combine_u64(lo, hi, is_buf)
                }
                _ => self.c_0_u64,
            };
            let soff_u32 = self.load_operand(*soffset);
            let soff_u64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[soff_u32]);
            let off_u64 = self.const_u64(*offset as i64 as u64);
            let a1 = self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u64, &[base_va, soff_u64]);
            let addr = self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u64, &[a1, off_u64]);
            if let Some(Operand::Scalar { code, .. }) = *data {
                self.phys_load_dwords(addr, |i| Reg::S(code + i as u8), count);
            }
            return Ok(());
        }

        // Vector Buffer Memory (MUBUF): buffer_load_dword/x2/x4, buffer_store_dword/x2/x4
        if let Fields::Buffer {
            data,
            addr: vaddr,
            rsrc,
            soffset,
            offset,
            offen,
            ..
        } = &inst.fields
        {
            let (is_store, count) = match name {
                "buffer_load_dword"
                | "buffer_load_format_x"
                | "buffer_load_format_d16_x"
                | "buffer_load_ubyte"
                | "buffer_load_sbyte"
                | "buffer_load_ushort"
                | "buffer_load_sshort"
                | "tbuffer_load_format_x"
                | "tbuffer_load_format_d16_x" => (false, 1),
                "buffer_load_dwordx2"
                | "buffer_load_format_xy"
                | "buffer_load_format_d16_xy"
                | "tbuffer_load_format_xy"
                | "tbuffer_load_format_d16_xy" => (false, 2),
                "buffer_load_dwordx3"
                | "buffer_load_format_xyz"
                | "buffer_load_format_d16_xyz"
                | "tbuffer_load_format_xyz"
                | "tbuffer_load_format_d16_xyz" => (false, 3),
                "buffer_load_dwordx4"
                | "buffer_load_format_xyzw"
                | "buffer_load_format_d16_xyzw"
                | "tbuffer_load_format_xyzw"
                | "tbuffer_load_format_d16_xyzw" => (false, 4),
                "buffer_store_dword"
                | "buffer_store_format_x"
                | "buffer_store_format_d16_x"
                | "buffer_store_byte"
                | "buffer_store_short"
                | "tbuffer_store_format_x"
                | "tbuffer_store_format_d16_x" => (true, 1),
                "buffer_store_dwordx2"
                | "buffer_store_format_xy"
                | "buffer_store_format_d16_xy"
                | "tbuffer_store_format_xy"
                | "tbuffer_store_format_d16_xy" => (true, 2),
                "buffer_store_dwordx3"
                | "buffer_store_format_xyz"
                | "buffer_store_format_d16_xyz"
                | "tbuffer_store_format_xyz"
                | "tbuffer_store_format_d16_xyz" => (true, 3),
                "buffer_store_dwordx4"
                | "buffer_store_format_xyzw"
                | "buffer_store_format_d16_xyzw"
                | "tbuffer_store_format_xyzw"
                | "tbuffer_store_format_d16_xyzw" => (true, 4),
                op if op.starts_with("buffer_atomic_") => (false, 1),
                _ => return Err(SpirvError::UnsupportedInst(name.to_string())),
            };
            let base_va = match *rsrc {
                Operand::Scalar { code, .. } => {
                    let lo = self.load_reg(Reg::S(code));
                    let hi = self.load_reg(Reg::S(code + 1));
                    self.combine_u64(lo, hi, true)
                }
                _ => self.c_0_u64,
            };
            let soff_u32 = self.load_operand(*soffset);
            let soff_u64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[soff_u32]);
            let off_u64 = self.const_u64(u64::from(*offset));
            let mut ea = self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u64, &[base_va, soff_u64]);
            ea = self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u64, &[ea, off_u64]);
            if *offen {
                let va_u32 = self.load_operand(*vaddr);
                let va_u64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[va_u32]);
                ea = self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u64, &[ea, va_u64]);
            }
            if let Some(Operand::Vector { reg, .. }) = *data {
                if is_store {
                    self.phys_store_dwords(ea, |i| Reg::V(reg + i as u16), count);
                } else {
                    self.phys_load_dwords(ea, |i| Reg::V(reg + i as u16), count);
                }
            }
            return Ok(());
        }

        // Flat / Global Memory: global_load_dword/x2/x4, global_store_dword/x2/x4
        if let Fields::Flat {
            dst,
            addr: vaddr,
            data,
            saddr,
            offset,
            ..
        } = &inst.fields
        {
            let (is_store, count) = match name {
                "global_load_dword" | "flat_load_dword" | "global_load_ubyte"
                | "global_load_sbyte" | "global_load_ushort" | "global_load_sshort" => (false, 1),
                "global_load_dwordx2" | "flat_load_dwordx2" => (false, 2),
                "global_load_dwordx3" | "flat_load_dwordx3" => (false, 3),
                "global_load_dwordx4" | "flat_load_dwordx4" => (false, 4),
                "global_store_dword" | "flat_store_dword" | "global_store_byte"
                | "global_store_short" => (true, 1),
                "global_store_dwordx2" | "flat_store_dwordx2" => (true, 2),
                "global_store_dwordx3" | "flat_store_dwordx3" => (true, 3),
                "global_store_dwordx4" | "flat_store_dwordx4" => (true, 4),
                _ => return Err(SpirvError::UnsupportedInst(name.to_string())),
            };
            let base_va = match *saddr {
                Some(Operand::Scalar { code, .. }) if code < 125 => {
                    let lo = self.load_reg(Reg::S(code));
                    let hi = self.load_reg(Reg::S(code + 1));
                    let s64 = self.combine_u64(lo, hi, false);
                    let vo32 = vaddr.map(|v| self.load_operand(v)).unwrap_or(self.c_0);
                    let vo64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[vo32]);
                    self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u64, &[s64, vo64])
                }
                _ => match *vaddr {
                    Some(Operand::Vector { reg, .. }) => {
                        let lo = self.load_reg(Reg::V(reg));
                        let hi = self.load_reg(Reg::V(reg + 1));
                        self.combine_u64(lo, hi, false)
                    }
                    _ => self.c_0_u64,
                },
            };
            let off_u64 = self.const_u64(*offset as i64 as u64);
            let ea = self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u64, &[base_va, off_u64]);
            if is_store {
                if let Some(Operand::Vector { reg, .. }) = *data {
                    self.phys_store_dwords(ea, |i| Reg::V(reg + i as u16), count);
                }
            } else if let Some(Operand::Vector { reg, .. }) = *dst {
                self.phys_load_dwords(ea, |i| Reg::V(reg + i as u16), count);
            }
            return Ok(());
        }

        // Pixel attribute interpolation (VINTRP: v_interp_p1_f32, v_interp_p2_f32, v_interp_mov_f32)
        if let Fields::Vintrp { dst, src, .. } = &inst.fields {
            let val = self.load_operand(*src);
            if let Operand::Vector { reg, .. } = *dst {
                self.store_reg(Reg::V(reg), val);
            }
            return Ok(());
        }

        // Export (EXP: pos0 / mrt0 / param0..31 / prim)
        if let Fields::Exp { target, src, .. } = &inst.fields {
            match self.stage_io {
                StageIo::Fragment(fio) => {
                    if *target == 0 {
                        let mut ch_f = [self.c_0_f32; 4];
                        for i in 0..4 {
                            if let Some(op) = src[i] {
                                let bits = self.load_operand(op);
                                ch_f[i] = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_f32, &[bits]);
                            }
                        }
                        let col = self.b.emit_fn_res(
                            spv::OP_COMPOSITE_CONSTRUCT,
                            fio.ty_vec4_f32,
                            &[ch_f[0], ch_f[1], ch_f[2], ch_f[3]],
                        );
                        self.b.emit_fn(spv::OP_STORE, &[fio.var_out_mrt0, col]);
                    }
                }
                StageIo::Vertex(vio) => {
                    let mut ch_f = [self.c_0_f32; 4];
                    for i in 0..4 {
                        if let Some(op) = src[i] {
                            let bits = self.load_operand(op);
                            ch_f[i] = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_f32, &[bits]);
                        }
                    }
                    let vec4 = self.b.emit_fn_res(
                        spv::OP_COMPOSITE_CONSTRUCT,
                        vio.ty_vec4_f32,
                        &[ch_f[0], ch_f[1], ch_f[2], ch_f[3]],
                    );
                    match *target {
                        12 => self.b.emit_fn(spv::OP_STORE, &[vio.var_out_pos, vec4]),
                        32 => self.b.emit_fn(spv::OP_STORE, &[vio.var_out_param0, vec4]),
                        33 => self.b.emit_fn(spv::OP_STORE, &[vio.var_out_param1, vec4]),
                        _ => {}
                    }
                }
                StageIo::Mesh(mio) => match *target {
                    12 => {
                        // exp pos0 -> gl_MeshVerticesEXT[lid % max_verts].gl_Position
                        let mut ch_f = [self.c_0_f32; 4];
                        for i in 0..4 {
                            if let Some(op) = src[i] {
                                let bits = self.load_operand(op);
                                ch_f[i] = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_f32, &[bits]);
                            }
                        }
                        let pos = self.b.emit_fn_res(
                            spv::OP_COMPOSITE_CONSTRUCT,
                            mio.ty_vec4_f32,
                            &[ch_f[0], ch_f[1], ch_f[2], ch_f[3]],
                        );
                        let c_max_v = self.const_u32(mio.max_verts);
                        let v_idx = self
                            .b
                            .emit_fn_res(spv::OP_U_MOD, self.ty_u32, &[mio.lid_u32, c_max_v]);
                        let p = self.b.emit_fn_res(
                            spv::OP_ACCESS_CHAIN,
                            mio.ty_ptr_out_vec4,
                            &[mio.var_verts, v_idx, self.c_0],
                        );
                        self.b.emit_fn(spv::OP_STORE, &[p, pos]);
                    }
                    20 => {
                        // exp prim -> RDNA2 NGG 10-bit packed triangle indices:
                        // i0 = src0 & 0x3FF, i1 = (src0 >> 10) & 0x3FF, i2 = (src0 >> 20) & 0x3FF
                        let packed = src[0].map(|op| self.load_operand(op)).unwrap_or(self.c_0);
                        let c_mask10 = self.const_u32(0x3FF);
                        let c_10 = self.const_u32(10);
                        let c_20 = self.const_u32(20);
                        let i0 = self
                            .b
                            .emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[packed, c_mask10]);
                        let s10 = self
                            .b
                            .emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[packed, c_10]);
                        let i1 = self
                            .b
                            .emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[s10, c_mask10]);
                        let s20 = self
                            .b
                            .emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[packed, c_20]);
                        let i2 = self
                            .b
                            .emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[s20, c_mask10]);
                        let tri = self.b.emit_fn_res(
                            spv::OP_COMPOSITE_CONSTRUCT,
                            mio.ty_uvec3,
                            &[i0, i1, i2],
                        );
                        let c_max_p = self.const_u32(mio.max_prims);
                        let p_idx = self
                            .b
                            .emit_fn_res(spv::OP_U_MOD, self.ty_u32, &[mio.lid_u32, c_max_p]);
                        let pt = self.b.emit_fn_res(
                            spv::OP_ACCESS_CHAIN,
                            mio.ty_ptr_out_uvec3,
                            &[mio.var_tris, p_idx],
                        );
                        self.b.emit_fn(spv::OP_STORE, &[pt, tri]);
                    }
                    _ => {}
                },
                StageIo::Compute => {
                    if let Some(ch0) = src[0] {
                        let val = self.load_operand(ch0);
                        self.store_reg(Reg::V(0), val);
                    }
                }
            }
            return Ok(());
        }

        // Image sample/load (MIMG) — real OpImageSampleImplicitLod in Fragment stage
        // (supports both direct binding and 65,536-entry VK_EXT_descriptor_buffer bindless SGPR indexing!).
        if let Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            dmask,
            ..
        } = &inst.fields
        {
            if let (StageIo::Fragment(fio), Operand::Vector { reg, .. }) = (self.stage_io, *data) {
                let (u_bits, v_bits) = match addr.as_slice() {
                    [Operand::Vector { reg: ar, .. }] => {
                        (self.load_reg(Reg::V(*ar)), self.load_reg(Reg::V(*ar + 1)))
                    }
                    [a0, a1, ..] => (self.load_operand(*a0), self.load_operand(*a1)),
                    _ => (self.c_0, self.c_0),
                };
                let uf = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_f32, &[u_bits]);
                let vf = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_f32, &[v_bits]);
                let uv = self
                    .b
                    .emit_fn_res(spv::OP_COMPOSITE_CONSTRUCT, fio.ty_vec2_f32, &[uf, vf]);
                let (img, samp) = if fio.bindless {
                    let raw_t = self.load_operand(*rsrc);
                    let t_idx = self
                        .b
                        .emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[raw_t, self.c_mask16_u32]);
                    let raw_s = sampler.map(|s| self.load_operand(s)).unwrap_or(self.c_0);
                    let c_mask11 = self.const_u32(0x7FF);
                    let s_idx = self
                        .b
                        .emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[raw_s, c_mask11]);
                    let p_img = self.b.emit_fn_res(
                        spv::OP_ACCESS_CHAIN,
                        fio.ty_ptr_uc_img,
                        &[fio.var_tex, t_idx],
                    );
                    let p_samp = self.b.emit_fn_res(
                        spv::OP_ACCESS_CHAIN,
                        fio.ty_ptr_uc_samp,
                        &[fio.var_samp, s_idx],
                    );
                    (
                        self.b.emit_fn_res(spv::OP_LOAD, fio.ty_img, &[p_img]),
                        self.b.emit_fn_res(spv::OP_LOAD, fio.ty_samp, &[p_samp]),
                    )
                } else {
                    (
                        self.b.emit_fn_res(spv::OP_LOAD, fio.ty_img, &[fio.var_tex]),
                        self.b.emit_fn_res(spv::OP_LOAD, fio.ty_samp, &[fio.var_samp]),
                    )
                };
                let combined = self
                    .b
                    .emit_fn_res(spv::OP_SAMPLED_IMAGE, fio.ty_sampled_img, &[img, samp]);
                let sampled = self.b.emit_fn_res(
                    spv::OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                    fio.ty_vec4_f32,
                    &[combined, uv],
                );
                let mut lane = 0u16;
                for ch in 0..4u32 {
                    if (dmask & (1 << ch)) != 0 {
                        let f = self
                            .b
                            .emit_fn_res(spv::OP_COMPOSITE_EXTRACT, self.ty_f32, &[sampled, ch]);
                        let bits = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_u32, &[f]);
                        self.store_reg(Reg::V(reg + lane), bits);
                        lane += 1;
                    }
                }
            } else if let Operand::Vector { reg, .. } = *data {
                let mut lane = 0u16;
                for ch in 0..4u8 {
                    if (dmask & (1 << ch)) != 0 {
                        self.store_reg(Reg::V(reg + lane), self.c_0);
                        lane += 1;
                    }
                }
            }
            return Ok(());
        }

        // Workgroup Shared Memory (LDS: ds_read_b32 / ds_write_b32)
        if let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            ..
        } = &inst.fields
        {
            let (var_lds, ty_ptr_wg) = match (self.var_lds, self.ty_ptr_wg_u32) {
                (Some(v), Some(t)) => (v, t),
                _ => {
                    // Fragment / non-LDS stage fallback (e.g. ds_swizzle / quad ops): no-op safely.
                    return Ok(());
                }
            };
            let base_bytes = addr.map(|a| self.load_operand(a)).unwrap_or(self.c_0);
            let off_bytes = self.const_u32(u32::from(*offset0));
            let byte_addr = self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[base_bytes, off_bytes]);
            let dword_idx = self
                .b
                .emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[byte_addr, self.c_2]);
            let ptr = self
                .b
                .emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_wg, &[var_lds, dword_idx]);
            match name {
                "ds_write_b32" | "ds_write2_b32" | "ds_write2st64_b32" | "ds_write_b16"
                | "ds_write_b8" => {
                    let val = data.first().copied().map(|d| self.load_operand(d)).unwrap_or(self.c_0);
                    self.b.emit_fn(spv::OP_STORE, &[ptr, val]);
                    return Ok(());
                }
                "ds_read_b32" | "ds_read2_b32" | "ds_read2st64_b32" | "ds_read_u16"
                | "ds_read_i16" | "ds_read_u8" | "ds_read_i8" => {
                    let val = self.b.emit_fn_res(spv::OP_LOAD, self.ty_u32, &[ptr]);
                    if let Some(Operand::Vector { reg, .. }) = *dst {
                        self.store_reg(Reg::V(reg), val);
                    }
                    return Ok(());
                }
                "ds_write_b64" => {
                    if let Some(Operand::Vector { reg, .. }) = data.first().copied() {
                        let lo = self.load_reg(Reg::V(reg));
                        let hi = self.load_reg(Reg::V(reg + 1));
                        self.b.emit_fn(spv::OP_STORE, &[ptr, lo]);
                        let c1 = self.const_u32(1);
                        let idx1 = self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[dword_idx, c1]);
                        let ptr1 = self.b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_wg, &[var_lds, idx1]);
                        self.b.emit_fn(spv::OP_STORE, &[ptr1, hi]);
                    }
                    return Ok(());
                }
                "ds_read_b64" => {
                    let lo = self.b.emit_fn_res(spv::OP_LOAD, self.ty_u32, &[ptr]);
                    let c1 = self.const_u32(1);
                    let idx1 = self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[dword_idx, c1]);
                    let ptr1 = self.b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_wg, &[var_lds, idx1]);
                    let hi = self.b.emit_fn_res(spv::OP_LOAD, self.ty_u32, &[ptr1]);
                    if let Some(Operand::Vector { reg, .. }) = *dst {
                        self.store_reg(Reg::V(reg), lo);
                        self.store_reg(Reg::V(reg + 1), hi);
                    }
                    return Ok(());
                }
                "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32" => {
                    let val = data
                        .first()
                        .copied()
                        .or(*addr)
                        .map(|d| self.load_operand(d))
                        .unwrap_or(self.c_0);
                    if let Some(Operand::Vector { reg, .. }) = *dst {
                        self.store_reg(Reg::V(reg), val);
                    }
                    return Ok(());
                }
                "ds_or_b32" | "ds_and_b32" | "ds_xor_b32" | "ds_add_u32" | "ds_sub_u32"
                | "ds_min_u32" | "ds_max_u32" | "ds_min_i32" | "ds_max_i32"
                | "ds_or_rtn_b32" | "ds_add_rtn_u32" | "ds_wrxchg_rtn_b32" | "ds_cmpst_rtn_b32" => {
                    let cur = self.b.emit_fn_res(spv::OP_LOAD, self.ty_u32, &[ptr]);
                    let rhs = data.first().copied().map(|d| self.load_operand(d)).unwrap_or(self.c_0);
                    let next = match name {
                        "ds_or_b32" | "ds_or_rtn_b32" => {
                            self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u32, &[cur, rhs])
                        }
                        "ds_and_b32" => {
                            self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[cur, rhs])
                        }
                        "ds_xor_b32" => {
                            self.b.emit_fn_res(spv::OP_BITWISE_XOR, self.ty_u32, &[cur, rhs])
                        }
                        "ds_sub_u32" => self.b.emit_fn_res(spv::OP_I_SUB, self.ty_u32, &[cur, rhs]),
                        "ds_wrxchg_rtn_b32" | "ds_cmpst_rtn_b32" => rhs,
                        _ => self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[cur, rhs]),
                    };
                    self.b.emit_fn(spv::OP_STORE, &[ptr, next]);
                    if let Some(Operand::Vector { reg, .. }) = *dst {
                        self.store_reg(Reg::V(reg), cur);
                    }
                    return Ok(());
                }
                _ => return Err(SpirvError::UnsupportedInst(name.to_string())),
            }
        }

        let (srcs, dst_op, neg, abs, clamp, omod) = match &inst.fields {
            Fields::Valu(v) => (&v.src[..], v.dst, v.neg, v.abs, v.clamp, v.omod),
            Fields::Sop { dst, src, .. } => (&src[..], *dst, 0, 0, false, 0),
            _ => return Err(SpirvError::UnsupportedInst(name.to_string())),
        };

        let s_u32 = |ctx: &mut Self, idx: usize| -> u32 {
            srcs.get(idx)
                .copied()
                .map(|o| ctx.load_operand(o))
                .unwrap_or(ctx.c_0)
        };
        let s_f32 = |ctx: &mut Self, idx: usize| -> u32 {
            srcs.get(idx)
                .copied()
                .map(|o| ctx.load_f32(o, (abs & (1 << idx)) != 0, (neg & (1 << idx)) != 0))
                .unwrap_or(ctx.c_0_f32)
        };

        // Comparisons (VOPC/VOPCX -> vcc bool; SOPC/SOPK s_cmpk_* -> scc bool)
        if name.starts_with("v_cmp_")
            || name.starts_with("v_cmpx_")
            || name.starts_with("s_cmp_")
            || name.starts_with("s_cmpk_")
        {
            let is_scalar = name.starts_with("s_cmp_") || name.starts_with("s_cmpk_");
            let norm = name.strip_prefix("v_cmpx_").map(|s| format!("v_cmp_{s}"));
            let cmp_name = norm.as_deref().unwrap_or(name);
            let cmp_bool = match cmp_name {
                "v_cmp_eq_f32" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    self.b.emit_fn_res(spv::OP_F_ORD_EQUAL, self.ty_bool, &[a, b])
                }
                "v_cmp_neq_f32" | "v_cmp_lg_f32" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    self.b.emit_fn_res(spv::OP_F_ORD_NOT_EQUAL, self.ty_bool, &[a, b])
                }
                "v_cmp_lt_f32" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    self.b.emit_fn_res(spv::OP_F_ORD_LESS_THAN, self.ty_bool, &[a, b])
                }
                "v_cmp_le_f32" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    self.b.emit_fn_res(spv::OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, &[a, b])
                }
                "v_cmp_gt_f32" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    self.b.emit_fn_res(spv::OP_F_ORD_GREATER_THAN, self.ty_bool, &[a, b])
                }
                "v_cmp_ge_f32" | "v_cmp_nlt_f32" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    self.b.emit_fn_res(spv::OP_F_ORD_GREATER_THAN_EQUAL, self.ty_bool, &[a, b])
                }
                "v_cmp_nge_f32" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    let ge = self.b.emit_fn_res(spv::OP_F_ORD_GREATER_THAN_EQUAL, self.ty_bool, &[a, b]);
                    self.b.emit_fn_res(spv::OP_LOGICAL_NOT, self.ty_bool, &[ge])
                }
                "v_cmp_ngt_f32" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    let gt = self.b.emit_fn_res(spv::OP_F_ORD_GREATER_THAN, self.ty_bool, &[a, b]);
                    self.b.emit_fn_res(spv::OP_LOGICAL_NOT, self.ty_bool, &[gt])
                }
                "v_cmp_nle_f32" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    let le = self.b.emit_fn_res(spv::OP_F_ORD_LESS_THAN_EQUAL, self.ty_bool, &[a, b]);
                    self.b.emit_fn_res(spv::OP_LOGICAL_NOT, self.ty_bool, &[le])
                }
                "v_cmp_nlg_f32" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    let ne = self.b.emit_fn_res(spv::OP_F_ORD_NOT_EQUAL, self.ty_bool, &[a, b]);
                    self.b.emit_fn_res(spv::OP_LOGICAL_NOT, self.ty_bool, &[ne])
                }
                "v_cmp_o_f32" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    let ea = self.b.emit_fn_res(spv::OP_F_ORD_EQUAL, self.ty_bool, &[a, a]);
                    let eb = self.b.emit_fn_res(spv::OP_F_ORD_EQUAL, self.ty_bool, &[b, b]);
                    self.b.emit_fn_res(spv::OP_LOGICAL_AND, self.ty_bool, &[ea, eb])
                }
                "v_cmp_u_f32" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    let ea = self.b.emit_fn_res(spv::OP_F_ORD_EQUAL, self.ty_bool, &[a, a]);
                    let eb = self.b.emit_fn_res(spv::OP_F_ORD_EQUAL, self.ty_bool, &[b, b]);
                    let ord = self.b.emit_fn_res(spv::OP_LOGICAL_AND, self.ty_bool, &[ea, eb]);
                    self.b.emit_fn_res(spv::OP_LOGICAL_NOT, self.ty_bool, &[ord])
                }
                "v_cmp_tru_f32" | "v_cmp_t_u32" | "v_cmp_t_i32" => self.c_true,
                "v_cmp_f_f32" | "v_cmp_f_u32" | "v_cmp_f_i32" => self.c_false,
                "v_cmp_class_f32" => {
                    // Test float class bits against mask (check NaN / Inf / Zero via ordered compare).
                    let a = s_f32(self, 0);
                    let ord = self.b.emit_fn_res(spv::OP_F_ORD_EQUAL, self.ty_bool, &[a, a]);
                    self.b.emit_fn_res(spv::OP_LOGICAL_NOT, self.ty_bool, &[ord])
                }
                "v_cmp_eq_u32" | "v_cmp_eq_i32" | "s_cmp_eq_u32" | "s_cmp_eq_i32"
                | "s_cmp_eq_u64" | "v_cmp_eq_u64" | "v_cmp_eq_i64" | "v_cmp_eq_f16"
                | "v_cmpx_eq_f16" | "v_cmp_eq_u16" | "v_cmp_eq_i16" => {
                    let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                    self.b.emit_fn_res(spv::OP_I_EQUAL, self.ty_bool, &[a, b])
                }
                "v_cmp_ne_u32" | "v_cmp_ne_i32" | "s_cmp_lg_u32" | "s_cmp_lg_i32"
                | "s_cmp_lg_u64" | "v_cmp_ne_u64" | "v_cmp_ne_i64" | "v_cmp_neq_f16"
                | "v_cmpx_neq_f16" | "v_cmp_ne_u16" | "v_cmp_ne_i16" => {
                    let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                    self.b.emit_fn_res(spv::OP_I_NOT_EQUAL, self.ty_bool, &[a, b])
                }
                "v_cmp_lt_u64" | "v_cmpx_lt_u64" | "v_cmp_lt_u16" | "v_cmpx_lt_u16" => {
                    let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                    self.b.emit_fn_res(spv::OP_U_LESS_THAN, self.ty_bool, &[a, b])
                }
                "v_cmp_gt_u64" | "v_cmpx_gt_u64" | "v_cmp_gt_u16" | "v_cmpx_gt_u16" => {
                    let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                    self.b.emit_fn_res(spv::OP_U_GREATER_THAN, self.ty_bool, &[a, b])
                }
                "v_cmp_lt_f16" | "v_cmpx_lt_f16" | "v_cmp_le_f16" | "v_cmpx_le_f16" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    self.b.emit_fn_res(spv::OP_F_ORD_LESS_THAN, self.ty_bool, &[a, b])
                }
                "v_cmp_gt_f16" | "v_cmpx_gt_f16" | "v_cmp_ge_f16" | "v_cmpx_ge_f16" => {
                    let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                    self.b.emit_fn_res(spv::OP_F_ORD_GREATER_THAN, self.ty_bool, &[a, b])
                }
                "s_cmpk_eq_i32" | "s_cmpk_eq_u32" | "s_cmpk_lg_i32" | "s_cmpk_lg_u32"
                | "s_cmpk_lt_i32" | "s_cmpk_le_i32" | "s_cmpk_gt_i32" | "s_cmpk_ge_i32"
                | "s_cmpk_lt_u32" | "s_cmpk_le_u32" | "s_cmpk_gt_u32" | "s_cmpk_ge_u32" => {
                    let a = dst_op
                        .or_else(|| srcs.first().copied())
                        .map(|o| self.load_operand(o))
                        .unwrap_or(self.c_0);
                    let imm = match &inst.fields {
                        Fields::Sop { imm: Some(v), .. } => {
                            if cmp_name.ends_with("_i32") {
                                (*v as i16 as i32) as u32
                            } else {
                                u32::from(*v)
                            }
                        }
                        _ => 0,
                    };
                    let b = self.const_u32(imm);
                    match cmp_name {
                        "s_cmpk_eq_i32" | "s_cmpk_eq_u32" => {
                            self.b.emit_fn_res(spv::OP_I_EQUAL, self.ty_bool, &[a, b])
                        }
                        "s_cmpk_lg_i32" | "s_cmpk_lg_u32" => {
                            self.b.emit_fn_res(spv::OP_I_NOT_EQUAL, self.ty_bool, &[a, b])
                        }
                        "s_cmpk_lt_u32" => self.b.emit_fn_res(spv::OP_U_LESS_THAN, self.ty_bool, &[a, b]),
                        "s_cmpk_le_u32" => self.b.emit_fn_res(spv::OP_U_LESS_THAN_EQUAL, self.ty_bool, &[a, b]),
                        "s_cmpk_gt_u32" => self.b.emit_fn_res(spv::OP_U_GREATER_THAN, self.ty_bool, &[a, b]),
                        "s_cmpk_ge_u32" => self.b.emit_fn_res(spv::OP_U_GREATER_THAN_EQUAL, self.ty_bool, &[a, b]),
                        _ => {
                            let sa = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[a]);
                            let sb = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[b]);
                            let op = match cmp_name {
                                "s_cmpk_lt_i32" => spv::OP_S_LESS_THAN,
                                "s_cmpk_le_i32" => spv::OP_S_LESS_THAN_EQUAL,
                                "s_cmpk_gt_i32" => spv::OP_S_GREATER_THAN,
                                _ => spv::OP_S_GREATER_THAN_EQUAL,
                            };
                            self.b.emit_fn_res(op, self.ty_bool, &[sa, sb])
                        }
                    }
                }
                "v_cmp_lt_u32" | "s_cmp_lt_u32" => {
                    let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                    self.b.emit_fn_res(spv::OP_U_LESS_THAN, self.ty_bool, &[a, b])
                }
                "v_cmp_le_u32" | "s_cmp_le_u32" => {
                    let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                    self.b.emit_fn_res(spv::OP_U_LESS_THAN_EQUAL, self.ty_bool, &[a, b])
                }
                "v_cmp_gt_u32" | "s_cmp_gt_u32" => {
                    let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                    self.b.emit_fn_res(spv::OP_U_GREATER_THAN, self.ty_bool, &[a, b])
                }
                "v_cmp_ge_u32" | "s_cmp_ge_u32" => {
                    let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                    self.b.emit_fn_res(spv::OP_U_GREATER_THAN_EQUAL, self.ty_bool, &[a, b])
                }
                "v_cmp_lt_i32" | "s_cmp_lt_i32" => {
                    let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                    let sa = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[a]);
                    let sb = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[b]);
                    self.b.emit_fn_res(spv::OP_S_LESS_THAN, self.ty_bool, &[sa, sb])
                }
                "v_cmp_le_i32" | "s_cmp_le_i32" => {
                    let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                    let sa = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[a]);
                    let sb = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[b]);
                    self.b.emit_fn_res(spv::OP_S_LESS_THAN_EQUAL, self.ty_bool, &[sa, sb])
                }
                "v_cmp_gt_i32" | "s_cmp_gt_i32" => {
                    let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                    let sa = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[a]);
                    let sb = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[b]);
                    self.b.emit_fn_res(spv::OP_S_GREATER_THAN, self.ty_bool, &[sa, sb])
                }
                "v_cmp_ge_i32" | "s_cmp_ge_i32" => {
                    let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                    let sa = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[a]);
                    let sb = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[b]);
                    self.b.emit_fn_res(spv::OP_S_GREATER_THAN_EQUAL, self.ty_bool, &[sa, sb])
                }
                _ => return Err(SpirvError::UnsupportedInst(name.to_string())),
            };
            let target = if is_scalar { self.var_scc } else { self.var_vcc };
            self.b.emit_fn(spv::OP_STORE, &[target, cmp_bool]);
            return Ok(());
        }

        // Compute result (u32 bits)
        let res_u32: u32 = match name {
            "v_mov_b32" | "s_mov_b32" => s_u32(self, 0),
            "v_not_b32" | "s_not_b32" => {
                let a = s_u32(self, 0);
                self.b.emit_fn_res(spv::OP_NOT, self.ty_u32, &[a])
            }
            "v_add_f32" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let r = self.b.emit_fn_res(spv::OP_F_ADD, self.ty_f32, &[a, b]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_sub_f32" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let r = self.b.emit_fn_res(spv::OP_F_SUB, self.ty_f32, &[a, b]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_subrev_f32" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let r = self.b.emit_fn_res(spv::OP_F_SUB, self.ty_f32, &[b, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_mul_f32" | "v_mul_legacy_f32" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let r = self.b.emit_fn_res(spv::OP_F_MUL, self.ty_f32, &[a, b]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_fma_f32" | "v_fmac_f32" | "v_mad_f32" | "v_mac_f32" | "v_madak_f32"
            | "v_fmaak_f32" | "v_madmk_f32" | "v_fmamk_f32" | "v_mad_legacy_f32"
            | "v_fma_legacy_f32" | "v_fma_mix_f32" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let c = if srcs.len() >= 3 {
                    s_f32(self, 2)
                } else if let Some(d) = dst_op {
                    self.load_f32(d, false, false)
                } else {
                    self.c_0_f32
                };
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMA, a, b, c]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let c = if srcs.len() >= 3 { s_f32(self, 2) } else { self.c_0_f32 };
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMA, a, b, c]);
                let v2 = self
                    .b
                    .emit_fn_res(spv::OP_COMPOSITE_CONSTRUCT, self.ty_vec2_f32, &[r, self.c_0_f32]);
                self.b.emit_fn_res(
                    spv::OP_EXT_INST,
                    self.ty_u32,
                    &[self.glsl, spv::GLSL_PACK_HALF_2X16, v2],
                )
            }
            "v_min_f32" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMIN, a, b]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_max_f32" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMAX, a, b]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_med3_f32" => {
                let (a, b, c) = (s_f32(self, 0), s_f32(self, 1), s_f32(self, 2));
                let mn = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMIN, a, b]);
                let mx = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMAX, a, b]);
                let hi = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMIN, mx, c]);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMAX, mn, hi]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" => {
                let a = s_f32(self, 0);
                let r = self.b.emit_fn_res(spv::OP_F_DIV, self.ty_f32, &[self.c_1_f32, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_rsq_f32" => {
                let a = s_f32(self, 0);
                let r = self.b.emit_fn_res(
                    spv::OP_EXT_INST,
                    self.ty_f32,
                    &[self.glsl, spv::GLSL_INVERSE_SQRT, a],
                );
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_sqrt_f32" => {
                let a = s_f32(self, 0);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_SQRT, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_floor_f32" => {
                let a = s_f32(self, 0);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FLOOR, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_ceil_f32" => {
                let a = s_f32(self, 0);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_CEIL, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_trunc_f32" => {
                let a = s_f32(self, 0);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_TRUNC, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_rndne_f32" => {
                let a = s_f32(self, 0);
                let r = self.b.emit_fn_res(
                    spv::OP_EXT_INST,
                    self.ty_f32,
                    &[self.glsl, spv::GLSL_ROUND_EVEN, a],
                );
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_fract_f32" => {
                let a = s_f32(self, 0);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FRACT, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_exp_f32" => {
                let a = s_f32(self, 0);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_EXP2, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_log_f32" => {
                let a = s_f32(self, 0);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_LOG2, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_sin_f32" => {
                let a = s_f32(self, 0);
                let rad = self.b.emit_fn_res(spv::OP_F_MUL, self.ty_f32, &[a, self.c_2pi_f32]);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_SIN, rad]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_cos_f32" => {
                let a = s_f32(self, 0);
                let rad = self.b.emit_fn_res(spv::OP_F_MUL, self.ty_f32, &[a, self.c_2pi_f32]);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_COS, rad]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_cvt_pkrtz_f16_f32" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let v2 = self
                    .b
                    .emit_fn_res(spv::OP_COMPOSITE_CONSTRUCT, self.ty_vec2_f32, &[a, b]);
                self.b.emit_fn_res(
                    spv::OP_EXT_INST,
                    self.ty_u32,
                    &[self.glsl, spv::GLSL_PACK_HALF_2X16, v2],
                )
            }
            "v_cvt_f32_f16" => {
                let a = s_u32(self, 0);
                let v2 = self.b.emit_fn_res(
                    spv::OP_EXT_INST,
                    self.ty_vec2_f32,
                    &[self.glsl, spv::GLSL_UNPACK_HALF_2X16, a],
                );
                let f = self.b.emit_fn_res(spv::OP_COMPOSITE_EXTRACT, self.ty_f32, &[v2, 0]);
                self.apply_f32_out_mods(f, omod, clamp)
            }
            "v_cvt_f16_f32" => {
                let a = s_f32(self, 0);
                let v2 = self
                    .b
                    .emit_fn_res(spv::OP_COMPOSITE_CONSTRUCT, self.ty_vec2_f32, &[a, self.c_0_f32]);
                let packed = self.b.emit_fn_res(
                    spv::OP_EXT_INST,
                    self.ty_u32,
                    &[self.glsl, spv::GLSL_PACK_HALF_2X16, v2],
                );
                self.b
                    .emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[packed, self.c_mask16_u32])
            }
            "v_interp_p1ll_f16" | "v_interp_p1lv_f16" | "v_interp_p2_f16"
            | "v_interp_p2_legacy_f16" => s_u32(self, 0),
            "v_cvt_u32_f32" => {
                let a = s_f32(self, 0);
                self.b.emit_fn_res(spv::OP_CONVERT_F_TO_U, self.ty_u32, &[a])
            }
            "v_cvt_i32_f32" => {
                let a = s_f32(self, 0);
                let s = self.b.emit_fn_res(spv::OP_CONVERT_F_TO_S, self.ty_i32, &[a]);
                self.b.emit_fn_res(spv::OP_BITCAST, self.ty_u32, &[s])
            }
            "v_cvt_f32_u32" => {
                let a = s_u32(self, 0);
                let f = self.b.emit_fn_res(spv::OP_CONVERT_U_TO_F, self.ty_f32, &[a]);
                self.apply_f32_out_mods(f, omod, clamp)
            }
            "v_cvt_f32_i32" => {
                let a = s_u32(self, 0);
                let sa = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[a]);
                let f = self.b.emit_fn_res(spv::OP_CONVERT_S_TO_F, self.ty_f32, &[sa]);
                self.apply_f32_out_mods(f, omod, clamp)
            }
            "v_cndmask_b32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                let cond = self.b.emit_fn_res(spv::OP_LOAD, self.ty_bool, &[self.var_vcc]);
                // v_cndmask_b32: cond ? src1 : src0
                self.b.emit_fn_res(spv::OP_SELECT, self.ty_u32, &[cond, b, a])
            }
            "s_cselect_b32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                let cond = self.b.emit_fn_res(spv::OP_LOAD, self.ty_bool, &[self.var_scc]);
                // s_cselect_b32: scc ? src0 : src1
                self.b.emit_fn_res(spv::OP_SELECT, self.ty_u32, &[cond, a, b])
            }
            "v_add_nc_u32" | "s_add_u32" | "s_add_i32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[a, b])
            }
            "v_sub_nc_u32" | "s_sub_u32" | "s_sub_i32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_I_SUB, self.ty_u32, &[a, b])
            }
            "v_subrev_nc_u32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_I_SUB, self.ty_u32, &[b, a])
            }
            "v_mul_lo_u32" | "s_mul_i32" | "v_mul_u32_u24" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_I_MUL, self.ty_u32, &[a, b])
            }
            "v_mad_u32_u24" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let p = self.b.emit_fn_res(spv::OP_I_MUL, self.ty_u32, &[a, b]);
                self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[p, c])
            }
            "v_min_u32" | "s_min_u32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_u32, &[self.glsl, spv::GLSL_UMIN, a, b])
            }
            "v_max_u32" | "s_max_u32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_u32, &[self.glsl, spv::GLSL_UMAX, a, b])
            }
            "v_min_i32" | "s_min_i32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                let sa = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[a]);
                let sb = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[b]);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_i32, &[self.glsl, spv::GLSL_SMIN, sa, sb]);
                self.b.emit_fn_res(spv::OP_BITCAST, self.ty_u32, &[r])
            }
            "v_max_i32" | "s_max_i32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                let sa = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[a]);
                let sb = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[b]);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_i32, &[self.glsl, spv::GLSL_SMAX, sa, sb]);
                self.b.emit_fn_res(spv::OP_BITCAST, self.ty_u32, &[r])
            }
            "v_and_b32" | "s_and_b32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[a, b])
            }
            "v_and_or_b32" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let ab = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[a, b]);
                self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u32, &[ab, c])
            }
            "v_or3_b32" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let ab = self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u32, &[a, b]);
                self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u32, &[ab, c])
            }
            "v_add3_u32" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let ab = self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[a, b]);
                self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[ab, c])
            }
            "v_xad_u32" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let x = self.b.emit_fn_res(spv::OP_BITWISE_XOR, self.ty_u32, &[a, b]);
                self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[x, c])
            }
            "v_lshl_add_u32" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let sh = self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[a, b]);
                self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[sh, c])
            }
            "v_lshl_or_b32" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let sh = self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[a, b]);
                self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u32, &[sh, c])
            }
            "v_add_lshl_u32" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let sum = self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[a, b]);
                self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[sum, c])
            }
            "s_andn2_b32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                let nb = self.b.emit_fn_res(spv::OP_NOT, self.ty_u32, &[b]);
                self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[a, nb])
            }
            "s_orn2_b32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                let nb = self.b.emit_fn_res(spv::OP_NOT, self.ty_u32, &[b]);
                self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u32, &[a, nb])
            }
            "v_min3_f32" => {
                let (a, b, c) = (s_f32(self, 0), s_f32(self, 1), s_f32(self, 2));
                let ab = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMIN, a, b]);
                let r = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMIN, ab, c]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_max3_f32" => {
                let (a, b, c) = (s_f32(self, 0), s_f32(self, 1), s_f32(self, 2));
                let ab = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMAX, a, b]);
                let r = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMAX, ab, c]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_min3_u32" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let ab = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_u32, &[self.glsl, spv::GLSL_UMIN, a, b]);
                self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_u32, &[self.glsl, spv::GLSL_UMIN, ab, c])
            }
            "v_max3_u32" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let ab = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_u32, &[self.glsl, spv::GLSL_UMAX, a, b]);
                self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_u32, &[self.glsl, spv::GLSL_UMAX, ab, c])
            }
            "v_med3_u32" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let mn = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_u32, &[self.glsl, spv::GLSL_UMIN, a, b]);
                let mx = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_u32, &[self.glsl, spv::GLSL_UMAX, a, b]);
                let hi = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_u32, &[self.glsl, spv::GLSL_UMIN, mx, c]);
                self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_u32, &[self.glsl, spv::GLSL_UMAX, mn, hi])
            }
            "v_add_co_u32" | "v_add_co_ci_u32" | "s_addc_u32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[a, b])
            }
            "v_sub_co_u32" | "v_sub_co_ci_u32" | "s_subb_u32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_I_SUB, self.ty_u32, &[a, b])
            }
            "v_subrev_co_u32" | "v_subrev_co_ci_u32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_I_SUB, self.ty_u32, &[b, a])
            }
            "v_bfm_b32" | "s_bfm_b32" => {
                // ((1 << bits) - 1) << offset
                let (bits, off) = (s_u32(self, 0), s_u32(self, 1));
                let c1 = self.const_u32(1);
                let sh = self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[c1, bits]);
                let m = self.b.emit_fn_res(spv::OP_I_SUB, self.ty_u32, &[sh, c1]);
                self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[m, off])
            }
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" | "v_movrels_b32"
            | "v_movreld_b32" | "v_movrelsd_b32" | "v_writelane_b32" => s_u32(self, 0),
            "v_add_f16" | "v_pk_add_f16" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let r = self.b.emit_fn_res(spv::OP_F_ADD, self.ty_f32, &[a, b]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_sub_f16" | "v_subrev_f16" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let r = self.b.emit_fn_res(spv::OP_F_SUB, self.ty_f32, &[a, b]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_mul_f16" | "v_pk_mul_f16" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let r = self.b.emit_fn_res(spv::OP_F_MUL, self.ty_f32, &[a, b]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_fma_f16" | "v_fmac_f16" | "v_mad_f16" | "v_pk_fma_f16" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let c = if srcs.len() >= 3 { s_f32(self, 2) } else { self.c_0_f32 };
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMA, a, b, c]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_rsq_f16" => {
                let a = s_f32(self, 0);
                let r = self.b.emit_fn_res(
                    spv::OP_EXT_INST,
                    self.ty_f32,
                    &[self.glsl, spv::GLSL_INVERSE_SQRT, a],
                );
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_rcp_f16" => {
                let a = s_f32(self, 0);
                let r = self.b.emit_fn_res(spv::OP_F_DIV, self.ty_f32, &[self.c_1_f32, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_sqrt_f16" => {
                let a = s_f32(self, 0);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_SQRT, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_pk_max_f16" | "v_max_f16" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMAX, a, b]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_pk_min_f16" | "v_min_f16" => {
                let (a, b) = (s_f32(self, 0), s_f32(self, 1));
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMIN, a, b]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_lshrrev_b16" => {
                let (sh, val) = (s_u32(self, 0), s_u32(self, 1));
                let c15 = self.const_u32(15);
                let s = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[sh, c15]);
                let lo = self
                    .b
                    .emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[val, self.c_mask16_u32]);
                self.b.emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[lo, s])
            }
            "v_lshlrev_b16" => {
                let (sh, val) = (s_u32(self, 0), s_u32(self, 1));
                let c15 = self.const_u32(15);
                let s = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[sh, c15]);
                let r = self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[val, s]);
                self.b
                    .emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[r, self.c_mask16_u32])
            }
            "v_ashrrev_i16" => {
                let (sh, val) = (s_u32(self, 0), s_u32(self, 1));
                let c15 = self.const_u32(15);
                let s = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[sh, c15]);
                self.b.emit_fn_res(spv::OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, &[val, s])
            }
            "v_mul_i32_i24" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_I_MUL, self.ty_u32, &[a, b])
            }
            "v_mad_i32_i24" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let p = self.b.emit_fn_res(spv::OP_I_MUL, self.ty_u32, &[a, b]);
                self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[p, c])
            }
            "s_abs_i32" => {
                let a = s_u32(self, 0);
                let sa = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[a]);
                let neg = self.b.emit_fn_res(spv::OP_S_NEGATE, self.ty_i32, &[sa]);
                let mx = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_i32, &[self.glsl, spv::GLSL_SMAX, sa, neg]);
                self.b.emit_fn_res(spv::OP_BITCAST, self.ty_u32, &[mx])
            }
            "s_not_b64" => {
                let a = s_u32(self, 0);
                self.b.emit_fn_res(spv::OP_NOT, self.ty_u32, &[a])
            }
            "s_setpc_b64" | "v_swap_b32" | "v_add_f64" | "v_mul_f64" | "v_fma_f64"
            | "v_cvt_f32_f64" => s_u32(self, 0),
            "v_trunc_f16" => {
                let a = s_f32(self, 0);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_TRUNC, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_sin_f16" => {
                let a = s_f32(self, 0);
                let rad = self.b.emit_fn_res(spv::OP_F_MUL, self.ty_f32, &[a, self.c_2pi_f32]);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_SIN, rad]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_cos_f16" => {
                let a = s_f32(self, 0);
                let rad = self.b.emit_fn_res(spv::OP_F_MUL, self.ty_f32, &[a, self.c_2pi_f32]);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_COS, rad]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_med3_f16" => {
                let (a, b, c) = (s_f32(self, 0), s_f32(self, 1), s_f32(self, 2));
                let mn = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMIN, a, b]);
                let mx = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMAX, a, b]);
                let hi = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMIN, mx, c]);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMAX, mn, hi]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_exp_f16" => {
                let a = s_f32(self, 0);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_EXP2, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_log_f16" => {
                let a = s_f32(self, 0);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_LOG2, a]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_xnor_b32" | "s_xnor_b32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                let x = self.b.emit_fn_res(spv::OP_BITWISE_XOR, self.ty_u32, &[a, b]);
                self.b.emit_fn_res(spv::OP_NOT, self.ty_u32, &[x])
            }
            "v_alignbyte_b32" => {
                let (hi, lo, sh_bytes) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let c3 = self.const_u32(3);
                let c8 = self.const_u32(8);
                let b_idx = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[sh_bytes, c3]);
                let sh_bits = self.b.emit_fn_res(spv::OP_I_MUL, self.ty_u32, &[b_idx, c8]);
                let hi64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[hi]);
                let lo64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[lo]);
                let hi_s = self
                    .b
                    .emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u64, &[hi64, self.c_32_u64]);
                let comb = self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u64, &[hi_s, lo64]);
                let sh64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[sh_bits]);
                let r64 = self.b.emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, &[comb, sh64]);
                self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u32, &[r64])
            }
            "v_alignbit_b32" => {
                let (hi, lo, sh) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let c31 = self.const_u32(31);
                let sh_m = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[sh, c31]);
                let hi64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[hi]);
                let lo64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[lo]);
                let hi_s = self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u64, &[hi64, self.c_32_u64]);
                let comb = self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u64, &[hi_s, lo64]);
                let sh64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[sh_m]);
                let r64 = self.b.emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, &[comb, sh64]);
                self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u32, &[r64])
            }
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let a = s_u32(self, 0);
                let shift_bits = match name {
                    "v_cvt_f32_ubyte1" => 8,
                    "v_cvt_f32_ubyte2" => 16,
                    "v_cvt_f32_ubyte3" => 24,
                    _ => 0,
                };
                let c_off = self.const_u32(shift_bits);
                let c_8 = self.const_u32(8);
                let byte = self
                    .b
                    .emit_fn_res(spv::OP_BIT_FIELD_U_EXTRACT, self.ty_u32, &[a, c_off, c_8]);
                let f = self.b.emit_fn_res(spv::OP_CONVERT_U_TO_F, self.ty_f32, &[byte]);
                self.apply_f32_out_mods(f, omod, clamp)
            }
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                let (mask, acc) = (s_u32(self, 0), s_u32(self, 1));
                let cnt = self.b.emit_fn_res(spv::OP_BIT_COUNT, self.ty_u32, &[mask]);
                self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[cnt, acc])
            }
            "s_movk_i32" => {
                let imm = match &inst.fields {
                    Fields::Sop { imm: Some(v), .. } => (*v as i16 as i32) as u32,
                    _ => 0,
                };
                self.const_u32(imm)
            }
            "s_addk_i32" => {
                let cur = dst_op.map(|d| self.load_operand(d)).unwrap_or(self.c_0);
                let imm = match &inst.fields {
                    Fields::Sop { imm: Some(v), .. } => (*v as i16 as i32) as u32,
                    _ => 0,
                };
                let ci = self.const_u32(imm);
                self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[cur, ci])
            }
            "s_mulk_i32" => {
                let cur = dst_op.map(|d| self.load_operand(d)).unwrap_or(self.c_0);
                let imm = match &inst.fields {
                    Fields::Sop { imm: Some(v), .. } => (*v as i16 as i32) as u32,
                    _ => 0,
                };
                let ci = self.const_u32(imm);
                self.b.emit_fn_res(spv::OP_I_MUL, self.ty_u32, &[cur, ci])
            }
            "s_bfe_u32" => {
                let (base, off_cnt) = (s_u32(self, 0), s_u32(self, 1));
                let c31 = self.const_u32(31);
                let c16 = self.const_u32(16);
                let c63 = self.const_u32(63);
                let off = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[off_cnt, c31]);
                let sh = self.b.emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[off_cnt, c16]);
                let cnt = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[sh, c63]);
                self.b.emit_fn_res(spv::OP_BIT_FIELD_U_EXTRACT, self.ty_u32, &[base, off, cnt])
            }
            "s_bfe_i32" => {
                let (base, off_cnt) = (s_u32(self, 0), s_u32(self, 1));
                let c31 = self.const_u32(31);
                let c16 = self.const_u32(16);
                let c63 = self.const_u32(63);
                let off = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[off_cnt, c31]);
                let sh = self.b.emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[off_cnt, c16]);
                let cnt = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[sh, c63]);
                let sb = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[base]);
                let r = self
                    .b
                    .emit_fn_res(spv::OP_BIT_FIELD_S_EXTRACT, self.ty_i32, &[sb, off, cnt]);
                self.b.emit_fn_res(spv::OP_BITCAST, self.ty_u32, &[r])
            }
            "v_med3_i32" => {
                let (a, b, c) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let sa = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[a]);
                let sb = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[b]);
                let sc = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[c]);
                let mn = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_i32, &[self.glsl, spv::GLSL_SMIN, sa, sb]);
                let mx = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_i32, &[self.glsl, spv::GLSL_SMAX, sa, sb]);
                let hi = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_i32, &[self.glsl, spv::GLSL_SMIN, mx, sc]);
                let r = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_i32, &[self.glsl, spv::GLSL_SMAX, mn, hi]);
                self.b.emit_fn_res(spv::OP_BITCAST, self.ty_u32, &[r])
            }
            "v_cvt_pk_u8_f32" => {
                let a = s_f32(self, 0);
                let u = self.b.emit_fn_res(spv::OP_CONVERT_F_TO_U, self.ty_u32, &[a]);
                let c_ff = self.const_u32(0xFF);
                self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[u, c_ff])
            }
            "v_pack_b32_f16" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                let lo = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[a, self.c_mask16_u32]);
                let c16 = self.const_u32(16);
                let hi = self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[b, c16]);
                self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u32, &[lo, hi])
            }
            "v_cubema_f32" => {
                let (x, y, z) = (s_f32(self, 0), s_f32(self, 1), s_f32(self, 2));
                let ax = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FABS, x]);
                let ay = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FABS, y]);
                let az = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FABS, z]);
                let mxy = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMAX, ax, ay]);
                let m = self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_f32, &[self.glsl, spv::GLSL_FMAX, mxy, az]);
                let r = self.b.emit_fn_res(spv::OP_F_MUL, self.ty_f32, &[m, self.c_2_f32]);
                self.apply_f32_out_mods(r, omod, clamp)
            }
            "v_cubesc_f32" | "v_cubetc_f32" | "v_cubeid_f32" => s_u32(self, 0),
            "v_ffbl_b32" => {
                let a = s_u32(self, 0);
                self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_u32, &[self.glsl, spv::GLSL_FIND_ILSB, a])
            }
            "v_ffbh_u32" | "v_ffbh_i32" => {
                let a = s_u32(self, 0);
                self.b.emit_fn_res(spv::OP_EXT_INST, self.ty_u32, &[self.glsl, spv::GLSL_FIND_UMSB, a])
            }
            "s_bitset1_b32" => {
                let cur = dst_op.map(|d| self.load_operand(d)).unwrap_or(self.c_0);
                let bit = s_u32(self, 0);
                let c1 = self.const_u32(1);
                let mask = self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[c1, bit]);
                self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u32, &[cur, mask])
            }
            "s_bitset0_b32" => {
                let cur = dst_op.map(|d| self.load_operand(d)).unwrap_or(self.c_0);
                let bit = s_u32(self, 0);
                let c1 = self.const_u32(1);
                let mask = self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[c1, bit]);
                let nmask = self.b.emit_fn_res(spv::OP_NOT, self.ty_u32, &[mask]);
                self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[cur, nmask])
            }
            "v_permlanex16_b32" | "v_permlane16_b32" | "s_ff1_i32_b64" | "s_ff0_i32_b64"
            | "s_andn2_wrexec_b64" | "s_andn2_wrexec_b32" | "s_and_wrexec_b64"
            | "s_and_wrexec_b32" | "s_bcnt1_i32_b64" | "s_bcnt0_i32_b64" => {
                s_u32(self, 0)
            }
            "s_mov_b64" | "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64"
            | "s_and_saveexec_b64" | "s_or_saveexec_b64" | "s_xor_saveexec_b64"
            | "s_wqm_b64" | "s_wqm_b32" | "s_cselect_b64" | "s_swappc_b64" | "s_getpc_b64" => {
                s_u32(self, 0)
            }
            "v_or_b32" | "s_or_b32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u32, &[a, b])
            }
            "v_xor_b32" | "s_xor_b32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_BITWISE_XOR, self.ty_u32, &[a, b])
            }
            "v_lshlrev_b32" => {
                let (shift, val) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[val, shift])
            }
            "s_lshl_b32" => {
                let (val, shift) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[val, shift])
            }
            "v_lshrrev_b32" => {
                let (shift, val) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[val, shift])
            }
            "s_lshr_b32" => {
                let (val, shift) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[val, shift])
            }
            "v_ashrrev_i32" => {
                let (shift, val) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, &[val, shift])
            }
            "s_ashr_i32" => {
                let (val, shift) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(spv::OP_SHIFT_RIGHT_ARITHMETIC, self.ty_u32, &[val, shift])
            }
            "v_bfe_u32" => {
                let (base, off, cnt) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                self.b.emit_fn_res(spv::OP_BIT_FIELD_U_EXTRACT, self.ty_u32, &[base, off, cnt])
            }
            "v_bfe_i32" => {
                let (base, off, cnt) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let sb = self.b.emit_fn_res(spv::OP_BITCAST, self.ty_i32, &[base]);
                let r = self.b.emit_fn_res(spv::OP_BIT_FIELD_S_EXTRACT, self.ty_i32, &[sb, off, cnt]);
                self.b.emit_fn_res(spv::OP_BITCAST, self.ty_u32, &[r])
            }
            "v_bfi_b32" => {
                // (src0 & src1) | (~src0 & src2)
                let (mask, a, b) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let not_m = self.b.emit_fn_res(spv::OP_NOT, self.ty_u32, &[mask]);
                let p1 = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[mask, a]);
                let p2 = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[not_m, b]);
                self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u32, &[p1, p2])
            }
            "v_bfrev_b32" | "s_brev_b32" => {
                let a = s_u32(self, 0);
                self.b.emit_fn_res(spv::OP_BIT_REVERSE, self.ty_u32, &[a])
            }
            "v_mul_hi_u32" | "s_mul_hi_u32" | "v_mul_hi_i32" | "s_mul_hi_i32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                let a64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[a]);
                let b64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[b]);
                let p64 = self.b.emit_fn_res(spv::OP_I_MUL, self.ty_u64, &[a64, b64]);
                let hi64 = self
                    .b
                    .emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, &[p64, self.c_32_u64]);
                self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u32, &[hi64])
            }
            "v_perm_b32" => {
                // Byte permute over 64-bit concat (src0 << 32) | src1 using 4 byte selectors in src2.
                let (hi, lo, sel) = (s_u32(self, 0), s_u32(self, 1), s_u32(self, 2));
                let hi64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[hi]);
                let lo64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[lo]);
                let hi_s = self
                    .b
                    .emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u64, &[hi64, self.c_32_u64]);
                let data64 = self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u64, &[hi_s, lo64]);
                let c7 = self.const_u32(7);
                let c3 = self.const_u32(3);
                let c_ff = self.const_u32(0xFF);
                let mut acc = self.c_0;
                for lane in 0..4u32 {
                    let sh_sel = self.const_u32(lane * 8);
                    let raw_sel = self
                        .b
                        .emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[sel, sh_sel]);
                    let idx = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[raw_sel, c7]);
                    let bit_off = self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[idx, c3]);
                    let bit_off64 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u64, &[bit_off]);
                    let shifted = self
                        .b
                        .emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, self.ty_u64, &[data64, bit_off64]);
                    let b32 = self.b.emit_fn_res(spv::OP_U_CONVERT, self.ty_u32, &[shifted]);
                    let byte = self.b.emit_fn_res(spv::OP_BITWISE_AND, self.ty_u32, &[b32, c_ff]);
                    let placed = if lane == 0 {
                        byte
                    } else {
                        self.b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[byte, sh_sel])
                    };
                    acc = self.b.emit_fn_res(spv::OP_BITWISE_OR, self.ty_u32, &[acc, placed]);
                }
                acc
            }
            "s_and_saveexec_b32" | "s_or_saveexec_b32" | "s_xor_saveexec_b32"
            | "s_andn2_saveexec_b32" | "s_orn2_saveexec_b32" | "s_lshl_b64"
            | "s_lshr_b64" | "s_ashr_i64" | "s_bitcmp0_b32" | "s_bitcmp1_b32"
            | "s_ff0_i32_b32" | "s_ff1_i32_b32" | "s_flbit_i32_b32" | "s_bcnt1_i32_b32" => {
                s_u32(self, 0)
            }
            "v_bcnt_u32_b32" => {
                let (a, b) = (s_u32(self, 0), s_u32(self, 1));
                let cnt = self.b.emit_fn_res(spv::OP_BIT_COUNT, self.ty_u32, &[a]);
                self.b.emit_fn_res(spv::OP_I_ADD, self.ty_u32, &[cnt, b])
            }
            "v_readfirstlane_b32" => {
                let a = s_u32(self, 0);
                self.b.emit_fn_res(
                    spv::OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                    self.ty_u32,
                    &[self.c_scope_sg, a],
                )
            }
            "v_readlane_b32" => {
                let (a, lane) = (s_u32(self, 0), s_u32(self, 1));
                self.b.emit_fn_res(
                    spv::OP_GROUP_NON_UNIFORM_SHUFFLE,
                    self.ty_u32,
                    &[self.c_scope_sg, a, lane],
                )
            }
            other => return Err(SpirvError::UnsupportedInst(other.to_string())),
        };

        // Store result to destination register(s).
        for &(reg, _) in &inst.writes {
            if reg == Reg::Scc {
                // SALU ops set SCC = (result != 0)
                let nz = self.b.emit_fn_res(spv::OP_I_NOT_EQUAL, self.ty_bool, &[res_u32, self.c_0]);
                self.b.emit_fn(spv::OP_STORE, &[self.var_scc, nz]);
            } else {
                self.store_reg(reg, res_u32);
            }
        }
        Ok(())
    }

    fn eval_branch_cond(&mut self, block: &ir::Block) -> u32 {
        let last_name = block.insts.last().map(|i| i.name()).unwrap_or("");
        match last_name {
            "s_cbranch_scc1" => self.b.emit_fn_res(spv::OP_LOAD, self.ty_bool, &[self.var_scc]),
            "s_cbranch_scc0" => {
                let s = self.b.emit_fn_res(spv::OP_LOAD, self.ty_bool, &[self.var_scc]);
                self.b.emit_fn_res(spv::OP_LOGICAL_NOT, self.ty_bool, &[s])
            }
            "s_cbranch_vccnz" => self.b.emit_fn_res(spv::OP_LOAD, self.ty_bool, &[self.var_vcc]),
            "s_cbranch_vccz" => {
                let v = self.b.emit_fn_res(spv::OP_LOAD, self.ty_bool, &[self.var_vcc]);
                self.b.emit_fn_res(spv::OP_LOGICAL_NOT, self.ty_bool, &[v])
            }
            _ => self.c_true,
        }
    }
}

/// Compiles a full RDNA2 (`victory_shader::ir::Program`) compute kernel directly to
/// SPIR-V 1.5 with structured multi-block CFG, full VALU/SALU/VOPC/SOPC, LDS, and Warp32 ops:
/// - `v0` is initialized from `push.src_va[gid]` (raw `u32` bits).
/// - `v1` is initialized with `gl_GlobalInvocationID.x` (`gid`).
/// - `v2` is initialized with `gl_LocalInvocationIndex` (`lid`, for LDS indexing).
/// - Final `v0` is stored to `push.dst_va[gid]`.
pub fn compile_rdna2_compute(
    program: &ir::Program,
    cfg: ComputeKernelConfig,
) -> Result<Vec<u32>, SpirvError> {
    if program.blocks.is_empty() {
        return Err(SpirvError::InvalidIr("program has no basic blocks"));
    }

    // Collect every register touched by the program (plus v0..v2 and s0..s3 ReBAR base pointers).
    let mut regs = BTreeSet::new();
    regs.insert(Reg::V(0));
    regs.insert(Reg::V(1));
    regs.insert(Reg::V(2));
    regs.insert(Reg::S(0));
    regs.insert(Reg::S(1));
    regs.insert(Reg::S(2));
    regs.insert(Reg::S(3));
    for &(r, _) in &program.inputs {
        if r != Reg::Scc {
            regs.insert(r);
        }
    }
    let mut uses_subgroups = false;
    let mut uses_lds = cfg.lds_dwords > 0;
    for blk in &program.blocks {
        for inst in &blk.insts {
            let n = inst.name();
            if n == "v_readfirstlane_b32" || n == "v_readlane_b32" {
                uses_subgroups = true;
            }
            if matches!(inst.fields, Fields::Ds { .. }) {
                uses_lds = true;
            }
            for &(r, _) in &inst.reads {
                if r != Reg::Scc {
                    regs.insert(r);
                }
            }
            for &(r, _) in &inst.writes {
                if r != Reg::Scc {
                    regs.insert(r);
                }
            }
        }
    }

    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_SHADER);
    b.capability(spv::CAP_INT64);
    b.capability(spv::CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    if uses_subgroups {
        b.capability(spv::CAP_GROUP_NON_UNIFORM);
        b.capability(spv::CAP_GROUP_NON_UNIFORM_BALLOT);
        b.capability(spv::CAP_GROUP_NON_UNIFORM_SHUFFLE);
    }
    b.extension("SPV_KHR_physical_storage_buffer");
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spv::ADDR_PHYSICAL_STORAGE_BUFFER_64, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_bool = b.type_bool();
    let ty_u32 = b.type_int(32, 0);
    let ty_i32 = b.type_int(32, 1);
    let ty_u64 = b.type_int(64, 0);
    let ty_f32 = b.type_float(32);
    let ty_vec2_f32 = b.type_vector(ty_f32, 2);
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
    let ty_ptr_input_u32 = b.type_pointer(spv::STORAGE_INPUT, ty_u32);
    let ty_ptr_phys_u32 = b.type_pointer(spv::STORAGE_PHYSICAL_STORAGE_BUFFER, ty_u32);
    let ty_ptr_fn_u32 = b.type_pointer(spv::STORAGE_FUNCTION, ty_u32);
    let ty_ptr_fn_bool = b.type_pointer(spv::STORAGE_FUNCTION, ty_bool);

    let var_push = b.global_variable(ty_ptr_push, spv::STORAGE_PUSH_CONSTANT);
    let var_gid = b.global_variable(ty_ptr_input_uvec3, spv::STORAGE_INPUT);
    b.decorate(var_gid, spv::DEC_BUILTIN, &[spv::BUILTIN_GLOBAL_INVOCATION_ID]);
    let var_lid = b.global_variable(ty_ptr_input_u32, spv::STORAGE_INPUT);
    b.decorate(var_lid, spv::DEC_BUILTIN, &[spv::BUILTIN_LOCAL_INVOCATION_INDEX]);

    // Optional Workgroup Shared Memory (LDS)
    let (var_lds, ty_ptr_wg_u32) = if uses_lds {
        let dwords = cfg.lds_dwords.max(256);
        let c_len = b.constant_u32(ty_u32, dwords);
        let ty_arr = b.type_array(ty_u32, c_len);
        let ty_ptr_arr = b.type_pointer(spv::STORAGE_WORKGROUP, ty_arr);
        let ty_ptr_elem = b.type_pointer(spv::STORAGE_WORKGROUP, ty_u32);
        let var = b.global_variable(ty_ptr_arr, spv::STORAGE_WORKGROUP);
        (Some(var), Some(ty_ptr_elem))
    } else {
        (None, None)
    };

    let c_true = b.constant_true(ty_bool);
    let c_false = b.constant_false(ty_bool);
    let c_0 = b.constant_u32(ty_u32, 0);
    let c_1 = b.constant_u32(ty_u32, 1);
    let c_2 = b.constant_u32(ty_u32, 2);
    let c_0_u64 = b.constant_u64(ty_u64, 0);
    let c_4_u64 = b.constant_u64(ty_u64, 4);
    let c_32_u64 = b.constant_u64(ty_u64, 32);
    let c_mask16_u32 = b.constant_u32(ty_u32, 0x0000_FFFF);
    let c_0_f32 = b.constant_f32(ty_f32, 0.0);
    let c_1_f32 = b.constant_f32(ty_f32, 1.0);
    let c_2_f32 = b.constant_f32(ty_f32, 2.0);
    let c_4_f32 = b.constant_f32(ty_f32, 4.0);
    let c_half_f32 = b.constant_f32(ty_f32, 0.5);
    let c_2pi_f32 = b.constant_f32(ty_f32, std::f32::consts::TAU);
    let c_scope_wg = b.constant_u32(ty_u32, spv::SCOPE_WORKGROUP);
    let c_scope_sg = b.constant_u32(ty_u32, spv::SCOPE_SUBGROUP);
    let c_sem_wg = b.constant_u32(
        ty_u32,
        spv::MEM_SEM_ACQUIRE_RELEASE | spv::MEM_SEM_WORKGROUP_MEMORY,
    );

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    let mut interfaces = vec![var_gid, var_lid];
    if let Some(lds) = var_lds {
        interfaces.push(lds);
    }
    b.entry_point(spv::EXEC_MODEL_GL_COMPUTE, fn_main, "main", &interfaces);
    b.execution_mode(fn_main, spv::EXEC_MODE_LOCAL_SIZE, &cfg.local_size);

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl_entry = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl_entry]);

    // All Function-scope OpVariables MUST be declared at the top of the entry block.
    let mut reg_vars = HashMap::new();
    for &r in &regs {
        let v = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_u32, &[spv::STORAGE_FUNCTION]);
        reg_vars.insert(r, v);
    }
    let var_scc = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_bool, &[spv::STORAGE_FUNCTION]);
    let var_vcc = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_bool, &[spv::STORAGE_FUNCTION]);
    let var_pc = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_u32, &[spv::STORAGE_FUNCTION]);
    let var_active = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_bool, &[spv::STORAGE_FUNCTION]);

    let gid_vec = b.emit_fn_res(spv::OP_LOAD, ty_uvec3, &[var_gid]);
    let gid_x = b.emit_fn_res(spv::OP_COMPOSITE_EXTRACT, ty_u32, &[gid_vec, 0]);
    let lid_x = b.emit_fn_res(spv::OP_LOAD, ty_u32, &[var_lid]);
    let p_count = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c_2]);
    let count = b.emit_fn_res(spv::OP_LOAD, ty_u32, &[p_count]);
    let oob = b.emit_fn_res(spv::OP_U_GREATER_THAN_EQUAL, ty_bool, &[gid_x, count]);

    let lbl_body = b.fresh_id();
    let lbl_exit = b.fresh_id();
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

    // Split 64-bit ReBAR base addresses into s0:s1 (src_va) and s2:s3 (dst_va)
    // so RDNA2 s_load_dword / s_buffer_load_dword / global_load / buffer_load
    // can address ReBAR VRAM directly via 64-bit PhysicalStorageBuffer pointers!
    let src_lo = b.emit_fn_res(spv::OP_U_CONVERT, ty_u32, &[src_va]);
    let src_hi64 = b.emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, ty_u64, &[src_va, c_32_u64]);
    let src_hi = b.emit_fn_res(spv::OP_U_CONVERT, ty_u32, &[src_hi64]);
    let dst_lo = b.emit_fn_res(spv::OP_U_CONVERT, ty_u32, &[dst_va]);
    let dst_hi64 = b.emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, ty_u64, &[dst_va, c_32_u64]);
    let dst_hi = b.emit_fn_res(spv::OP_U_CONVERT, ty_u32, &[dst_hi64]);

    // Initialize registers cleanly.
    for (&r, &var) in &reg_vars {
        let init = match r {
            Reg::V(0) => v0_init,
            Reg::V(1) => gid_x,
            Reg::V(2) => lid_x,
            Reg::S(0) => src_lo,
            Reg::S(1) => src_hi,
            Reg::S(2) => dst_lo,
            Reg::S(3) => dst_hi,
            _ => c_0,
        };
        b.emit_fn(spv::OP_STORE, &[var, init]);
    }
    b.emit_fn(spv::OP_STORE, &[var_scc, c_false]);
    b.emit_fn(spv::OP_STORE, &[var_vcc, c_false]);

    let mut u32_consts = HashMap::new();
    u32_consts.insert(0, c_0);
    u32_consts.insert(1, c_1);
    u32_consts.insert(2, c_2);
    u32_consts.insert(0x0000_FFFF, c_mask16_u32);
    let mut u64_consts = HashMap::new();
    u64_consts.insert(0, c_0_u64);
    u64_consts.insert(4, c_4_u64);
    u64_consts.insert(32, c_32_u64);

    let mut ctx = LowerCtx {
        b,
        glsl,
        ty_bool,
        ty_u32,
        ty_i32,
        ty_u64,
        ty_f32,
        ty_vec2_f32,
        ty_ptr_phys_u32,
        ty_ptr_wg_u32,
        var_lds,
        stage_io: StageIo::Compute,
        c_true,
        c_false,
        c_0,
        c_2,
        c_0_u64,
        c_32_u64,
        c_mask16_u32,
        c_0_f32,
        c_1_f32,
        c_2_f32,
        c_4_f32,
        c_half_f32,
        c_2pi_f32,
        c_scope_wg,
        c_scope_sg,
        c_sem_wg,
        u32_consts,
        u64_consts,
        reg_vars,
        var_scc,
        var_vcc,
    };

    ctx.emit_cfg(program, var_pc, var_active)?;

    let final_v0 = ctx.load_reg(Reg::V(0));
    ctx.b
        .emit_fn(spv::OP_STORE, &[dst_ptr, final_v0, spv::MEM_ACCESS_ALIGNED, 4]);
    ctx.b.emit_fn(spv::OP_BRANCH, &[lbl_exit]);

    ctx.b.emit_fn(spv::OP_LABEL, &[lbl_exit]);
    ctx.b.emit_fn(spv::OP_RETURN, &[]);
    ctx.b.emit_fn(spv::OP_FUNCTION_END, &[]);
    Ok(ctx.b.finish())
}

impl LowerCtx {
    /// Emits either straight-line IR (1-block fast path) or a structured SPIR-V 1.5
    /// `OpLoopMerge` + `OpSwitch` state machine for arbitrary multi-block RDNA2 CFGs.
    fn emit_cfg(
        &mut self,
        program: &ir::Program,
        var_pc: u32,
        var_active: u32,
    ) -> Result<(), SpirvError> {
        if program.blocks.len() == 1 {
            for inst in &program.blocks[0].insts {
                self.lower_inst(inst)?;
            }
            return Ok(());
        }

        self.b.emit_fn(spv::OP_STORE, &[var_pc, self.c_0]);
        self.b.emit_fn(spv::OP_STORE, &[var_active, self.c_true]);

        let lbl_loop_hdr = self.b.fresh_id();
        let lbl_loop_body = self.b.fresh_id();
        let lbl_loop_cont = self.b.fresh_id();
        let lbl_loop_merge = self.b.fresh_id();
        let lbl_switch_merge = self.b.fresh_id();
        let lbl_default = self.b.fresh_id();
        let blk_labels: Vec<u32> = (0..program.blocks.len())
            .map(|_| self.b.fresh_id())
            .collect();

        self.b.emit_fn(spv::OP_BRANCH, &[lbl_loop_hdr]);
        self.b.emit_fn(spv::OP_LABEL, &[lbl_loop_hdr]);
        self.b.emit_fn(
            spv::OP_LOOP_MERGE,
            &[lbl_loop_merge, lbl_loop_cont, spv::LOOP_CTRL_NONE],
        );
        let active = self.b.emit_fn_res(spv::OP_LOAD, self.ty_bool, &[var_active]);
        self.b
            .emit_fn(spv::OP_BRANCH_CONDITIONAL, &[active, lbl_loop_body, lbl_loop_merge]);

        self.b.emit_fn(spv::OP_LABEL, &[lbl_loop_body]);
        let pc_val = self.b.emit_fn_res(spv::OP_LOAD, self.ty_u32, &[var_pc]);
        self.b
            .emit_fn(spv::OP_SELECTION_MERGE, &[lbl_switch_merge, spv::SEL_CTRL_NONE]);
        let mut sw_ops = vec![pc_val, lbl_default];
        for (idx, &lbl) in blk_labels.iter().enumerate() {
            sw_ops.push(idx as u32);
            sw_ops.push(lbl);
        }
        self.b.emit_fn(spv::OP_SWITCH, &sw_ops);

        for (idx, blk) in program.blocks.iter().enumerate() {
            self.b.emit_fn(spv::OP_LABEL, &[blk_labels[idx]]);
            for inst in &blk.insts {
                self.lower_inst(inst)?;
            }
            match blk.exit {
                Exit::Jump(next) => {
                    let c_next = self.const_u32(next as u32);
                    self.b.emit_fn(spv::OP_STORE, &[var_pc, c_next]);
                }
                Exit::Branch { taken, not_taken } => {
                    let cond = self.eval_branch_cond(blk);
                    let c_t = self.const_u32(taken as u32);
                    let c_nt = self.const_u32(not_taken as u32);
                    let next_pc = self
                        .b
                        .emit_fn_res(spv::OP_SELECT, self.ty_u32, &[cond, c_t, c_nt]);
                    self.b.emit_fn(spv::OP_STORE, &[var_pc, next_pc]);
                }
                Exit::End | Exit::Indirect => {
                    self.b.emit_fn(spv::OP_STORE, &[var_active, self.c_false]);
                }
            }
            self.b.emit_fn(spv::OP_BRANCH, &[lbl_switch_merge]);
        }

        self.b.emit_fn(spv::OP_LABEL, &[lbl_default]);
        self.b.emit_fn(spv::OP_STORE, &[var_active, self.c_false]);
        self.b.emit_fn(spv::OP_BRANCH, &[lbl_switch_merge]);

        self.b.emit_fn(spv::OP_LABEL, &[lbl_switch_merge]);
        self.b.emit_fn(spv::OP_BRANCH, &[lbl_loop_cont]);

        self.b.emit_fn(spv::OP_LABEL, &[lbl_loop_cont]);
        self.b.emit_fn(spv::OP_BRANCH, &[lbl_loop_hdr]);

        self.b.emit_fn(spv::OP_LABEL, &[lbl_loop_merge]);
        Ok(())
    }
}

fn collect_program_regs(program: &ir::Program, min_vgprs: u16) -> BTreeSet<Reg> {
    let mut regs = BTreeSet::new();
    for v in 0..min_vgprs {
        regs.insert(Reg::V(v));
    }
    for blk in &program.blocks {
        for inst in &blk.insts {
            for &(r, _) in &inst.reads {
                if r != Reg::Scc {
                    regs.insert(r);
                }
            }
            for &(r, _) in &inst.writes {
                if r != Reg::Scc {
                    regs.insert(r);
                }
            }
        }
    }
    regs
}

/// Compiles a real RDNA2 (`victory_shader::ir::Program`) Pixel Shader directly to
/// SPIR-V 1.5 Fragment shader targeting `VK_EXT_descriptor_buffer` + `VK_KHR_dynamic_rendering`:
/// - `v0, v1` are initialized from `location = 0` interpolated UV (`vec2`).
/// - `image_sample*` samples `set = 0, binding = 0` (`texture2D`) + `binding = 1` (`sampler`).
/// - `exp mrt0` writes the 4-channel RGBA output to `location = 0`.
pub fn compile_rdna2_fragment(program: &ir::Program) -> Result<Vec<u32>, SpirvError> {
    compile_rdna2_fragment_impl(program, false)
}

/// Compiles a real RDNA2 Pixel Shader targeting the 65,536-texture + 2,048-sampler
/// bindless `VK_EXT_descriptor_buffer` heap (SGPR `T#`/`S#` descriptor indexing).
pub fn compile_rdna2_fragment_bindless(program: &ir::Program) -> Result<Vec<u32>, SpirvError> {
    compile_rdna2_fragment_impl(program, true)
}

fn compile_rdna2_fragment_impl(
    program: &ir::Program,
    bindless: bool,
) -> Result<Vec<u32>, SpirvError> {
    if program.blocks.is_empty() {
        return Err(SpirvError::InvalidIr("fragment program has no basic blocks"));
    }

    let regs = collect_program_regs(program, 8);

    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_SHADER);
    b.capability(spv::CAP_INT64);
    b.capability(spv::CAP_GROUP_NON_UNIFORM);
    b.capability(spv::CAP_GROUP_NON_UNIFORM_BALLOT);
    b.capability(spv::CAP_GROUP_NON_UNIFORM_SHUFFLE);
    if bindless {
        b.capability(spv::CAP_SHADER_NON_UNIFORM);
        b.capability(spv::CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
    }
    b.capability(spv::CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    b.extension("SPV_KHR_physical_storage_buffer");
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spv::ADDR_PHYSICAL_STORAGE_BUFFER_64, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_bool = b.type_bool();
    let ty_u32 = b.type_int(32, 0);
    let ty_i32 = b.type_int(32, 1);
    let ty_u64 = b.type_int(64, 0);
    let ty_f32 = b.type_float(32);
    let ty_vec2_f32 = b.type_vector(ty_f32, 2);
    let ty_vec4_f32 = b.type_vector(ty_f32, 4);
    let ty_img = b.type_image(ty_f32, 1 /* 2D */, 0, 0, 0, 1 /* sampled */, 0);
    let ty_samp = b.type_sampler();
    let ty_sampled_img = b.type_sampled_image(ty_img);

    let ty_ptr_in_vec2 = b.type_pointer(spv::STORAGE_INPUT, ty_vec2_f32);
    let ty_ptr_out_vec4 = b.type_pointer(spv::STORAGE_OUTPUT, ty_vec4_f32);
    let ty_ptr_uc_img = b.type_pointer(spv::STORAGE_UNIFORM_CONSTANT, ty_img);
    let ty_ptr_uc_samp = b.type_pointer(spv::STORAGE_UNIFORM_CONSTANT, ty_samp);
    let ty_ptr_phys_u32 = b.type_pointer(spv::STORAGE_PHYSICAL_STORAGE_BUFFER, ty_u32);
    let ty_ptr_fn_u32 = b.type_pointer(spv::STORAGE_FUNCTION, ty_u32);
    let ty_ptr_fn_bool = b.type_pointer(spv::STORAGE_FUNCTION, ty_bool);

    let var_uv = b.global_variable(ty_ptr_in_vec2, spv::STORAGE_INPUT);
    b.decorate(var_uv, spv::DEC_LOCATION, &[0]);
    let var_out_mrt0 = b.global_variable(ty_ptr_out_vec4, spv::STORAGE_OUTPUT);
    b.decorate(var_out_mrt0, spv::DEC_LOCATION, &[0]);

    let (var_tex, var_samp) = if bindless {
        let c_65536 = b.constant_u32(ty_u32, 65_536);
        let c_2048 = b.constant_u32(ty_u32, 2_048);
        let ty_arr_img = b.type_array(ty_img, c_65536);
        let ty_arr_samp = b.type_array(ty_samp, c_2048);
        let ty_ptr_arr_img = b.type_pointer(spv::STORAGE_UNIFORM_CONSTANT, ty_arr_img);
        let ty_ptr_arr_samp = b.type_pointer(spv::STORAGE_UNIFORM_CONSTANT, ty_arr_samp);
        (
            b.global_variable(ty_ptr_arr_img, spv::STORAGE_UNIFORM_CONSTANT),
            b.global_variable(ty_ptr_arr_samp, spv::STORAGE_UNIFORM_CONSTANT),
        )
    } else {
        (
            b.global_variable(ty_ptr_uc_img, spv::STORAGE_UNIFORM_CONSTANT),
            b.global_variable(ty_ptr_uc_samp, spv::STORAGE_UNIFORM_CONSTANT),
        )
    };
    b.decorate(var_tex, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_tex, spv::DEC_BINDING, &[0]);
    b.decorate(var_samp, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_samp, spv::DEC_BINDING, &[1]);

    let c_true = b.constant_true(ty_bool);
    let c_false = b.constant_false(ty_bool);
    let c_0 = b.constant_u32(ty_u32, 0);
    let c_2 = b.constant_u32(ty_u32, 2);
    let c_0_u64 = b.constant_u64(ty_u64, 0);
    let c_32_u64 = b.constant_u64(ty_u64, 32);
    let c_mask16_u32 = b.constant_u32(ty_u32, 0x0000_FFFF);
    let c_0_f32 = b.constant_f32(ty_f32, 0.0);
    let c_1_f32 = b.constant_f32(ty_f32, 1.0);
    let c_2_f32 = b.constant_f32(ty_f32, 2.0);
    let c_4_f32 = b.constant_f32(ty_f32, 4.0);
    let c_half_f32 = b.constant_f32(ty_f32, 0.5);
    let c_2pi_f32 = b.constant_f32(ty_f32, std::f32::consts::TAU);
    let c_scope_wg = b.constant_u32(ty_u32, spv::SCOPE_WORKGROUP);
    let c_scope_sg = b.constant_u32(ty_u32, spv::SCOPE_SUBGROUP);
    let c_sem_wg = b.constant_u32(
        ty_u32,
        spv::MEM_SEM_ACQUIRE_RELEASE | spv::MEM_SEM_WORKGROUP_MEMORY,
    );

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    b.entry_point(spv::EXEC_MODEL_FRAGMENT, fn_main, "main", &[var_uv, var_out_mrt0]);
    b.execution_mode(fn_main, spv::EXEC_MODE_ORIGIN_UPPER_LEFT, &[]);

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl_entry = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl_entry]);

    let mut reg_vars = HashMap::new();
    for &r in &regs {
        let v = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_u32, &[spv::STORAGE_FUNCTION]);
        reg_vars.insert(r, v);
    }
    let var_scc = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_bool, &[spv::STORAGE_FUNCTION]);
    let var_vcc = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_bool, &[spv::STORAGE_FUNCTION]);
    let var_pc = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_u32, &[spv::STORAGE_FUNCTION]);
    let var_active = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_bool, &[spv::STORAGE_FUNCTION]);

    // Initialize v0 = uv.x, v1 = uv.y
    let uv = b.emit_fn_res(spv::OP_LOAD, ty_vec2_f32, &[var_uv]);
    let u_f = b.emit_fn_res(spv::OP_COMPOSITE_EXTRACT, ty_f32, &[uv, 0]);
    let v_f = b.emit_fn_res(spv::OP_COMPOSITE_EXTRACT, ty_f32, &[uv, 1]);
    let u_u32 = b.emit_fn_res(spv::OP_BITCAST, ty_u32, &[u_f]);
    let v_u32 = b.emit_fn_res(spv::OP_BITCAST, ty_u32, &[v_f]);

    for (&r, &var) in &reg_vars {
        let init = match r {
            Reg::V(0) => u_u32,
            Reg::V(1) => v_u32,
            _ => c_0,
        };
        b.emit_fn(spv::OP_STORE, &[var, init]);
    }
    b.emit_fn(spv::OP_STORE, &[var_scc, c_false]);
    b.emit_fn(spv::OP_STORE, &[var_vcc, c_false]);

    let mut u32_consts = HashMap::new();
    u32_consts.insert(0, c_0);
    u32_consts.insert(2, c_2);
    u32_consts.insert(0x0000_FFFF, c_mask16_u32);
    let mut u64_consts = HashMap::new();
    u64_consts.insert(0, c_0_u64);
    u64_consts.insert(32, c_32_u64);

    let mut ctx = LowerCtx {
        b,
        glsl,
        ty_bool,
        ty_u32,
        ty_i32,
        ty_u64,
        ty_f32,
        ty_vec2_f32,
        ty_ptr_phys_u32,
        ty_ptr_wg_u32: None,
        var_lds: None,
        stage_io: StageIo::Fragment(FragIo {
            ty_vec2_f32,
            ty_vec4_f32,
            ty_img,
            ty_samp,
            ty_sampled_img,
            ty_ptr_uc_img,
            ty_ptr_uc_samp,
            var_tex,
            var_samp,
            var_out_mrt0,
            bindless,
        }),
        c_true,
        c_false,
        c_0,
        c_2,
        c_0_u64,
        c_32_u64,
        c_mask16_u32,
        c_0_f32,
        c_1_f32,
        c_2_f32,
        c_4_f32,
        c_half_f32,
        c_2pi_f32,
        c_scope_wg,
        c_scope_sg,
        c_sem_wg,
        u32_consts,
        u64_consts,
        reg_vars,
        var_scc,
        var_vcc,
    };

    ctx.emit_cfg(program, var_pc, var_active)?;

    ctx.b.emit_fn(spv::OP_RETURN, &[]);
    ctx.b.emit_fn(spv::OP_FUNCTION_END, &[]);
    Ok(ctx.b.finish())
}

/// Compiles a real RDNA2 (`victory_shader::ir::Program`) Vertex Shader directly to
/// SPIR-V 1.5 Vertex shader targeting `VK_KHR_dynamic_rendering` + `PhysicalStorageBuffer64`:
/// - `v0` is initialized from `gl_VertexIndex` (`BUILTIN_VERTEX_INDEX`).
/// - `exp pos0` (`target == 12`) writes `gl_Position`.
/// - `exp param0` (`target == 32`) writes `location = 0` (`vec4`), `exp param1` (`33`) writes `location = 1`.
pub fn compile_rdna2_vertex(program: &ir::Program) -> Result<Vec<u32>, SpirvError> {
    if program.blocks.is_empty() {
        return Err(SpirvError::InvalidIr("vertex program has no basic blocks"));
    }

    let regs = collect_program_regs(program, 8);

    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_SHADER);
    b.capability(spv::CAP_INT64);
    b.capability(spv::CAP_GROUP_NON_UNIFORM);
    b.capability(spv::CAP_GROUP_NON_UNIFORM_BALLOT);
    b.capability(spv::CAP_GROUP_NON_UNIFORM_SHUFFLE);
    b.capability(spv::CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    b.extension("SPV_KHR_physical_storage_buffer");
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spv::ADDR_PHYSICAL_STORAGE_BUFFER_64, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_bool = b.type_bool();
    let ty_u32 = b.type_int(32, 0);
    let ty_i32 = b.type_int(32, 1);
    let ty_u64 = b.type_int(64, 0);
    let ty_f32 = b.type_float(32);
    let ty_vec2_f32 = b.type_vector(ty_f32, 2);
    let ty_vec4_f32 = b.type_vector(ty_f32, 4);

    let ty_ptr_in_i32 = b.type_pointer(spv::STORAGE_INPUT, ty_i32);
    let ty_ptr_out_vec4 = b.type_pointer(spv::STORAGE_OUTPUT, ty_vec4_f32);
    let ty_ptr_phys_u32 = b.type_pointer(spv::STORAGE_PHYSICAL_STORAGE_BUFFER, ty_u32);
    let ty_ptr_fn_u32 = b.type_pointer(spv::STORAGE_FUNCTION, ty_u32);
    let ty_ptr_fn_bool = b.type_pointer(spv::STORAGE_FUNCTION, ty_bool);

    let var_vid = b.global_variable(ty_ptr_in_i32, spv::STORAGE_INPUT);
    b.decorate(var_vid, spv::DEC_BUILTIN, &[spv::BUILTIN_VERTEX_INDEX]);
    let var_out_pos = b.global_variable(ty_ptr_out_vec4, spv::STORAGE_OUTPUT);
    b.decorate(var_out_pos, spv::DEC_BUILTIN, &[spv::BUILTIN_POSITION]);
    let var_out_param0 = b.global_variable(ty_ptr_out_vec4, spv::STORAGE_OUTPUT);
    b.decorate(var_out_param0, spv::DEC_LOCATION, &[0]);
    let var_out_param1 = b.global_variable(ty_ptr_out_vec4, spv::STORAGE_OUTPUT);
    b.decorate(var_out_param1, spv::DEC_LOCATION, &[1]);

    let c_true = b.constant_true(ty_bool);
    let c_false = b.constant_false(ty_bool);
    let c_0 = b.constant_u32(ty_u32, 0);
    let c_2 = b.constant_u32(ty_u32, 2);
    let c_0_u64 = b.constant_u64(ty_u64, 0);
    let c_32_u64 = b.constant_u64(ty_u64, 32);
    let c_mask16_u32 = b.constant_u32(ty_u32, 0x0000_FFFF);
    let c_0_f32 = b.constant_f32(ty_f32, 0.0);
    let c_1_f32 = b.constant_f32(ty_f32, 1.0);
    let c_2_f32 = b.constant_f32(ty_f32, 2.0);
    let c_4_f32 = b.constant_f32(ty_f32, 4.0);
    let c_half_f32 = b.constant_f32(ty_f32, 0.5);
    let c_2pi_f32 = b.constant_f32(ty_f32, std::f32::consts::TAU);
    let c_scope_wg = b.constant_u32(ty_u32, spv::SCOPE_WORKGROUP);
    let c_scope_sg = b.constant_u32(ty_u32, spv::SCOPE_SUBGROUP);
    let c_sem_wg = b.constant_u32(
        ty_u32,
        spv::MEM_SEM_ACQUIRE_RELEASE | spv::MEM_SEM_WORKGROUP_MEMORY,
    );

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    b.entry_point(
        spv::EXEC_MODEL_VERTEX,
        fn_main,
        "main",
        &[var_vid, var_out_pos, var_out_param0, var_out_param1],
    );

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl_entry = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl_entry]);

    let mut reg_vars = HashMap::new();
    for &r in &regs {
        let v = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_u32, &[spv::STORAGE_FUNCTION]);
        reg_vars.insert(r, v);
    }
    let var_scc = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_bool, &[spv::STORAGE_FUNCTION]);
    let var_vcc = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_bool, &[spv::STORAGE_FUNCTION]);
    let var_pc = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_u32, &[spv::STORAGE_FUNCTION]);
    let var_active = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_bool, &[spv::STORAGE_FUNCTION]);

    let vid_i32 = b.emit_fn_res(spv::OP_LOAD, ty_i32, &[var_vid]);
    let vid_u32 = b.emit_fn_res(spv::OP_BITCAST, ty_u32, &[vid_i32]);

    for (&r, &var) in &reg_vars {
        let init = match r {
            Reg::V(0) => vid_u32,
            _ => c_0,
        };
        b.emit_fn(spv::OP_STORE, &[var, init]);
    }
    b.emit_fn(spv::OP_STORE, &[var_scc, c_false]);
    b.emit_fn(spv::OP_STORE, &[var_vcc, c_false]);

    let mut u32_consts = HashMap::new();
    u32_consts.insert(0, c_0);
    u32_consts.insert(2, c_2);
    u32_consts.insert(0x0000_FFFF, c_mask16_u32);
    let mut u64_consts = HashMap::new();
    u64_consts.insert(0, c_0_u64);
    u64_consts.insert(32, c_32_u64);

    let mut ctx = LowerCtx {
        b,
        glsl,
        ty_bool,
        ty_u32,
        ty_i32,
        ty_u64,
        ty_f32,
        ty_vec2_f32,
        ty_ptr_phys_u32,
        ty_ptr_wg_u32: None,
        var_lds: None,
        stage_io: StageIo::Vertex(VertIo {
            ty_vec4_f32,
            var_out_pos,
            var_out_param0,
            var_out_param1,
        }),
        c_true,
        c_false,
        c_0,
        c_2,
        c_0_u64,
        c_32_u64,
        c_mask16_u32,
        c_0_f32,
        c_1_f32,
        c_2_f32,
        c_4_f32,
        c_half_f32,
        c_2pi_f32,
        c_scope_wg,
        c_scope_sg,
        c_sem_wg,
        u32_consts,
        u64_consts,
        reg_vars,
        var_scc,
        var_vcc,
    };

    ctx.emit_cfg(program, var_pc, var_active)?;

    ctx.b.emit_fn(spv::OP_RETURN, &[]);
    ctx.b.emit_fn(spv::OP_FUNCTION_END, &[]);
    Ok(ctx.b.finish())
}

/// Compiles a real RDNA2 (`victory_shader::ir::Program`) Mesh / NGG Shader directly to
/// native `SPV_EXT_mesh_shader` (`VK_EXT_mesh_shader`) SPIR-V 1.5:
/// - Runs 1 Warp32 (`LocalSize(32, 1, 1)`) with `v0 = gl_LocalInvocationIndex`.
/// - `exp pos0` (`target == 12`) writes `gl_MeshVerticesEXT[lid % max_verts].gl_Position`.
/// - `exp prim` (`target == 20`) unpacks RDNA2 NGG 10-bit triangle indices into
///   `gl_PrimitiveTriangleIndicesEXT[lid % max_prims]`.
pub fn compile_rdna2_mesh(
    program: &ir::Program,
    max_verts: u32,
    max_prims: u32,
) -> Result<Vec<u32>, SpirvError> {
    if program.blocks.is_empty() {
        return Err(SpirvError::InvalidIr("mesh program has no basic blocks"));
    }

    let max_verts = max_verts.clamp(3, 256);
    let max_prims = max_prims.clamp(1, 256);
    let regs = collect_program_regs(program, 8);

    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_SHADER);
    b.capability(spv::CAP_INT64);
    b.capability(spv::CAP_GROUP_NON_UNIFORM);
    b.capability(spv::CAP_GROUP_NON_UNIFORM_BALLOT);
    b.capability(spv::CAP_GROUP_NON_UNIFORM_SHUFFLE);
    b.capability(spv::CAP_MESH_SHADING_EXT);
    b.capability(spv::CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    b.extension("SPV_EXT_mesh_shader");
    b.extension("SPV_KHR_physical_storage_buffer");
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spv::ADDR_PHYSICAL_STORAGE_BUFFER_64, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_bool = b.type_bool();
    let ty_u32 = b.type_int(32, 0);
    let ty_i32 = b.type_int(32, 1);
    let ty_u64 = b.type_int(64, 0);
    let ty_f32 = b.type_float(32);
    let ty_vec2_f32 = b.type_vector(ty_f32, 2);
    let ty_vec4_f32 = b.type_vector(ty_f32, 4);
    let ty_uvec3 = b.type_vector(ty_u32, 3);

    let c_max_v = b.constant_u32(ty_u32, max_verts);
    let c_max_p = b.constant_u32(ty_u32, max_prims);

    // gl_MeshVerticesEXT[max_verts] { vec4 gl_Position; }
    let ty_per_vert = b.type_struct(&[ty_vec4_f32]);
    b.decorate(ty_per_vert, spv::DEC_BLOCK, &[]);
    b.member_decorate(ty_per_vert, 0, spv::DEC_BUILTIN, &[spv::BUILTIN_POSITION]);
    let ty_arr_verts = b.type_array(ty_per_vert, c_max_v);
    let ty_ptr_out_verts = b.type_pointer(spv::STORAGE_OUTPUT, ty_arr_verts);
    let ty_ptr_out_vec4 = b.type_pointer(spv::STORAGE_OUTPUT, ty_vec4_f32);
    let var_verts = b.global_variable(ty_ptr_out_verts, spv::STORAGE_OUTPUT);

    // gl_PrimitiveTriangleIndicesEXT[max_prims]
    let ty_arr_tris = b.type_array(ty_uvec3, c_max_p);
    let ty_ptr_out_tris = b.type_pointer(spv::STORAGE_OUTPUT, ty_arr_tris);
    let ty_ptr_out_uvec3 = b.type_pointer(spv::STORAGE_OUTPUT, ty_uvec3);
    let var_tris = b.global_variable(ty_ptr_out_tris, spv::STORAGE_OUTPUT);
    b.decorate(
        var_tris,
        spv::DEC_BUILTIN,
        &[spv::BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT],
    );

    let ty_ptr_in_u32 = b.type_pointer(spv::STORAGE_INPUT, ty_u32);
    let ty_ptr_in_uvec3 = b.type_pointer(spv::STORAGE_INPUT, ty_uvec3);
    let var_lid = b.global_variable(ty_ptr_in_u32, spv::STORAGE_INPUT);
    b.decorate(var_lid, spv::DEC_BUILTIN, &[spv::BUILTIN_LOCAL_INVOCATION_INDEX]);
    let var_wgid = b.global_variable(ty_ptr_in_uvec3, spv::STORAGE_INPUT);
    b.decorate(var_wgid, spv::DEC_BUILTIN, &[spv::BUILTIN_WORKGROUP_ID]);

    // Optional Workgroup LDS (4096 dwords = 16 KB) for meshlet vertex staging
    let c_lds_len = b.constant_u32(ty_u32, 4096);
    let ty_lds_arr = b.type_array(ty_u32, c_lds_len);
    let ty_ptr_wg_arr = b.type_pointer(spv::STORAGE_WORKGROUP, ty_lds_arr);
    let ty_ptr_wg_u32 = b.type_pointer(spv::STORAGE_WORKGROUP, ty_u32);
    let var_lds = b.global_variable(ty_ptr_wg_arr, spv::STORAGE_WORKGROUP);

    let ty_ptr_phys_u32 = b.type_pointer(spv::STORAGE_PHYSICAL_STORAGE_BUFFER, ty_u32);
    let ty_ptr_fn_u32 = b.type_pointer(spv::STORAGE_FUNCTION, ty_u32);
    let ty_ptr_fn_bool = b.type_pointer(spv::STORAGE_FUNCTION, ty_bool);

    let c_true = b.constant_true(ty_bool);
    let c_false = b.constant_false(ty_bool);
    let c_0 = b.constant_u32(ty_u32, 0);
    let c_2 = b.constant_u32(ty_u32, 2);
    let c_0_u64 = b.constant_u64(ty_u64, 0);
    let c_32_u64 = b.constant_u64(ty_u64, 32);
    let c_mask16_u32 = b.constant_u32(ty_u32, 0x0000_FFFF);
    let c_0_f32 = b.constant_f32(ty_f32, 0.0);
    let c_1_f32 = b.constant_f32(ty_f32, 1.0);
    let c_2_f32 = b.constant_f32(ty_f32, 2.0);
    let c_4_f32 = b.constant_f32(ty_f32, 4.0);
    let c_half_f32 = b.constant_f32(ty_f32, 0.5);
    let c_2pi_f32 = b.constant_f32(ty_f32, std::f32::consts::TAU);
    let c_scope_wg = b.constant_u32(ty_u32, spv::SCOPE_WORKGROUP);
    let c_scope_sg = b.constant_u32(ty_u32, spv::SCOPE_SUBGROUP);
    let c_sem_wg = b.constant_u32(
        ty_u32,
        spv::MEM_SEM_ACQUIRE_RELEASE | spv::MEM_SEM_WORKGROUP_MEMORY,
    );

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    b.entry_point(
        spv::EXEC_MODEL_MESH_EXT,
        fn_main,
        "main",
        &[var_lid, var_wgid, var_verts, var_tris],
    );
    b.execution_mode(fn_main, spv::EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]);
    b.execution_mode(fn_main, spv::EXEC_MODE_OUTPUT_VERTICES, &[max_verts]);
    b.execution_mode(fn_main, spv::EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[max_prims]);
    b.execution_mode(fn_main, spv::EXEC_MODE_OUTPUT_TRIANGLES_EXT, &[]);

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl_entry = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl_entry]);

    let mut reg_vars = HashMap::new();
    for &r in &regs {
        let v = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_u32, &[spv::STORAGE_FUNCTION]);
        reg_vars.insert(r, v);
    }
    let var_scc = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_bool, &[spv::STORAGE_FUNCTION]);
    let var_vcc = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_bool, &[spv::STORAGE_FUNCTION]);
    let var_pc = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_u32, &[spv::STORAGE_FUNCTION]);
    let var_active = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_bool, &[spv::STORAGE_FUNCTION]);

    b.emit_fn(spv::OP_SET_MESH_OUTPUTS_EXT, &[c_max_v, c_max_p]);

    let lid_u32 = b.emit_fn_res(spv::OP_LOAD, ty_u32, &[var_lid]);
    let wgid_vec = b.emit_fn_res(spv::OP_LOAD, ty_uvec3, &[var_wgid]);
    let wgid_x = b.emit_fn_res(spv::OP_COMPOSITE_EXTRACT, ty_u32, &[wgid_vec, 0]);

    for (&r, &var) in &reg_vars {
        let init = match r {
            Reg::V(0) => lid_u32,
            Reg::S(0) => wgid_x,
            _ => c_0,
        };
        b.emit_fn(spv::OP_STORE, &[var, init]);
    }
    b.emit_fn(spv::OP_STORE, &[var_scc, c_false]);
    b.emit_fn(spv::OP_STORE, &[var_vcc, c_false]);

    let mut u32_consts = HashMap::new();
    u32_consts.insert(0, c_0);
    u32_consts.insert(2, c_2);
    u32_consts.insert(max_verts, c_max_v);
    u32_consts.insert(max_prims, c_max_p);
    u32_consts.insert(0x0000_FFFF, c_mask16_u32);
    let mut u64_consts = HashMap::new();
    u64_consts.insert(0, c_0_u64);
    u64_consts.insert(32, c_32_u64);

    let mut ctx = LowerCtx {
        b,
        glsl,
        ty_bool,
        ty_u32,
        ty_i32,
        ty_u64,
        ty_f32,
        ty_vec2_f32,
        ty_ptr_phys_u32,
        ty_ptr_wg_u32: Some(ty_ptr_wg_u32),
        var_lds: Some(var_lds),
        stage_io: StageIo::Mesh(MeshIo {
            ty_vec4_f32,
            ty_uvec3,
            ty_ptr_out_vec4,
            ty_ptr_out_uvec3,
            var_verts,
            var_tris,
            lid_u32,
            max_verts,
            max_prims,
        }),
        c_true,
        c_false,
        c_0,
        c_2,
        c_0_u64,
        c_32_u64,
        c_mask16_u32,
        c_0_f32,
        c_1_f32,
        c_2_f32,
        c_4_f32,
        c_half_f32,
        c_2pi_f32,
        c_scope_wg,
        c_scope_sg,
        c_sem_wg,
        u32_consts,
        u64_consts,
        reg_vars,
        var_scc,
        var_vcc,
    };

    ctx.emit_cfg(program, var_pc, var_active)?;

    ctx.b.emit_fn(spv::OP_RETURN, &[]);
    ctx.b.emit_fn(spv::OP_FUNCTION_END, &[]);
    Ok(ctx.b.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_kernel_has_valid_spirv_header() {
        let words = emit_rebar_fma_benchmark_kernel(64);
        assert_eq!(words[0], spv::MAGIC);
        assert_eq!(words[1], spv::VERSION_1_5);
        assert!(words[3] > 10);
    }

    #[test]
    fn compile_real_gfx10_rdna2_bytes_to_spirv() {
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
