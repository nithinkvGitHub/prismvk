//! Universal GPU Async-Compute Xbox Texture Detiler (SPIR-V 1.5).
//!
//! Compiles any GFX10 16-bit XOR swizzle equation (64KB_D, 64KB_S, 4KB_S, 64KB_D_X, etc.)
//! into a native NVIDIA Warp32 SPIR-V compute shader using hardware `OpBitCount` (`POPC`)
//! and `PhysicalStorageBuffer64` ReBAR pointers.
//!
//! Push-constant layout (`DetilePushArgs`, 32 bytes):
//!   0: u64 src_va        (swizzled Xbox texture bytes in ReBAR VRAM)
//!   8: u64 dst_va        (linear detiled output in ReBAR VRAM)
//!  16: u32 width         (texture width in 32-bit texels)
//!  20: u32 height        (texture height in 32-bit texels)
//!  24: u32 tiles_per_row (ceil(width / tile_w))
//!  28: u32 reserved

use crate::spv::{self, ModuleBuilder};

/// Push-constant arguments for the GPU texture detiler (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DetilePushArgs {
    pub src_va: u64,
    pub dst_va: u64,
    pub width: u32,
    pub height: u32,
    pub tiles_per_row: u32,
    pub _pad: u32,
}

/// Xbox Series X `64KB_D` 32bpp (`bpe = 4`, `128 × 128` texels per 64 KB tile)
/// 16-bit byte-offset XOR equation `[x_mask, y_mask]` for bits `0..16`.
/// Bits 0..2 are sub-texel byte offset (0 for 32-bit texels); bits 2..16 index the
/// 16,384 texels inside each 64 KB macro-tile.
pub const XBOX_64KB_D_32BPP_EQ: [[u16; 2]; 16] = [
    [0x0000, 0x0000], // bit 0 (byte within u32)
    [0x0000, 0x0000], // bit 1 (byte within u32)
    [0x0001, 0x0000], // bit 2: x0
    [0x0002, 0x0000], // bit 3: x1
    [0x0000, 0x0001], // bit 4: y0
    [0x0000, 0x0002], // bit 5: y1
    [0x0004, 0x0000], // bit 6: x2
    [0x0000, 0x0004], // bit 7: y2
    [0x0008, 0x0000], // bit 8: x3
    [0x0000, 0x0008], // bit 9: y3
    [0x0010, 0x0000], // bit 10: x4
    [0x0000, 0x0010], // bit 11: y4
    [0x0020, 0x0000], // bit 12: x5
    [0x0000, 0x0020], // bit 13: y5
    [0x0040, 0x0000], // bit 14: x6
    [0x0000, 0x0040], // bit 15: y6
];

/// Reference CPU evaluator for the same 16-bit XOR tile equation (for bit-exact tests).
pub fn swizzle_offset_bytes_cpu(
    x: u32,
    y: u32,
    tiles_per_row: u32,
    tile_w_shift: u32,
    tile_h_shift: u32,
    tile_bytes_shift: u32,
    eq: &[[u16; 2]; 16],
) -> u64 {
    let tx = x >> tile_w_shift;
    let ty = y >> tile_h_shift;
    let lx = x & ((1u32 << tile_w_shift) - 1);
    let ly = y & ((1u32 << tile_h_shift) - 1);
    let mut in_tile = 0u32;
    for (bit, &[xm, ym]) in eq.iter().enumerate() {
        if xm == 0 && ym == 0 {
            continue;
        }
        let p = ((lx & u32::from(xm)).count_ones() + (ly & u32::from(ym)).count_ones()) & 1;
        in_tile |= p << bit;
    }
    let tile_idx = u64::from(ty * tiles_per_row + tx);
    (tile_idx << tile_bytes_shift) | u64::from(in_tile)
}

/// Emits a native Warp32 SPIR-V 1.5 compute shader (`LocalSize = 16×16×1`) that detiles
/// any 32bpp 2D swizzled texture described by `eq` directly on the GPU Async Compute queue.
pub fn emit_detile_2d_u32_kernel(
    eq: &[[u16; 2]; 16],
    tile_w_shift: u32,
    tile_h_shift: u32,
    tile_bytes_shift: u32,
) -> Vec<u32> {
    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_SHADER);
    b.capability(spv::CAP_INT64);
    b.capability(spv::CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    b.extension("SPV_KHR_physical_storage_buffer");
    let _glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spv::ADDR_PHYSICAL_STORAGE_BUFFER_64, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_bool = b.type_bool();
    let ty_u32 = b.type_int(32, 0);
    let ty_u64 = b.type_int(64, 0);
    let ty_uvec3 = b.type_vector(ty_u32, 3);

    // DetilePushArgs: { u64 src_va; u64 dst_va; u32 width; u32 height; u32 tiles_per_row; u32 pad; }
    let ty_push_struct = b.type_struct(&[ty_u64, ty_u64, ty_u32, ty_u32, ty_u32, ty_u32]);
    b.decorate(ty_push_struct, spv::DEC_BLOCK, &[]);
    b.member_decorate(ty_push_struct, 0, spv::DEC_OFFSET, &[0]);
    b.member_decorate(ty_push_struct, 1, spv::DEC_OFFSET, &[8]);
    b.member_decorate(ty_push_struct, 2, spv::DEC_OFFSET, &[16]);
    b.member_decorate(ty_push_struct, 3, spv::DEC_OFFSET, &[20]);
    b.member_decorate(ty_push_struct, 4, spv::DEC_OFFSET, &[24]);
    b.member_decorate(ty_push_struct, 5, spv::DEC_OFFSET, &[28]);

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
    let c_3 = b.constant_u32(ty_u32, 3);
    let c_4 = b.constant_u32(ty_u32, 4);
    let c_4_u64 = b.constant_u64(ty_u64, 4);
    let c_tw_shift = b.constant_u32(ty_u32, tile_w_shift);
    let c_th_shift = b.constant_u32(ty_u32, tile_h_shift);
    let c_tw_mask = b.constant_u32(ty_u32, (1u32 << tile_w_shift) - 1);
    let c_th_mask = b.constant_u32(ty_u32, (1u32 << tile_h_shift) - 1);
    let c_tb_shift = b.constant_u64(ty_u64, u64::from(tile_bytes_shift));

    // Pre-create mask constants for each active bit equation.
    let mut bit_consts = Vec::new();
    for (bit, &[xm, ym]) in eq.iter().enumerate() {
        if xm == 0 && ym == 0 {
            continue;
        }
        let cx = b.constant_u32(ty_u32, u32::from(xm));
        let cy = b.constant_u32(ty_u32, u32::from(ym));
        let cb = b.constant_u32(ty_u32, bit as u32);
        bit_consts.push((bit as u32, xm, ym, cx, cy, cb));
    }

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    b.entry_point(spv::EXEC_MODEL_GL_COMPUTE, fn_main, "main", &[var_gid]);
    b.execution_mode(fn_main, spv::EXEC_MODE_LOCAL_SIZE, &[16, 16, 1]);

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl_entry = b.fresh_id();
    let lbl_body = b.fresh_id();
    let lbl_exit = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl_entry]);

    let gid = b.emit_fn_res(spv::OP_LOAD, ty_uvec3, &[var_gid]);
    let x = b.emit_fn_res(spv::OP_COMPOSITE_EXTRACT, ty_u32, &[gid, 0]);
    let y = b.emit_fn_res(spv::OP_COMPOSITE_EXTRACT, ty_u32, &[gid, 1]);

    let p_w = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c_2]);
    let width = b.emit_fn_res(spv::OP_LOAD, ty_u32, &[p_w]);
    let p_h = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c_3]);
    let height = b.emit_fn_res(spv::OP_LOAD, ty_u32, &[p_h]);

    let oob_x = b.emit_fn_res(spv::OP_U_GREATER_THAN_EQUAL, ty_bool, &[x, width]);
    let oob_y = b.emit_fn_res(spv::OP_U_GREATER_THAN_EQUAL, ty_bool, &[y, height]);
    let oob = b.emit_fn_res(spv::OP_LOGICAL_OR, ty_bool, &[oob_x, oob_y]);
    b.emit_fn(spv::OP_SELECTION_MERGE, &[lbl_exit, spv::SEL_CTRL_NONE]);
    b.emit_fn(spv::OP_BRANCH_CONDITIONAL, &[oob, lbl_exit, lbl_body]);

    b.emit_fn(spv::OP_LABEL, &[lbl_body]);
    let p_src = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c_0]);
    let src_va = b.emit_fn_res(spv::OP_LOAD, ty_u64, &[p_src]);
    let p_dst = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c_1]);
    let dst_va = b.emit_fn_res(spv::OP_LOAD, ty_u64, &[p_dst]);
    let p_tpr = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c_4]);
    let tiles_per_row = b.emit_fn_res(spv::OP_LOAD, ty_u32, &[p_tpr]);

    // Macro-tile index = (y >> tile_h_shift) * tiles_per_row + (x >> tile_w_shift)
    let tx = b.emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, ty_u32, &[x, c_tw_shift]);
    let ty = b.emit_fn_res(spv::OP_SHIFT_RIGHT_LOGICAL, ty_u32, &[y, c_th_shift]);
    let ty_row = b.emit_fn_res(spv::OP_I_MUL, ty_u32, &[ty, tiles_per_row]);
    let tile_idx = b.emit_fn_res(spv::OP_I_ADD, ty_u32, &[ty_row, tx]);

    // Local coordinates inside macro-tile
    let lx = b.emit_fn_res(spv::OP_BITWISE_AND, ty_u32, &[x, c_tw_mask]);
    let ly = b.emit_fn_res(spv::OP_BITWISE_AND, ty_u32, &[y, c_th_mask]);

    // Evaluate 16-bit XOR address equation using hardware OpBitCount (POPC)
    let mut in_tile = c_0;
    for &(bit, xm, ym, cx, cy, cb) in &bit_consts {
        let parity = if xm != 0 && ym == 0 {
            let mx = b.emit_fn_res(spv::OP_BITWISE_AND, ty_u32, &[lx, cx]);
            let px = b.emit_fn_res(spv::OP_BIT_COUNT, ty_u32, &[mx]);
            b.emit_fn_res(spv::OP_BITWISE_AND, ty_u32, &[px, c_1])
        } else if xm == 0 && ym != 0 {
            let my = b.emit_fn_res(spv::OP_BITWISE_AND, ty_u32, &[ly, cy]);
            let py = b.emit_fn_res(spv::OP_BIT_COUNT, ty_u32, &[my]);
            b.emit_fn_res(spv::OP_BITWISE_AND, ty_u32, &[py, c_1])
        } else {
            let mx = b.emit_fn_res(spv::OP_BITWISE_AND, ty_u32, &[lx, cx]);
            let my = b.emit_fn_res(spv::OP_BITWISE_AND, ty_u32, &[ly, cy]);
            let px = b.emit_fn_res(spv::OP_BIT_COUNT, ty_u32, &[mx]);
            let py = b.emit_fn_res(spv::OP_BIT_COUNT, ty_u32, &[my]);
            let sum = b.emit_fn_res(spv::OP_I_ADD, ty_u32, &[px, py]);
            b.emit_fn_res(spv::OP_BITWISE_AND, ty_u32, &[sum, c_1])
        };
        let shifted = if bit == 0 {
            parity
        } else {
            b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, ty_u32, &[parity, cb])
        };
        in_tile = b.emit_fn_res(spv::OP_BITWISE_OR, ty_u32, &[in_tile, shifted]);
    }

    let tile_idx_u64 = b.emit_fn_res(spv::OP_U_CONVERT, ty_u64, &[tile_idx]);
    let tile_base = b.emit_fn_res(spv::OP_SHIFT_LEFT_LOGICAL, ty_u64, &[tile_idx_u64, c_tb_shift]);
    let in_tile_u64 = b.emit_fn_res(spv::OP_U_CONVERT, ty_u64, &[in_tile]);
    let src_off = b.emit_fn_res(spv::OP_BITWISE_OR, ty_u64, &[tile_base, in_tile_u64]);
    let src_addr = b.emit_fn_res(spv::OP_I_ADD, ty_u64, &[src_va, src_off]);

    // Linear destination byte offset = (y * width + x) * 4
    let yw = b.emit_fn_res(spv::OP_I_MUL, ty_u32, &[y, width]);
    let lin_idx = b.emit_fn_res(spv::OP_I_ADD, ty_u32, &[yw, x]);
    let lin_u64 = b.emit_fn_res(spv::OP_U_CONVERT, ty_u64, &[lin_idx]);
    let dst_off = b.emit_fn_res(spv::OP_I_MUL, ty_u64, &[lin_u64, c_4_u64]);
    let dst_addr = b.emit_fn_res(spv::OP_I_ADD, ty_u64, &[dst_va, dst_off]);

    let src_ptr = b.emit_fn_res(spv::OP_CONVERT_U_TO_PTR, ty_ptr_phys_u32, &[src_addr]);
    let dst_ptr = b.emit_fn_res(spv::OP_CONVERT_U_TO_PTR, ty_ptr_phys_u32, &[dst_addr]);
    let texel = b.emit_fn_res(spv::OP_LOAD, ty_u32, &[src_ptr, spv::MEM_ACCESS_ALIGNED, 4]);
    b.emit_fn(spv::OP_STORE, &[dst_ptr, texel, spv::MEM_ACCESS_ALIGNED, 4]);
    b.emit_fn(spv::OP_BRANCH, &[lbl_exit]);

    b.emit_fn(spv::OP_LABEL, &[lbl_exit]);
    b.emit_fn(spv::OP_RETURN, &[]);
    b.emit_fn(spv::OP_FUNCTION_END, &[]);
    b.finish()
}
