//! Hardware `SPV_KHR_ray_query` SPIR-V 1.5 Compute Kernel Emitter (`victory-spirv::rt`).
//!
//! Traces rays directly on RTX 5070 RT cores against a `TLAS` bound via
//! `VK_EXT_descriptor_buffer` (`set = 0, binding = 0`) and writes hit/miss (`1.0`/`0.0`)
//! directly into ReBAR VRAM (`PhysicalStorageBuffer64`).

use crate::spv::{self, ModuleBuilder};

/// Emits a native `SPV_KHR_ray_query` compute shader (`LocalSize = 64×1×1`):
/// - Reads ray origin X from `push.src_va[gid]` (`f32`), shoots along `(0, 0, +1)` from `(x, 0, -1)`.
/// - Traces against `set = 0, binding = 0` (`accelerationStructureEXT`) on RTX 5070 RT cores.
/// - Writes `1.0f32` on triangle hit, `0.0f32` on miss into `push.dst_va[gid]`.
pub fn emit_ray_query_test_kernel() -> Vec<u32> {
    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_SHADER);
    b.capability(spv::CAP_INT64);
    b.capability(spv::CAP_RAY_QUERY_KHR);
    b.capability(spv::CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    b.extension("SPV_KHR_ray_query");
    b.extension("SPV_KHR_physical_storage_buffer");
    let _glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spv::ADDR_PHYSICAL_STORAGE_BUFFER_64, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_bool = b.type_bool();
    let ty_u32 = b.type_int(32, 0);
    let ty_u64 = b.type_int(64, 0);
    let ty_f32 = b.type_float(32);
    let ty_uvec3 = b.type_vector(ty_u32, 3);
    let ty_vec3 = b.type_vector(ty_f32, 3);
    let ty_as = b.type_acceleration_structure_khr();
    let ty_rq = b.type_ray_query_khr();

    // ComputePushArgs: { u64 src_va; u64 dst_va; u32 count; u32 flags; }
    let ty_push = b.type_struct(&[ty_u64, ty_u64, ty_u32, ty_u32]);
    b.decorate(ty_push, spv::DEC_BLOCK, &[]);
    b.member_decorate(ty_push, 0, spv::DEC_OFFSET, &[0]);
    b.member_decorate(ty_push, 1, spv::DEC_OFFSET, &[8]);
    b.member_decorate(ty_push, 2, spv::DEC_OFFSET, &[16]);
    b.member_decorate(ty_push, 3, spv::DEC_OFFSET, &[20]);

    let ty_ptr_push = b.type_pointer(spv::STORAGE_PUSH_CONSTANT, ty_push);
    let ty_ptr_push_u64 = b.type_pointer(spv::STORAGE_PUSH_CONSTANT, ty_u64);
    let ty_ptr_push_u32 = b.type_pointer(spv::STORAGE_PUSH_CONSTANT, ty_u32);
    let ty_ptr_in_uvec3 = b.type_pointer(spv::STORAGE_INPUT, ty_uvec3);
    let ty_ptr_uc_as = b.type_pointer(spv::STORAGE_UNIFORM_CONSTANT, ty_as);
    let ty_ptr_fn_rq = b.type_pointer(spv::STORAGE_FUNCTION, ty_rq);
    let ty_ptr_phys_f32 = b.type_pointer(spv::STORAGE_PHYSICAL_STORAGE_BUFFER, ty_f32);

    let var_push = b.global_variable(ty_ptr_push, spv::STORAGE_PUSH_CONSTANT);
    let var_gid = b.global_variable(ty_ptr_in_uvec3, spv::STORAGE_INPUT);
    b.decorate(var_gid, spv::DEC_BUILTIN, &[spv::BUILTIN_GLOBAL_INVOCATION_ID]);
    let var_tlas = b.global_variable(ty_ptr_uc_as, spv::STORAGE_UNIFORM_CONSTANT);
    b.decorate(var_tlas, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_tlas, spv::DEC_BINDING, &[0]);

    let c_0 = b.constant_u32(ty_u32, 0);
    let c_1 = b.constant_u32(ty_u32, 1);
    let c_2 = b.constant_u32(ty_u32, 2);
    let c_ray_flags = b.constant_u32(ty_u32, 0x1 | 0x4); // Opaque | TerminateOnFirstHit
    let c_cull_mask = b.constant_u32(ty_u32, 0xFF);
    let c_4_u64 = b.constant_u64(ty_u64, 4);
    let c_0f = b.constant_f32(ty_f32, 0.0);
    let c_1f = b.constant_f32(ty_f32, 1.0);
    let c_m1f = b.constant_f32(ty_f32, -1.0);
    let c_tmin = b.constant_f32(ty_f32, 0.001);
    let c_tmax = b.constant_f32(ty_f32, 100.0);
    let c_dir = b.constant_composite(ty_vec3, &[c_0f, c_0f, c_1f]);

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    b.entry_point(spv::EXEC_MODEL_GL_COMPUTE, fn_main, "main", &[var_gid]);
    b.execution_mode(fn_main, spv::EXEC_MODE_LOCAL_SIZE, &[64, 1, 1]);

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl_entry = b.fresh_id();
    let lbl_body = b.fresh_id();
    let lbl_loop_hdr = b.fresh_id();
    let lbl_loop_body = b.fresh_id();
    let lbl_loop_cont = b.fresh_id();
    let lbl_loop_merge = b.fresh_id();
    let lbl_exit = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl_entry]);

    let var_rq = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_rq, &[spv::STORAGE_FUNCTION]);

    let gid_vec = b.emit_fn_res(spv::OP_LOAD, ty_uvec3, &[var_gid]);
    let gid_x = b.emit_fn_res(spv::OP_COMPOSITE_EXTRACT, ty_u32, &[gid_vec, 0]);
    let p_count = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c_2]);
    let count = b.emit_fn_res(spv::OP_LOAD, ty_u32, &[p_count]);
    let oob = b.emit_fn_res(spv::OP_U_GREATER_THAN_EQUAL, ty_bool, &[gid_x, count]);
    b.emit_fn(spv::OP_SELECTION_MERGE, &[lbl_exit, spv::SEL_CTRL_NONE]);
    b.emit_fn(spv::OP_BRANCH_CONDITIONAL, &[oob, lbl_exit, lbl_body]);

    b.emit_fn(spv::OP_LABEL, &[lbl_body]);
    let p_src = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c_0]);
    let src_va = b.emit_fn_res(spv::OP_LOAD, ty_u64, &[p_src]);
    let p_dst = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c_1]);
    let dst_va = b.emit_fn_res(spv::OP_LOAD, ty_u64, &[p_dst]);

    let gid64 = b.emit_fn_res(spv::OP_U_CONVERT, ty_u64, &[gid_x]);
    let off = b.emit_fn_res(spv::OP_I_MUL, ty_u64, &[gid64, c_4_u64]);
    let s_addr = b.emit_fn_res(spv::OP_I_ADD, ty_u64, &[src_va, off]);
    let d_addr = b.emit_fn_res(spv::OP_I_ADD, ty_u64, &[dst_va, off]);
    let s_ptr = b.emit_fn_res(spv::OP_CONVERT_U_TO_PTR, ty_ptr_phys_f32, &[s_addr]);
    let d_ptr = b.emit_fn_res(spv::OP_CONVERT_U_TO_PTR, ty_ptr_phys_f32, &[d_addr]);
    let ray_x = b.emit_fn_res(spv::OP_LOAD, ty_f32, &[s_ptr, spv::MEM_ACCESS_ALIGNED, 4]);

    let origin = b.emit_fn_res(spv::OP_COMPOSITE_CONSTRUCT, ty_vec3, &[ray_x, c_0f, c_m1f]);
    let tlas = b.emit_fn_res(spv::OP_LOAD, ty_as, &[var_tlas]);
    b.emit_fn(
        spv::OP_RAY_QUERY_INITIALIZE_KHR,
        &[var_rq, tlas, c_ray_flags, c_cull_mask, origin, c_tmin, c_dir, c_tmax],
    );

    b.emit_fn(spv::OP_BRANCH, &[lbl_loop_hdr]);
    b.emit_fn(spv::OP_LABEL, &[lbl_loop_hdr]);
    b.emit_fn(
        spv::OP_LOOP_MERGE,
        &[lbl_loop_merge, lbl_loop_cont, spv::LOOP_CTRL_NONE],
    );
    let cont = b.emit_fn_res(spv::OP_RAY_QUERY_PROCEED_KHR, ty_bool, &[var_rq]);
    b.emit_fn(spv::OP_BRANCH_CONDITIONAL, &[cont, lbl_loop_body, lbl_loop_merge]);

    b.emit_fn(spv::OP_LABEL, &[lbl_loop_body]);
    b.emit_fn(spv::OP_BRANCH, &[lbl_loop_cont]);

    b.emit_fn(spv::OP_LABEL, &[lbl_loop_cont]);
    b.emit_fn(spv::OP_BRANCH, &[lbl_loop_hdr]);

    b.emit_fn(spv::OP_LABEL, &[lbl_loop_merge]);
    // Intersection = 1 (RayQueryCommittedIntersectionKHR), Type = 1 (Triangle)
    let hit_ty = b.emit_fn_res(spv::OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR, ty_u32, &[var_rq, c_1]);
    let is_hit = b.emit_fn_res(spv::OP_I_EQUAL, ty_bool, &[hit_ty, c_1]);
    let out_f = b.emit_fn_res(spv::OP_SELECT, ty_f32, &[is_hit, c_1f, c_0f]);
    b.emit_fn(spv::OP_STORE, &[d_ptr, out_f, spv::MEM_ACCESS_ALIGNED, 4]);
    b.emit_fn(spv::OP_BRANCH, &[lbl_exit]);

    b.emit_fn(spv::OP_LABEL, &[lbl_exit]);
    b.emit_fn(spv::OP_RETURN, &[]);
    b.emit_fn(spv::OP_FUNCTION_END, &[]);
    b.finish()
}
