//! SPIR-V 1.5 Graphics & Native `SPV_EXT_mesh_shader` Emitters (`victory-spirv::graphics`).
//!
//! Targets `VK_KHR_dynamic_rendering` + `VK_EXT_mesh_shader` directly on RTX 5070.

use crate::spv::{self, ModuleBuilder};

/// Emits a SPIR-V 1.5 Vertex shader that generates a fullscreen triangle from
/// `gl_VertexIndex` (0 -> (-1,-1), 1 -> (3,-1), 2 -> (-1,3)) with zero vertex buffers.
pub fn emit_fullscreen_vertex_shader() -> Vec<u32> {
    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_SHADER);
    b.memory_model(0 /* Logical */, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_i32 = b.type_int(32, 1);
    let ty_f32 = b.type_float(32);
    let ty_vec4 = b.type_vector(ty_f32, 4);
    let ty_u32 = b.type_int(32, 0);

    let c_3 = b.constant_u32(ty_u32, 3);
    let ty_arr_vec4_3 = b.type_array(ty_vec4, c_3);
    let ty_ptr_in_i32 = b.type_pointer(spv::STORAGE_INPUT, ty_i32);
    let ty_ptr_out_vec4 = b.type_pointer(spv::STORAGE_OUTPUT, ty_vec4);
    let ty_ptr_fn_arr = b.type_pointer(spv::STORAGE_FUNCTION, ty_arr_vec4_3);
    let ty_ptr_fn_vec4 = b.type_pointer(spv::STORAGE_FUNCTION, ty_vec4);

    let var_vid = b.global_variable(ty_ptr_in_i32, spv::STORAGE_INPUT);
    b.decorate(var_vid, spv::DEC_BUILTIN, &[spv::BUILTIN_VERTEX_INDEX]);
    let var_pos = b.global_variable(ty_ptr_out_vec4, spv::STORAGE_OUTPUT);
    b.decorate(var_pos, spv::DEC_BUILTIN, &[spv::BUILTIN_POSITION]);

    let c_m1 = b.constant_f32(ty_f32, -1.0);
    let c_0 = b.constant_f32(ty_f32, 0.0);
    let c_1 = b.constant_f32(ty_f32, 1.0);
    let c_3f = b.constant_f32(ty_f32, 3.0);

    let v0 = b.constant_composite(ty_vec4, &[c_m1, c_m1, c_0, c_1]);
    let v1 = b.constant_composite(ty_vec4, &[c_3f, c_m1, c_0, c_1]);
    let v2 = b.constant_composite(ty_vec4, &[c_m1, c_3f, c_0, c_1]);
    let c_verts = b.constant_composite(ty_arr_vec4_3, &[v0, v1, v2]);

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    b.entry_point(spv::EXEC_MODEL_VERTEX, fn_main, "main", &[var_vid, var_pos]);

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl]);

    let var_arr = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_arr, &[spv::STORAGE_FUNCTION]);
    b.emit_fn(spv::OP_STORE, &[var_arr, c_verts]);
    let vid = b.emit_fn_res(spv::OP_LOAD, ty_i32, &[var_vid]);
    let ptr = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_fn_vec4, &[var_arr, vid]);
    let pos = b.emit_fn_res(spv::OP_LOAD, ty_vec4, &[ptr]);
    b.emit_fn(spv::OP_STORE, &[var_pos, pos]);

    b.emit_fn(spv::OP_RETURN, &[]);
    b.emit_fn(spv::OP_FUNCTION_END, &[]);
    b.finish()
}

/// Emits a SPIR-V 1.5 Fragment shader outputting constant `rgba` to `location = 0` (`mrt0`).
pub fn emit_solid_fragment_shader(rgba: [f32; 4]) -> Vec<u32> {
    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_SHADER);
    b.memory_model(0 /* Logical */, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_f32 = b.type_float(32);
    let ty_vec4 = b.type_vector(ty_f32, 4);
    let ty_ptr_out_vec4 = b.type_pointer(spv::STORAGE_OUTPUT, ty_vec4);

    let var_out = b.global_variable(ty_ptr_out_vec4, spv::STORAGE_OUTPUT);
    b.decorate(var_out, spv::DEC_LOCATION, &[0]);

    let cr = b.constant_f32(ty_f32, rgba[0]);
    let cg = b.constant_f32(ty_f32, rgba[1]);
    let cb = b.constant_f32(ty_f32, rgba[2]);
    let ca = b.constant_f32(ty_f32, rgba[3]);
    let c_col = b.constant_composite(ty_vec4, &[cr, cg, cb, ca]);

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    b.entry_point(spv::EXEC_MODEL_FRAGMENT, fn_main, "main", &[var_out]);
    b.execution_mode(fn_main, spv::EXEC_MODE_ORIGIN_UPPER_LEFT, &[]);

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl]);
    b.emit_fn(spv::OP_STORE, &[var_out, c_col]);
    b.emit_fn(spv::OP_RETURN, &[]);
    b.emit_fn(spv::OP_FUNCTION_END, &[]);
    b.finish()
}

/// Emits a native `SPV_EXT_mesh_shader` (`VK_EXT_mesh_shader`) SPIR-V 1.5 Mesh Shader
/// that outputs 3 vertices + 1 fullscreen triangle directly from GPU meshlet hardware.
pub fn emit_fullscreen_mesh_shader_ext() -> Vec<u32> {
    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_MESH_SHADING_EXT);
    b.extension("SPV_EXT_mesh_shader");
    b.memory_model(0 /* Logical */, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_u32 = b.type_int(32, 0);
    let ty_f32 = b.type_float(32);
    let ty_vec4 = b.type_vector(ty_f32, 4);
    let ty_uvec3 = b.type_vector(ty_u32, 3);

    let c_0 = b.constant_u32(ty_u32, 0);
    let c_1 = b.constant_u32(ty_u32, 1);
    let c_2 = b.constant_u32(ty_u32, 2);
    let c_3 = b.constant_u32(ty_u32, 3);

    // gl_MeshVerticesEXT[3] { vec4 gl_Position; }
    let ty_per_vert = b.type_struct(&[ty_vec4]);
    b.decorate(ty_per_vert, spv::DEC_BLOCK, &[]);
    b.member_decorate(ty_per_vert, 0, spv::DEC_BUILTIN, &[spv::BUILTIN_POSITION]);
    let ty_arr_verts = b.type_array(ty_per_vert, c_3);
    let ty_ptr_out_verts = b.type_pointer(spv::STORAGE_OUTPUT, ty_arr_verts);
    let ty_ptr_out_vec4 = b.type_pointer(spv::STORAGE_OUTPUT, ty_vec4);
    let var_verts = b.global_variable(ty_ptr_out_verts, spv::STORAGE_OUTPUT);

    // gl_PrimitiveTriangleIndicesEXT[1] = uvec3(0, 1, 2)
    let ty_arr_tris = b.type_array(ty_uvec3, c_1);
    let ty_ptr_out_tris = b.type_pointer(spv::STORAGE_OUTPUT, ty_arr_tris);
    let ty_ptr_out_uvec3 = b.type_pointer(spv::STORAGE_OUTPUT, ty_uvec3);
    let var_tris = b.global_variable(ty_ptr_out_tris, spv::STORAGE_OUTPUT);
    b.decorate(
        var_tris,
        spv::DEC_BUILTIN,
        &[spv::BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT],
    );

    let c_m1 = b.constant_f32(ty_f32, -1.0);
    let c_0f = b.constant_f32(ty_f32, 0.0);
    let c_1f = b.constant_f32(ty_f32, 1.0);
    let c_3f = b.constant_f32(ty_f32, 3.0);
    let v0 = b.constant_composite(ty_vec4, &[c_m1, c_m1, c_0f, c_1f]);
    let v1 = b.constant_composite(ty_vec4, &[c_3f, c_m1, c_0f, c_1f]);
    let v2 = b.constant_composite(ty_vec4, &[c_m1, c_3f, c_0f, c_1f]);
    let tri0 = b.constant_composite(ty_uvec3, &[c_0, c_1, c_2]);

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    b.entry_point(
        spv::EXEC_MODEL_MESH_EXT,
        fn_main,
        "main",
        &[var_verts, var_tris],
    );
    b.execution_mode(fn_main, spv::EXEC_MODE_LOCAL_SIZE, &[1, 1, 1]);
    b.execution_mode(fn_main, spv::EXEC_MODE_OUTPUT_VERTICES, &[3]);
    b.execution_mode(fn_main, spv::EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[1]);
    b.execution_mode(fn_main, spv::EXEC_MODE_OUTPUT_TRIANGLES_EXT, &[]);

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl]);

    b.emit_fn(spv::OP_SET_MESH_OUTPUTS_EXT, &[c_3, c_1]);
    for (idx_c, val) in [(c_0, v0), (c_1, v1), (c_2, v2)] {
        let p = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_out_vec4, &[var_verts, idx_c, c_0]);
        b.emit_fn(spv::OP_STORE, &[p, val]);
    }
    let pt = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_out_uvec3, &[var_tris, c_0]);
    b.emit_fn(spv::OP_STORE, &[pt, tri0]);

    b.emit_fn(spv::OP_RETURN, &[]);
    b.emit_fn(spv::OP_FUNCTION_END, &[]);
    b.finish()
}

/// Emits a SPIR-V 1.5 Vertex shader generating a fullscreen triangle with `location = 0` UV
/// (`(0,0)` at top-left to `(1,1)` at bottom-right across the viewport).
pub fn emit_textured_fullscreen_vertex_shader() -> Vec<u32> {
    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_SHADER);
    b.memory_model(0 /* Logical */, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_i32 = b.type_int(32, 1);
    let ty_u32 = b.type_int(32, 0);
    let ty_f32 = b.type_float(32);
    let ty_vec2 = b.type_vector(ty_f32, 2);
    let ty_vec4 = b.type_vector(ty_f32, 4);

    let c_3 = b.constant_u32(ty_u32, 3);
    let ty_arr_vec4_3 = b.type_array(ty_vec4, c_3);
    let ty_arr_vec2_3 = b.type_array(ty_vec2, c_3);

    let ty_ptr_in_i32 = b.type_pointer(spv::STORAGE_INPUT, ty_i32);
    let ty_ptr_out_vec4 = b.type_pointer(spv::STORAGE_OUTPUT, ty_vec4);
    let ty_ptr_out_vec2 = b.type_pointer(spv::STORAGE_OUTPUT, ty_vec2);
    let ty_ptr_fn_arr4 = b.type_pointer(spv::STORAGE_FUNCTION, ty_arr_vec4_3);
    let ty_ptr_fn_arr2 = b.type_pointer(spv::STORAGE_FUNCTION, ty_arr_vec2_3);
    let ty_ptr_fn_vec4 = b.type_pointer(spv::STORAGE_FUNCTION, ty_vec4);
    let ty_ptr_fn_vec2 = b.type_pointer(spv::STORAGE_FUNCTION, ty_vec2);

    let var_vid = b.global_variable(ty_ptr_in_i32, spv::STORAGE_INPUT);
    b.decorate(var_vid, spv::DEC_BUILTIN, &[spv::BUILTIN_VERTEX_INDEX]);
    let var_pos = b.global_variable(ty_ptr_out_vec4, spv::STORAGE_OUTPUT);
    b.decorate(var_pos, spv::DEC_BUILTIN, &[spv::BUILTIN_POSITION]);
    let var_uv = b.global_variable(ty_ptr_out_vec2, spv::STORAGE_OUTPUT);
    b.decorate(var_uv, spv::DEC_LOCATION, &[0]);

    let c_m1 = b.constant_f32(ty_f32, -1.0);
    let c_0 = b.constant_f32(ty_f32, 0.0);
    let c_1 = b.constant_f32(ty_f32, 1.0);
    let c_2 = b.constant_f32(ty_f32, 2.0);
    let c_3f = b.constant_f32(ty_f32, 3.0);

    let v0 = b.constant_composite(ty_vec4, &[c_m1, c_m1, c_0, c_1]);
    let v1 = b.constant_composite(ty_vec4, &[c_3f, c_m1, c_0, c_1]);
    let v2 = b.constant_composite(ty_vec4, &[c_m1, c_3f, c_0, c_1]);
    let c_verts = b.constant_composite(ty_arr_vec4_3, &[v0, v1, v2]);

    let uv0 = b.constant_composite(ty_vec2, &[c_0, c_0]);
    let uv1 = b.constant_composite(ty_vec2, &[c_2, c_0]);
    let uv2 = b.constant_composite(ty_vec2, &[c_0, c_2]);
    let c_uvs = b.constant_composite(ty_arr_vec2_3, &[uv0, uv1, uv2]);

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    b.entry_point(
        spv::EXEC_MODEL_VERTEX,
        fn_main,
        "main",
        &[var_vid, var_pos, var_uv],
    );

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl]);

    let var_arr4 = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_arr4, &[spv::STORAGE_FUNCTION]);
    let var_arr2 = b.emit_fn_res(spv::OP_VARIABLE, ty_ptr_fn_arr2, &[spv::STORAGE_FUNCTION]);
    b.emit_fn(spv::OP_STORE, &[var_arr4, c_verts]);
    b.emit_fn(spv::OP_STORE, &[var_arr2, c_uvs]);

    let vid = b.emit_fn_res(spv::OP_LOAD, ty_i32, &[var_vid]);
    let p_pos = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_fn_vec4, &[var_arr4, vid]);
    let pos = b.emit_fn_res(spv::OP_LOAD, ty_vec4, &[p_pos]);
    b.emit_fn(spv::OP_STORE, &[var_pos, pos]);

    let p_uv = b.emit_fn_res(spv::OP_ACCESS_CHAIN, ty_ptr_fn_vec2, &[var_arr2, vid]);
    let uv = b.emit_fn_res(spv::OP_LOAD, ty_vec2, &[p_uv]);
    b.emit_fn(spv::OP_STORE, &[var_uv, uv]);

    b.emit_fn(spv::OP_RETURN, &[]);
    b.emit_fn(spv::OP_FUNCTION_END, &[]);
    b.finish()
}

/// Emits a SPIR-V 1.5 Fragment shader that samples `set = 0, binding = 0` (`texture2D`)
/// using `set = 0, binding = 1` (`sampler`) via `OpImageSampleImplicitLod` and writes to `mrt0`.
pub fn emit_textured_fragment_shader() -> Vec<u32> {
    let mut b = ModuleBuilder::new();
    b.capability(spv::CAP_SHADER);
    b.memory_model(0 /* Logical */, spv::MEM_GLSL450);

    let ty_void = b.type_void();
    let ty_f32 = b.type_float(32);
    let ty_vec2 = b.type_vector(ty_f32, 2);
    let ty_vec4 = b.type_vector(ty_f32, 4);
    let ty_img = b.type_image(ty_f32, 1 /* 2D */, 0, 0, 0, 1 /* sampled */, 0);
    let ty_samp = b.type_sampler();
    let ty_sampled_img = b.type_sampled_image(ty_img);

    let ty_ptr_in_vec2 = b.type_pointer(spv::STORAGE_INPUT, ty_vec2);
    let ty_ptr_out_vec4 = b.type_pointer(spv::STORAGE_OUTPUT, ty_vec4);
    let ty_ptr_uc_img = b.type_pointer(spv::STORAGE_UNIFORM_CONSTANT, ty_img);
    let ty_ptr_uc_samp = b.type_pointer(spv::STORAGE_UNIFORM_CONSTANT, ty_samp);

    let var_uv = b.global_variable(ty_ptr_in_vec2, spv::STORAGE_INPUT);
    b.decorate(var_uv, spv::DEC_LOCATION, &[0]);
    let var_out = b.global_variable(ty_ptr_out_vec4, spv::STORAGE_OUTPUT);
    b.decorate(var_out, spv::DEC_LOCATION, &[0]);

    let var_tex = b.global_variable(ty_ptr_uc_img, spv::STORAGE_UNIFORM_CONSTANT);
    b.decorate(var_tex, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_tex, spv::DEC_BINDING, &[0]);

    let var_samp = b.global_variable(ty_ptr_uc_samp, spv::STORAGE_UNIFORM_CONSTANT);
    b.decorate(var_samp, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_samp, spv::DEC_BINDING, &[1]);

    let ty_fn = b.type_function(ty_void, &[]);
    let fn_main = b.fresh_id();
    b.entry_point(spv::EXEC_MODEL_FRAGMENT, fn_main, "main", &[var_uv, var_out]);
    b.execution_mode(fn_main, spv::EXEC_MODE_ORIGIN_UPPER_LEFT, &[]);

    b.emit_fn(spv::OP_FUNCTION, &[ty_void, fn_main, spv::FUNC_CTRL_NONE, ty_fn]);
    let lbl = b.fresh_id();
    b.emit_fn(spv::OP_LABEL, &[lbl]);

    let uv = b.emit_fn_res(spv::OP_LOAD, ty_vec2, &[var_uv]);
    let img = b.emit_fn_res(spv::OP_LOAD, ty_img, &[var_tex]);
    let samp = b.emit_fn_res(spv::OP_LOAD, ty_samp, &[var_samp]);
    let combined = b.emit_fn_res(spv::OP_SAMPLED_IMAGE, ty_sampled_img, &[img, samp]);
    let color = b.emit_fn_res(spv::OP_IMAGE_SAMPLE_IMPLICIT_LOD, ty_vec4, &[combined, uv]);
    b.emit_fn(spv::OP_STORE, &[var_out, color]);

    b.emit_fn(spv::OP_RETURN, &[]);
    b.emit_fn(spv::OP_FUNCTION_END, &[]);
    b.finish()
}
