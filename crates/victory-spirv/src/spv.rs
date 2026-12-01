//! Pure-Rust SPIR-V 1.5 binary word builder with spec-compliant section ordering.
//!
//! Supports `PhysicalStorageBuffer64` (ReBAR zero-copy pointers), Workgroup Shared
//! Memory (RDNA2 LDS), `OpControlBarrier` (`s_barrier`), full `GLSL.std.450` math,
//! structured `OpLoopMerge`/`OpSelectionMerge`/`OpSwitch` CFG, and Warp32 subgroup ops.

/// SPIR-V magic number (`0x07230203`).
pub const MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.5 (core in Vulkan 1.2 / 1.3 / 1.4, native `PhysicalStorageBuffer64`).
pub const VERSION_1_5: u32 = 0x0001_0500;

// Capabilities
pub const CAP_SHADER: u32 = 1;
pub const CAP_INT64: u32 = 11;
pub const CAP_GROUP_NON_UNIFORM: u32 = 61;
pub const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
pub const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
pub const CAP_RAY_QUERY_KHR: u32 = 4472;
pub const CAP_MESH_SHADING_EXT: u32 = 5283;
pub const CAP_SHADER_NON_UNIFORM: u32 = 5301;
pub const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
pub const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5304;
pub const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

// Addressing & Memory Models
pub const ADDR_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
pub const MEM_GLSL450: u32 = 1;

// Execution Models & Modes
pub const EXEC_MODEL_VERTEX: u32 = 0;
pub const EXEC_MODEL_FRAGMENT: u32 = 4;
pub const EXEC_MODEL_GL_COMPUTE: u32 = 5;
pub const EXEC_MODEL_MESH_EXT: u32 = 5365;
pub const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
pub const EXEC_MODE_LOCAL_SIZE: u32 = 17;
pub const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
pub const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
pub const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;

// Storage Classes
pub const STORAGE_UNIFORM_CONSTANT: u32 = 0;
pub const STORAGE_INPUT: u32 = 1;
pub const STORAGE_OUTPUT: u32 = 3;
pub const STORAGE_WORKGROUP: u32 = 4;
pub const STORAGE_FUNCTION: u32 = 7;
pub const STORAGE_PUSH_CONSTANT: u32 = 9;
pub const STORAGE_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

// Decorations
pub const DEC_BLOCK: u32 = 2;
pub const DEC_ARRAY_STRIDE: u32 = 6;
pub const DEC_BUILTIN: u32 = 11;
pub const DEC_RESTRICT: u32 = 19;
pub const DEC_NON_WRITABLE: u32 = 24;
pub const DEC_LOCATION: u32 = 30;
pub const DEC_BINDING: u32 = 33;
pub const DEC_DESCRIPTOR_SET: u32 = 34;
pub const DEC_OFFSET: u32 = 35;

// BuiltIns
pub const BUILTIN_POSITION: u32 = 0;
pub const BUILTIN_WORKGROUP_ID: u32 = 26;
pub const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
pub const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
pub const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
pub const BUILTIN_VERTEX_INDEX: u32 = 42;
pub const BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5294;

// Scopes & Memory Semantics (for OpControlBarrier / s_barrier)
pub const SCOPE_WORKGROUP: u32 = 2;
pub const SCOPE_SUBGROUP: u32 = 3;
pub const MEM_SEM_ACQUIRE_RELEASE: u32 = 0x0008;
pub const MEM_SEM_WORKGROUP_MEMORY: u32 = 0x0100;

// Memory Access Mask
pub const MEM_ACCESS_ALIGNED: u32 = 0x2;

// Function / Selection / Loop Control
pub const FUNC_CTRL_NONE: u32 = 0;
pub const SEL_CTRL_NONE: u32 = 0;
pub const LOOP_CTRL_NONE: u32 = 0;

// Opcodes
pub const OP_EXTENSION: u16 = 10;
pub const OP_EXT_INST_IMPORT: u16 = 11;
pub const OP_EXT_INST: u16 = 12;
pub const OP_MEMORY_MODEL: u16 = 14;
pub const OP_ENTRY_POINT: u16 = 15;
pub const OP_EXECUTION_MODE: u16 = 16;
pub const OP_CAPABILITY: u16 = 17;
pub const OP_TYPE_VOID: u16 = 19;
pub const OP_TYPE_BOOL: u16 = 20;
pub const OP_TYPE_INT: u16 = 21;
pub const OP_TYPE_FLOAT: u16 = 22;
pub const OP_TYPE_VECTOR: u16 = 23;
pub const OP_TYPE_IMAGE: u16 = 25;
pub const OP_TYPE_SAMPLER: u16 = 26;
pub const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
pub const OP_TYPE_ARRAY: u16 = 28;
pub const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub const OP_TYPE_STRUCT: u16 = 30;
pub const OP_TYPE_POINTER: u16 = 32;
pub const OP_TYPE_FUNCTION: u16 = 33;
pub const OP_CONSTANT_TRUE: u16 = 41;
pub const OP_CONSTANT_FALSE: u16 = 42;
pub const OP_CONSTANT: u16 = 43;
pub const OP_CONSTANT_COMPOSITE: u16 = 44;
pub const OP_FUNCTION: u16 = 54;
pub const OP_FUNCTION_END: u16 = 56;
pub const OP_VARIABLE: u16 = 59;
pub const OP_LOAD: u16 = 61;
pub const OP_STORE: u16 = 62;
pub const OP_ACCESS_CHAIN: u16 = 65;
pub const OP_DECORATE: u16 = 71;
pub const OP_MEMBER_DECORATE: u16 = 72;
pub const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub const OP_COMPOSITE_EXTRACT: u16 = 81;
pub const OP_SAMPLED_IMAGE: u16 = 86;
pub const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
pub const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
pub const OP_IMAGE_FETCH: u16 = 95;
pub const OP_IMAGE_READ: u16 = 98;
pub const OP_IMAGE_WRITE: u16 = 99;
pub const OP_CONVERT_F_TO_U: u16 = 109;
pub const OP_CONVERT_F_TO_S: u16 = 110;
pub const OP_CONVERT_S_TO_F: u16 = 111;
pub const OP_CONVERT_U_TO_F: u16 = 112;
pub const OP_U_CONVERT: u16 = 113;
pub const OP_S_CONVERT: u16 = 114;
pub const OP_CONVERT_PTR_TO_U: u16 = 117;
pub const OP_CONVERT_U_TO_PTR: u16 = 120;
pub const OP_BITCAST: u16 = 124;
pub const OP_S_NEGATE: u16 = 126;
pub const OP_F_NEGATE: u16 = 127;
pub const OP_I_ADD: u16 = 128;
pub const OP_F_ADD: u16 = 129;
pub const OP_I_SUB: u16 = 130;
pub const OP_F_SUB: u16 = 131;
pub const OP_I_MUL: u16 = 132;
pub const OP_F_MUL: u16 = 133;
pub const OP_U_DIV: u16 = 134;
pub const OP_S_DIV: u16 = 135;
pub const OP_F_DIV: u16 = 136;
pub const OP_U_MOD: u16 = 137;
pub const OP_S_REM: u16 = 138;
pub const OP_LOGICAL_OR: u16 = 166;
pub const OP_LOGICAL_AND: u16 = 167;
pub const OP_LOGICAL_NOT: u16 = 168;
pub const OP_SELECT: u16 = 169;
pub const OP_I_EQUAL: u16 = 170;
pub const OP_I_NOT_EQUAL: u16 = 171;
pub const OP_U_GREATER_THAN: u16 = 172;
pub const OP_S_GREATER_THAN: u16 = 173;
pub const OP_U_GREATER_THAN_EQUAL: u16 = 174;
pub const OP_S_GREATER_THAN_EQUAL: u16 = 175;
pub const OP_U_LESS_THAN: u16 = 176;
pub const OP_S_LESS_THAN: u16 = 177;
pub const OP_U_LESS_THAN_EQUAL: u16 = 178;
pub const OP_S_LESS_THAN_EQUAL: u16 = 179;
pub const OP_F_ORD_EQUAL: u16 = 180;
pub const OP_F_ORD_NOT_EQUAL: u16 = 182;
pub const OP_F_ORD_LESS_THAN: u16 = 184;
pub const OP_F_ORD_GREATER_THAN: u16 = 186;
pub const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
pub const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
pub const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
pub const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
pub const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub const OP_BITWISE_OR: u16 = 197;
pub const OP_BITWISE_XOR: u16 = 198;
pub const OP_BITWISE_AND: u16 = 199;
pub const OP_NOT: u16 = 200;
pub const OP_BIT_FIELD_INSERT: u16 = 201;
pub const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
pub const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
pub const OP_BIT_REVERSE: u16 = 204;
pub const OP_BIT_COUNT: u16 = 205;
pub const OP_CONTROL_BARRIER: u16 = 224;
pub const OP_PHI: u16 = 245;
pub const OP_LOOP_MERGE: u16 = 246;
pub const OP_SELECTION_MERGE: u16 = 247;
pub const OP_LABEL: u16 = 248;
pub const OP_BRANCH: u16 = 249;
pub const OP_BRANCH_CONDITIONAL: u16 = 250;
pub const OP_SWITCH: u16 = 251;
pub const OP_RETURN: u16 = 253;
pub const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
pub const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
pub const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
pub const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
pub const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
pub const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
pub const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
pub const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;

// GLSL.std.450 Extended Instructions
pub const GLSL_ROUND_EVEN: u32 = 2;
pub const GLSL_TRUNC: u32 = 3;
pub const GLSL_FABS: u32 = 4;
pub const GLSL_FLOOR: u32 = 8;
pub const GLSL_CEIL: u32 = 9;
pub const GLSL_FRACT: u32 = 10;
pub const GLSL_SIN: u32 = 13;
pub const GLSL_COS: u32 = 14;
pub const GLSL_EXP2: u32 = 29;
pub const GLSL_LOG2: u32 = 30;
pub const GLSL_SQRT: u32 = 31;
pub const GLSL_INVERSE_SQRT: u32 = 32;
pub const GLSL_FMIN: u32 = 37;
pub const GLSL_UMIN: u32 = 38;
pub const GLSL_SMIN: u32 = 39;
pub const GLSL_FMAX: u32 = 40;
pub const GLSL_UMAX: u32 = 41;
pub const GLSL_SMAX: u32 = 42;
pub const GLSL_FCLAMP: u32 = 43;
pub const GLSL_FMA: u32 = 50;
pub const GLSL_PACK_HALF_2X16: u32 = 58;
pub const GLSL_UNPACK_HALF_2X16: u32 = 62;
pub const GLSL_FIND_ILSB: u32 = 73;
pub const GLSL_FIND_UMSB: u32 = 75;

/// Encodes a null-terminated UTF-8 string into SPIR-V 32-bit words (little-endian).
pub fn encode_string(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let word_count = (bytes.len() + 4) / 4;
    let mut words = vec![0u32; word_count];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= u32::from(b) << ((i % 4) * 8);
    }
    words
}

fn push_inst(dst: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = (1 + operands.len()) as u32;
    dst.push((word_count << 16) | u32::from(opcode));
    dst.extend_from_slice(operands);
}

/// Section-ordered SPIR-V 1.5 binary module builder.
#[derive(Default)]
pub struct ModuleBuilder {
    next_id: u32,
    capabilities: Vec<u32>,
    extensions: Vec<u32>,
    ext_inst_imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    execution_modes: Vec<u32>,
    annotations: Vec<u32>,
    types_globals: Vec<u32>,
    functions: Vec<u32>,
}

impl ModuleBuilder {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            ..Self::default()
        }
    }

    pub fn fresh_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn capability(&mut self, cap: u32) {
        push_inst(&mut self.capabilities, OP_CAPABILITY, &[cap]);
    }

    pub fn extension(&mut self, name: &str) {
        let words = encode_string(name);
        push_inst(&mut self.extensions, OP_EXTENSION, &words);
    }

    pub fn ext_inst_import(&mut self, name: &str) -> u32 {
        let id = self.fresh_id();
        let mut ops = vec![id];
        ops.extend(encode_string(name));
        push_inst(&mut self.ext_inst_imports, OP_EXT_INST_IMPORT, &ops);
        id
    }

    pub fn memory_model(&mut self, addressing: u32, memory: u32) {
        push_inst(&mut self.memory_model, OP_MEMORY_MODEL, &[addressing, memory]);
    }

    pub fn entry_point(&mut self, model: u32, func_id: u32, name: &str, interfaces: &[u32]) {
        let mut ops = vec![model, func_id];
        ops.extend(encode_string(name));
        ops.extend_from_slice(interfaces);
        push_inst(&mut self.entry_points, OP_ENTRY_POINT, &ops);
    }

    pub fn execution_mode(&mut self, func_id: u32, mode: u32, literals: &[u32]) {
        let mut ops = vec![func_id, mode];
        ops.extend_from_slice(literals);
        push_inst(&mut self.execution_modes, OP_EXECUTION_MODE, &ops);
    }

    pub fn decorate(&mut self, target: u32, decoration: u32, literals: &[u32]) {
        let mut ops = vec![target, decoration];
        ops.extend_from_slice(literals);
        push_inst(&mut self.annotations, OP_DECORATE, &ops);
    }

    pub fn member_decorate(
        &mut self,
        struct_ty: u32,
        member: u32,
        decoration: u32,
        literals: &[u32],
    ) {
        let mut ops = vec![struct_ty, member, decoration];
        ops.extend_from_slice(literals);
        push_inst(&mut self.annotations, OP_MEMBER_DECORATE, &ops);
    }

    // --- Types & Constants ---

    pub fn type_void(&mut self) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_TYPE_VOID, &[id]);
        id
    }

    pub fn type_bool(&mut self) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_TYPE_BOOL, &[id]);
        id
    }

    pub fn type_int(&mut self, width: u32, signedness: u32) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_TYPE_INT, &[id, width, signedness]);
        id
    }

    pub fn type_float(&mut self, width: u32) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_TYPE_FLOAT, &[id, width]);
        id
    }

    pub fn type_vector(&mut self, elem_ty: u32, count: u32) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_TYPE_VECTOR, &[id, elem_ty, count]);
        id
    }

    /// `OpTypeImage` (e.g. `dim = 1` for 2D, `depth = 0`, `arrayed = 0`, `ms = 0`, `sampled = 1`, `format = 0 (Unknown)`).
    pub fn type_image(
        &mut self,
        sampled_ty: u32,
        dim: u32,
        depth: u32,
        arrayed: u32,
        ms: u32,
        sampled: u32,
        format: u32,
    ) -> u32 {
        let id = self.fresh_id();
        push_inst(
            &mut self.types_globals,
            OP_TYPE_IMAGE,
            &[id, sampled_ty, dim, depth, arrayed, ms, sampled, format],
        );
        id
    }

    pub fn type_sampler(&mut self) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_TYPE_SAMPLER, &[id]);
        id
    }

    pub fn type_sampled_image(&mut self, image_ty: u32) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_TYPE_SAMPLED_IMAGE, &[id, image_ty]);
        id
    }

    pub fn type_acceleration_structure_khr(&mut self) -> u32 {
        let id = self.fresh_id();
        push_inst(
            &mut self.types_globals,
            OP_TYPE_ACCELERATION_STRUCTURE_KHR,
            &[id],
        );
        id
    }

    pub fn type_ray_query_khr(&mut self) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_TYPE_RAY_QUERY_KHR, &[id]);
        id
    }

    pub fn type_array(&mut self, elem_ty: u32, length_const_id: u32) -> u32 {
        let id = self.fresh_id();
        push_inst(
            &mut self.types_globals,
            OP_TYPE_ARRAY,
            &[id, elem_ty, length_const_id],
        );
        id
    }

    pub fn type_struct(&mut self, members: &[u32]) -> u32 {
        let id = self.fresh_id();
        let mut ops = vec![id];
        ops.extend_from_slice(members);
        push_inst(&mut self.types_globals, OP_TYPE_STRUCT, &ops);
        id
    }

    pub fn type_pointer(&mut self, storage_class: u32, pointee_ty: u32) -> u32 {
        let id = self.fresh_id();
        push_inst(
            &mut self.types_globals,
            OP_TYPE_POINTER,
            &[id, storage_class, pointee_ty],
        );
        id
    }

    pub fn type_function(&mut self, ret_ty: u32, params: &[u32]) -> u32 {
        let id = self.fresh_id();
        let mut ops = vec![id, ret_ty];
        ops.extend_from_slice(params);
        push_inst(&mut self.types_globals, OP_TYPE_FUNCTION, &ops);
        id
    }

    pub fn constant_true(&mut self, ty_bool: u32) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_CONSTANT_TRUE, &[ty_bool, id]);
        id
    }

    pub fn constant_false(&mut self, ty_bool: u32) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_CONSTANT_FALSE, &[ty_bool, id]);
        id
    }

    pub fn constant_u32(&mut self, ty_u32: u32, val: u32) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_CONSTANT, &[ty_u32, id, val]);
        id
    }

    pub fn constant_u64(&mut self, ty_u64: u32, val: u64) -> u32 {
        let id = self.fresh_id();
        let lo = val as u32;
        let hi = (val >> 32) as u32;
        push_inst(&mut self.types_globals, OP_CONSTANT, &[ty_u64, id, lo, hi]);
        id
    }

    pub fn constant_f32(&mut self, ty_f32: u32, val: f32) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_CONSTANT, &[ty_f32, id, val.to_bits()]);
        id
    }

    pub fn constant_composite(&mut self, ty: u32, constituents: &[u32]) -> u32 {
        let id = self.fresh_id();
        let mut ops = Vec::with_capacity(2 + constituents.len());
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(constituents);
        push_inst(&mut self.types_globals, OP_CONSTANT_COMPOSITE, &ops);
        id
    }

    pub fn global_variable(&mut self, ptr_ty: u32, storage_class: u32) -> u32 {
        let id = self.fresh_id();
        push_inst(&mut self.types_globals, OP_VARIABLE, &[ptr_ty, id, storage_class]);
        id
    }

    // --- Function Body Instructions ---

    pub fn emit_fn(&mut self, opcode: u16, operands: &[u32]) {
        push_inst(&mut self.functions, opcode, operands);
    }

    pub fn emit_fn_res(&mut self, opcode: u16, result_ty: u32, operands: &[u32]) -> u32 {
        let id = self.fresh_id();
        let mut ops = Vec::with_capacity(2 + operands.len());
        ops.push(result_ty);
        ops.push(id);
        ops.extend_from_slice(operands);
        push_inst(&mut self.functions, opcode, &ops);
        id
    }

    /// Finalizes the module into a valid SPIR-V 1.5 binary word stream.
    pub fn finish(self) -> Vec<u32> {
        let total = 5
            + self.capabilities.len()
            + self.extensions.len()
            + self.ext_inst_imports.len()
            + self.memory_model.len()
            + self.entry_points.len()
            + self.execution_modes.len()
            + self.annotations.len()
            + self.types_globals.len()
            + self.functions.len();
        let mut out = Vec::with_capacity(total);
        out.push(MAGIC);
        out.push(VERSION_1_5);
        out.push(0); // generator magic
        out.push(self.next_id); // ID bound
        out.push(0); // reserved schema
        out.extend_from_slice(&self.capabilities);
        out.extend_from_slice(&self.extensions);
        out.extend_from_slice(&self.ext_inst_imports);
        out.extend_from_slice(&self.memory_model);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.execution_modes);
        out.extend_from_slice(&self.annotations);
        out.extend_from_slice(&self.types_globals);
        out.extend_from_slice(&self.functions);
        out
    }
}
