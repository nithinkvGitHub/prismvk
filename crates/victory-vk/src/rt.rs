//! Hardware `VK_KHR_acceleration_structure` BLAS & TLAS Builder (`victory-vk::rt`).
//!
//! Builds Bottom-Level (BLAS) and Top-Level (TLAS) acceleration structures directly
//! from ReBAR VRAM geometry on your RTX 5070 RT cores.

use ash::vk;

use crate::cmd::CommandRing;
use crate::device::{VkContext, VkError};
use crate::rebar::RebarArena;

/// Owned `VkAccelerationStructureKHR` backed by `DEVICE_LOCAL` VRAM.
pub struct AccelerationStructure {
    device: ash::Device,
    ext: ash::khr::acceleration_structure::Device,
    pub handle: vk::AccelerationStructureKHR,
    pub gpu_va: u64,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl AccelerationStructure {
    /// Builds a hardware triangle BLAS from `vertices` (`[x, y, z]`) stored in ReBAR VRAM.
    pub fn build_triangle_blas(
        ctx: &VkContext,
        ring: &mut CommandRing,
        rebar: &RebarArena,
        vertices: &[[f32; 3]],
    ) -> Result<Self, VkError> {
        let ext = ash::khr::acceleration_structure::Device::new(&ctx.instance, &ctx.device);
        let vert_bytes = (vertices.len() * std::mem::size_of::<[f32; 3]>()) as u64;
        let mut vert_alloc = rebar.alloc(vert_bytes, 256)?;
        unsafe {
            let dst = vert_alloc.as_slice_mut::<[f32; 3]>(vertices.len());
            dst.copy_from_slice(vertices);
        }

        let prim_count = (vertices.len() / 3) as u32;
        let tri_data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                device_address: vert_alloc.gpu_va,
            })
            .vertex_stride(std::mem::size_of::<[f32; 3]>() as u64)
            .max_vertex(vertices.len() as u32 - 1)
            .index_type(vk::IndexType::NONE_KHR);

        let geom = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                triangles: tri_data,
            })];

        let mut build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geom);

        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            ext.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &[prim_count],
                &mut sizes,
            );
        }

        let (buffer, memory, handle, gpu_va) = Self::alloc_as(
            ctx,
            &ext,
            sizes.acceleration_structure_size,
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
        )?;
        let scratch = rebar.alloc(sizes.build_scratch_size.max(256), 256)?;

        build_info = build_info
            .dst_acceleration_structure(handle)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch.gpu_va,
            });

        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default()
            .primitive_count(prim_count)];
        let ranges: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&range];

        let cmd = ring.begin()?;
        unsafe {
            ext.cmd_build_acceleration_structures(cmd, &[build_info], &ranges);
        }
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
            .dst_stage_mask(
                vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR,
            )
            .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)];
        unsafe {
            ctx.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
        }
        let done = ring.submit(None)?;
        ctx.wait_timeline(done, u64::MAX)?;

        Ok(Self {
            device: ctx.device.clone(),
            ext,
            handle,
            gpu_va,
            buffer,
            memory,
        })
    }

    /// Builds a hardware TLAS referencing a single BLAS with an identity transform.
    pub fn build_single_tlas(
        ctx: &VkContext,
        ring: &mut CommandRing,
        rebar: &RebarArena,
        blas: &AccelerationStructure,
    ) -> Result<Self, VkError> {
        let ext = ash::khr::acceleration_structure::Device::new(&ctx.instance, &ctx.device);

        let instance = vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR {
                matrix: [
                    1.0, 0.0, 0.0, 0.0, //
                    0.0, 1.0, 0.0, 0.0, //
                    0.0, 0.0, 1.0, 0.0, //
                ],
            },
            instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xFF),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                0,
                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
            ),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle: blas.gpu_va,
            },
        };

        let inst_bytes = std::mem::size_of::<vk::AccelerationStructureInstanceKHR>() as u64;
        let mut inst_alloc = rebar.alloc(inst_bytes, 256)?;
        unsafe {
            let dst = inst_alloc.as_slice_mut::<vk::AccelerationStructureInstanceKHR>(1);
            dst[0] = instance;
        }

        let inst_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: inst_alloc.gpu_va,
            });
        let geom = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: inst_data,
            })];

        let mut build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geom);

        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            ext.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &[1],
                &mut sizes,
            );
        }

        let (buffer, memory, handle, gpu_va) = Self::alloc_as(
            ctx,
            &ext,
            sizes.acceleration_structure_size,
            vk::AccelerationStructureTypeKHR::TOP_LEVEL,
        )?;
        let scratch = rebar.alloc(sizes.build_scratch_size.max(256), 256)?;

        build_info = build_info
            .dst_acceleration_structure(handle)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch.gpu_va,
            });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(1)];
        let ranges: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&range];

        let cmd = ring.begin()?;
        unsafe {
            ext.cmd_build_acceleration_structures(cmd, &[build_info], &ranges);
        }
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)];
        unsafe {
            ctx.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
        }
        let done = ring.submit(None)?;
        ctx.wait_timeline(done, u64::MAX)?;

        Ok(Self {
            device: ctx.device.clone(),
            ext,
            handle,
            gpu_va,
            buffer,
            memory,
        })
    }

    fn alloc_as(
        ctx: &VkContext,
        ext: &ash::khr::acceleration_structure::Device,
        size: u64,
        ty: vk::AccelerationStructureTypeKHR,
    ) -> Result<(vk::Buffer, vk::DeviceMemory, vk::AccelerationStructureKHR, u64), VkError> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { ctx.device.create_buffer(&buf_info, None)? };
        let reqs = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let mut flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(ctx.memory.device_local_type_index)
            .push_next(&mut flags);
        let memory = unsafe { ctx.device.allocate_memory(&alloc, None)? };
        unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0)? };

        let as_info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer)
            .size(size)
            .ty(ty);
        let handle = unsafe { ext.create_acceleration_structure(&as_info, None)? };
        let addr_info =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
        let gpu_va = unsafe { ext.get_acceleration_structure_device_address(&addr_info) };
        Ok((buffer, memory, handle, gpu_va))
    }
}

impl Drop for AccelerationStructure {
    fn drop(&mut self) {
        unsafe {
            self.ext.destroy_acceleration_structure(self.handle, None);
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}
