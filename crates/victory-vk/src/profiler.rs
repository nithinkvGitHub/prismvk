//! Hardware GPU Timestamp Profiler (`victory-vk::profiler`).

use ash::vk;

use crate::device::{VkContext, VkError};

/// Hardware GPU timestamp query pool for nanosecond-accurate pass profiling.
pub struct GpuProfiler {
    device: ash::Device,
    pool: vk::QueryPool,
    capacity: u32,
    timestamp_period_ns: f64,
}

impl GpuProfiler {
    pub fn new(ctx: &VkContext, capacity: u32) -> Result<Self, VkError> {
        let props = unsafe { ctx.instance.get_physical_device_properties(ctx.physical_device) };
        let timestamp_period_ns = props.limits.timestamp_period as f64;
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(capacity);
        let pool = unsafe { ctx.device.create_query_pool(&info, None)? };
        Ok(Self {
            device: ctx.device.clone(),
            pool,
            capacity,
            timestamp_period_ns,
        })
    }

    pub fn cmd_reset(&self, cmd: vk::CommandBuffer) {
        unsafe { self.device.cmd_reset_query_pool(cmd, self.pool, 0, self.capacity) };
    }

    pub fn cmd_write_timestamp(
        &self,
        cmd: vk::CommandBuffer,
        stage: vk::PipelineStageFlags2,
        slot: u32,
    ) {
        unsafe { self.device.cmd_write_timestamp2(cmd, stage, self.pool, slot) };
    }

    pub fn elapsed_us(&self, start_slot: u32, end_slot: u32) -> Result<f64, VkError> {
        let mut results = [0u64; 2];
        unsafe {
            self.device.get_query_pool_results(
                self.pool,
                start_slot,
                &mut results[0..1],
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            self.device.get_query_pool_results(
                self.pool,
                end_slot,
                &mut results[1..2],
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
        }
        let ticks = results[1].saturating_sub(results[0]) as f64;
        Ok((ticks * self.timestamp_period_ns) / 1000.0)
    }
}

impl Drop for GpuProfiler {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_query_pool(self.pool, None);
        }
    }
}
