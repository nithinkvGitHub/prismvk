//! Persistent Vulkan `VkPipelineCache` for NVIDIA Blackwell SASS disk caching (`victory-vk::cache`).

use std::path::Path;

use ash::vk;

use crate::device::{VkContext, VkError};

/// Persistent `VkPipelineCache` storing compiled GPU machine code (Blackwell SASS).
pub struct PipelineDiskCache {
    device: ash::Device,
    pub handle: vk::PipelineCache,
}

unsafe impl Send for PipelineDiskCache {}
unsafe impl Sync for PipelineDiskCache {}

impl PipelineDiskCache {
    pub fn load_or_create(ctx: &VkContext, path: Option<&Path>) -> Result<Self, VkError> {
        let initial_bytes = path
            .and_then(|p| std::fs::read(p).ok())
            .unwrap_or_default();
        let info = vk::PipelineCacheCreateInfo::default().initial_data(&initial_bytes);
        let handle = unsafe { ctx.device.create_pipeline_cache(&info, None)? };
        Ok(Self {
            device: ctx.device.clone(),
            handle,
        })
    }

    pub fn save_to_disk(&self, path: &Path) -> Result<usize, VkError> {
        let data = unsafe { self.device.get_pipeline_cache_data(self.handle)? };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(path, &data)
            .map_err(|e| VkError::Shader(format!("pipeline cache write failed: {e}")))?;
        Ok(data.len())
    }
}

impl Drop for PipelineDiskCache {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline_cache(self.handle, None);
        }
    }
}
