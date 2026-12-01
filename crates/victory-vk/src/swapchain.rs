//! Win32 Presentation Swapchain (`VK_KHR_win32_surface` + `VK_KHR_swapchain`).
//!
//! Creates a low-latency `MAILBOX` / `IMMEDIATE` / `FIFO` Vulkan swapchain directly on
//! an existing Win32 `HWND` with `B8G8R8A8_UNORM` image views ready for `VK_KHR_dynamic_rendering`.

use std::ffi::c_void;

use ash::vk;

use crate::device::{VkContext, VkError};

/// Owned Win32 `VkSurfaceKHR` + `VkSwapchainKHR` with image views and sync semaphores.
pub struct VkSwapchain {
    device: ash::Device,
    surface_ext: ash::khr::surface::Instance,
    swapchain_ext: ash::khr::swapchain::Device,
    pub surface: vk::SurfaceKHR,
    pub swapchain: vk::SwapchainKHR,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
    pub views: Vec<vk::ImageView>,
    pub image_available: vk::Semaphore,
    pub render_finished: vk::Semaphore,
}

impl VkSwapchain {
    /// Creates a Vulkan Win32 surface and swapchain for `hwnd` (`HINSTANCE` + `HWND`).
    ///
    /// # Safety
    /// `hinstance` and `hwnd` must be valid Win32 handles that outlive this `VkSwapchain`.
    pub unsafe fn new_win32(
        ctx: &VkContext,
        hinstance: *const c_void,
        hwnd: *const c_void,
        width: u32,
        height: u32,
        vsync: bool,
    ) -> Result<Self, VkError> {
        let win32_ext = ash::khr::win32_surface::Instance::new(&ctx._entry, &ctx.instance);
        let surface_ext = ash::khr::surface::Instance::new(&ctx._entry, &ctx.instance);
        let swapchain_ext = ash::khr::swapchain::Device::new(&ctx.instance, &ctx.device);

        let create_surface = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(hinstance as vk::HINSTANCE)
            .hwnd(hwnd as vk::HWND);
        let surface = unsafe { win32_ext.create_win32_surface(&create_surface, None)? };

        let caps = unsafe {
            surface_ext.get_physical_device_surface_capabilities(ctx.physical_device, surface)?
        };
        let formats = unsafe {
            surface_ext.get_physical_device_surface_formats(ctx.physical_device, surface)?
        };
        let present_modes = unsafe {
            surface_ext.get_physical_device_surface_present_modes(ctx.physical_device, surface)?
        };

        let surf_format = formats
            .iter()
            .copied()
            .find(|f| {
                f.format == vk::Format::B8G8R8A8_UNORM
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .unwrap_or(formats[0]);

        let present_mode = if vsync {
            vk::PresentModeKHR::FIFO
        } else if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else if present_modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            vk::PresentModeKHR::IMMEDIATE
        } else {
            vk::PresentModeKHR::FIFO
        };

        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };

        let mut image_count = (caps.min_image_count + 1).max(3);
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }

        let sc_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(surf_format.format)
            .image_color_space(surf_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true);

        let swapchain = unsafe { swapchain_ext.create_swapchain(&sc_info, None)? };
        let images = unsafe { swapchain_ext.get_swapchain_images(swapchain)? };

        let mut views = Vec::with_capacity(images.len());
        for &img in &images {
            let vi = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(surf_format.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            views.push(unsafe { ctx.device.create_image_view(&vi, None)? });
        }

        let sem_info = vk::SemaphoreCreateInfo::default();
        let image_available = unsafe { ctx.device.create_semaphore(&sem_info, None)? };
        let render_finished = unsafe { ctx.device.create_semaphore(&sem_info, None)? };

        Ok(Self {
            device: ctx.device.clone(),
            surface_ext,
            swapchain_ext,
            surface,
            swapchain,
            format: surf_format.format,
            extent,
            images,
            views,
            image_available,
            render_finished,
        })
    }

    /// Acquires the next presentable swapchain image index.
    pub fn acquire_next(&self) -> Result<(u32, bool), VkError> {
        let res = unsafe {
            self.swapchain_ext.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available,
                vk::Fence::null(),
            )?
        };
        Ok(res)
    }

    /// Presents `image_index` on `present_queue`.
    pub fn present(&self, present_queue: vk::Queue, image_index: u32) -> Result<bool, VkError> {
        let wait = [self.render_finished];
        let scs = [self.swapchain];
        let idxs = [image_index];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait)
            .swapchains(&scs)
            .image_indices(&idxs);
        let suboptimal = unsafe { self.swapchain_ext.queue_present(present_queue, &info)? };
        Ok(suboptimal)
    }
}

impl Drop for VkSwapchain {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_semaphore(self.render_finished, None);
            self.device.destroy_semaphore(self.image_available, None);
            for &v in &self.views {
                self.device.destroy_image_view(v, None);
            }
            self.swapchain_ext.destroy_swapchain(self.swapchain, None);
            self.surface_ext.destroy_surface(self.surface, None);
        }
    }
}
