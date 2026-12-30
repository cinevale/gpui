//! Imports dmabuf video frames into wgpu's Vulkan backend without copying.
//!
//! Ported from lumina-video's `crates/lumina-video-core/src/zero_copy.rs` (MIT OR Apache-2.0).
//!
//! Ownership: each imported plane's `wgpu::Texture` owns its `VkImage`, its `VkDeviceMemory` (which
//! owns a `dup` of the plane's fd) and a clone of the `DmaBufImage`. wgpu calls the texture's drop
//! callback once the last submission sampling it has finished; the callback destroys the image,
//! frees the memory, then drops the clone. The last clone drops the owner, which closes the
//! producer's fds and lets it reuse the memory.

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use ash::vk;
use gpui::{CpuFormat, DevicePixels, DmaBufImage, DmaBufPlane, Size};
use gpui_util::collections::FxHashMap;
use std::os::fd::{AsRawFd as _, BorrowedFd, IntoRawFd as _};
use wgpu::hal::{self, api::Vulkan};

/// Both planes of a frame, imported as the textures a CPU frame of its format is uploaded to.
pub(crate) struct ImportedFrame {
    pub y: wgpu::Texture,
    pub cb_cr: wgpu::Texture,
}

/// Imports frames on one device, remembering which (format, modifier) pairs it can sample.
pub(crate) struct DmaBufImporter {
    supported: FxHashMap<(vk::Format, u64), Result<(), String>>,
    /// NVK before Mesa 26.1 reads every plane from offset 0, ignoring the offset it's given
    /// (fixed by "nvk: Calculate and stash the plane offset and alignment at create time",
    /// https://docs.mesa3d.org/relnotes/26.1.0.html).
    ignores_plane_offsets: bool,
}

#[cfg(test)]
pub(crate) static CREATED_IMAGES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static RELEASED_IMAGES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

impl DmaBufImporter {
    /// Returns `None` when the device isn't Vulkan, is a software rasterizer, or lacks dmabuf
    /// import, which wgpu enables whenever the GPU supports it.
    pub(crate) fn new(device: &wgpu::Device) -> Option<Self> {
        // SAFETY: The device handle is only read for its extensions and properties.
        let hal_device = unsafe { device.as_hal::<Vulkan>() }?;
        let extensions = hal_device.enabled_device_extensions();
        let available = [
            ash::khr::external_memory_fd::NAME,
            ash::ext::external_memory_dma_buf::NAME,
            ash::ext::image_drm_format_modifier::NAME,
        ]
        .iter()
        .all(|name| extensions.contains(name));
        let instance = hal_device.shared_instance().raw_instance();
        let physical_device = hal_device.raw_physical_device();
        // SAFETY: The instance and physical device are wgpu's live handles.
        let device_properties = unsafe { instance.get_physical_device_properties(physical_device) };
        let api_version = device_properties.api_version;
        // Driver properties are core in Vulkan 1.2.
        let ignores_plane_offsets = api_version >= vk::API_VERSION_1_2 && {
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
            // SAFETY: As above; the chained struct outlives the call.
            unsafe { instance.get_physical_device_properties2(physical_device, &mut properties) };
            driver.driver_id == vk::DriverId::MESA_NVK
                && mesa_version(driver.driver_info_as_c_str().unwrap_or_default())
                    .is_none_or(|version| version < (26, 1))
        };
        // A software rasterizer gains nothing over the CPU path, and lavapipe's imported images
        // report no format features to the validation layer.
        let hardware = device_properties.device_type != vk::PhysicalDeviceType::CPU;
        (available && hardware).then(|| Self {
            supported: FxHashMap::default(),
            ignores_plane_offsets,
        })
    }

    /// Imports both planes and records their acquire from the producer on `queue`.
    pub(crate) fn import(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image: &DmaBufImage,
    ) -> Result<ImportedFrame> {
        // P010 planes are sampled as (low, high) byte pairs, like uploaded CPU frames, so both
        // formats share one shader path and need no 16-bit normalized texture support.
        let (y_format, cb_cr_format) = match image.format() {
            CpuFormat::Nv12 => (wgpu::TextureFormat::R8Unorm, wgpu::TextureFormat::Rg8Unorm),
            CpuFormat::P010 => (
                wgpu::TextureFormat::Rg8Unorm,
                wgpu::TextureFormat::Rgba8Unorm,
            ),
        };
        let [y_plane, cb_cr_plane] = *image.planes();
        let (y, cb_cr) = {
            // SAFETY: The guard is used only on this thread while `device` is alive.
            let hal_device = unsafe { device.as_hal::<Vulkan>() }
                .ok_or_else(|| anyhow!("the GPU device isn't using Vulkan"))?;
            let mut plane = |plane, size, format| {
                // SAFETY: `DmaBufImage::new`'s contract keeps the plane's fd a dmabuf holding
                // this layout for as long as `image` lives, and the texture keeps `image`.
                unsafe { self.import_plane(&hal_device, image, plane, size, format) }
            };
            let y = plane(y_plane, image.size(), y_format).context("importing the Y plane")?;
            let cb_cr = plane(cb_cr_plane, image.chroma_size(), cb_cr_format)
                .context("importing the CbCr plane")?;
            let family = hal_device.queue_family_index();
            let raw_device = hal_device.raw_device().clone();
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dmabuf_acquire"),
            });
            // SAFETY: Both images are valid and not yet known to wgpu, so the barrier is the
            // only use recorded for them before the submission below, into the encoder's
            // active command buffer on this device.
            unsafe {
                encoder.as_hal_mut::<Vulkan, _, _>(|encoder| {
                    let encoder =
                        encoder.ok_or_else(|| anyhow!("the GPU device isn't using Vulkan"))?;
                    // The handles are only read; the textures outlive the recorded barrier.
                    let barriers = [&y, &cb_cr]
                        .map(|(texture, _)| acquire_barrier(texture.raw_handle(), family));
                    raw_device.cmd_pipeline_barrier(
                        encoder.raw_handle(),
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &barriers,
                    );
                    anyhow::Ok(())
                })
            }?;
            queue.submit([encoder.finish()]);
            (y, cb_cr)
        };
        let wrap = |(texture, descriptor): (hal::vulkan::Texture, wgpu::TextureDescriptor)| {
            // SAFETY: The texture was created from `descriptor` on this device and acquired
            // into `RESOURCE` by the submission above, and its contents are the frame's.
            unsafe {
                device.create_texture_from_hal::<Vulkan>(
                    texture,
                    &descriptor,
                    wgpu::TextureUses::RESOURCE,
                    true,
                )
            }
        };
        let frame = ImportedFrame {
            y: wrap(y),
            cb_cr: wrap(cb_cr),
        };
        // The acquire above uses the images outside wgpu's tracking, so nothing else keeps them
        // for it: if this frame then fails before its own submission, the next frame would free
        // images the pending barrier still uses. Hold them until that submission has finished.
        let keep = (frame.y.clone(), frame.cb_cr.clone());
        queue.on_submitted_work_done(move || drop(keep));
        Ok(frame)
    }

    /// Imports one plane of `image`. The texture holds a clone of `image` until wgpu has
    /// destroyed it, which wgpu does only after the last submission sampling it has finished, so
    /// the producer can't reuse the memory while the GPU still reads it.
    ///
    /// # Safety
    ///
    /// `plane.fd` must be a dmabuf holding a `size` plane of `format` at `plane.offset`, rows
    /// `plane.stride` bytes apart in `image`'s modifier layout, open while `image` lives.
    unsafe fn import_plane(
        &mut self,
        hal_device: &hal::vulkan::Device,
        image: &DmaBufImage,
        plane: DmaBufPlane,
        size: Size<DevicePixels>,
        format: wgpu::TextureFormat,
    ) -> Result<(hal::vulkan::Texture, wgpu::TextureDescriptor<'static>)> {
        let modifier = image.modifier();
        ensure!(
            plane.offset == 0 || !self.ignores_plane_offsets,
            "NVK before Mesa 26.1 ignores dmabuf plane offsets"
        );
        let vk_format = match format {
            wgpu::TextureFormat::R8Unorm => vk::Format::R8_UNORM,
            wgpu::TextureFormat::Rg8Unorm => vk::Format::R8G8_UNORM,
            wgpu::TextureFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
            _ => bail!("unexpected plane format {format:?}"),
        };
        let extent = vk::Extent3D {
            width: size.width.0 as u32,
            height: size.height.0 as u32,
            depth: 1,
        };
        let instance = hal_device.shared_instance().raw_instance();
        let physical_device = hal_device.raw_physical_device();
        let device = hal_device.raw_device();
        self.supported
            .entry((vk_format, modifier))
            .or_insert_with(|| {
                // SAFETY: The instance and physical device are wgpu's live handles.
                unsafe { check_support(instance, physical_device, vk_format, modifier) }
            })
            .clone()
            .map_err(|reason| anyhow!(reason))?;
        ensure!(
            plane_fits(instance, physical_device, vk_format, modifier, extent),
            "{}x{} is larger than the GPU can import",
            extent.width,
            extent.height
        );

        let layouts = [vk::SubresourceLayout {
            offset: u64::from(plane.offset),
            row_pitch: u64::from(plane.stride),
            ..Default::default()
        }];
        let mut explicit = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
            .drm_format_modifier(modifier)
            .plane_layouts(&layouts);
        let mut external = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(extent)
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut explicit)
            .push_next(&mut external);
        // SAFETY: `info` is a valid image description and the chained structs outlive the call.
        let vk_image = unsafe { device.create_image(&info, None) }.context("vkCreateImage")?;
        #[cfg(test)]
        CREATED_IMAGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // Destroys what's been created so far if a later step fails.
        let mut guard = ImageGuard {
            device: device.clone(),
            image: vk_image,
            memory: vk::DeviceMemory::null(),
        };

        // SAFETY: `vk_image` was just created on `device`.
        let requirements = unsafe { device.get_image_memory_requirements(vk_image) };
        // SAFETY: The caller guarantees `fd` is open for this call.
        let fd = unsafe { BorrowedFd::borrow_raw(plane.fd) }
            .try_clone_to_owned()
            .context("duplicating the dmabuf fd")?;
        let fd_device = ash::khr::external_memory_fd::Device::new(instance, device);
        let mut fd_properties = vk::MemoryFdPropertiesKHR::default();
        // SAFETY: `fd` is an open fd, which the call only inspects.
        unsafe {
            fd_device.get_memory_fd_properties(
                vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                fd.as_raw_fd(),
                &mut fd_properties,
            )
        }
        .context("vkGetMemoryFdPropertiesKHR")?;
        let memory_types = requirements.memory_type_bits & fd_properties.memory_type_bits;
        ensure!(
            memory_types != 0,
            "no memory type can hold both the image and the dmabuf"
        );
        let mut import = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
            .fd(fd.as_raw_fd());
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(vk_image);
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_types.trailing_zeros())
            .push_next(&mut import)
            .push_next(&mut dedicated);
        // SAFETY: The chained import and dedicated-allocation infos outlive the call.
        guard.memory = unsafe { device.allocate_memory(&allocate, None) }
            .context("vkAllocateMemory importing the dmabuf")?;
        // Vulkan owns the fd once the import succeeds.
        let _ = fd.into_raw_fd();
        // SAFETY: The memory was allocated for this image, which has no memory bound yet.
        unsafe { device.bind_image_memory(vk_image, guard.memory, 0) }
            .context("vkBindImageMemory")?;

        let descriptor = wgpu::TextureDescriptor {
            label: Some("dmabuf_plane"),
            size: wgpu::Extent3d {
                width: extent.width,
                height: extent.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        let hal_descriptor = hal::TextureDescriptor {
            label: descriptor.label,
            size: descriptor.size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: descriptor.dimension,
            format,
            usage: wgpu::TextureUses::RESOURCE,
            memory_flags: hal::MemoryFlags::empty(),
            texture_binding_view_dimension: None,
            view_formats: Vec::new(),
        };
        let frame = image.clone();
        // SAFETY: The image was created from `hal_descriptor`'s values with no
        // `MUTABLE_FORMAT`, and its memory stays valid until the drop callback frees it.
        let texture = unsafe {
            hal_device.texture_from_raw(
                vk_image,
                &hal_descriptor,
                // The image and memory go first, then the frame and with it the producer's fds.
                Some(Box::new(move || drop((guard, frame)))),
                hal::vulkan::TextureMemory::External,
            )
        };
        Ok((texture, descriptor))
    }
}

/// The `(major, minor)` of a driver info string like `Mesa 25.0.7-2+deb13u1`.
fn mesa_version(info: &std::ffi::CStr) -> Option<(u32, u32)> {
    let version = info.to_str().ok()?.strip_prefix("Mesa ")?;
    let mut numbers = version.split(|c: char| !c.is_ascii_digit());
    Some((numbers.next()?.parse().ok()?, numbers.next()?.parse().ok()?))
}

/// The barrier that hands a newly imported image from its producer to wgpu's queue, keeping
/// what the producer wrote. It's recorded with ash because wgpu-hal can only start a
/// transition from `UNDEFINED` (its `UNINITIALIZED`), which lets the driver discard the
/// contents; an acquire from an external producer starts from `GENERAL`.
fn acquire_barrier(image: vk::Image, family: u32) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(vk::AccessFlags::SHADER_READ)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        // `VK_QUEUE_FAMILY_FOREIGN_EXT` would need `VK_EXT_queue_family_foreign`, which wgpu
        // doesn't enable; `EXTERNAL` is the family core Vulkan offers for external memory.
        .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
        .dst_queue_family_index(family)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        )
}

/// Whether the GPU can import and linearly sample a one-plane image of `format` laid out with
/// `modifier`. Modifiers with more memory planes (compression metadata) can't be imported per
/// plane.
///
/// # Safety
///
/// `instance` and `physical_device` must be live handles.
unsafe fn check_support(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    modifier: u64,
) -> Result<(), String> {
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
    let mut properties = vk::FormatProperties2::default().push_next(&mut list);
    // SAFETY: Called twice as the spec describes: once for the count, once to fill.
    unsafe {
        instance.get_physical_device_format_properties2(physical_device, format, &mut properties)
    };
    let mut modifiers = vec![
        vk::DrmFormatModifierPropertiesEXT::default();
        list.drm_format_modifier_count as usize
    ];
    let mut list = vk::DrmFormatModifierPropertiesListEXT::default()
        .drm_format_modifier_properties(&mut modifiers);
    let mut properties = vk::FormatProperties2::default().push_next(&mut list);
    // SAFETY: As above; `modifiers` has room for the count the driver reported.
    unsafe {
        instance.get_physical_device_format_properties2(physical_device, format, &mut properties)
    };
    let count = list.drm_format_modifier_count as usize;
    let needed =
        vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    match modifiers[..count.min(modifiers.len())]
        .iter()
        .find(|properties| properties.drm_format_modifier == modifier)
    {
        None => Err(format!(
            "the GPU doesn't list modifier {modifier:#018x} for {format:?}"
        )),
        Some(properties) if properties.drm_format_modifier_plane_count != 1 => Err(format!(
            "modifier {modifier:#018x} has {} memory planes, and only 1 can be imported per plane",
            properties.drm_format_modifier_plane_count
        )),
        Some(properties)
            if !properties
                .drm_format_modifier_tiling_features
                .contains(needed) =>
        {
            Err(format!(
                "the GPU can't filter {format:?} with modifier {modifier:#018x}"
            ))
        }
        Some(_) => Ok(()),
    }
}

/// Whether an imported dmabuf image of this format, modifier and size is within the GPU's
/// limits for external images.
fn plane_fits(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    modifier: u64,
    extent: vk::Extent3D,
) -> bool {
    let mut modifier_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
        .drm_format_modifier(modifier)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let mut external_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
        .usage(vk::ImageUsageFlags::SAMPLED)
        .push_next(&mut modifier_info)
        .push_next(&mut external_info);
    let mut external = vk::ExternalImageFormatProperties::default();
    let mut properties = vk::ImageFormatProperties2::default().push_next(&mut external);
    // SAFETY: The chained structs outlive the call, and the handles are wgpu's live ones.
    let supported = unsafe {
        instance.get_physical_device_image_format_properties2(
            physical_device,
            &info,
            &mut properties,
        )
    }
    .is_ok();
    let max = properties.image_format_properties.max_extent;
    supported
        && external
            .external_memory_properties
            .external_memory_features
            .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
        && extent.width <= max.width
        && extent.height <= max.height
}

/// Owns an imported image and its memory: dropped on a failed import, or moved into the
/// texture's drop callback.
struct ImageGuard {
    device: ash::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
}

impl Drop for ImageGuard {
    fn drop(&mut self) {
        #[cfg(test)]
        RELEASED_IMAGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // SAFETY: The image and memory were created on `device` and nothing uses them once
        // the guard drops (wgpu calls the drop callback after its last use). Null handles are
        // ignored by both calls.
        unsafe {
            self.device.destroy_image(self.image, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
mod tests;
