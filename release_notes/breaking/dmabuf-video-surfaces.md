gpui_renderer_wgpu: Draw Linux dmabuf video frames without copying. A
`VideoImage::DmaBuf(DmaBufImage)` holds an NV12 or P010 frame from a hardware
decoder, and the wgpu renderer imports its planes into Vulkan instead of
uploading them. When the renderer can't import a frame (the GL backend, a
software rasterizer, an unsupported DRM format modifier), it draws the frame's
CPU fallback and logs why once. `GpuSpecs` has a new `supports_dmabuf_video`
field, true only where imports work, so code that builds `GpuSpecs` with a
struct literal needs to set it, and exhaustive matches on `VideoImage` on Linux
need a `VideoImage::DmaBuf` arm.
