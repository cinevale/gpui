gpui_renderer_d3d11: Draw video surfaces on Windows. `VideoImage::Cpu` frames
(NV12 and P010) are uploaded into per-surface textures and converted with the
same Y'CbCr, BT.2020 and HDR-to-SDR tone mapping as the Metal and wgpu
renderers. Before, surfaces drew nothing on Windows.
