gpui: Draw video frames with `Window::paint_surface` and `surface()` on every
platform. A `VideoSurface` carries the frame (`VideoImage::PixelBuffer` on
macOS and iOS, or 8-bit NV12 planes in CPU memory as `VideoImage::Cpu`) and
its Y'CbCr matrix and range (`VideoColor`). The Metal and wgpu renderers draw
CPU frames; the Direct3D 11 renderer doesn't draw surfaces yet. Code that
builds `PaintSurface` or matches `SurfaceSource` [needs
updating](#migration).

## Update surface code

Applications that build `PaintSurface` themselves replace `image_buffer` with
`surface`, converting the buffer with `.into()`, which reads its range and
matrix tags:

```rust
// Before
PaintSurface { order, bounds, content_mask, image_buffer }
// After
PaintSurface { order, bounds, content_mask, surface: image_buffer.into() }
```

Exhaustive matches on `SurfaceSource` need an arm for the new
`SurfaceSource::Video(VideoSurface)` variant. Calls to `Window::paint_surface`
that pass a `CFRetained<CVPixelBuffer>` keep compiling, since it now takes
`impl Into<VideoSurface>`.
