use crate::{DevicePixels, Size, size};
#[cfg(target_os = "linux")]
use anyhow::Context as _;
use anyhow::{Result, ensure};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_foundation::{CFRetained, CFString};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferGetHeight, CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth,
    kCVImageBufferColorPrimaries_ITU_R_2020, kCVImageBufferColorPrimariesKey,
    kCVImageBufferTransferFunction_ITU_R_2100_HLG, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ,
    kCVImageBufferTransferFunctionKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2,
    kCVImageBufferYCbCrMatrix_ITU_R_2020, kCVImageBufferYCbCrMatrix_SMPTE_240M_1995,
    kCVImageBufferYCbCrMatrixKey, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
    kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
    kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
};
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::{
    io::{Seek as _, SeekFrom},
    os::fd::{BorrowedFd, RawFd},
};

/// A decoded video frame for [`crate::Window::paint_surface`].
///
/// Cloning is cheap: the image is reference counted, and the renderer holds a clone until the GPU
/// has finished reading it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoSurface {
    /// The frame's pixels.
    pub image: VideoImage,
    /// How to turn the frame's Y'CbCr values into RGB.
    pub color: VideoColor,
}

impl VideoSurface {
    /// The frame's size in pixels.
    pub fn size(&self) -> Size<DevicePixels> {
        match &self.image {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            VideoImage::PixelBuffer(buffer) => size(
                DevicePixels(CVPixelBufferGetWidth(buffer) as i32),
                DevicePixels(CVPixelBufferGetHeight(buffer) as i32),
            ),
            #[cfg(target_os = "linux")]
            VideoImage::DmaBuf(image) => image.size(),
            VideoImage::Cpu(planes) => planes.size,
        }
    }

    /// The depth of the frame's samples.
    pub fn bit_depth(&self) -> BitDepth {
        match &self.image {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            VideoImage::PixelBuffer(buffer) => {
                let format = CVPixelBufferGetPixelFormatType(buffer);
                if format == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                    || format == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
                {
                    BitDepth::Ten
                } else {
                    BitDepth::Eight
                }
            }
            #[cfg(target_os = "linux")]
            VideoImage::DmaBuf(image) => image.format().bit_depth(),
            VideoImage::Cpu(planes) => planes.format.bit_depth(),
        }
    }

    /// The values a surface shader needs to turn this frame's samples into display RGB, with the picture adjusted
    /// by `adjust` (folded into the matrix, and the gamma exponent).
    pub fn shader_color_with(&self, adjust: &PictureAdjust) -> SurfaceShaderColor {
        let mut color = self.shader_color();
        if !adjust.is_none() {
            let adjust = adjust.clamped();
            color.ycbcr_to_rgb = self.color.ycbcr_to_rgb_adjusted(self.bit_depth(), &adjust);
            color.gamma = 1.0 / adjust.gamma;
            color.sharpen = adjust.sharpen;
            color.transform = adjust.transform.code();
        }
        color
    }

    /// The values a surface shader needs to turn this frame's samples into display RGB.
    pub fn shader_color(&self) -> SurfaceShaderColor {
        let VideoColor {
            matrix: _,
            range: _,
            primaries,
            transfer,
        } = self.color;
        SurfaceShaderColor {
            ycbcr_to_rgb: self.color.ycbcr_to_rgb(self.bit_depth()),
            transfer: match transfer {
                TransferFunction::Sdr => SurfaceShaderColor::TRANSFER_SDR,
                TransferFunction::Pq => SurfaceShaderColor::TRANSFER_PQ,
                TransferFunction::Hlg => SurfaceShaderColor::TRANSFER_HLG,
            },
            bt2020_primaries: (primaries == ColorPrimaries::Bt2020) as u32,
            packed_16_bit: 0,
            gamma: 1.0,
            sharpen: 0.0,
            transform: PictureTransform::None.code(),
            padding: [0; 2],
        }
    }
}

/// What a surface shader needs per frame, laid out for a uniform buffer with no implicit padding.
/// The shaders decode, linearize, convert BT.2020 to BT.709 and tone map HDR to SDR from these.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct SurfaceShaderColor {
    /// Column-major, from sampled `(y, cb, cr, 1)` to non-linear RGB in the source primaries.
    pub ycbcr_to_rgb: [[f32; 4]; 4],
    /// One of the `TRANSFER_*` constants.
    pub transfer: u32,
    /// 1 when the source uses BT.2020 primaries and must be converted to BT.709.
    pub bt2020_primaries: u32,
    /// Set to 1 by renderers that upload 16-bit samples as pairs of 8-bit channels (low, high),
    /// for the shader to recombine before decoding.
    pub packed_16_bit: u32,
    /// The exponent the display RGB is raised to ([`PictureAdjust::gamma`]'s inverse); 1 leaves it, and shaders
    /// take 0 or less as 1.
    pub gamma: f32,
    /// [`PictureAdjust::sharpen`]: how much of the luma's 3x3 high-pass is added; 0 leaves it.
    pub sharpen: f32,
    /// [`PictureTransform::code`]: how the picture is turned or flipped as it's sampled.
    pub transform: u32,
    /// Keeps the size a multiple of 16 bytes, as the shaders' structs are.
    pub padding: [u32; 2],
}

// The Metal, HLSL and WGSL structs are this size (Metal rounds a struct holding a float4x4 up to 16 bytes).
const _: () = assert!(std::mem::size_of::<SurfaceShaderColor>() == 96);

/// VLC's Transform: the picture turned or flipped as it's drawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PictureTransform {
    /// As decoded.
    #[default]
    None,
    /// Turned a quarter clockwise.
    Rotate90,
    /// Upside down.
    Rotate180,
    /// Turned a quarter anticlockwise.
    Rotate270,
    /// Mirrored left to right.
    FlipHorizontal,
    /// Mirrored top to bottom.
    FlipVertical,
    /// Mirrored across the diagonal from the top left.
    Transpose,
    /// Mirrored across the diagonal from the top right.
    AntiTranspose,
}

impl PictureTransform {
    /// Whether the drawn picture's width is the frame's height (a quarter turn or a diagonal mirror): what fits it to
    /// a space swaps the frame's sides.
    pub fn swaps_sides(self) -> bool {
        matches!(
            self,
            Self::Rotate90 | Self::Rotate270 | Self::Transpose | Self::AntiTranspose
        )
    }

    /// The number the shaders know it by.
    pub fn code(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Rotate90 => 1,
            Self::Rotate180 => 2,
            Self::Rotate270 => 3,
            Self::FlipHorizontal => 4,
            Self::FlipVertical => 5,
            Self::Transpose => 6,
            Self::AntiTranspose => 7,
        }
    }
}

/// VLC's Adjust Image: brightness, contrast, saturation, hue and gamma, and two of its video effects, Sharpen and
/// Transform, applied as the frame is drawn (on the GPU, with no copy). Brightness, contrast, saturation and hue act
/// on Y'CbCr as VLC's `adjust` filter does and are folded into the conversion matrix; gamma raises the drawn RGB;
/// sharpen adds the luma's high-pass as VLC's `sharpen` does; the transform changes where the frame is sampled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PictureAdjust {
    /// 0 to 2; 1 leaves it. Adds `brightness - 1` to luma.
    pub brightness: f32,
    /// 0 to 2; 1 leaves it. Scales luma around its middle.
    pub contrast: f32,
    /// 0 to 3; 1 leaves it, 0 is grey.
    pub saturation: f32,
    /// Degrees, -180 to 180; 0 leaves it. Turns the chroma.
    pub hue: f32,
    /// 0.01 to 10; 1 leaves it. Above 1 lightens the middle tones.
    pub gamma: f32,
    /// VLC's sharpen sigma, 0 to 2; 0 leaves it.
    pub sharpen: f32,
    /// Turned or flipped.
    pub transform: PictureTransform,
}

impl PictureAdjust {
    /// Nothing changed.
    pub const NONE: Self = Self {
        brightness: 1.0,
        contrast: 1.0,
        saturation: 1.0,
        hue: 0.0,
        gamma: 1.0,
        sharpen: 0.0,
        transform: PictureTransform::None,
    };

    /// Whether it changes nothing.
    pub fn is_none(&self) -> bool {
        *self == Self::NONE
    }

    /// Each value within its range (a value that isn't a number is taken as unchanged).
    pub fn clamped(self) -> Self {
        let fit = |v: f32, min: f32, max: f32, none: f32| {
            if v.is_nan() { none } else { v.clamp(min, max) }
        };
        Self {
            brightness: fit(self.brightness, 0.0, 2.0, 1.0),
            contrast: fit(self.contrast, 0.0, 2.0, 1.0),
            saturation: fit(self.saturation, 0.0, 3.0, 1.0),
            hue: fit(self.hue, -180.0, 180.0, 0.0),
            gamma: fit(self.gamma, 0.01, 10.0, 1.0),
            sharpen: fit(self.sharpen, 0.0, 2.0, 0.0),
            transform: self.transform,
        }
    }

    /// Column-major, on normalized `(Y', Cb', Cr', 1)` (Y' in 0..=1, chroma in -0.5..=0.5), as VLC's `adjust`:
    /// luma scaled by contrast around 0.5 and moved by brightness; chroma turned by hue and scaled by saturation.
    fn matrix(&self) -> [[f32; 4]; 4] {
        let (sin, cos) = self.hue.to_radians().sin_cos();
        let s = self.saturation;
        let c = self.contrast;
        [
            [c, 0.0, 0.0, 0.0],
            [0.0, s * cos, -s * sin, 0.0],
            [0.0, s * sin, s * cos, 0.0],
            [0.5 - 0.5 * c + (self.brightness - 1.0), 0.0, 0.0, 1.0],
        ]
    }
}

impl Default for PictureAdjust {
    fn default() -> Self {
        Self::NONE
    }
}

/// `a * b` for column-major 4x4 matrices.
fn mat_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for (col, out_col) in out.iter_mut().enumerate() {
        for (row, value) in out_col.iter_mut().enumerate() {
            *value = (0..4).map(|k| a[k][row] * b[col][k]).sum();
        }
    }
    out
}

impl SurfaceShaderColor {
    /// Non-linear SDR video, drawn as decoded.
    pub const TRANSFER_SDR: u32 = 0;
    /// SMPTE ST 2084 (PQ), tone mapped to SDR.
    pub const TRANSFER_PQ: u32 = 1;
    /// ARIB STD-B67 (HLG), tone mapped to SDR.
    pub const TRANSFER_HLG: u32 = 2;
}

/// Takes the range from the buffer's pixel format, and the matrix, primaries and transfer function
/// from its attachments, defaulting to BT.601, BT.709 and SDR when untagged.
#[cfg(any(target_os = "macos", target_os = "ios"))]
impl From<CFRetained<CVPixelBuffer>> for VideoSurface {
    fn from(buffer: CFRetained<CVPixelBuffer>) -> Self {
        let format = CVPixelBufferGetPixelFormatType(&buffer);
        let range = if format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            || format == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        {
            YCbCrRange::Full
        } else {
            YCbCrRange::Limited
        };
        let tag = |key: &CFString| {
            // SAFETY: A null attachment mode pointer is allowed, and the key is a live CFString.
            unsafe { buffer.attachment(key, std::ptr::null_mut()) }
        };
        let is = |value: &Option<CFRetained<objc2_core_foundation::CFType>>, name: &CFString| {
            value.as_deref() == Some(&**name)
        };
        // SAFETY: These are immutable CoreVideo constants available on our deployment targets.
        let color = unsafe {
            let matrix = tag(kCVImageBufferYCbCrMatrixKey);
            let primaries = tag(kCVImageBufferColorPrimariesKey);
            let transfer = tag(kCVImageBufferTransferFunctionKey);
            VideoColor {
                matrix: if is(&matrix, kCVImageBufferYCbCrMatrix_ITU_R_709_2) {
                    YCbCrMatrix::Bt709
                } else if is(&matrix, kCVImageBufferYCbCrMatrix_ITU_R_2020) {
                    YCbCrMatrix::Bt2020Ncl
                } else if is(&matrix, kCVImageBufferYCbCrMatrix_SMPTE_240M_1995) {
                    YCbCrMatrix::Smpte240m
                } else {
                    YCbCrMatrix::Bt601
                },
                range,
                primaries: if is(&primaries, kCVImageBufferColorPrimaries_ITU_R_2020) {
                    ColorPrimaries::Bt2020
                } else {
                    ColorPrimaries::Bt709
                },
                transfer: if is(&transfer, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ) {
                    TransferFunction::Pq
                } else if is(&transfer, kCVImageBufferTransferFunction_ITU_R_2100_HLG) {
                    TransferFunction::Hlg
                } else {
                    TransferFunction::Sdr
                },
            }
        };
        Self {
            image: VideoImage::PixelBuffer(buffer),
            color,
        }
    }
}

/// The pixels of a [`VideoSurface`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VideoImage {
    /// A CoreVideo buffer in bi-planar 4:2:0, 8-bit (`420f`, `420v`) or 10-bit (`xf20`, `x420`),
    /// drawn without a copy.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    PixelBuffer(CFRetained<CVPixelBuffer>),
    /// A frame in dmabufs from a hardware decoder, imported without a copy where the renderer
    /// can (see [`crate::GpuSpecs::supports_dmabuf_video`]), or else drawn from its fallback.
    #[cfg(target_os = "linux")]
    DmaBuf(DmaBufImage),
    /// Planes in CPU memory, copied to the GPU by the renderer.
    Cpu(CpuPlanes),
}

/// A 4:2:0 frame in CPU memory: a full-size Y plane followed by a half-size plane of
/// interleaved Cb, Cr pairs, both tightly packed.
#[derive(Clone, Debug)]
pub struct CpuPlanes {
    format: CpuFormat,
    size: Size<DevicePixels>,
    y: Arc<[u8]>,
    cb_cr: Arc<[u8]>,
}

/// The sample layout of [`CpuPlanes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CpuFormat {
    /// One byte per sample.
    Nv12,
    /// Two bytes per sample, little endian, with the 10-bit value in the high bits.
    P010,
}

impl CpuFormat {
    /// Bytes per sample.
    pub fn bytes_per_sample(self) -> usize {
        match self {
            CpuFormat::Nv12 => 1,
            CpuFormat::P010 => 2,
        }
    }

    fn bit_depth(self) -> BitDepth {
        match self {
            CpuFormat::Nv12 => BitDepth::Eight,
            CpuFormat::P010 => BitDepth::Ten,
        }
    }
}

impl CpuPlanes {
    /// Checks that the planes hold exactly `size` pixels: `width * height` Y samples, and
    /// `ceil(width / 2) * ceil(height / 2)` Cb, Cr pairs.
    pub fn new(
        format: CpuFormat,
        size: Size<DevicePixels>,
        y: Arc<[u8]>,
        cb_cr: Arc<[u8]>,
    ) -> Result<Self> {
        ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "video frame size {size:?} is empty"
        );
        let plane_len = |size: Size<DevicePixels>, bytes_per_pixel: usize| {
            (size.width.0 as usize)
                .checked_mul(size.height.0 as usize)?
                .checked_mul(bytes_per_pixel)
        };
        let sample = format.bytes_per_sample();
        let y_len = plane_len(size, sample);
        ensure!(
            Some(y.len()) == y_len,
            "video frame Y plane holds {} bytes, expected {y_len:?}",
            y.len(),
        );
        let chroma_len = plane_len(Self::chroma_size_of(size), 2 * sample);
        ensure!(
            Some(cb_cr.len()) == chroma_len,
            "video frame CbCr plane holds {} bytes, expected {chroma_len:?}",
            cb_cr.len()
        );
        Ok(Self {
            format,
            size,
            y,
            cb_cr,
        })
    }

    /// The sample layout.
    pub fn format(&self) -> CpuFormat {
        self.format
    }

    /// The size of the Y plane.
    pub fn size(&self) -> Size<DevicePixels> {
        self.size
    }

    /// The size of the CbCr plane, in Cb, Cr pairs.
    pub fn chroma_size(&self) -> Size<DevicePixels> {
        Self::chroma_size_of(self.size)
    }

    fn chroma_size_of(luma: Size<DevicePixels>) -> Size<DevicePixels> {
        size(
            DevicePixels((luma.width.0 + 1) / 2),
            DevicePixels((luma.height.0 + 1) / 2),
        )
    }

    /// The Y plane.
    pub fn y(&self) -> &Arc<[u8]> {
        &self.y
    }

    /// The interleaved CbCr plane.
    pub fn cb_cr(&self) -> &Arc<[u8]> {
        &self.cb_cr
    }
}

/// Frames are compared by identity, so a renderer can tell a new frame from a redraw without
/// comparing their bytes.
impl PartialEq for CpuPlanes {
    fn eq(&self, other: &Self) -> bool {
        let Self {
            format,
            size,
            y,
            cb_cr,
        } = self;
        *format == other.format
            && *size == other.size
            && Arc::ptr_eq(y, &other.y)
            && Arc::ptr_eq(cb_cr, &other.cb_cr)
    }
}

impl Eq for CpuPlanes {}

/// One plane of a [`DmaBufImage`].
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaBufPlane {
    /// The dmabuf holding the plane. Planes may share one.
    pub fd: RawFd,
    /// Where the plane starts in the dmabuf, in bytes.
    pub offset: u32,
    /// The distance between rows, in bytes.
    pub stride: u32,
}

/// A two-plane 4:2:0 frame in dmabufs, laid out like [`CpuPlanes`] of the same [`CpuFormat`]
/// (`DRM_FORMAT_NV12` or `DRM_FORMAT_P010`) but with strides and a DRM format modifier.
///
/// Cheap to clone. Frames are compared by identity: a new frame is a new `DmaBufImage`.
#[cfg(target_os = "linux")]
#[derive(Clone)]
pub struct DmaBufImage(Arc<DmaBufInner>);

#[cfg(target_os = "linux")]
struct DmaBufInner {
    format: CpuFormat,
    size: Size<DevicePixels>,
    modifier: u64,
    planes: [DmaBufPlane; 2],
    fallback: Option<CpuPlanes>,
    // Dropped last, with the image: it keeps the fds and the decoder's surface alive.
    _owner: Arc<dyn std::any::Any + Send + Sync>,
}

#[cfg(target_os = "linux")]
impl DmaBufImage {
    /// Checks the layout against the frame size and the dmabufs' sizes: `[Y, CbCr]` planes,
    /// each row at least `width` samples (CbCr: `ceil(width / 2)` pairs), all rows inside the
    /// dmabuf. `fallback`, drawn when a renderer can't import the frame, must have the same
    /// format and size.
    ///
    /// # Safety
    ///
    /// Each plane's `fd` must be a dmabuf that stays open for as long as `owner` lives, holding
    /// the plane at `offset` with rows `stride` bytes apart in the layout `modifier` describes,
    /// and the producer must have finished writing it.
    pub unsafe fn new(
        format: CpuFormat,
        size: Size<DevicePixels>,
        modifier: u64,
        planes: [DmaBufPlane; 2],
        owner: Arc<dyn std::any::Any + Send + Sync>,
        fallback: Option<CpuPlanes>,
    ) -> Result<Self> {
        ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "video frame size {size:?} is empty"
        );
        let sample = format.bytes_per_sample() as u64;
        let chroma = CpuPlanes::chroma_size_of(size);
        for (name, plane, plane_size, bytes_per_pixel) in [
            ("Y", planes[0], size, sample),
            ("CbCr", planes[1], chroma, 2 * sample),
        ] {
            let DmaBufPlane { fd, offset, stride } = plane;
            ensure!(fd >= 0, "dmabuf {name} plane has invalid fd {fd}");
            let row = plane_size.width.0 as u64 * bytes_per_pixel;
            ensure!(
                u64::from(stride) >= row,
                "dmabuf {name} plane stride {stride} is shorter than a row of {row} bytes"
            );
            // SAFETY: The caller guarantees `fd` is open; it's only borrowed for this call.
            let fd = unsafe { BorrowedFd::borrow_raw(fd) };
            let dmabuf_len = std::fs::File::from(fd.try_clone_to_owned()?)
                .seek(SeekFrom::End(0))
                .with_context(|| format!("reading the size of the dmabuf {name} plane"))?;
            let end =
                u64::from(offset) + u64::from(stride) * (plane_size.height.0 as u64 - 1) + row;
            ensure!(
                end <= dmabuf_len,
                "dmabuf {name} plane ends at byte {end}, past the dmabuf's {dmabuf_len} bytes"
            );
        }
        if let Some(fallback) = &fallback {
            ensure!(
                fallback.format == format && fallback.size == size,
                "fallback frame is {:?} {:?}, expected {format:?} {size:?}",
                fallback.format,
                fallback.size,
            );
        }
        Ok(Self(Arc::new(DmaBufInner {
            format,
            size,
            modifier,
            planes,
            fallback,
            _owner: owner,
        })))
    }

    /// The sample layout.
    pub fn format(&self) -> CpuFormat {
        self.0.format
    }

    /// The size of the Y plane.
    pub fn size(&self) -> Size<DevicePixels> {
        self.0.size
    }

    /// The size of the CbCr plane, in Cb, Cr pairs.
    pub fn chroma_size(&self) -> Size<DevicePixels> {
        CpuPlanes::chroma_size_of(self.0.size)
    }

    /// The DRM format modifier both planes are laid out with.
    pub fn modifier(&self) -> u64 {
        self.0.modifier
    }

    /// The `[Y, CbCr]` planes.
    pub fn planes(&self) -> &[DmaBufPlane; 2] {
        &self.0.planes
    }

    /// The frame drawn when a renderer can't import the dmabufs.
    pub fn fallback(&self) -> Option<&CpuPlanes> {
        self.0.fallback.as_ref()
    }
}

#[cfg(target_os = "linux")]
impl std::fmt::Debug for DmaBufImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let DmaBufInner {
            format,
            size,
            modifier,
            planes,
            fallback,
            _owner: _,
        } = &*self.0;
        f.debug_struct("DmaBufImage")
            .field("format", format)
            .field("size", size)
            .field("modifier", &format_args!("{modifier:#018x}"))
            .field("planes", planes)
            .field("fallback", &fallback.is_some())
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "linux")]
impl PartialEq for DmaBufImage {
    fn eq(&self, other: &Self) -> bool {
        let Self(inner) = self;
        Arc::ptr_eq(inner, &other.0)
    }
}

#[cfg(target_os = "linux")]
impl Eq for DmaBufImage {}

/// How a [`VideoSurface`]'s Y'CbCr values map to RGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoColor {
    /// The Y'CbCr matrix coefficients.
    pub matrix: YCbCrMatrix,
    /// The range the values are quantized to.
    pub range: YCbCrRange,
    /// The primaries the RGB values refer to.
    pub primaries: ColorPrimaries,
    /// The transfer function the RGB values are encoded with.
    pub transfer: TransferFunction,
}

impl VideoColor {
    /// BT.709 SDR video in limited range, as most HD video is.
    pub const BT709: Self = Self {
        matrix: YCbCrMatrix::Bt709,
        range: YCbCrRange::Limited,
        primaries: ColorPrimaries::Bt709,
        transfer: TransferFunction::Sdr,
    };
}

/// The color primaries of a video's RGB values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorPrimaries {
    /// ITU-R BT.709, shared by sRGB. Also used for BT.601 video, close enough to draw as is.
    Bt709,
    /// ITU-R BT.2020, used by HDR and wide color gamut video.
    Bt2020,
}

/// How a video's RGB values encode light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferFunction {
    /// Standard dynamic range (BT.709, BT.601 or sRGB-like gamma).
    Sdr,
    /// SMPTE ST 2084 perceptual quantizer, used by HDR10.
    Pq,
    /// ARIB STD-B67 hybrid log-gamma.
    Hlg,
}

/// The depth of a frame's samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitDepth {
    /// 8-bit samples, sampled as 8-bit normalized values.
    Eight,
    /// 10-bit samples in the high bits of 16-bit values (P010), sampled as 16-bit normalized values.
    Ten,
}

/// The matrix coefficients of a Y'CbCr encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YCbCrMatrix {
    /// ITU-R BT.601, used for standard definition.
    Bt601,
    /// ITU-R BT.709, used for high definition.
    Bt709,
    /// ITU-R BT.2020 non-constant luminance, used for ultra high definition.
    Bt2020Ncl,
    /// SMPTE 240M.
    Smpte240m,
}

/// The range Y'CbCr values are quantized to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YCbCrRange {
    /// Y in 16..=235 and Cb, Cr in 16..=240 (scaled by 4 for 10-bit), as most video is.
    Limited,
    /// Y, Cb and Cr over the whole range of their bit depth.
    Full,
}

impl VideoColor {
    /// As [`Self::ycbcr_to_rgb`], with `adjust` applied to the normalized Y'CbCr between decoding and conversion.
    pub fn ycbcr_to_rgb_adjusted(&self, depth: BitDepth, adjust: &PictureAdjust) -> [[f32; 4]; 4] {
        let (normalize, convert) = self.ycbcr_steps(depth);
        mat_mul(&convert, &mat_mul(&adjust.matrix(), &normalize))
    }

    /// The column-major matrix taking sampled `(y, cb, cr, 1)`, each in `0.0..=1.0`, to
    /// non-linear RGBA in the source primaries.
    pub fn ycbcr_to_rgb(&self, depth: BitDepth) -> [[f32; 4]; 4] {
        let (normalize, convert) = self.ycbcr_steps(depth);
        mat_mul(&convert, &normalize)
    }

    /// From samples to normalized Y'CbCr (Y' in 0..=1, chroma in -0.5..=0.5), and from that to non-linear RGB, as
    /// two column-major matrices.
    fn ycbcr_steps(&self, depth: BitDepth) -> ([[f32; 4]; 4], [[f32; 4]; 4]) {
        let Self {
            matrix,
            range,
            primaries: _,
            transfer: _,
        } = *self;
        let (kr, kb) = match matrix {
            YCbCrMatrix::Bt601 => (0.299, 0.114),
            YCbCrMatrix::Bt709 => (0.2126, 0.0722),
            YCbCrMatrix::Bt2020Ncl => (0.2627, 0.0593),
            YCbCrMatrix::Smpte240m => (0.212, 0.087),
        };
        // The integer code a sample in 0..=1 stands for, and the codes' scale relative to 8 bits.
        let (code_max, step): (f32, f32) = match depth {
            BitDepth::Eight => (255.0, 1.0),
            // P010 samples are 16-bit normalized with the 10-bit code in the high bits.
            BitDepth::Ten => (65535.0 / 64.0, 4.0),
        };
        let full_max = 255.0 * step + (step - 1.0);
        // Y' = y_scale * y + y_offset in 0..=1, and C' = c_scale * c + c_offset in -0.5..=0.5.
        let (y_scale, y_offset, c_scale, c_offset) = match range {
            YCbCrRange::Full => (
                code_max / full_max,
                0.0,
                code_max / full_max,
                -128.0 * step / full_max,
            ),
            YCbCrRange::Limited => (
                code_max / (219.0 * step),
                -16.0 / 219.0,
                code_max / (224.0 * step),
                -128.0 / 224.0,
            ),
        };
        let kg = 1.0 - kr - kb;
        let cr_to_r = 2.0 * (1.0 - kr);
        let cb_to_b = 2.0 * (1.0 - kb);
        let cb_to_g = -cb_to_b * kb / kg;
        let cr_to_g = -cr_to_r * kr / kg;
        let normalize = [
            [y_scale, 0.0, 0.0, 0.0],
            [0.0, c_scale, 0.0, 0.0],
            [0.0, 0.0, c_scale, 0.0],
            [y_offset, c_offset, c_offset, 1.0],
        ];
        let convert = [
            [1.0, 1.0, 1.0, 0.0],
            [0.0, cb_to_g, cb_to_b, 0.0],
            [cr_to_r, cr_to_g, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        (normalize, convert)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decodes an 8-bit limited-range sample `(y, cb, cr)` (codes) with `adjust`.
    fn adjusted_rgb(adjust: PictureAdjust, codes: [f32; 3]) -> [f32; 3] {
        let m = VideoColor::BT709.ycbcr_to_rgb_adjusted(BitDepth::Eight, &adjust);
        let v = [codes[0] / 255.0, codes[1] / 255.0, codes[2] / 255.0, 1.0];
        let mut out = [0.0; 3];
        for (row, o) in out.iter_mut().enumerate() {
            *o = (0..4).map(|k| m[k][row] * v[k]).sum();
        }
        out
    }

    #[test]
    fn picture_adjustments_act_as_vlcs_adjust_filter() {
        let close = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 2e-3);
        // Mid grey is Y 125.5, chroma 128.
        let grey = [125.5, 128.0, 128.0];
        let red = [63.0, 102.0, 240.0];
        assert!(close(adjusted_rgb(PictureAdjust::NONE, red), {
            let m = VideoColor::BT709.ycbcr_to_rgb(BitDepth::Eight);
            let v = [63.0 / 255.0, 102.0 / 255.0, 240.0 / 255.0, 1.0];
            std::array::from_fn(|row| (0..4).map(|k| m[k][row] * v[k]).sum())
        }));
        let brighter = PictureAdjust {
            brightness: 1.2,
            ..PictureAdjust::NONE
        };
        assert!(
            close(adjusted_rgb(brighter, grey), [0.7, 0.7, 0.7]),
            "{:?}",
            adjusted_rgb(brighter, grey)
        );
        // No contrast: everything is mid grey.
        let flat = PictureAdjust {
            contrast: 0.0,
            ..PictureAdjust::NONE
        };
        assert!(close(
            adjusted_rgb(flat, [235.0, 128.0, 128.0]),
            [0.5, 0.5, 0.5]
        ));
        // No saturation: red's own luma, in grey.
        let grey_red = adjusted_rgb(
            PictureAdjust {
                saturation: 0.0,
                ..PictureAdjust::NONE
            },
            red,
        );
        assert!(
            (grey_red[0] - grey_red[1]).abs() < 1e-4 && (grey_red[1] - grey_red[2]).abs() < 1e-4
        );
        // Hue turned half way: red's chroma reversed, towards cyan.
        let turned = adjusted_rgb(
            PictureAdjust {
                hue: 180.0,
                ..PictureAdjust::NONE
            },
            red,
        );
        assert!(turned[0] < turned[1] && turned[0] < turned[2], "{turned:?}");
        // Gamma is the shader's exponent, the inverse of VLC's value; none leaves it at 1.
        let surface = VideoSurface {
            image: VideoImage::Cpu(CpuPlanes {
                format: CpuFormat::Nv12,
                size: size(DevicePixels(2), DevicePixels(2)),
                y: vec![0; 4].into(),
                cb_cr: vec![128; 2].into(),
            }),
            color: VideoColor::BT709,
        };
        assert_eq!(
            surface.shader_color_with(&PictureAdjust::NONE),
            surface.shader_color()
        );
        let lighter = PictureAdjust {
            gamma: 2.0,
            ..PictureAdjust::NONE
        };
        assert!((surface.shader_color_with(&lighter).gamma - 0.5).abs() < 1e-6);
        assert_eq!(
            PictureAdjust {
                hue: f32::NAN,
                gamma: 50.0,
                ..PictureAdjust::NONE
            }
            .clamped()
            .hue,
            0.0
        );
        // Sharpen within VLC's range; the transform reaches the shader as its number.
        let effects = PictureAdjust {
            sharpen: 5.0,
            transform: PictureTransform::Rotate90,
            ..PictureAdjust::NONE
        };
        let color = surface.shader_color_with(&effects);
        assert_eq!((color.sharpen, color.transform), (2.0, 1));
        let nan = PictureAdjust {
            sharpen: f32::NAN,
            ..PictureAdjust::NONE
        };
        assert_eq!(nan.clamped().sharpen, 0.0);
    }

    /// Encodes RGB with the forward equations at each depth and checks the matrix decodes it back.
    #[test]
    fn ycbcr_to_rgb_inverts_each_encoding() {
        let colors = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.75, 0.75, 0.0],
        ];
        for (matrix, (kr, kb)) in [
            (YCbCrMatrix::Bt601, (0.299, 0.114)),
            (YCbCrMatrix::Bt709, (0.2126, 0.0722)),
            (YCbCrMatrix::Bt2020Ncl, (0.2627, 0.0593)),
            (YCbCrMatrix::Smpte240m, (0.212, 0.087)),
        ] {
            for (depth, step, sample_of_code) in [
                (
                    BitDepth::Eight,
                    1.0,
                    (|code: f32| code / 255.0) as fn(f32) -> f32,
                ),
                (BitDepth::Ten, 4.0, |code: f32| code * 64.0 / 65535.0),
            ] {
                for (range, (y_scale, y_offset, c_scale)) in [
                    (
                        YCbCrRange::Full,
                        (255.0 * step + step - 1.0, 0.0, 255.0 * step + step - 1.0),
                    ),
                    (
                        YCbCrRange::Limited,
                        (219.0 * step, 16.0 * step, 224.0 * step),
                    ),
                ] {
                    let m = VideoColor {
                        matrix,
                        range,
                        ..VideoColor::BT709
                    }
                    .ycbcr_to_rgb(depth);
                    for [r, g, b] in colors {
                        let y = kr * r + (1.0 - kr - kb) * g + kb * b;
                        let cb = (b - y) / (2.0 * (1.0 - kb));
                        let cr = (r - y) / (2.0 * (1.0 - kr));
                        let input = [
                            sample_of_code(y * y_scale + y_offset),
                            sample_of_code(cb * c_scale + 128.0 * step),
                            sample_of_code(cr * c_scale + 128.0 * step),
                            1.0,
                        ];
                        let output: [f32; 4] = std::array::from_fn(|row| {
                            (0..4).map(|column| m[column][row] * input[column]).sum()
                        });
                        for (actual, expected) in output.into_iter().zip([r, g, b, 1.0]) {
                            assert!(
                                (actual - expected).abs() < 0.002,
                                "{matrix:?} {depth:?} {range:?} {:?}: got {output:?}",
                                [r, g, b]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cpu_planes_reject_mismatched_planes() {
        let frame = |format, width, height, y: usize, cb_cr: usize| {
            CpuPlanes::new(
                format,
                size(DevicePixels(width), DevicePixels(height)),
                vec![0; y].into(),
                vec![0; cb_cr].into(),
            )
        };
        assert!(frame(CpuFormat::Nv12, 4, 2, 8, 4).is_ok());
        // Odd sizes round the chroma plane up.
        assert!(frame(CpuFormat::Nv12, 3, 3, 9, 8).is_ok());
        assert!(frame(CpuFormat::Nv12, 4, 2, 7, 4).is_err());
        assert!(frame(CpuFormat::Nv12, 4, 2, 8, 6).is_err());
        assert!(frame(CpuFormat::Nv12, 0, 2, 0, 0).is_err());
        assert!(frame(CpuFormat::Nv12, -2, 2, 0, 0).is_err());
        // P010 holds two bytes per sample.
        assert!(frame(CpuFormat::P010, 4, 2, 16, 8).is_ok());
        assert!(frame(CpuFormat::P010, 4, 2, 8, 4).is_err());
    }

    /// A file of `len` bytes, standing in for a dmabuf: `DmaBufImage::new` only reads its size.
    #[cfg(target_os = "linux")]
    fn buffer(len: u64) -> std::os::fd::OwnedFd {
        use std::os::fd::FromRawFd as _;
        // SAFETY: The name is a valid C string, and a returned fd is owned by nothing else.
        let fd = unsafe { libc::memfd_create(c"gpui-video-test".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0, "memfd_create: {}", std::io::Error::last_os_error());
        // SAFETY: `fd` was just created and is owned here.
        let file = std::fs::File::from(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) });
        file.set_len(len).expect("sizing the memfd");
        file.into()
    }

    #[cfg(target_os = "linux")]
    fn dmabuf_image(
        format: CpuFormat,
        (width, height): (i32, i32),
        planes: [(std::os::fd::RawFd, u32, u32); 2],
        fallback: Option<CpuPlanes>,
    ) -> Result<DmaBufImage> {
        // SAFETY: The fds are memfds that outlive the image; the tests only check validation.
        unsafe {
            DmaBufImage::new(
                format,
                size(DevicePixels(width), DevicePixels(height)),
                0,
                planes.map(|(fd, offset, stride)| DmaBufPlane { fd, offset, stride }),
                Arc::new(()),
                fallback,
            )
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dmabuf_image_rejects_bad_layouts() {
        use std::os::fd::AsRawFd as _;
        let file = buffer(4096);
        let fd = file.as_raw_fd();
        let nv12 = |size, planes| dmabuf_image(CpuFormat::Nv12, size, planes, None);
        // 4x2 NV12 at a 64-byte stride: Y rows at 0 and 64, CbCr row at 128.
        assert!(nv12((4, 2), [(fd, 0, 64), (fd, 128, 64)]).is_ok());
        // Odd widths round the CbCr row up to whole pairs.
        assert!(nv12((3, 1), [(fd, 0, 3), (fd, 3, 4)]).is_ok());
        assert!(nv12((3, 1), [(fd, 0, 3), (fd, 3, 3)]).is_err());
        assert!(nv12((0, 2), [(fd, 0, 64), (fd, 128, 64)]).is_err());
        assert!(nv12((4, -2), [(fd, 0, 64), (fd, 128, 64)]).is_err());
        assert!(nv12((4, 2), [(-1, 0, 64), (fd, 128, 64)]).is_err());
        assert!(nv12((4, 2), [(fd, 0, 64), (-1, 128, 64)]).is_err());
        assert!(nv12((4, 2), [(fd, 0, 3), (fd, 128, 64)]).is_err());
        // P010 rows hold two bytes per sample.
        assert!(dmabuf_image(CpuFormat::P010, (4, 2), [(fd, 0, 8), (fd, 64, 8)], None).is_ok());
        assert!(dmabuf_image(CpuFormat::P010, (4, 2), [(fd, 0, 4), (fd, 64, 8)], None).is_err());
        // Planes must end inside the buffer: the last CbCr byte here is byte 4096.
        assert!(nv12((4, 2), [(fd, 0, 64), (fd, 4093, 64)]).is_err());
        assert!(nv12((4, 2), [(fd, 0, 64), (fd, 4092, 64)]).is_ok());
        assert!(nv12((4, 64), [(fd, 0, 64), (fd, 0, 64)]).is_ok());
        assert!(nv12((4, 65), [(fd, 0, 64), (fd, 0, 64)]).is_err());
        // A closed fd can't be measured.
        let closed = buffer(4096);
        let closed_fd = closed.as_raw_fd();
        drop(closed);
        assert!(nv12((4, 2), [(closed_fd, 0, 64), (fd, 128, 64)]).is_err());

        let cpu = |format, width, height| {
            let sample = CpuFormat::bytes_per_sample(format);
            let chroma = ((width + 1) / 2 * ((height + 1) / 2)) as usize;
            CpuPlanes::new(
                format,
                size(DevicePixels(width), DevicePixels(height)),
                vec![0; (width * height) as usize * sample].into(),
                vec![0; chroma * 2 * sample].into(),
            )
            .expect("valid CPU planes")
        };
        let fallback = |planes| {
            dmabuf_image(
                CpuFormat::Nv12,
                (4, 2),
                [(fd, 0, 64), (fd, 128, 64)],
                Some(planes),
            )
        };
        assert!(fallback(cpu(CpuFormat::Nv12, 4, 2)).is_ok());
        assert!(fallback(cpu(CpuFormat::Nv12, 4, 4)).is_err());
        assert!(fallback(cpu(CpuFormat::P010, 4, 2)).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dmabuf_images_compare_by_identity() {
        use std::os::fd::AsRawFd as _;
        let file = buffer(4096);
        let planes = [(file.as_raw_fd(), 0, 64), (file.as_raw_fd(), 128, 64)];
        let image = dmabuf_image(CpuFormat::Nv12, (4, 2), planes, None).expect("valid layout");
        assert_eq!(image, image.clone());
        let same_fds = dmabuf_image(CpuFormat::Nv12, (4, 2), planes, None).expect("valid layout");
        assert_ne!(image, same_fds);
        assert_eq!(
            VideoSurface {
                image: VideoImage::DmaBuf(image),
                color: VideoColor::BT709
            }
            .bit_depth(),
            BitDepth::Eight
        );
    }

    #[cfg(target_os = "linux")]
    proptest::proptest! {
        /// Whatever layout is accepted, every byte of every row lies inside the buffer.
        #[test]
        fn dmabuf_image_accepts_only_planes_inside_the_buffer(
            p010 in proptest::bool::ANY,
            width in 1i32..300,
            height in 1i32..300,
            strides in (0u32..2000, 0u32..2000),
            offsets in (0u32..200_000, 0u32..200_000),
            len in 0u64..200_000,
        ) {
            use std::os::fd::AsRawFd as _;
            let format = if p010 { CpuFormat::P010 } else { CpuFormat::Nv12 };
            let file = buffer(len);
            let fd = file.as_raw_fd();
            let planes = [(fd, offsets.0, strides.0), (fd, offsets.1, strides.1)];
            if dmabuf_image(format, (width, height), planes, None).is_ok() {
                let sample = format.bytes_per_sample() as u64;
                let chroma_width = (width as u64).div_ceil(2);
                let chroma_height = (height as u64).div_ceil(2);
                for ((_, offset, stride), row_bytes, rows) in [
                    (planes[0], width as u64 * sample, height as u64),
                    (planes[1], chroma_width * 2 * sample, chroma_height),
                ] {
                    for row in 0..rows {
                        let start = u64::from(offset) + row * u64::from(stride);
                        proptest::prop_assert!(start + row_bytes <= len, "row {row} ends past {len}");
                        if row + 1 < rows {
                            proptest::prop_assert!(row_bytes <= u64::from(stride), "rows overlap");
                        }
                    }
                }
            }
        }
    }
}
