use crate::{DevicePixels, Size, size};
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
            VideoImage::Cpu(planes) => match planes.format {
                CpuFormat::Nv12 => BitDepth::Eight,
                CpuFormat::P010 => BitDepth::Ten,
            },
        }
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
            _pad: 0,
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
    #[doc(hidden)]
    pub _pad: u32,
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
    /// The column-major matrix taking sampled `(y, cb, cr, 1)`, each in `0.0..=1.0`, to
    /// non-linear RGBA in the source primaries.
    pub fn ycbcr_to_rgb(&self, depth: BitDepth) -> [[f32; 4]; 4] {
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
        [
            [y_scale, y_scale, y_scale, 0.0],
            [0.0, cb_to_g * c_scale, cb_to_b * c_scale, 0.0],
            [cr_to_r * c_scale, cr_to_g * c_scale, 0.0, 0.0],
            [
                y_offset + cr_to_r * c_offset,
                y_offset + (cb_to_g + cr_to_g) * c_offset,
                y_offset + cb_to_b * c_offset,
                1.0,
            ],
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
