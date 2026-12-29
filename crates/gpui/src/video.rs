use crate::{DevicePixels, Size, size};
use anyhow::{Result, ensure};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_foundation::{CFRetained, CFString};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferGetHeight, CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth,
    kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVImageBufferYCbCrMatrix_ITU_R_2020,
    kCVImageBufferYCbCrMatrix_SMPTE_240M_1995, kCVImageBufferYCbCrMatrixKey,
    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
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
}

/// Takes the range from the buffer's pixel format and the matrix from its
/// `kCVImageBufferYCbCrMatrixKey` attachment, defaulting to BT.601 when untagged.
#[cfg(any(target_os = "macos", target_os = "ios"))]
impl From<CFRetained<CVPixelBuffer>> for VideoSurface {
    fn from(buffer: CFRetained<CVPixelBuffer>) -> Self {
        let range = if CVPixelBufferGetPixelFormatType(&buffer)
            == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        {
            YCbCrRange::Full
        } else {
            YCbCrRange::Limited
        };
        // SAFETY: A null attachment mode pointer is allowed, and the key is an immutable CoreVideo constant.
        let tag = unsafe { buffer.attachment(kCVImageBufferYCbCrMatrixKey, std::ptr::null_mut()) };
        let is = |name: &CFString| tag.as_deref() == Some(&**name);
        // SAFETY: These are immutable CoreVideo constants available on our deployment targets.
        let matrix = unsafe {
            if is(kCVImageBufferYCbCrMatrix_ITU_R_709_2) {
                YCbCrMatrix::Bt709
            } else if is(kCVImageBufferYCbCrMatrix_ITU_R_2020) {
                YCbCrMatrix::Bt2020Ncl
            } else if is(kCVImageBufferYCbCrMatrix_SMPTE_240M_1995) {
                YCbCrMatrix::Smpte240m
            } else {
                YCbCrMatrix::Bt601
            }
        };
        Self {
            image: VideoImage::PixelBuffer(buffer),
            color: VideoColor { matrix, range },
        }
    }
}

/// The pixels of a [`VideoSurface`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VideoImage {
    /// A CoreVideo buffer in bi-planar 8-bit 4:2:0 (`420f` or `420v`), drawn without a copy.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    PixelBuffer(CFRetained<CVPixelBuffer>),
    /// Planes in CPU memory, copied to the GPU by the renderer.
    Cpu(CpuPlanes),
}

/// An 8-bit 4:2:0 frame in CPU memory, laid out as NV12: a full-size Y plane followed by a
/// half-size plane of interleaved Cb, Cr pairs, both tightly packed.
#[derive(Clone, Debug)]
pub struct CpuPlanes {
    size: Size<DevicePixels>,
    y: Arc<[u8]>,
    cb_cr: Arc<[u8]>,
}

impl CpuPlanes {
    /// Checks that the planes hold exactly `size` pixels: `width * height` bytes of Y, and
    /// `ceil(width / 2) * ceil(height / 2)` Cb, Cr pairs.
    pub fn new(size: Size<DevicePixels>, y: Arc<[u8]>, cb_cr: Arc<[u8]>) -> Result<Self> {
        ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "video frame size {size:?} is empty"
        );
        let plane_len = |size: Size<DevicePixels>, bytes_per_pixel: usize| {
            (size.width.0 as usize)
                .checked_mul(size.height.0 as usize)?
                .checked_mul(bytes_per_pixel)
        };
        let y_len = plane_len(size, 1);
        ensure!(
            Some(y.len()) == y_len,
            "video frame Y plane holds {} bytes, expected {y_len:?}",
            y.len(),
        );
        let chroma_len = plane_len(Self::chroma_size_of(size), 2);
        ensure!(
            Some(cb_cr.len()) == chroma_len,
            "video frame CbCr plane holds {} bytes, expected {chroma_len:?}",
            cb_cr.len()
        );
        Ok(Self { size, y, cb_cr })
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
        let Self { size, y, cb_cr } = self;
        *size == other.size && Arc::ptr_eq(y, &other.y) && Arc::ptr_eq(cb_cr, &other.cb_cr)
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

/// The range 8-bit Y'CbCr values are quantized to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YCbCrRange {
    /// Y in 16..=235 and Cb, Cr in 16..=240, as most video is.
    Limited,
    /// Y, Cb and Cr in 0..=255.
    Full,
}

impl VideoColor {
    /// The column-major matrix taking sampled `(y, cb, cr, 1)`, each in `0.0..=1.0`, to RGBA.
    pub fn ycbcr_to_rgb(&self) -> [[f32; 4]; 4] {
        let Self { matrix, range } = *self;
        let (kr, kb) = match matrix {
            YCbCrMatrix::Bt601 => (0.299, 0.114),
            YCbCrMatrix::Bt709 => (0.2126, 0.0722),
            YCbCrMatrix::Bt2020Ncl => (0.2627, 0.0593),
            YCbCrMatrix::Smpte240m => (0.212, 0.087),
        };
        // Y' = y_scale * y + y_offset in 0..=1, and C' = c_scale * c + c_offset in -0.5..=0.5.
        let (y_scale, y_offset, c_scale, c_offset) = match range {
            YCbCrRange::Full => (1.0, 0.0, 1.0, -128.0 / 255.0),
            YCbCrRange::Limited => (255.0 / 219.0, -16.0 / 219.0, 255.0 / 224.0, -128.0 / 224.0),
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

    /// Encodes RGB with the forward equations and checks the matrix decodes it back.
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
            for (range, (y_scale, y_offset, c_scale)) in [
                (YCbCrRange::Full, (255.0, 0.0, 255.0)),
                (YCbCrRange::Limited, (219.0, 16.0, 224.0)),
            ] {
                let m = VideoColor { matrix, range }.ycbcr_to_rgb();
                for [r, g, b] in colors {
                    let y = kr * r + (1.0 - kr - kb) * g + kb * b;
                    let cb = (b - y) / (2.0 * (1.0 - kb));
                    let cr = (r - y) / (2.0 * (1.0 - kr));
                    let input = [
                        (y * y_scale + y_offset) / 255.0,
                        (cb * c_scale + 128.0) / 255.0,
                        (cr * c_scale + 128.0) / 255.0,
                        1.0,
                    ];
                    let output: [f32; 4] = std::array::from_fn(|row| {
                        (0..4).map(|column| m[column][row] * input[column]).sum()
                    });
                    for (actual, expected) in output.into_iter().zip([r, g, b, 1.0]) {
                        assert!(
                            (actual - expected).abs() < 0.002,
                            "{matrix:?} {range:?} {:?}: got {output:?}",
                            [r, g, b]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cpu_planes_reject_mismatched_planes() {
        let frame = |width, height, y: usize, cb_cr: usize| {
            CpuPlanes::new(
                size(DevicePixels(width), DevicePixels(height)),
                vec![0; y].into(),
                vec![0; cb_cr].into(),
            )
        };
        assert!(frame(4, 2, 8, 4).is_ok());
        // Odd sizes round the chroma plane up.
        assert!(frame(3, 3, 9, 8).is_ok());
        assert!(frame(4, 2, 7, 4).is_err());
        assert!(frame(4, 2, 8, 6).is_err());
        assert!(frame(0, 2, 0, 0).is_err());
        assert!(frame(-2, 2, 0, 0).is_err());
    }
}
