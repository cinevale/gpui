//! Draws real dmabufs, memfd-backed udmabufs (linear) and VA-API surfaces (the GPU's own
//! tiling), and compares them with the same frames drawn from CPU memory and with the colours
//! they encode.

use super::{CREATED_IMAGES, RELEASED_IMAGES};
use crate::WgpuHeadlessRenderer;
use anyhow::{Context as _, Result, ensure};
use gpui::{
    Bounds, ContentMask, CpuFormat, CpuPlanes, DevicePixels, DmaBufImage, DmaBufPlane,
    PaintSurface, PlatformHeadlessRenderer, Point, ScaledPixels, Scene, Size, TransferFunction,
    VideoColor, VideoImage, VideoSurface, YCbCrMatrix, YCbCrRange,
};
use std::{
    fs::File,
    io::Write as _,
    os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd},
    sync::{Arc, Mutex, MutexGuard, atomic::Ordering},
};

/// Import counters and fd counts are process-wide, so the tests that make dmabufs take turns.
static DMABUF_TESTS: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    DMABUF_TESTS
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
}

const BT709: (f64, f64) = (0.2126, 0.0722);
const BT2020: (f64, f64) = (0.2627, 0.0593);

/// Colour bars, wide enough that each bar's centre is clear of chroma filtering at its edges.
const BARS: [[f64; 3]; 8] = [
    [1.0, 1.0, 1.0],
    [0.75, 0.75, 0.0],
    [0.0, 0.75, 0.75],
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, 0.0],
];

fn bar_at(width: i32) -> impl Fn(i32) -> [f64; 3] {
    move |x| BARS[(x * 8 / width) as usize]
}

/// Encodes `rgb_at(x)` with the forward equations, independently of `VideoColor::ycbcr_to_rgb`.
fn encode(
    format: CpuFormat,
    (width, height): (i32, i32),
    (kr, kb): (f64, f64),
    range: YCbCrRange,
    rgb_at: impl Fn(i32) -> [f64; 3],
) -> CpuPlanes {
    let step = match format {
        CpuFormat::Nv12 => 1.0,
        CpuFormat::P010 => 4.0,
    };
    let max = 255.0 * step + step - 1.0;
    let (y_scale, y_offset, c_scale) = match range {
        YCbCrRange::Limited => (219.0 * step, 16.0 * step, 224.0 * step),
        YCbCrRange::Full => (max, 0.0, max),
    };
    let codes = |[r, g, b]: [f64; 3]| {
        let y = kr * r + (1.0 - kr - kb) * g + kb * b;
        let cb = (b - y) / (2.0 * (1.0 - kb));
        let cr = (r - y) / (2.0 * (1.0 - kr));
        [
            y * y_scale + y_offset,
            cb * c_scale + 128.0 * step,
            cr * c_scale + 128.0 * step,
        ]
        .map(|code| code.round().clamp(0.0, max) as u16)
    };
    let push = |bytes: &mut Vec<u8>, code: u16| match format {
        CpuFormat::Nv12 => bytes.push(code as u8),
        CpuFormat::P010 => bytes.extend((code << 6).to_le_bytes()),
    };
    let (mut y, mut cb_cr) = (Vec::new(), Vec::new());
    for _ in 0..height {
        for x in 0..width {
            push(&mut y, codes(rgb_at(x))[0]);
        }
    }
    for _ in 0..(height + 1) / 2 {
        for x in 0..(width + 1) / 2 {
            let [_, cb, cr] = codes(rgb_at(2 * x));
            push(&mut cb_cr, cb);
            push(&mut cb_cr, cr);
        }
    }
    CpuPlanes::new(format, device_size(width, height), y.into(), cb_cr.into())
        .expect("encoded planes match the frame size")
}

fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
    Size {
        width: DevicePixels(width),
        height: DevicePixels(height),
    }
}

/// Copies the planes into one buffer the way decoders lay them out: rows `stride` bytes apart,
/// CbCr after Y. Returns the bytes, the stride and the CbCr offset.
fn lay_out(planes: &CpuPlanes) -> (Vec<u8>, u32, u32) {
    let sample = planes.format().bytes_per_sample();
    let (width, height) = (
        planes.size().width.0 as usize,
        planes.size().height.0 as usize,
    );
    let chroma = planes.chroma_size();
    let (y_row, cb_cr_row) = (width * sample, chroma.width.0 as usize * 2 * sample);
    let stride = y_row.max(cb_cr_row).next_multiple_of(256);
    let offset = stride * height;
    let mut bytes = vec![0; offset + stride * chroma.height.0 as usize];
    for (row, data) in planes.y().chunks(y_row).enumerate() {
        bytes[row * stride..][..y_row].copy_from_slice(data);
    }
    for (row, data) in planes.cb_cr().chunks(cb_cr_row).enumerate() {
        bytes[offset + row * stride..][..cb_cr_row].copy_from_slice(data);
    }
    (bytes, stride as u32, offset as u32)
}

fn memfd(bytes: &[u8]) -> Result<File> {
    // SAFETY: The name is a valid C string, and a returned fd is owned by nothing else.
    let fd = unsafe {
        libc::memfd_create(
            c"gpui-dmabuf-test".as_ptr(),
            libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC,
        )
    };
    ensure!(fd >= 0, "memfd_create: {}", std::io::Error::last_os_error());
    // SAFETY: `fd` was just created and is owned here.
    let mut file = File::from(unsafe { OwnedFd::from_raw_fd(fd) });
    // udmabuf takes whole pages.
    file.set_len(bytes.len().next_multiple_of(4096) as u64)?;
    file.write_all(bytes)?;
    Ok(file)
}

/// A linear dmabuf holding `bytes`, made from a sealed memfd by `/dev/udmabuf`.
fn udmabuf(bytes: &[u8]) -> Result<OwnedFd> {
    #[repr(C)]
    struct UdmabufCreate {
        memfd: u32,
        flags: u32,
        offset: u64,
        size: u64,
    }
    // _IOW('u', 0x42, struct udmabuf_create)
    const UDMABUF_CREATE: libc::c_ulong = 0x4018_7542;
    const UDMABUF_FLAGS_CLOEXEC: u32 = 1;
    let memfd = memfd(bytes)?;
    // SAFETY: Sealing an owned memfd; udmabuf requires that it can't shrink.
    let sealed = unsafe { libc::fcntl(memfd.as_raw_fd(), libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) };
    ensure!(sealed == 0, "sealing: {}", std::io::Error::last_os_error());
    let device = File::options()
        .read(true)
        .write(true)
        .open("/dev/udmabuf")
        .context("opening /dev/udmabuf (sudo modprobe udmabuf, and give yourself access)")?;
    let create = UdmabufCreate {
        memfd: memfd.as_raw_fd() as u32,
        flags: UDMABUF_FLAGS_CLOEXEC,
        offset: 0,
        size: memfd.metadata()?.len(),
    };
    // SAFETY: `create` matches `struct udmabuf_create` and outlives the call.
    let fd = unsafe { libc::ioctl(device.as_raw_fd(), UDMABUF_CREATE, &create) };
    ensure!(
        fd >= 0,
        "UDMABUF_CREATE: {}",
        std::io::Error::last_os_error()
    );
    // SAFETY: The ioctl returned a new dmabuf fd owned by nothing else.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// How a test frame's planes are spread over dmabufs.
#[derive(Clone, Copy, Debug)]
enum Planes {
    /// Both planes in one dmabuf, CbCr after Y, as most decoders export them.
    OneDmabuf,
    /// Each plane at the start of its own dmabuf.
    TwoDmabufs,
}

/// `planes` in linear dmabufs, and the fds its owner holds, to count references to.
fn dmabuf_frame(
    planes: &CpuPlanes,
    layout: Planes,
    modifier: u64,
    fallback: Option<CpuPlanes>,
) -> Result<(DmaBufImage, Arc<Vec<OwnedFd>>)> {
    let (bytes, stride, offset) = lay_out(planes);
    let (fds, offset) = match layout {
        Planes::OneDmabuf => (vec![udmabuf(&bytes)?], offset),
        Planes::TwoDmabufs => {
            let (y, cb_cr) = bytes.split_at(offset as usize);
            (vec![udmabuf(y)?, udmabuf(cb_cr)?], 0)
        }
    };
    let fds = Arc::new(fds);
    let plane = |index: usize, offset| DmaBufPlane {
        fd: fds[index.min(fds.len() - 1)].as_raw_fd(),
        offset,
        stride,
    };
    // SAFETY: The fds are dmabufs holding the planes at these offsets, kept open by the owner.
    let image = unsafe {
        DmaBufImage::new(
            planes.format(),
            planes.size(),
            modifier,
            [plane(0, 0), plane(1, offset)],
            fds.clone(),
            fallback,
        )
    }?;
    Ok((image, fds))
}

/// A scene drawing `image` over a target of its size, one texel per pixel.
fn scene_of(image: VideoImage, color: VideoColor) -> (Scene, Size<DevicePixels>) {
    let surface = VideoSurface { image, color };
    let size = surface.size();
    let bounds = Bounds {
        origin: Point::default(),
        size: Size {
            width: ScaledPixels(size.width.0 as f32),
            height: ScaledPixels(size.height.0 as f32),
        },
    };
    let mut scene = Scene::default();
    scene.insert_primitive(PaintSurface {
        order: 0,
        bounds,
        content_mask: ContentMask { bounds },
        surface,
        adjust: Default::default(),
    });
    scene.finish();
    (scene, size)
}

fn render(
    renderer: &mut WgpuHeadlessRenderer,
    image: VideoImage,
    color: VideoColor,
) -> Result<Vec<[u8; 4]>> {
    let (scene, size) = scene_of(image, color);
    Ok(renderer
        .render_scene_to_image(&scene, size)?
        .pixels()
        .to_vec())
}

/// Checks every pixel's RGB against `expected` within ±3 levels.
fn assert_close(actual: &[[u8; 4]], expected: &[[u8; 4]], width: usize, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: pixel counts differ");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual[..3]
                .iter()
                .zip(&expected[..3])
                .all(|(a, e)| a.abs_diff(*e) <= 3),
            "{what}: pixel ({}, {}) is BGRA {actual:?}, expected {expected:?}",
            index % width,
            index / width,
        );
    }
}

/// Checks the centre of each bar against the colour it encodes, `to_display` mapping it to
/// display RGB in 0..=255.
fn assert_bars(
    pixels: &[[u8; 4]],
    (width, height): (i32, i32),
    rgb_at: impl Fn(i32) -> [f64; 3],
    to_display: impl Fn([f64; 3]) -> [u8; 3],
    what: &str,
) {
    for bar in 0..8 {
        let x = bar * width / 8 + width / 16;
        let [blue, green, red, _] = pixels[((height / 2) * width + x) as usize];
        let expected = to_display(rgb_at(x));
        assert!(
            [red, green, blue]
                .iter()
                .zip(expected)
                .all(|(a, e)| a.abs_diff(e) <= 3),
            "{what}: bar {bar} at x = {x} is RGB {:?}, expected {expected:?}",
            [red, green, blue],
        );
    }
}

fn sdr(rgb: [f64; 3]) -> [u8; 3] {
    rgb.map(|value| (value * 255.0).round() as u8)
}

/// HDR10 bars and the SDR colours they tone map to: 20 nits is below the knee, so it shows as
/// (20 / 203) ^ (1 / 2.4); BT.709 red given as BT.2020 light comes back pure; 10,000 nits clips.
fn pq_bars() -> (impl Fn(i32) -> [f64; 3], impl Fn([f64; 3]) -> [u8; 3]) {
    let nits_to_pq = |nits: f64| {
        let (m1, m2, c1, c2, c3) = (0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875);
        let y = (nits / 10000.0).powf(m1);
        ((c1 + c2 * y) / (1.0 + c3 * y)).powf(m2)
    };
    let grey = ((20.0f64 / 203.0).powf(1.0 / 2.4) * 255.0).round() as u8;
    let bars = [
        ([nits_to_pq(20.0); 3], [grey; 3]),
        (
            [0.6274, 0.0691, 0.0164].map(|share| nits_to_pq(20.0 * share)),
            [grey, 0, 0],
        ),
        ([1.0; 3], [255; 3]),
    ];
    // Eight bars on a 64-pixel-wide frame, cycling through the three colours.
    let rgb_at = move |x: i32| bars[(x / 8 % 3) as usize].0;
    let to_display = move |rgb: [f64; 3]| {
        bars.iter()
            .find(|(bar, _)| *bar == rgb)
            .map(|(_, display)| *display)
            .expect("a bar colour")
    };
    (rgb_at, to_display)
}

const HDR10: VideoColor = VideoColor {
    matrix: YCbCrMatrix::Bt2020Ncl,
    range: YCbCrRange::Limited,
    primaries: gpui::ColorPrimaries::Bt2020,
    transfer: TransferFunction::Pq,
};

fn open_fds() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .expect("listing /proc/self/fd")
        .count()
}

#[test]
#[ignore = "needs /dev/udmabuf and a hardware Vulkan GPU"]
fn headless_renderer_draws_dmabuf_frames() -> Result<()> {
    let _serial = serial();
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let adapter = renderer.adapter_info().clone();
    println!(
        "adapter: {} ({:?}, {})",
        adapter.name, adapter.backend, adapter.driver_info
    );
    ensure!(
        renderer.supports_dmabuf(),
        "{} can't import dmabufs",
        adapter.name
    );
    // NVK before Mesa 26.1 reads planes from offset 0, so frames with CbCr after Y are refused.
    let mesa = adapter.driver_info.strip_prefix("Mesa ").map(|version| {
        let mut numbers = version
            .split('.')
            .map(|number| number.parse::<u32>().unwrap_or(0));
        (numbers.next().unwrap_or(0), numbers.next().unwrap_or(0))
    });
    let nvk_ignoring_offsets = adapter.driver == "NVK" && mesa.is_some_and(|mesa| mesa < (26, 1));
    let (pq_at, pq_display) = pq_bars();
    let sdr_cases = [(64, 32), (63, 33), (1, 1)].into_iter().flat_map(|size| {
        [YCbCrRange::Limited, YCbCrRange::Full].map(|range| {
            let color = VideoColor {
                range,
                ..VideoColor::BT709
            };
            let planes = encode(CpuFormat::Nv12, size, BT709, range, bar_at(size.0));
            (planes, color)
        })
    });
    let hdr_case = (
        encode(
            CpuFormat::P010,
            (64, 32),
            BT2020,
            YCbCrRange::Limited,
            &pq_at,
        ),
        HDR10,
    );
    // An odd size rounds the chroma plane up; 1x1 is the smallest frame.
    for (planes, color) in sdr_cases.chain([hdr_case]) {
        let (width, height) = (planes.size().width.0, planes.size().height.0);
        let cpu = render(&mut renderer, VideoImage::Cpu(planes.clone()), color)?;
        for layout in [Planes::TwoDmabufs, Planes::OneDmabuf] {
            let what = format!(
                "{:?} {width}x{height} {:?} {:?} {layout:?}",
                planes.format(),
                color.range,
                color.transfer
            );
            let (image, _fds) = dmabuf_frame(&planes, layout, 0, None)?;
            let pixels = render(&mut renderer, VideoImage::DmaBuf(image), color)?;
            if matches!(layout, Planes::OneDmabuf) && nvk_ignoring_offsets {
                println!("{what}: refused, the driver ignores plane offsets");
                assert!(!renderer.surface_is_imported(0), "{what}: imported");
                assert!(pixels.iter().all(|pixel| *pixel == [0, 0, 0, 255]));
                continue;
            }
            assert!(renderer.surface_is_imported(0), "{what}: not imported");
            assert_close(&pixels, &cpu, width as usize, &what);
            if planes.format() == CpuFormat::P010 {
                assert_bars(&pixels, (width, height), &pq_at, &pq_display, &what);
            } else if width >= 16 {
                assert_bars(&pixels, (width, height), bar_at(width), sdr, &what);
            }
        }
    }
    Ok(())
}

/// Runs on any adapter: the modifier is refused before the fd is read, so a memfd stands in for
/// the dmabuf, and on GL nothing is imported at all.
#[test]
fn dmabuf_import_failure_draws_the_fallback() -> Result<()> {
    let _serial = serial();
    let mut renderer = WgpuHeadlessRenderer::new()?;
    // On a GPU that imports dmabufs; on one that doesn't (lavapipe), support is false throughout.
    let supported = renderer.supports_dmabuf();
    const UNLISTED_MODIFIER: u64 = 0x00ff_ffff_ffff_ffff;
    let planes = encode(
        CpuFormat::Nv12,
        (64, 32),
        BT709,
        YCbCrRange::Limited,
        bar_at(64),
    );
    let (bytes, stride, offset) = lay_out(&planes);
    let file = Arc::new(memfd(&bytes)?);
    let frame = |fallback| {
        let fd = file.as_raw_fd();
        // SAFETY: The memfd holds the planes at these offsets and outlives the frames; the
        // renderer refuses the modifier without reading it.
        unsafe {
            DmaBufImage::new(
                CpuFormat::Nv12,
                planes.size(),
                UNLISTED_MODIFIER,
                [
                    DmaBufPlane {
                        fd,
                        offset: 0,
                        stride,
                    },
                    DmaBufPlane { fd, offset, stride },
                ],
                file.clone(),
                fallback,
            )
        }
    };

    for _ in 0..2 {
        let pixels = render(
            &mut renderer,
            VideoImage::DmaBuf(frame(Some(planes.clone()))?),
            VideoColor::BT709,
        )?;
        assert!(!renderer.surface_is_imported(0));
        assert_bars(&pixels, (64, 32), bar_at(64), sdr, "fallback");
        assert_eq!(
            renderer.supports_dmabuf(),
            supported,
            "a refused frame that drew its fallback changed dmabuf support"
        );
    }
    // A producer closing the fd under the image (against `DmaBufImage::new`'s contract) makes the
    // import fail, and the fallback is drawn.
    let closed = memfd(&bytes)?;
    let closed_fd = closed.as_raw_fd();
    let plane = |offset| DmaBufPlane {
        fd: closed_fd,
        offset,
        stride,
    };
    // SAFETY: Breaks the contract on purpose: the fd is closed right after.
    let image = unsafe {
        DmaBufImage::new(
            CpuFormat::Nv12,
            planes.size(),
            0,
            [plane(0), plane(offset)],
            Arc::new(()),
            Some(planes.clone()),
        )
    }?;
    drop(closed);
    let pixels = render(&mut renderer, VideoImage::DmaBuf(image), VideoColor::BT709)?;
    assert!(!renderer.surface_is_imported(0));
    assert_bars(&pixels, (64, 32), bar_at(64), sdr, "closed fd");

    let pixels = render(
        &mut renderer,
        VideoImage::DmaBuf(frame(None)?),
        VideoColor::BT709,
    )?;
    assert!(
        pixels.iter().all(|pixel| *pixel == [0, 0, 0, 255]),
        "a frame without a fallback should leave the clear colour"
    );
    // That frame drew nothing, so players are told to send CPU frames.
    assert!(
        !renderer.supports_dmabuf(),
        "a refused frame without a fallback left dmabuf support on"
    );
    // One entry for the unlisted modifier (three frames, with and without a fallback) and one
    // for the closed fd's linear frame, on every backend.
    let logged = renderer.dmabuf_failures_logged();
    println!("logged: {logged:?}");
    assert_eq!(logged.len(), 2, "each failure is logged once: {logged:?}");
    Ok(())
}

/// The acquire must keep what the producer wrote: from `GENERAL` (an old layout of `UNDEFINED`
/// lets the driver discard the contents), owned by the external producer until our queue.
#[test]
fn the_acquire_keeps_what_the_producer_wrote() {
    use ash::vk;
    let barrier = super::acquire_barrier(vk::Image::null(), 3);
    assert_eq!(barrier.old_layout, vk::ImageLayout::GENERAL);
    assert_eq!(
        barrier.new_layout,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    );
    assert_eq!(barrier.src_queue_family_index, vk::QUEUE_FAMILY_EXTERNAL);
    assert_eq!(barrier.dst_queue_family_index, 3);
    assert_eq!(barrier.dst_access_mask, vk::AccessFlags::SHADER_READ);
    assert_eq!(
        barrier.subresource_range.aspect_mask,
        vk::ImageAspectFlags::COLOR
    );
}

/// A frame can fail after its planes were imported and their acquire submitted, but before
/// any draw samples them. Dropping it then must not free images the acquire still uses.
#[test]
#[ignore = "needs /dev/udmabuf and a hardware Vulkan GPU"]
fn an_import_outlives_its_acquire_when_the_frame_is_dropped() -> Result<()> {
    let _serial = serial();
    let renderer = WgpuHeadlessRenderer::new()?;
    ensure!(renderer.supports_dmabuf(), "the GPU can't import dmabufs");
    let planes = encode(
        CpuFormat::Nv12,
        (64, 32),
        BT709,
        YCbCrRange::Limited,
        bar_at(64),
    );
    let (image, fds) = dmabuf_frame(&planes, Planes::TwoDmabufs, 0, None)?;
    let mut importer =
        super::DmaBufImporter::new(renderer.device()).context("no dmabuf importer")?;
    let frame = importer.import(renderer.device(), renderer.queue(), &image)?;
    drop(image);
    // No draw is submitted, as when the frame fails; nothing here polls, so no callback runs yet.
    drop(frame);
    assert!(
        Arc::strong_count(&fds) > 1,
        "the images were released while their acquire was still pending"
    );
    renderer
        .device()
        .poll(wgpu::PollType::wait_indefinitely())?;
    assert_eq!(Arc::strong_count(&fds), 1, "the images were never released");
    Ok(())
}

/// A refusal about one frame's layout (NVK before Mesa 26.1 refuses a one-fd frame with a plane at a
/// non-zero offset) mustn't stop the renderer importing frames it can take.
#[test]
#[ignore = "needs /dev/udmabuf and a hardware Vulkan GPU"]
fn a_layout_refusal_leaves_import_on_for_other_frames() -> Result<()> {
    let _serial = serial();
    let mut renderer = WgpuHeadlessRenderer::new()?;
    ensure!(renderer.supports_dmabuf(), "the GPU can't import dmabufs");
    let planes = encode(
        CpuFormat::Nv12,
        (64, 32),
        BT709,
        YCbCrRange::Limited,
        bar_at(64),
    );
    // No fallback: if refused, it draws nothing and support turns off, but import must stay on.
    let (one_fd, _one_fd_owner) = dmabuf_frame(&planes, Planes::OneDmabuf, 0, None)?;
    render(&mut renderer, VideoImage::DmaBuf(one_fd), VideoColor::BT709)?;
    let first_refused = !renderer.surface_is_imported(0);
    let (two_fds, _two_fds_owner) = dmabuf_frame(&planes, Planes::TwoDmabufs, 0, None)?;
    let pixels = render(
        &mut renderer,
        VideoImage::DmaBuf(two_fds),
        VideoColor::BT709,
    )?;
    assert!(
        renderer.surface_is_imported(0),
        "a two-fd frame wasn't imported after the one-fd frame (refused: {first_refused})"
    );
    assert_bars(&pixels, (64, 32), bar_at(64), sdr, "two-fd frame");
    assert_eq!(
        renderer.supports_dmabuf(),
        !first_refused,
        "dmabuf support should be off exactly when a frame without a fallback was refused"
    );
    Ok(())
}

#[test]
#[ignore = "needs /dev/udmabuf and a hardware Vulkan GPU"]
fn retired_dmabuf_frames_are_released_after_the_gpu() -> Result<()> {
    let _serial = serial();
    let mut renderer = WgpuHeadlessRenderer::new()?;
    ensure!(renderer.supports_dmabuf(), "the GPU can't import dmabufs");
    let planes = encode(
        CpuFormat::Nv12,
        (64, 32),
        BT709,
        YCbCrRange::Limited,
        bar_at(64),
    );
    let (a, a_fd) = dmabuf_frame(&planes, Planes::TwoDmabufs, 0, None)?;
    let (b, b_fd) = dmabuf_frame(&planes, Planes::TwoDmabufs, 0, None)?;
    render(&mut renderer, VideoImage::DmaBuf(a), VideoColor::BT709)?;
    render(&mut renderer, VideoImage::DmaBuf(b), VideoColor::BT709)?;
    assert!(renderer.surface_is_imported(0));
    renderer
        .device()
        .poll(wgpu::PollType::wait_indefinitely())?;
    assert_eq!(Arc::strong_count(&a_fd), 1, "frame A is still held");
    assert!(
        Arc::strong_count(&b_fd) > 1,
        "frame B, still on screen, was released"
    );
    Ok(())
}

#[test]
#[ignore = "needs /dev/udmabuf and a hardware Vulkan GPU"]
fn dropping_the_renderer_releases_frames_in_flight() -> Result<()> {
    let _serial = serial();
    let mut renderer = WgpuHeadlessRenderer::new()?;
    ensure!(renderer.supports_dmabuf(), "the GPU can't import dmabufs");
    let device = renderer.device().clone();
    let planes = encode(
        CpuFormat::Nv12,
        (64, 32),
        BT709,
        YCbCrRange::Limited,
        bar_at(64),
    );
    let (image, fds) = dmabuf_frame(&planes, Planes::TwoDmabufs, 0, None)?;
    let (scene, size) = scene_of(VideoImage::DmaBuf(image), VideoColor::BT709);
    // Submitted and not waited for, then the renderer goes away, as when a window closes.
    renderer.render_scene(&scene, size)?;
    assert!(renderer.surface_is_imported(0));
    drop((scene, renderer));
    device.poll(wgpu::PollType::wait_indefinitely())?;
    assert_eq!(
        Arc::strong_count(&fds),
        1,
        "the frame outlived its renderer"
    );
    Ok(())
}

#[test]
#[ignore = "needs /dev/udmabuf and a hardware Vulkan GPU"]
fn losing_the_device_releases_imported_frames() -> Result<()> {
    let _serial = serial();
    let mut renderer = WgpuHeadlessRenderer::with_own_device()?;
    ensure!(renderer.supports_dmabuf(), "the GPU can't import dmabufs");
    let planes = encode(
        CpuFormat::Nv12,
        (64, 32),
        BT709,
        YCbCrRange::Limited,
        bar_at(64),
    );
    let (image, fds) = dmabuf_frame(&planes, Planes::TwoDmabufs, 0, None)?;
    render(
        &mut renderer,
        VideoImage::DmaBuf(image.clone()),
        VideoColor::BT709,
    )?;
    assert!(renderer.surface_is_imported(0));
    renderer.device().destroy();
    let error = render(&mut renderer, VideoImage::DmaBuf(image), VideoColor::BT709)
        .expect_err("drawing on a lost device");
    println!("after device loss: {error:#}");
    // The renderer still holds the frame in its slot; dropping it, as recovery does, releases it.
    drop(renderer);
    assert_eq!(Arc::strong_count(&fds), 1, "the lost device kept the frame");
    Ok(())
}

#[test]
#[ignore = "needs /dev/udmabuf and a hardware Vulkan GPU"]
fn dmabuf_frames_release_every_import_and_fd() -> Result<()> {
    let _serial = serial();
    let mut renderer = WgpuHeadlessRenderer::new()?;
    ensure!(renderer.supports_dmabuf(), "the GPU can't import dmabufs");
    let frame = |index: usize| {
        let shade = (index % 256) as f64 / 255.0;
        let planes = encode(
            CpuFormat::Nv12,
            (64, 32),
            BT709,
            YCbCrRange::Limited,
            move |_| [shade, 1.0 - shade, 0.5],
        );
        dmabuf_frame(&planes, Planes::TwoDmabufs, 0, None)
    };
    let empty = |renderer: &mut WgpuHeadlessRenderer| {
        renderer.render_scene(&Scene::default(), device_size(64, 32))?;
        renderer
            .device()
            .poll(wgpu::PollType::wait_indefinitely())?;
        anyhow::Ok(())
    };
    // Warm up, so that state created once (pipelines, the support cache) isn't counted.
    render(
        &mut renderer,
        VideoImage::DmaBuf(frame(0)?.0),
        VideoColor::BT709,
    )?;
    empty(&mut renderer)?;
    let fds = open_fds();
    let created = CREATED_IMAGES.load(Ordering::SeqCst);
    let released = RELEASED_IMAGES.load(Ordering::SeqCst);

    for index in 0..1000 {
        let (image, _fd) = frame(index)?;
        render(&mut renderer, VideoImage::DmaBuf(image), VideoColor::BT709)?;
        assert!(
            renderer.surface_is_imported(0),
            "frame {index} wasn't imported"
        );
    }
    empty(&mut renderer)?;

    let created = CREATED_IMAGES.load(Ordering::SeqCst) - created;
    let released = RELEASED_IMAGES.load(Ordering::SeqCst) - released;
    println!("1000 frames: {created} images created, {released} released");
    assert_eq!(created, 2000, "two planes per frame");
    assert_eq!(released, created);
    assert_eq!(open_fds(), fds, "fds leaked");
    Ok(())
}

#[test]
#[ignore = "needs VA-API on an Intel GPU"]
fn headless_renderer_draws_va_api_surfaces() -> Result<()> {
    let _serial = serial();
    let va = va::Va::open()?;
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let adapter = renderer.adapter_info().clone();
    println!(
        "adapter: {} ({:?}, {})",
        adapter.name, adapter.backend, adapter.driver_info
    );
    let (pq_at, pq_display) = pq_bars();
    let cases: [(CpuFormat, (i32, i32), VideoColor, &dyn Fn(i32) -> [f64; 3]); 3] = [
        (CpuFormat::Nv12, (64, 32), VideoColor::BT709, &bar_at(64)),
        (
            CpuFormat::Nv12,
            (1920, 1080),
            VideoColor::BT709,
            &bar_at(1920),
        ),
        (CpuFormat::P010, (64, 32), HDR10, &pq_at),
    ];
    for (format, size, color, rgb_at) in cases {
        let coefficients = match color.matrix {
            YCbCrMatrix::Bt2020Ncl => BT2020,
            _ => BT709,
        };
        let planes = encode(format, size, coefficients, color.range, rgb_at);
        let image = va.frame(&planes)?;
        let what = format!(
            "VA-API {format:?} {}x{} modifier {:#018x}",
            size.0,
            size.1,
            image.modifier()
        );
        let cpu = render(&mut renderer, VideoImage::Cpu(planes), color)?;
        let pixels = render(&mut renderer, VideoImage::DmaBuf(image), color)?;
        let imported = renderer.surface_is_imported(0);
        println!(
            "{what}: {}",
            if imported {
                "imported"
            } else {
                "drew the fallback"
            }
        );
        // The surfaces come from the Intel GPU, so its own driver must import them.
        if adapter.vendor == 0x8086 && adapter.backend == wgpu::Backend::Vulkan {
            assert!(imported, "{what}: not imported");
        }
        assert_close(&pixels, &cpu, size.0 as usize, &what);
        if format == CpuFormat::P010 {
            assert_bars(&pixels, size, &pq_at, &pq_display, &what);
        } else {
            assert_bars(&pixels, size, rgb_at, sdr, &what);
        }
    }
    Ok(())
}

/// Median and worst of `samples`, in milliseconds.
fn stats(samples: &mut [std::time::Duration]) -> (f64, f64) {
    samples.sort();
    let ms = |duration: std::time::Duration| duration.as_secs_f64() * 1000.0;
    (
        ms(samples[samples.len() / 2]),
        ms(samples[samples.len() - 1]),
    )
}

/// Per-frame cost of drawing a new frame from CPU memory (upload) and from dmabufs (import),
/// alternating three runs of 300 frames each. Frames cycle through a pool of four, as decoders
/// reuse surfaces, and each is a new `CpuPlanes` or `DmaBufImage`. On Intel the dmabufs are
/// VA-API surfaces; elsewhere linear udmabufs. Run in release with `--nocapture`.
#[test]
#[ignore = "measurement: run in release on a hardware Vulkan GPU"]
fn measure_dmabuf_import_against_cpu_upload() -> Result<()> {
    use std::time::Instant;
    let _serial = serial();
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let adapter = renderer.adapter_info().clone();
    println!("adapter: {} ({})", adapter.name, adapter.driver_info);
    ensure!(renderer.supports_dmabuf(), "the GPU can't import dmabufs");
    let va = (adapter.vendor == 0x8086).then(va::Va::open).transpose()?;
    for (width, height) in [(1920, 1080), (3840, 2160)] {
        let pool: Vec<CpuPlanes> = (0..4)
            .map(|index| {
                encode(
                    CpuFormat::Nv12,
                    (width, height),
                    BT709,
                    YCbCrRange::Limited,
                    move |x| BARS[((x * 8 / width) as usize + index) % 8],
                )
            })
            .collect();
        // The dmabufs of each pool frame, wrapped in a new `DmaBufImage` per drawn frame.
        let dmabufs: Vec<DmaBufImage> = pool
            .iter()
            .map(|planes| match &va {
                Some(va) => va.frame(planes),
                None => Ok(dmabuf_frame(planes, Planes::TwoDmabufs, 0, None)?.0),
            })
            .collect::<Result<_>>()?;
        let size = device_size(width, height);
        for run in 0..3 {
            for path in ["cpu upload", "dmabuf import"] {
                let (mut submit, mut complete) = (Vec::new(), Vec::new());
                for index in 0..300 {
                    let image = if path == "cpu upload" {
                        let planes = &pool[index % 4];
                        // A new allocation per frame, as a decoder delivers it.
                        VideoImage::Cpu(CpuPlanes::new(
                            CpuFormat::Nv12,
                            size,
                            planes.y().to_vec().into(),
                            planes.cb_cr().to_vec().into(),
                        )?)
                    } else {
                        let pooled = &dmabufs[index % 4];
                        // SAFETY: Same dmabufs as `pooled`, which the owner keeps open.
                        VideoImage::DmaBuf(unsafe {
                            DmaBufImage::new(
                                CpuFormat::Nv12,
                                size,
                                pooled.modifier(),
                                *pooled.planes(),
                                Arc::new(pooled.clone()),
                                None,
                            )
                        }?)
                    };
                    let (scene, _) = scene_of(image, VideoColor::BT709);
                    let start = Instant::now();
                    renderer.render_scene(&scene, size)?;
                    submit.push(start.elapsed());
                    renderer
                        .device()
                        .poll(wgpu::PollType::wait_indefinitely())?;
                    complete.push(start.elapsed());
                }
                if path == "dmabuf import" {
                    assert!(renderer.surface_is_imported(0));
                }
                let (submit_median, submit_worst) = stats(&mut submit);
                let (complete_median, complete_worst) = stats(&mut complete);
                println!(
                    "{width}x{height} run {run} {path:13}: render_scene {submit_median:.3} ms median, \
                     {submit_worst:.3} worst; until GPU idle {complete_median:.3} median, \
                     {complete_worst:.3} worst"
                );
            }
        }

        // The import alone, both planes, on the renderer's device.
        let mut importer =
            super::DmaBufImporter::new(renderer.device()).context("no dmabuf importer")?;
        let queue = renderer.queue().clone();
        let mut imports = Vec::new();
        for index in 0..300 {
            let start = Instant::now();
            let frame = importer.import(renderer.device(), &queue, &dmabufs[index % 4])?;
            imports.push(start.elapsed());
            drop(frame);
            renderer
                .device()
                .poll(wgpu::PollType::wait_indefinitely())?;
        }
        let (median, worst) = stats(&mut imports);
        println!("{width}x{height} import alone: {median:.3} ms median, {worst:.3} worst");
    }
    Ok(())
}

/// Draws a new dmabuf frame continuously for ten minutes, sampling open fds, resident memory,
/// the DRM driver's per-client memory counters and the import counters every minute.
#[test]
#[ignore = "soak: ten minutes on a hardware Vulkan GPU"]
fn dmabuf_soak_keeps_memory_flat() -> Result<()> {
    use std::time::{Duration, Instant};
    let _serial = serial();
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let adapter = renderer.adapter_info().clone();
    println!("adapter: {} ({})", adapter.name, adapter.driver_info);
    ensure!(renderer.supports_dmabuf(), "the GPU can't import dmabufs");
    let pool: Vec<CpuPlanes> = (0..4)
        .map(|index| {
            encode(
                CpuFormat::Nv12,
                (1920, 1080),
                BT709,
                YCbCrRange::Limited,
                move |x| BARS[((x * 8 / 1920) as usize + index) % 8],
            )
        })
        .collect();
    let sample = |frames: usize| {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let rss = status
            .lines()
            .find(|line| line.starts_with("VmRSS"))
            .unwrap_or("VmRSS: ?")
            .to_string();
        let mut drm = std::collections::BTreeMap::<String, u64>::new();
        for entry in std::fs::read_dir("/proc/self/fdinfo")
            .into_iter()
            .flatten()
            .flatten()
        {
            let info = std::fs::read_to_string(entry.path()).unwrap_or_default();
            for line in info.lines().filter(|line| {
                line.starts_with("drm-total-")
                    || line.starts_with("drm-resident-")
                    || line.starts_with("drm-memory-")
            }) {
                if let Some((key, value)) = line.split_once(':') {
                    let kib: u64 = value.trim().trim_end_matches(" KiB").parse().unwrap_or(0);
                    *drm.entry(key.to_string()).or_default() += kib;
                }
            }
        }
        println!(
            "frames {frames}: fds {}, {rss}, created {}, released {}, drm {drm:?}",
            open_fds(),
            CREATED_IMAGES.load(Ordering::SeqCst),
            RELEASED_IMAGES.load(Ordering::SeqCst),
        );
    };
    let start = Instant::now();
    let mut next_sample = Duration::ZERO;
    let mut frames = 0;
    while start.elapsed() < Duration::from_secs(600) {
        if start.elapsed() >= next_sample {
            sample(frames);
            next_sample += Duration::from_secs(60);
        }
        let (image, _fds) = dmabuf_frame(&pool[frames % 4], Planes::TwoDmabufs, 0, None)?;
        let (scene, size) = scene_of(VideoImage::DmaBuf(image), VideoColor::BT709);
        renderer.render_scene(&scene, size)?;
        frames += 1;
    }
    renderer.render_scene(&Scene::default(), device_size(64, 32))?;
    renderer
        .device()
        .poll(wgpu::PollType::wait_indefinitely())?;
    sample(frames);
    Ok(())
}

/// Just enough of libva, loaded at run time so that the tests build without it, to put frames
/// into decoder surfaces and export them.
mod va {
    use super::*;
    use std::ffi::{CStr, c_void};

    type Display = *mut c_void;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct ImageFormat {
        fourcc: u32,
        byte_order: u32,
        bits_per_pixel: u32,
        depth: u32,
        red_mask: u32,
        green_mask: u32,
        blue_mask: u32,
        alpha_mask: u32,
        reserved: [u32; 4],
    }

    #[repr(C)]
    #[derive(Default)]
    struct Image {
        image_id: u32,
        format: ImageFormat,
        buf: u32,
        width: u16,
        height: u16,
        data_size: u32,
        num_planes: u32,
        pitches: [u32; 3],
        offsets: [u32; 3],
        num_palette_entries: i32,
        entry_bytes: i32,
        component_order: [i8; 4],
        reserved: [u32; 4],
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct PrimeObject {
        fd: i32,
        size: u32,
        drm_format_modifier: u64,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct PrimeLayer {
        drm_format: u32,
        num_planes: u32,
        object_index: [u32; 4],
        offset: [u32; 4],
        pitch: [u32; 4],
    }

    #[repr(C)]
    #[derive(Default)]
    struct PrimeDescriptor {
        fourcc: u32,
        width: u32,
        height: u32,
        num_objects: u32,
        objects: [PrimeObject; 4],
        num_layers: u32,
        layers: [PrimeLayer; 4],
    }

    const RT_FORMAT_YUV420: u32 = 0x1;
    const RT_FORMAT_YUV420_10: u32 = 0x100;
    const MEM_TYPE_DRM_PRIME_2: u32 = 0x4000_0000;
    const EXPORT_READ_ONLY: u32 = 0x1;
    const EXPORT_COMPOSED_LAYERS: u32 = 0x8;
    const LSB_FIRST: u32 = 1;

    const fn fourcc(code: &[u8; 4]) -> u32 {
        u32::from_le_bytes(*code)
    }

    struct Functions {
        terminate: unsafe extern "C" fn(Display) -> i32,
        create_surfaces:
            unsafe extern "C" fn(Display, u32, u32, u32, *mut u32, u32, *mut c_void, u32) -> i32,
        destroy_surfaces: unsafe extern "C" fn(Display, *mut u32, i32) -> i32,
        create_image: unsafe extern "C" fn(Display, *mut ImageFormat, i32, i32, *mut Image) -> i32,
        destroy_image: unsafe extern "C" fn(Display, u32) -> i32,
        map_buffer: unsafe extern "C" fn(Display, u32, *mut *mut c_void) -> i32,
        unmap_buffer: unsafe extern "C" fn(Display, u32) -> i32,
        put_image:
            unsafe extern "C" fn(Display, u32, u32, i32, i32, u32, u32, i32, i32, u32, u32) -> i32,
        sync_surface: unsafe extern "C" fn(Display, u32) -> i32,
        export_surface_handle: unsafe extern "C" fn(Display, u32, u32, u32, *mut c_void) -> i32,
    }

    pub(super) struct Va {
        display: Display,
        functions: Functions,
        _drm: File,
    }

    /// # Safety
    ///
    /// `T` must be the function pointer type of the C function `name`.
    unsafe fn symbol<T: Copy>(library: *mut c_void, name: &CStr) -> Result<T> {
        // SAFETY: `library` is a handle from `dlopen`, and `name` a C string.
        let pointer = unsafe { libc::dlsym(library, name.as_ptr()) };
        ensure!(!pointer.is_null(), "libva has no {name:?}");
        // SAFETY: The caller names `T` as the symbol's type, a pointer-sized fn pointer.
        Ok(unsafe { std::mem::transmute_copy(&pointer) })
    }

    fn check(status: i32, call: &str) -> Result<()> {
        ensure!(status == 0, "{call} failed with VA status {status:#x}");
        Ok(())
    }

    impl Va {
        /// Opens the Intel GPU's render node.
        pub(super) fn open() -> Result<Self> {
            let node = (128..136)
                .map(|minor| format!("renderD{minor}"))
                .find(|node| {
                    std::fs::read_to_string(format!("/sys/class/drm/{node}/device/vendor"))
                        .is_ok_and(|vendor| vendor.trim() == "0x8086")
                })
                .context("no Intel render node")?;
            let drm = File::options()
                .read(true)
                .write(true)
                .open(format!("/dev/dri/{node}"))?;
            let open = |name: &CStr| {
                // SAFETY: Loading a system library by name; libva has no unsound initializers.
                let library = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW) };
                ensure!(!library.is_null(), "can't load {name:?}");
                Ok(library)
            };
            let (va, va_drm) = (open(c"libva.so.2")?, open(c"libva-drm.so.2")?);
            // SAFETY: Each type matches the libva 1.x prototype of the symbol it's loaded for.
            let (functions, get_display, initialize) = unsafe {
                (
                    Functions {
                        terminate: symbol(va, c"vaTerminate")?,
                        create_surfaces: symbol(va, c"vaCreateSurfaces")?,
                        destroy_surfaces: symbol(va, c"vaDestroySurfaces")?,
                        create_image: symbol(va, c"vaCreateImage")?,
                        destroy_image: symbol(va, c"vaDestroyImage")?,
                        map_buffer: symbol(va, c"vaMapBuffer")?,
                        unmap_buffer: symbol(va, c"vaUnmapBuffer")?,
                        put_image: symbol(va, c"vaPutImage")?,
                        sync_surface: symbol(va, c"vaSyncSurface")?,
                        export_surface_handle: symbol(va, c"vaExportSurfaceHandle")?,
                    },
                    symbol::<unsafe extern "C" fn(i32) -> Display>(va_drm, c"vaGetDisplayDRM")?,
                    symbol::<unsafe extern "C" fn(Display, *mut i32, *mut i32) -> i32>(
                        va,
                        c"vaInitialize",
                    )?,
                )
            };
            // SAFETY: `drm` is an open render node that outlives the display.
            let display = unsafe { get_display(drm.as_raw_fd()) };
            ensure!(!display.is_null(), "vaGetDisplayDRM failed");
            let (mut major, mut minor) = (0, 0);
            // SAFETY: `display` is a new display, and the version pointers are valid.
            check(
                unsafe { initialize(display, &mut major, &mut minor) },
                "vaInitialize",
            )?;
            Ok(Self {
                display,
                functions,
                _drm: drm,
            })
        }

        /// Writes `planes` into a new decoder surface and exports it. The surface itself is
        /// destroyed before returning; the exported dmabufs keep its memory.
        pub(super) fn frame(&self, planes: &CpuPlanes) -> Result<DmaBufImage> {
            let f = &self.functions;
            let (width, height) = (planes.size().width.0, planes.size().height.0);
            let (rt_format, code, bits) = match planes.format() {
                CpuFormat::Nv12 => (RT_FORMAT_YUV420, fourcc(b"NV12"), 12),
                CpuFormat::P010 => (RT_FORMAT_YUV420_10, fourcc(b"P010"), 24),
            };
            let mut surface = 0u32;
            // SAFETY: The display is initialized and `surface` has room for one id.
            check(
                unsafe {
                    (f.create_surfaces)(
                        self.display,
                        rt_format,
                        width as u32,
                        height as u32,
                        &mut surface,
                        1,
                        std::ptr::null_mut(),
                        0,
                    )
                },
                "vaCreateSurfaces",
            )?;
            let result = self.fill_and_export(surface, planes, code, bits);
            // SAFETY: `surface` was created above, and its exported dmabufs outlive it.
            unsafe { (f.destroy_surfaces)(self.display, &mut surface, 1) };
            result
        }

        fn fill_and_export(
            &self,
            surface: u32,
            planes: &CpuPlanes,
            code: u32,
            bits: u32,
        ) -> Result<DmaBufImage> {
            let f = &self.functions;
            let (width, height) = (planes.size().width.0, planes.size().height.0);
            let mut format = ImageFormat {
                fourcc: code,
                byte_order: LSB_FIRST,
                bits_per_pixel: bits,
                ..Default::default()
            };
            let mut image = Image::default();
            // SAFETY: `format` and `image` are valid for the call.
            check(
                unsafe { (f.create_image)(self.display, &mut format, width, height, &mut image) },
                "vaCreateImage",
            )?;
            let put = (|| {
                let mut data = std::ptr::null_mut();
                // SAFETY: `image.buf` is the image's buffer, mapped for writing.
                check(
                    unsafe { (f.map_buffer)(self.display, image.buf, &mut data) },
                    "vaMapBuffer",
                )?;
                let sample = planes.format().bytes_per_sample();
                let chroma = planes.chroma_size();
                for (plane, bytes, row) in [
                    (0, planes.y(), width as usize * sample),
                    (1, planes.cb_cr(), chroma.width.0 as usize * 2 * sample),
                ] {
                    for (index, source) in bytes.chunks(row).enumerate() {
                        let start =
                            image.offsets[plane] as usize + index * image.pitches[plane] as usize;
                        ensure!(
                            start + row <= image.data_size as usize,
                            "VA image too small"
                        );
                        // SAFETY: The mapping holds `data_size` bytes, checked above.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                source.as_ptr(),
                                data.cast::<u8>().add(start),
                                row,
                            )
                        };
                    }
                }
                // SAFETY: The buffer was mapped above.
                check(
                    unsafe { (f.unmap_buffer)(self.display, image.buf) },
                    "vaUnmapBuffer",
                )?;
                // SAFETY: The surface and image are this display's and the same size.
                check(
                    unsafe {
                        (f.put_image)(
                            self.display,
                            surface,
                            image.image_id,
                            0,
                            0,
                            width as u32,
                            height as u32,
                            0,
                            0,
                            width as u32,
                            height as u32,
                        )
                    },
                    "vaPutImage",
                )
            })();
            // SAFETY: The image was created above and isn't mapped.
            unsafe { (f.destroy_image)(self.display, image.image_id) };
            put?;
            // SAFETY: The surface is this display's.
            check(
                unsafe { (f.sync_surface)(self.display, surface) },
                "vaSyncSurface",
            )?;
            let mut descriptor = PrimeDescriptor::default();
            // SAFETY: `descriptor` is a `VADRMPRIMESurfaceDescriptor` for this memory type.
            check(
                unsafe {
                    (f.export_surface_handle)(
                        self.display,
                        surface,
                        MEM_TYPE_DRM_PRIME_2,
                        EXPORT_READ_ONLY | EXPORT_COMPOSED_LAYERS,
                        (&mut descriptor as *mut PrimeDescriptor).cast(),
                    )
                },
                "vaExportSurfaceHandle",
            )?;
            let objects = &descriptor.objects[..descriptor.num_objects as usize];
            let fds: Vec<OwnedFd> = objects
                .iter()
                // SAFETY: Exporting handed each object's fd to us.
                .map(|object| unsafe { OwnedFd::from_raw_fd(object.fd) })
                .collect();
            let layer = descriptor.layers[0];
            ensure!(
                descriptor.num_layers == 1 && layer.num_planes == 2,
                "expected one layer of two planes"
            );
            let modifier = objects[layer.object_index[0] as usize].drm_format_modifier;
            ensure!(
                objects[layer.object_index[1] as usize].drm_format_modifier == modifier,
                "planes with different modifiers"
            );
            let plane = |index: usize| DmaBufPlane {
                fd: objects[layer.object_index[index] as usize].fd,
                offset: layer.offset[index],
                stride: layer.pitch[index],
            };
            // SAFETY: The exported dmabufs hold the synced surface in this layout, and the
            // owner keeps them open.
            unsafe {
                DmaBufImage::new(
                    planes.format(),
                    planes.size(),
                    modifier,
                    [plane(0), plane(1)],
                    Arc::new(fds),
                    Some(planes.clone()),
                )
            }
        }
    }

    impl Drop for Va {
        fn drop(&mut self) {
            // SAFETY: The display was initialized in `open` and is terminated once.
            unsafe { (self.functions.terminate)(self.display) };
        }
    }
}
