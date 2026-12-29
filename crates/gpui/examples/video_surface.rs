#![cfg_attr(target_family = "wasm", no_main)]

//! Draws a video frame from CPU memory with `surface()`: BT.709 limited-range colour bars, above
//! the same colours drawn as ordinary quads. The two rows should match.

use gpui::{
    App, Bounds, Context, CpuPlanes, DevicePixels, ObjectFit, Rgba, VideoColor, VideoImage,
    VideoSurface, Window, WindowBounds, WindowOptions, YCbCrMatrix, YCbCrRange, div, prelude::*,
    px, rgb, size, surface,
};
use gpui_platform::application;

const BARS: [u32; 8] = [
    0xffffff, 0xffff00, 0x00ffff, 0x00ff00, 0xff00ff, 0xff0000, 0x0000ff, 0x000000,
];
const WIDTH: i32 = 320;
const HEIGHT: i32 = 180;

/// Encodes RGB to BT.709 limited-range Y'CbCr, as a decoder would hand it over.
fn bt709_limited(color: u32) -> [u8; 3] {
    let Rgba { r, g, b, .. } = rgb(color);
    let (kr, kb) = (0.2126, 0.0722);
    let y = kr * r + (1.0 - kr - kb) * g + kb * b;
    let cb = (b - y) / (2.0 * (1.0 - kb));
    let cr = (r - y) / (2.0 * (1.0 - kr));
    [16.0 + 219.0 * y, 128.0 + 224.0 * cb, 128.0 + 224.0 * cr].map(|value| value.round() as u8)
}

fn color_bars() -> VideoSurface {
    let bar_width = WIDTH / BARS.len() as i32;
    let mut y_plane = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    let mut cb_cr_plane = Vec::with_capacity((WIDTH * HEIGHT / 2) as usize);
    for row in 0..HEIGHT {
        for column in 0..WIDTH {
            let [y, cb, cr] = bt709_limited(BARS[(column / bar_width) as usize]);
            y_plane.push(y);
            // One Cb, Cr pair per 2x2 block of pixels.
            if row % 2 == 0 && column % 2 == 0 {
                cb_cr_plane.extend([cb, cr]);
            }
        }
    }
    let planes = CpuPlanes::new(
        size(DevicePixels(WIDTH), DevicePixels(HEIGHT)),
        y_plane.into(),
        cb_cr_plane.into(),
    )
    .expect("the planes match the frame size");
    VideoSurface {
        image: VideoImage::Cpu(planes),
        color: VideoColor {
            matrix: YCbCrMatrix::Bt709,
            range: YCbCrRange::Limited,
        },
    }
}

struct VideoSurfaceExample {
    frame: VideoSurface,
}

impl Render for VideoSurfaceExample {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(0x404040))
            // Fill stretches the frame to the window's width, so each bar sits above its quad.
            .child(
                surface(self.frame.clone())
                    .object_fit(ObjectFit::Fill)
                    .w_full()
                    .flex_1(),
            )
            .child(
                div()
                    .flex()
                    .flex_none()
                    .h(px(60.))
                    .children(BARS.map(|color| div().flex_1().h_full().bg(rgb(color)))),
            )
    }
}

fn run_example() {
    application().run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(640.), px(420.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            |_, cx| {
                cx.new(|_| VideoSurfaceExample {
                    frame: color_bars(),
                })
            },
        )
        .detach_and_log_err(cx);
        cx.activate(true);
    });
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    run_example();
}

#[cfg(target_family = "wasm")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn start() {
    gpui_platform::web_init();
    run_example();
}
