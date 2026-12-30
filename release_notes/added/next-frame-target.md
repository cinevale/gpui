gpui: Add `Window::next_frame_target`, when the platform expects the frame
being drawn to reach the display, so video and animation can pick content for
that time. X11 and Wayland report it; macOS, Windows, iOS, the web and headless
return `None` for now. Custom platforms that build `RequestFrameOptions` with
every field must set the new `present_target` field (`None` if they can't say).
