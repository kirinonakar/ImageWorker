use super::*;

pub(super) const PREVIEW_PADDING: f32 = 18.;

fn apply_dark_titlebar() -> bool {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn FindWindowW(class: *const u16, title: *const u16) -> isize;
    }
    #[link(name = "dwmapi")]
    unsafe extern "system" {
        fn DwmSetWindowAttribute(
            hwnd: isize,
            attr: u32,
            value: *const core::ffi::c_void,
            size: u32,
        ) -> i32;
    }
    let title: Vec<u16> = "ImageWorker"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let hwnd = unsafe { FindWindowW(std::ptr::null(), title.as_ptr()) };
    if hwnd == 0 {
        return false;
    }
    // DWMWA_USE_IMMERSIVE_DARK_MODE first, then caption colours matching the panel.
    let on: i32 = 1;
    let caption: u32 = 0x2a201a;
    let border: u32 = 0x473830;
    let text: u32 = 0xf7eee9;
    unsafe {
        DwmSetWindowAttribute(hwnd, 20, (&on as *const i32).cast(), 4);
        DwmSetWindowAttribute(hwnd, 35, (&caption as *const u32).cast(), 4);
        DwmSetWindowAttribute(hwnd, 34, (&border as *const u32).cast(), 4);
        DwmSetWindowAttribute(hwnd, 36, (&text as *const u32).cast(), 4);
    }
    true
}

impl Studio {
    fn window_content(&self, cx: &mut Context<Self>) -> Div {
        column()
            // Keep shortcut focus mounted when a temporary list is dismissed.
            .track_focus(&self.window_focus)
            .gap_0()
            .size_full()
            .relative()
            .font_family(FONT)
            .text_size(px(14.))
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .on_drop(cx.listener(|s, paths: &ExternalPaths, _, cx| {
                // GPUI submits external file drops with empty modifiers.
                use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_CONTROL};
                let append = unsafe { GetAsyncKeyState(VK_CONTROL as i32) < 0 };
                s.open_files(paths.paths(), append, cx)
            }))
            .capture_key_down(cx.listener(|s, event: &KeyDownEvent, window, cx| {
                if event.keystroke.key == "escape" && s.open_choice == Some(toolbar::MORE) {
                    s.open_choice = None;
                    s.window_focus.focus(window, cx);
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                if s.recent_open || s.prompt_list.is_some() {
                    cx.stop_propagation();
                    if event.keystroke.key == "escape" {
                        s.recent_open = false;
                        s.prompt_list = None;
                        s.prompt.read(cx).focus.clone().focus(window, cx);
                        cx.notify();
                    }
                    return;
                }
                if event.keystroke.key == "escape"
                    && matches!(
                        s.page,
                        Page::Models | Page::Workflows | Page::Loras
                            | Page::Upscalers | Page::VideoUpscalers
                    )
                    && !s.settings_open
                    && !s.about_open
                {
                    cx.stop_propagation();
                    s.close_picker(cx);
                    return;
                }
                if event.keystroke.key == "enter" && event.keystroke.modifiers.control {
                    cx.stop_propagation();
                    let result = if s.busy { s.enqueue(cx) } else { s.run(cx) };
                    if let Err(e) = result {
                        s.fail(e)
                    }
                    cx.notify();
                }
            }))
            .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                if s.seek_drag.is_some() {
                    s.drag_seek(e.position, e.pressed_button != Some(MouseButton::Left), cx);
                    return;
                }
                if s.active_brush().is_some() && s.overlay_drag.is_none() {
                    let hover = s
                        .bounds
                        .get()
                        .contains(&e.position)
                        .then(|| s.point(e.position));
                    if s.brush_hover != hover {
                        s.brush_hover = hover;
                        cx.notify()
                    }
                }
                if let Some(which) = s.brush_slider {
                    s.brush_slide(which, e.position);
                    cx.notify()
                } else if s.zoom_drag {
                    s.zoom_slider(e.position);
                    cx.notify()
                } else if let Some((axis, start, center)) = s.scroll_drag {
                    s.drag_scrollbar(axis, start, center, e.position);
                    cx.notify()
                } else if s.overlay_drag.is_some() {
                    if e.pressed_button == Some(MouseButton::Left) {
                        s.drag_panel(e.position);
                    } else {
                        s.overlay_drag = None;
                    }
                    cx.notify()
                } else if let Some((start, center)) = s.pan {
                    let b = s.bounds.get();
                    let (sw, sh) = (
                        f32::from(b.size.width).max(1.),
                        f32::from(b.size.height).max(1.),
                    );
                    s.center = (
                        center.0 - f32::from(e.position.x - start.x) / sw,
                        center.1 - f32::from(e.position.y - start.y) / sh,
                    );
                    s.clamp_view();
                    cx.notify()
                } else if s.active_brush().is_some_and(BrushState::drawing) {
                    // 창 밖에서 버튼을 떼면 mouse_up이 오지 않을 수 있어 이동 이벤트로 확인한다.
                    if e.pressed_button == Some(MouseButton::Left) {
                        s.brush_move(e.position);
                    } else {
                        s.brush_end();
                    }
                    cx.notify()
                } else if s.start.is_some() {
                    s.drag(e.position);
                    cx.notify()
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|s, e: &MouseUpEvent, _, cx| {
                    if s.seek_drag.is_some() {
                        s.drag_seek(e.position, true, cx);
                        return;
                    }
                    if s.zoom_drag {
                        s.zoom_drag = false;
                        cx.notify()
                    }
                    if s.overlay_drag.take().is_some() {
                        cx.notify()
                    }
                    if s.scroll_drag.take().is_some() {
                        cx.notify()
                    }
                    if s.brush_slider.take().is_some() {
                        cx.notify()
                    }
                    if s.active_brush().is_some_and(BrushState::drawing) {
                        if s.box_active() { s.brush_move(e.position); }
                        s.brush_end();
                        cx.notify()
                    }
                    if s.start.is_some() {
                        s.drag(e.position);
                        s.start = None;
                        if s.region.is_some_and(|r| r[2] < 0.002 || r[3] < 0.002) {
                            s.region = None
                        } else if s.region.is_some() {
                            // 숨겨 둔 프레임도 다시 선택하면 보여 준다.
                            s.frame_show = true
                        }
                        cx.notify()
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Right,
                cx.listener(|s, _, _, cx| {
                    if s.pan.is_some() {
                        s.pan = None;
                        cx.notify()
                    }
                }),
            )
    }

    pub(super) fn status_text(&self) -> String {
        if let Some(job) = &self.generation && !self.error {
            return format!("{}   ·   {}", job.stage_number(), self.status);
        }
        if !self.error
            && let Some(info) = self.video_info
            && let Some(name) = self.active_video().and_then(|path| path.file_name())
            && self.status.ends_with(name.to_string_lossy().as_ref())
        {
            let frames = match self.video_frames {
                Some(count) => count.to_string(),
                None if info.duration > 0. => format!("~{:.0}", (info.duration * info.fps).max(1.)),
                None => "–".into(),
            };
            let duration = if info.duration > 0. { format!("{:.3}", info.duration) } else { "–".into() };
            let timing = tr!("{}프레임   ·   {}초", "{} frames   ·   {}s", frames, duration);
            return format!(
                "{}   ·   {} × {} ({}MP)   ·   {} fps   ·   {}",
                self.status, info.width, info.height, mp_text(info.width, info.height),
                fmt_num(info.fps), timing
            );
        }
        self.status.clone()
    }

    // Keep progress inline so the status bar stays one row tall.
    fn status_bar(&self) -> Div {
        row()
            .justify_between()
            .gap_0()
            .items_center()
            .child(
                label(self.status_text())
                    .flex_1()
                    .min_w_0()
                    .text_color(rgb(if self.error { 0xff927e } else { SOFT }))
                    .max_h(px(48.))
                    .overflow_hidden(),
            )
            .when_some(self.percent(), |d, percent| {
                d.child(
                    row()
                        .gap(px(6.))
                        .flex_none()
                        .child(
                            div()
                                .w(px(140.))
                                .h(px(5.))
                                .rounded(px(3.))
                                .bg(rgb(0x293240))
                                .child(
                                    div()
                                        .h_full()
                                        .w(relative(percent / 100.))
                                        .rounded(px(3.))
                                        .bg(rgb(ACCENT)),
                                ),
                        )
                        .child(
                            div()
                                .flex_none()
                                .w(px(40.))
                                .text_size(px(11.))
                                .text_color(rgb(ACCENT))
                                .whitespace_nowrap()
                                .child(self.percent_label(percent)),
                        ),
                )
            })
            // 시간 문구 길이가 변해도 진행률 바 위치가 흔들리지 않게 폭을 고정한다.
            .when_some(self.timing(), |d, timing| {
                d.child(
                    row()
                        .flex_none()
                        .min_w(px(if english() { 356. } else { 300. }))
                        .justify_end()
                        .child(label(timing).whitespace_nowrap()),
                )
            })
    }
}
impl Render for Studio {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if !self.title_dark {
            self.title_dark = apply_dark_titlebar();
        }
        let settings = if self.settings_open {
            Some(self.settings_menu(cx))
        } else {
            None
        };
        let about = if self.about_open {
            Some(self.about_overlay(cx))
        } else {
            None
        };
        self.window_content(cx)
            .child(self.header(cx))
            .child(
                row()
                    .gap_0()
                    .flex_1()
                    .min_h_0()
                    .child(self.sidebar(cx))
                    .child(
                        column()
                            .p(px(PREVIEW_PADDING))
                            .h_full()
                            .flex_1()
                            .min_w_0()
                            .child(self.toolbar(window, cx))
                            .child(label(self.preview_note()).truncate())
                            .child(self.preview(window, cx))
                            .when(!self.history.is_empty(), |c| {
                                c.child(self.history_strip(cx))
                            })
                            .child(self.footer(window, cx))
                            .child(self.status_bar()),
                    ),
            )
            .when(self.recent_open, |d| d.child(self.recent_overlay(cx)))
            .when_some(self.prompt_list, |d, list| d.child(self.prompt_overlay(list, cx)))
            .when_some(settings, |d, overlay| d.child(overlay))
            .when_some(about, |d, overlay| d.child(overlay))
    }
}
