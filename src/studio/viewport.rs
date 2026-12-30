use super::*;

const ZOOM_BUTTON: f32 = 30.;
const ZOOM_BUTTON_GAP: f32 = 4.;
const ZOOM_TRACK: f32 = 150.;
const ZOOM_RESET: f32 = 58.;
const ZOOM_GAP: f32 = 6.;
pub(super) const ZOOM_WIDTH: f32 =
    2. * ZOOM_BUTTON + ZOOM_BUTTON_GAP + ZOOM_TRACK + ZOOM_RESET + 2. * ZOOM_GAP;

const MIN_ZOOM: f32 = 0.1;
const MAX_ZOOM: f32 = 16.;
/// 배율을 슬라이더 위치(0~1)로, 또는 그 반대로 바꾼다(로그 스케일).
fn zoom_fraction(zoom: f32) -> f32 {
    (zoom.clamp(MIN_ZOOM, MAX_ZOOM) / MIN_ZOOM).ln() / (MAX_ZOOM / MIN_ZOOM).ln()
}
fn zoom_from_fraction(f: f32) -> f32 {
    MIN_ZOOM * (MAX_ZOOM / MIN_ZOOM).powf(f.clamp(0., 1.))
}
/// 막대 트랙 위 썸의 시작 위치와 길이. 확대하지 않아 스크롤할 내용이 없으면 None.
fn scroll_thumb(track: f32, view: f32, content: f32, offset: f32) -> Option<(f32, f32)> {
    if track <= 0. || content <= view {
        return None;
    }
    let len = (track * view / content).clamp(24., track);
    let travel = track - len;
    let progress = if travel <= 0. {
        0.
    } else {
        (offset / (content - view)).clamp(0., 1.)
    };
    Some((progress * travel, len))
}

impl Studio {
    /// 확대 배율과 중심을 표시 영역 안으로 맞춘다.
    pub(super) fn clamp_view(&mut self) {
        self.zoom = self.zoom.clamp(MIN_ZOOM, MAX_ZOOM);
        let (vw, vh) = self.area.get();
        let (pw, ph) = self.fit.get();
        let (sw, sh) = (pw * self.zoom, ph * self.zoom);
        let half_x = if sw > vw && sw > 0. {
            vw / 2. / sw
        } else {
            0.5
        };
        let half_y = if sh > vh && sh > 0. {
            vh / 2. / sh
        } else {
            0.5
        };
        self.center = (
            self.center.0.clamp(half_x, 1. - half_x),
            self.center.1.clamp(half_y, 1. - half_y),
        );
    }
    /// 배율을 한 단계 확대/축소한다.
    fn zoom_by(&mut self, factor: f32) {
        self.zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        self.clamp_view();
    }
    /// 슬라이더 위치로 확대 배율을 정한다.
    pub(super) fn zoom_slider(&mut self, pos: Point<Pixels>) {
        let b = self.zoom_track.get();
        let width = f32::from(b.size.width);
        if width <= 0. {
            return;
        }
        let f = (f32::from(pos.x - b.origin.x) / width).clamp(0., 1.);
        self.zoom = zoom_from_fraction(f);
        self.clamp_view();
    }
    /// 커서 위치를 기준으로 이미지를 확대/축소한다.
    fn zoom_at(&mut self, pos: Point<Pixels>, delta: f32) {
        let next = (self.zoom * (delta * 0.0015).exp()).clamp(0.1, 16.);
        let factor = next / self.zoom;
        if (factor - 1.).abs() < f32::EPSILON {
            return;
        }
        let b = self.bounds.get();
        let (sw, sh) = (f32::from(b.size.width), f32::from(b.size.height));
        self.zoom = next;
        if sw > 0. && sh > 0. {
            let cursor = (f32::from(pos.x), f32::from(pos.y));
            let origin = (f32::from(b.origin.x), f32::from(b.origin.y));
            let (px, py) = ((cursor.0 - origin.0) / sw, (cursor.1 - origin.1) / sh);
            let view = (origin.0 + self.center.0 * sw, origin.1 + self.center.1 * sh);
            self.center = (
                px - (cursor.0 - view.0) / (sw * factor),
                py - (cursor.1 - view.1) / (sh * factor),
            );
        }
        self.clamp_view();
    }
    /// 확대/축소와 이동을 초기 상태로 되돌린다.
    pub(super) fn reset_view(&mut self) {
        self.zoom = 1.;
        self.center = (0.5, 0.5);
        self.pan = None;
        self.scroll_drag = None;
    }
    fn start_pan(&mut self, pos: Point<Pixels>) {
        self.pan = Some((pos, self.center));
        self.scroll_drag = None;
        self.start = None;
    }
    /// 스크롤 막대 썸을 끌어 확대된 이미지를 이동한다. 썸이 커서를 따라가도록 이동량을 환산한다.
    pub(super) fn drag_scrollbar(
        &mut self,
        axis: u8,
        start: Point<Pixels>,
        from: (f32, f32),
        pointer: Point<Pixels>,
    ) {
        let (vw, vh) = self.area.get();
        let b = self.bounds.get();
        let (sw, sh) = (f32::from(b.size.width), f32::from(b.size.height));
        let (view, content, track, delta) = if axis == 0 {
            (vw, sw, (vw - 4.).max(0.), f32::from(pointer.x - start.x))
        } else {
            (vh, sh, (vh - 4.).max(0.), f32::from(pointer.y - start.y))
        };
        if track <= 0. || content <= view || content <= 0. {
            return;
        }
        let len = (track * view / content).clamp(24., track);
        let travel = track - len;
        if travel <= 0. {
            return;
        }
        let shift = delta * (content - view) / (travel * content);
        self.center = if axis == 0 {
            (from.0 + shift, from.1)
        } else {
            (from.0, from.1 + shift)
        };
        self.clamp_view();
    }
    pub(super) fn point(&self, pos: Point<Pixels>) -> (f32, f32) {
        let b = self.bounds.get();
        (
            ((pos.x - b.origin.x) / b.size.width).clamp(0., 1.),
            ((pos.y - b.origin.y) / b.size.height).clamp(0., 1.),
        )
    }
    pub(super) fn drag(&mut self, pos: Point<Pixels>) {
        if let Some((x, y)) = self.start {
            let (a, b) = self.point(pos);
            self.region = Some([a.min(x), b.min(y), (a - x).abs(), (b - y).abs()]);
        }
    }
    /// 측정한 오버레이 크기. 아직 측정 전이면 0이다.
    fn panel_size(&self, which: u8) -> (f32, f32) {
        let size = if which == 0 {
            self.brush_panel_size.get()
        } else {
            self.mask_panel_size.get()
        };
        if size.0 > 0. && size.1 > 0. {
            size
        } else {
            (0., 0.)
        }
    }
    /// 오버레이 왼쪽 위 위치를 미리보기 안으로 제한한다.
    fn clamp_panel(&self, which: u8, pos: (f32, f32), area: (f32, f32)) -> (f32, f32) {
        let (pw, ph) = self.panel_size(which);
        let max_x = (area.0 - pw).max(0.);
        let max_y = (area.1 - ph).max(0.);
        (pos.0.clamp(0., max_x), pos.1.clamp(0., max_y))
    }
    /// 저장된 위치가 없으면 브러시는 왼쪽 위, 마스크는 오른쪽 위에 둔다.
    pub(super) fn panel_position(&self, which: u8, area: (f32, f32)) -> (f32, f32) {
        let raw = if which == 0 {
            self.brush_pos.unwrap_or((8., 8.))
        } else {
            let width = self.panel_size(1).0;
            let width = if width > 0. { width } else { MASK_PANEL };
            self.mask_pos
                .unwrap_or(((area.0 - width - 10.).max(0.), 58.))
        };
        self.clamp_panel(which, raw, area)
    }
    /// 미리보기 오버레이 끌기를 시작한다.
    pub(super) fn begin_panel_drag(&mut self, which: u8, pos: Point<Pixels>) {
        let area = self.area.get();
        let from = self.panel_position(which, area);
        if which == 0 {
            self.brush_pos = Some(from);
        } else {
            self.mask_pos = Some(from);
        }
        self.overlay_drag = Some((which, pos, from));
        self.brush_slider = None;
        self.zoom_drag = false;
        self.pan = None;
        self.start = None;
        self.scroll_drag = None;
    }
    /// 끄는 동안의 커서 이동량만큼 오버레이를 옮긴다.
    pub(super) fn drag_panel(&mut self, pos: Point<Pixels>) {
        let Some((which, start, from)) = self.overlay_drag else {
            return;
        };
        let moved = (
            from.0 + f32::from(pos.x - start.x),
            from.1 + f32::from(pos.y - start.y),
        );
        let next = self.clamp_panel(which, moved, self.area.get());
        if which == 0 {
            self.brush_pos = Some(next);
        } else {
            self.mask_pos = Some(next);
        }
    }
    /// 오버레이 위에서도 진행 중인 슬라이더·패널 드래그를 이어 간다.
    pub(super) fn drag_overlay_pointer(
        &mut self,
        pos: Point<Pixels>,
        pressed: Option<MouseButton>,
    ) -> bool {
        if let Some(which) = self.brush_slider {
            self.brush_slide(which, pos);
            true
        } else if self.overlay_drag.is_some() {
            if pressed == Some(MouseButton::Left) {
                self.drag_panel(pos);
            } else {
                self.overlay_drag = None;
            }
            true
        } else {
            false
        }
    }
    /// 오버레이 위에서 왼쪽 버튼을 떼면 진행 중인 드래그를 끝낸다.
    pub(super) fn end_overlay_pointer(&mut self) -> bool {
        let mut changed = false;
        if self.overlay_drag.take().is_some() {
            changed = true;
        }
        if self.brush_slider.take().is_some() {
            changed = true;
        }
        changed
    }

    /// 이미지 표시 영역. w×h 전체를 뷰포트로 쓰고 그 안에 배율을 적용한 이미지를 배치한다.
    pub(super) fn viewer(
        &self,
        path: &PathBuf,
        w: f32,
        h: f32,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let ratio = self.preview_size(path)
            .map(|(x, y)| x as f32 / y as f32)
            .unwrap_or(1.);
        let (pw, ph) = (w.min(h * ratio), h.min(w / ratio));
        self.fit.set((pw, ph));
        let bounds = self.bounds.clone();
        let image_mode = !self.cat.models.get(self.current).is_some_and(Model::video);
        let region_mode = self.source && image_mode && !self.painting;
        let zoom = self.zoom.clamp(MIN_ZOOM, MAX_ZOOM);
        let (sw, sh) = (pw * zoom, ph * zoom);
        let half_x = if sw > w && sw > 0. { w / 2. / sw } else { 0.5 };
        let half_y = if sh > h && sh > 0. { h / 2. / sh } else { 0.5 };
        let center = (
            self.center.0.clamp(half_x, 1. - half_x),
            self.center.1.clamp(half_y, 1. - half_y),
        );
        // 브러시를 쓰는 동안에는 합성한 메모리 이미지를 보여 준다.
        let brush = self.active_brush().map(|b| b.frame.clone());
        // Closing the source brush returns to crop/pan without hiding the paint.
        let display = brush
            .clone()
            .or_else(|| {
                self.source_paint
                    .as_ref()
                    .filter(|p| self.source && p.stroke_count() > 0)
                    .map(|p| p.frame.clone())
            })
            .or_else(|| self.animation_frame(path))
            .or_else(|| {
                self.source_frame
                    .as_ref()
                    .filter(|(p, _)| p == path)
                    .map(|(_, frame)| frame.clone())
            });
        let mut surface = div()
            .id("surface")
            .absolute()
            .left(px(w / 2. - center.0 * sw))
            .top(px(h / 2. - center.1 * sh))
            .w(px(sw))
            .h(px(sh))
            .child(match display {
                Some(frame) => img(frame)
                    .size_full()
                    .object_fit(ObjectFit::Fill)
                    .into_any_element(),
                None if media::is_avif(path) || self.loading_animation(path) => div().into_any_element(),
                None => img(path.clone())
                    .size_full()
                    .object_fit(ObjectFit::Fill)
                    .into_any_element(),
            })
            .child(
                canvas(move |b, _, _| bounds.set(b), |_, _, _, _| {})
                    .absolute()
                    .inset_0()
                    .size_full(),
            );
        if let Some(brush) = self.active_brush()
            && let Some((strips, opacity)) = brush.box_preview()
        {
            let (iw, ih) = brush.size();
            for [x, y, width, height] in strips {
                surface = surface.child(div().absolute()
                    .left(px(x as f32 * sw / iw)).top(px(y as f32 * sh / ih))
                    .w(px(width as f32 * sw / iw)).h(px(height as f32 * sh / ih))
                    .bg(rgb(0xff0000)).opacity(opacity));
            }
        }
        // 선택한 영역 프레임은 원본과 결과 화면 모두에 표시한다.
        if self.frame_show
            && image_mode
            && let Some([x, y, a, b]) = self.region
        {
            surface = surface.child(
                div()
                    .absolute()
                    .left(px(sw * x))
                    .top(px(sh * y))
                    .w(px(a * sw))
                    .h(px(b * sh))
                    .border_2()
                    .border_color(rgb(ACCENT))
                    .bg(rgba(0x4da3ff33)),
            );
        }
        // 브러시 크기를 반투명 원으로 보여 준다.
        if brush.is_some() && !self.box_active()
            && let Some((hx, hy)) = self.brush_hover
        {
            let (iw, _) = self.active_brush().map_or((1., 1.), |b| b.size());
            let radius = (self.brush_radius() * sw / iw.max(1.)).max(2.);
            surface = surface.child(
                div()
                    .absolute()
                    .left(px(hx * sw - radius))
                    .top(px(hy * sh - radius))
                    .w(px(radius * 2.))
                    .h(px(radius * 2.))
                    .rounded(px(radius))
                    .border_1()
                    .border_color(rgba(0xffffff99))
                    .bg(rgba(0xffffff22)),
            );
        }
        let cursor = if self.pan.is_some() {
            CursorStyle::ClosedHand
        } else if brush.is_some() || region_mode {
            CursorStyle::Crosshair
        } else if zoom > 1. {
            CursorStyle::OpenHand
        } else {
            CursorStyle::Arrow
        };
        let mut viewport = div()
            .id("viewport")
            .relative()
            .flex_none()
            .w(px(w))
            .h(px(h))
            .overflow_hidden()
            .cursor(cursor)
            .on_scroll(cx.listener(|s, e: &ScrollEvent, _, cx| {
                let delta = match e.delta {
                    ScrollDelta::Pixels(p) => f32::from(p.y),
                    ScrollDelta::Lines(p) => p.y * 40.,
                };
                s.zoom_at(e.position, delta);
                cx.notify()
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                    s.start_pan(e.position);
                    cx.notify()
                }),
            )
            .child(surface);
        if region_mode {
            viewport = viewport.on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                    if !s.bounds.get().contains(&e.position) {
                        return;
                    }
                    s.start = Some(s.point(e.position));
                    s.pan = None;
                    s.scroll_drag = None;
                    s.region = None;
                    s.mask = None;
                    cx.notify()
                }),
            );
        }
        if brush.is_some() {
            viewport = viewport.on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                    s.brush_begin(e.position);
                    cx.notify()
                }),
            );
        }
        // 확대해 화면 밖으로 잘린 부분이 있으면 스크롤 막대를 그린다.
        let dragging = self.scroll_drag.map(|(axis, _, _)| axis);
        let bar = |axis: u8| {
            rgb(if dragging == Some(axis) {
                0x6f89a8
            } else {
                0x4a586e
            })
        };
        if let Some((pos, len)) = scroll_thumb(w - 4., w, sw, center.0 * sw - w / 2.) {
            viewport = viewport.child(
                div()
                    .id("hscrollbar")
                    .absolute()
                    .left(px(2. + pos))
                    .bottom(px(2.))
                    .w(px(len))
                    .h(px(8.))
                    .rounded(px(4.))
                    .bg(bar(0))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|s, e: &MouseDownEvent, _, cx| {
                            cx.stop_propagation();
                            s.scroll_drag = Some((0, e.position, s.center));
                            s.pan = None;
                            s.start = None;
                            cx.notify()
                        }),
                    ),
            );
        }
        if let Some((pos, len)) = scroll_thumb(h - 4., h, sh, center.1 * sh - h / 2.) {
            viewport = viewport.child(
                div()
                    .id("vscrollbar")
                    .absolute()
                    .top(px(2. + pos))
                    .right(px(2.))
                    .w(px(8.))
                    .h(px(len))
                    .rounded(px(4.))
                    .bg(bar(1))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|s, e: &MouseDownEvent, _, cx| {
                            cx.stop_propagation();
                            s.scroll_drag = Some((1, e.position, s.center));
                            s.pan = None;
                            s.start = None;
                            cx.notify()
                        }),
                    ),
            );
        }
        viewport
    }
    /// 확대/축소 단계 버튼.
    fn zoom_buttons(&self, cx: &mut Context<Self>) -> Div {
        row()
            .flex_none()
            .gap(px(ZOOM_BUTTON_GAP))
            .child(
                button("zoom-out", "−", false)
                    .w(px(ZOOM_BUTTON))
                    .px(px(0.))
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.zoom_by(1. / 1.25);
                        cx.notify()
                    })),
            )
            .child(
                button("zoom-in", "+", false)
                    .w(px(ZOOM_BUTTON))
                    .px(px(0.))
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.zoom_by(1.25);
                        cx.notify()
                    })),
            )
    }

    /// 슬라이더와 배율 표시. 슬라이더는 로그 스케일이다.
    pub(super) fn zoom_controls(&self, cx: &mut Context<Self>) -> Div {
        let zoom = self.zoom.clamp(MIN_ZOOM, MAX_ZOOM);
        let fraction = zoom_fraction(zoom);
        let track = self.zoom_track.clone();
        row()
            .flex_none()
            .gap(px(ZOOM_GAP))
            .child(self.zoom_buttons(cx))
            .child(
                div()
                    .id("zoom-track")
                    .relative()
                    .flex_none()
                    .w(px(ZOOM_TRACK))
                    .h(px(24.))
                    .cursor_pointer()
                    .child(
                        div()
                            .absolute()
                            .left_0()
                            .right_0()
                            .top(px(10.))
                            .h(px(4.))
                            .rounded(px(2.))
                            .bg(rgb(0x293240)),
                    )
                    .child(
                        div()
                            .absolute()
                            .left_0()
                            .top(px(10.))
                            .h(px(4.))
                            .w(relative(fraction))
                            .rounded(px(2.))
                            .bg(rgb(ACCENT)),
                    )
                    .child(
                        div()
                            .absolute()
                            .left(relative(fraction))
                            .top(px(5.))
                            .ml(px(-6.))
                            .size(px(12.))
                            .rounded(px(6.))
                            .bg(rgb(TEXT)),
                    )
                    .child(
                        canvas(move |b, _, _| track.set(b), |_, _, _, _| {})
                            .absolute()
                            .inset_0()
                            .size_full(),
                    )
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|s, e: &MouseDownEvent, _, cx| {
                            s.zoom_drag = true;
                            s.zoom_slider(e.position);
                            cx.notify()
                        }),
                    ),
            )
            .child(
                button(
                    "zoom-reset",
                    format!("{:.0}%", zoom * 100.),
                    (zoom - 1.).abs() > 0.001,
                )
                .w(px(ZOOM_RESET))
                .px(px(0.))
                .on_click(cx.listener(|s, _, _, cx| {
                    s.reset_view();
                    cx.notify()
                })),
            )
    }
}
