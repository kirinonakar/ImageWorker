use super::*;

impl Studio {
    pub(super) fn preview(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        if let Some(editor) = &self.model_editor {
            return self.model_panel(editor, cx);
        }
        if let Some(report) = &self.diagnostics {
            return self.diagnostic_panel(report, cx);
        }
        if self.mcp_open {
            return self.mcp_panel(cx);
        }
        let area = self.area.clone();
        let weak = cx.weak_entity();
        let probe = canvas(
            move |b, window, _| {
                let next = (f32::from(b.size.width), f32::from(b.size.height));
                if next.0 > 0. && next.1 > 0. && area.get() != next {
                    area.set(next);
                    window.on_next_frame(move |_, cx| {
                        if let Some(entity) = weak.upgrade() {
                            entity.update(cx, |_, cx| cx.notify());
                        }
                    });
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .inset_0()
        .size_full();
        let mut panel = column()
            .relative()
            .flex_1()
            .min_h_0()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .child(probe);
        let path = if self.source {
            self.source_video.as_ref().or(self.input.as_ref())
        } else {
            self.result.as_ref()
        };
        let Some(path) = path else {
            return panel.child(
                column()
                    .items_center()
                    .gap(px(15.))
                    .child(
                        div()
                            .relative()
                            .size(px(86.))
                            .child(
                                div()
                                    .absolute()
                                    .size(px(62.))
                                    .border_2()
                                    .rounded(px(14.))
                                    .border_color(rgb(0x435362))
                                    .top(px(5.))
                                    .left(px(4.)),
                            )
                            .child(
                                row()
                                    .absolute()
                                    .justify_center()
                                    .size(px(62.))
                                    .rounded(px(14.))
                                    .top(px(20.))
                                    .left(px(19.))
                                    .border_2()
                                    .border_color(rgb(ACCENT))
                                    .text_color(rgb(ACCENT))
                                    .text_size(px(30.))
                                    .bg(rgb(0x14263a))
                                    .child("✦"),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(19.))
                            .child(t("새 이미지 만들기", "Create a new image")),
                    )
                    .child(label(t(
                        "아래에 프롬프트를 입력하거나 이미지나 동영상을 열어 주세요.",
                        "Type a prompt below or open an image or video.",
                    )))
                    .child(
                        button("open-center", t("이미지·동영상 열기", "Open image or video"), false)
                            .on_click(cx.listener(|s, _, _, cx| s.open(false, cx))),
                    ),
            );
        };
        // 레이아웃이 확정된 미리보기 패널의 실제 크기를 쓴다. 측정 전에는 추정값으로 대체한다.
        let (w, h) = match self.area.get() {
            (w, h) if w > 0. && h > 0. => (w, h),
            _ => {
                let viewport = window.viewport_size();
                (
                    (f32::from(viewport.width) - 406.).max(100.),
                    (f32::from(viewport.height)
                        - if self.history.is_empty() { 365. } else { 425. })
                    .max(80.),
                )
            }
        };
        if self.active_video().is_some() {
            return panel.child(self.player_view(path, w, h, cx));
        }
        if self.showing_references() {
            let mut paths = Vec::with_capacity(1 + self.refs.len());
            paths.push(path.clone());
            paths.extend(self.refs.iter().cloned());
            return panel.child(self.reference_gallery(&paths, w, h));
        }
        // 브러시를 켜도 이미지 영역 크기는 그대로 두고 조절 막대와 마스크를 위에 겹쳐 보여 준다.
        // 두 오버레이는 손잡이를 끌어 미리보기 안에서 위치를 옮길 수 있다.
        panel = panel.child(self.viewer(path, w, h, cx));
        let editing = self.active_brush().is_some();
        let show_restore_mask =
            self.brush.is_some() && !self.video_result && !(self.source && self.painting);
        if editing || show_restore_mask {
            let brush_pos = self.panel_position(0, (w, h));
            let mask_pos = self.panel_position(1, (w, h));
            let brush_size = self.brush_panel_size.clone();
            let mask_size = self.mask_panel_size.clone();
            let mask_dragging = self.overlay_drag.is_some_and(|(which, ..)| which == 1);
            panel = panel
                .when(show_restore_mask, |panel| {
                    panel.child(
                        div()
                            .id("mask-overlay")
                            .absolute()
                            .left(px(mask_pos.0))
                            .top(px(mask_pos.1))
                            .cursor(if mask_dragging {
                                CursorStyle::ClosedHand
                            } else {
                                CursorStyle::OpenHand
                            })
                            .occlude()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                                    s.begin_panel_drag(1, e.position);
                                    cx.stop_propagation();
                                    cx.notify()
                                }),
                            )
                            .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                                if s.drag_overlay_pointer(e.position, e.pressed_button) {
                                    cx.notify()
                                }
                            }))
                            .on_mouse_up(
                                MouseButton::Left,
                                cx.listener(|s, _, _, cx| {
                                    if s.end_overlay_pointer() {
                                        cx.notify()
                                    }
                                }),
                            )
                            .child(
                                canvas(
                                    move |b, _, _| {
                                        mask_size.set((
                                            f32::from(b.size.width),
                                            f32::from(b.size.height),
                                        ))
                                    },
                                    |_, _, _, _| {},
                                )
                                .absolute()
                                .inset_0()
                                .size_full(),
                            )
                            .child(self.mask_panel()),
                    )
                })
                .when(editing, |panel| {
                    panel.child(
                        div()
                            .id("brush-overlay")
                            .absolute()
                            .left(px(brush_pos.0))
                            .top(px(brush_pos.1))
                            .p(px(6.))
                            .rounded(px(9.))
                            .bg(rgb(PANEL))
                            .border_1()
                            .border_color(rgb(BORDER))
                            .occlude()
                            .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                                if s.drag_overlay_pointer(e.position, e.pressed_button) {
                                    cx.notify()
                                }
                            }))
                            .on_mouse_up(
                                MouseButton::Left,
                                cx.listener(|s, _, _, cx| {
                                    if s.end_overlay_pointer() {
                                        cx.notify()
                                    }
                                }),
                            )
                            .child(
                                canvas(
                                    move |b, _, _| {
                                        brush_size.set((
                                            f32::from(b.size.width),
                                            f32::from(b.size.height),
                                        ))
                                    },
                                    |_, _, _, _| {},
                                )
                                .absolute()
                                .inset_0()
                                .size_full(),
                            )
                            .child(self.brush_bar(cx)),
                    )
                });
        }
        panel
    }
    /// 선택한 레퍼런스 이미지를 영역 크기에 맞춰 한 화면에 모두 표시한다.
    fn reference_gallery(&self, paths: &[PathBuf], w: f32, h: f32) -> Div {
        let cols = if paths.len() <= 1 {
            1
        } else if paths.len() <= 4 {
            2
        } else {
            3
        };
        let rows = paths.len().div_ceil(cols).max(1);
        let gap = 10.;
        let grid_h = (h - gap * rows.saturating_sub(1) as f32).max(1.);
        let cell_w = ((w - gap * cols.saturating_sub(1) as f32) / cols as f32).max(1.);
        let cell_h = (grid_h / rows as f32).max(1.);
        let caption = 18_f32.min((cell_h - 5.).max(0.));
        let image_h = (cell_h - caption - 4.).max(1.);
        let radius = 8_f32;
        let border = 1_f32;
        let mut grid = column().w_full().gap(px(gap));
        let endpoints = self.accepts_end_frame();
        for (row_index, chunk) in paths.chunks(cols).enumerate() {
            let mut line = row().w_full().h(px(cell_h)).flex_none().gap(px(gap));
            for (column_index, path) in chunk.iter().enumerate() {
                let frame = self
                    .source_paint
                    .as_ref()
                    .filter(|_| self.input.as_ref() == Some(path))
                    .map(|paint| paint.frame.clone())
                    .or_else(|| self.animation_frame(path))
                    .or_else(|| {
                        self.source_frame
                            .as_ref()
                            .filter(|(p, _)| p == path)
                            .map(|(_, frame)| frame.clone())
                    });
                let dims = self.preview_size(path);
                let (iw, ih) = dims.as_ref().map(|(w, h)| (*w, *h)).unwrap_or((1, 1));
                let size = dims.map(|(w, h)| format!("{w} × {h}")).unwrap_or_default();
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let title = if endpoints {
                    let role = if row_index == 0 && column_index == 0 {
                        t("첫 프레임", "First frame")
                    } else {
                        t("마지막 프레임", "Last frame")
                    };
                    format!("{role}  ·  {name}  ·  {size}")
                } else {
                    format!("{name}  ·  {size}")
                };
                let inner_w = cell_w - 2. * border;
                let inner_h = image_h - 2. * border;
                let scale = (inner_w / iw as f32).min(inner_h / ih as f32);
                let draw_w = (iw as f32 * scale.max(0.)).max(1.);
                let draw_h = (ih as f32 * scale.max(0.)).max(1.);
                // GPUI clips children to a rectangle. Keep inset images square when clear of the corners.
                let inset = (inner_w - draw_w).max(inner_h - draw_h).max(0.) / 2.;
                let image_radius = (radius - border - inset).max(0.);
                let image = match frame {
                    Some(frame) => img(frame),
                    None => img(path.clone()),
                };
                line = line.child(
                    column()
                        .w(px(cell_w))
                        .h(px(cell_h))
                        .flex_none()
                        .gap(px(4.))
                        .child(
                            div()
                                .w_full()
                                .h(px(image_h))
                                .flex()
                                .items_center()
                                .justify_center()
                                .overflow_hidden()
                                .rounded(px(radius))
                                .border(px(border))
                                .border_color(rgb(BORDER))
                                .bg(rgb(PANEL))
                                .child(
                                    image
                                        .w(px(draw_w))
                                        .h(px(draw_h))
                                        .rounded(px(image_radius))
                                        .object_fit(ObjectFit::Contain),
                                ),
                        )
                        .child(
                            label(title)
                                .h(px(caption))
                                .w_full()
                                .truncate(),
                        ),
                );
            }
            grid = grid.child(line);
        }
        grid
    }
}

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn reference_gallery_corners() -> Result<()> {
    use gpui_renderer_wgpu::WgpuHeadlessRenderer;

    struct Gallery(Entity<Studio>);
    impl Render for Gallery {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            // Two 100px square panels with a 10px gap and 22px for captions.
            let paths = ["square.png".into(), "square.png".into()];
            self.0.read(cx).reference_gallery(&paths, 210., 122.)
        }
    }

    let mut app = HeadlessAppContext::with_platform(
        gpui_platform::current_platform(true).text_system(),
        Arc::new(()),
        || Ok(Some(Box::new(WgpuHeadlessRenderer::new()?))),
    );
    let handle = app.open_window(size(px(210.), px(122.)), |_, cx| {
        let studio = cx.new(|cx| {
            let mut s = Studio::new(cx);
            s.events.close();
            let pixels = image::RgbaImage::from_pixel(98, 98, image::Rgba([255; 4]));
            let frame = Arc::new(RenderImage::new(vec![image::Frame::new(pixels)]));
            s.source_frame = Some(("square.png".into(), frame));
            s
        });
        cx.new(|_| Gallery(studio))
    })?;
    app.run_until_parked();
    let image = app.capture_screenshot(handle.into())?;
    let scale = image.width() as f32 / 210.;
    let at = |x: f32, y: f32| image.get_pixel((x * scale) as u32, (y * scale) as u32);
    for left in [0., 110.] {
        assert!(at(left + 50., 50.)[0] > 240);
        for x in [1.5, 98.5] {
            for y in [1.5, 98.5] {
                assert!(at(left + x, y)[0] < 180, "image leaked at {left}+{x},{y}");
            }
        }
    }
    Ok(())
}
