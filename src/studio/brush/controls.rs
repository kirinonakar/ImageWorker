use super::*;

fn brush_fraction(size: f32) -> f32 {
    (size.clamp(BRUSH_MIN, BRUSH_MAX) / BRUSH_MIN).ln() / (BRUSH_MAX / BRUSH_MIN).ln()
}
fn brush_icon(id: &'static str, glyph: &'static str, name: &'static str) -> Stateful<Div> {
    button(id, glyph, false)
        .role(Role::Button)
        .accessibility_id(id)
        .aria_label(name)
        .tooltip(tip(name))
        .font_family("Segoe MDL2 Assets")
        .text_size(px(16.))
        .w(px(34.))
        .px(px(0.))
}
/// 브러시 크기·불투명도 슬라이더. 확대 슬라이더와 같은 모양이다.
fn brush_slider(
    id: &'static str,
    fraction: f32,
    track: Rc<Cell<Bounds<Pixels>>>,
    which: u8,
    width: f32,
    cx: &mut Context<Studio>,
) -> Stateful<Div> {
    let f = fraction.clamp(0., 1.);
    div()
        .id(id)
        .relative()
        .flex_none()
        .w(px(width))
        .h(px(22.))
        .cursor_pointer()
        .child(
            div()
                .absolute()
                .left_0()
                .right_0()
                .top(px(9.))
                .h(px(4.))
                .rounded(px(2.))
                .bg(rgb(0x293240)),
        )
        .child(
            div()
                .absolute()
                .left_0()
                .top(px(9.))
                .h(px(4.))
                .w(relative(f))
                .rounded(px(2.))
                .bg(rgb(ACCENT)),
        )
        .child(
            div()
                .absolute()
                .left(relative(f))
                .top(px(4.))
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
            cx.listener(move |s, e: &MouseDownEvent, _, cx| {
                s.brush_slider = Some(which);
                s.brush_slide(which, e.position);
                cx.notify()
            }),
        )
}

impl Studio {
    fn source_tool_button(&self, tool: BrushTool, cx: &mut Context<Self>) -> Stateful<Div> {
        let is_box = tool == BrushTool::RedBox;
        let (id, name) = if is_box {
            (
                "paint-red-box",
                t("빨간 사각형 테두리", "Red rectangle outline"),
            )
        } else {
            ("paint-black", t("검은색 브러시", "Black brush"))
        };
        // Real color swatches, independent of the installed icon fonts.
        let swatch = if is_box {
            div()
                .w(px(17.))
                .h(px(13.))
                .border_2()
                .border_color(rgb(0xff4747))
        } else {
            div()
                .size(px(14.))
                .rounded_full()
                .bg(rgb(0))
                .border_1()
                .border_color(rgb(0xa9b2bf))
        };
        button(id, "", is_box == self.box_active())
            .role(Role::Button)
            .accessibility_id(id)
            .aria_label(name)
            .tooltip(tip(name))
            .gap_0()
            .w(px(30.))
            .px_0()
            .child(swatch)
            .on_click(cx.listener(move |s, _, _, cx| {
                if let Some(state) = s.source_paint.as_mut() {
                    state.end();
                    state.tool = tool;
                }
                cx.notify()
            }))
    }

    /// 브러시가 칠한 복원 마스크를 흑백 썸네일로 보여 준다. 흰색은 결과, 검정은 원본이다.
    /// 선택 영역이 있으면 그 부분만 잘라 보여 준다.
    /// 원본 이미지를 반투명하게 겹쳐 어느 부위인지 알아보기 쉽게 한다.
    pub(in crate::studio) fn mask_panel(&self) -> Div {
        let Some(brush) = &self.brush else {
            return div();
        };
        let (
            BrushImages::Restore {
                original_preview, ..
            },
            Some(mask_preview),
        ) = (&brush.images, &brush.mask_preview)
        else {
            return div();
        };
        let (mw, mh) = brush.size();
        let (box_w, box_h) = (MASK_PANEL - 24., 150.);
        let region = self.region.filter(|[_, _, w, h]| *w > 0.002 && *h > 0.002);
        let [rx, ry, rw, rh] = region.unwrap_or([0., 0., 1., 1.]);
        let ratio = (rw * mw / (rh * mh).max(1.)).clamp(0.05, 20.);
        let width = box_w.min(box_h * ratio);
        let height = width / ratio;
        // 전체 마스크를 영역보다 크게 그린 뒤 영역 밖을 잘라낸다.
        let (full_w, full_h) = (width / rw, height / rh);
        // 영역만 잘라 보여 준다. overlay를 켜면 원본을 반투명하게 겹친다.
        let crop = |overlay: bool| {
            let mut frame = div()
                .relative()
                .w(px(width))
                .h(px(height))
                .rounded(px(6.))
                .overflow_hidden()
                .child(
                    img(mask_preview.clone())
                        .absolute()
                        .left(px(-rx * full_w))
                        .top(px(-ry * full_h))
                        .w(px(full_w))
                        .h(px(full_h))
                        .object_fit(ObjectFit::Fill),
                );
            if overlay {
                frame = frame.child(
                    div()
                        .absolute()
                        .left(px(-rx * full_w))
                        .top(px(-ry * full_h))
                        .w(px(full_w))
                        .h(px(full_h))
                        .opacity(0.45)
                        .child(
                            img(original_preview.clone())
                                .size_full()
                                .object_fit(ObjectFit::Fill),
                        ),
                );
            }
            frame
        };
        column()
            .flex_none()
            .w(px(MASK_PANEL))
            .p(px(12.))
            .gap(px(6.))
            .rounded(px(10.))
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .child(label(t(
                "마스크  ·  흰색 = 결과, 검정 = 원본",
                "Mask  ·  white = result, black = original",
            )))
            .child(crop(true))
            .child(label(t("마스크만", "Mask only")))
            .child(crop(false))
    }

    /// 브러시 모드에서만 보이는 크기·불투명도·실행 취소·저장 줄.
    pub(in crate::studio) fn brush_bar(&self, cx: &mut Context<Self>) -> Div {
        let radius = self.brush_radius().round() as u32;
        let opacity = self.brush_opacity();
        let brush = self.active_brush();
        let can_reset = brush.is_some_and(BrushState::can_reset);
        let can_undo = brush.is_some_and(BrushState::can_undo);
        let compact = self.area.get().0 < 700.;
        let slider_width = if compact && self.source {
            55.
        } else if compact {
            76.
        } else {
            110.
        };
        let dragging = self.overlay_drag.is_some_and(|(which, ..)| which == 0);
        row()
            .flex_none()
            .gap(px(if compact { 6. } else { 10. }))
            .child(
                row()
                    .id("brush-drag")
                    .flex_none()
                    .gap(px(4.))
                    .cursor(if dragging {
                        CursorStyle::ClosedHand
                    } else {
                        CursorStyle::OpenHand
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|s, e: &MouseDownEvent, _, cx| {
                            s.begin_panel_drag(0, e.position);
                            cx.stop_propagation();
                            cx.notify()
                        }),
                    )
                    .child(label("≡").font_family(ICON_FONT).text_color(rgb(ACCENT)))
                    .when(!self.source || !compact, |r| {
                        r.child(label(t("브러시", "Brush")).text_color(rgb(ACCENT)))
                    }),
            )
            .when(self.source, |r| {
                r.child(
                    row()
                        .gap(px(3.))
                        .child(self.source_tool_button(BrushTool::Freehand, cx))
                        .child(self.source_tool_button(BrushTool::RedBox, cx)),
                )
            })
            .when(self.box_active(), |r| {
                let (w, h) = brush.unwrap().images.dimensions();
                let width = outline::thickness(w, h);
                r.child(label(tr!(
                    "자동 두께  {width} px",
                    "Auto width  {width} px"
                )))
            })
            .when(!self.box_active(), |r| {
                r.child(label(t("크기", "Size")))
                    .child(brush_slider(
                        "brush-size",
                        brush_fraction(self.brush_size),
                        self.brush_size_track.clone(),
                        0,
                        slider_width,
                        cx,
                    ))
                    .child(label(format!("{radius} px")).min_w(px(48.)))
            })
            .child(label(t("불투명도", "Opacity")))
            .child(brush_slider(
                "brush-opacity",
                opacity,
                self.brush_opacity_track.clone(),
                1,
                slider_width,
                cx,
            ))
            .child(label(format!("{:.0}%", opacity * 100.)).min_w(px(40.)))
            .child(
                button("brush-reset", t("리셋", "Reset"), false)
                    .role(Role::Button)
                    .accessibility_id("brush-reset")
                    .aria_label(t("브러시 작업 초기화", "Reset brush strokes"))
                    .tooltip(tip(t("브러시 작업 초기화", "Reset brush strokes")))
                    .when(!can_reset, |b| b.opacity(0.45).cursor(CursorStyle::Arrow))
                    .when(can_reset, |b| {
                        b.on_click(cx.listener(|s, _, _, cx| {
                            s.brush_reset();
                            cx.notify()
                        }))
                    }),
            )
            .child(
                brush_icon("brush-undo", "\u{E7A7}", t("실행 취소", "Undo"))
                    .when(!can_undo, |b| b.opacity(0.45).cursor(CursorStyle::Arrow))
                    .when(can_undo, |b| {
                        b.on_click(cx.listener(|s, _, _, cx| {
                            s.brush_undo();
                            cx.notify()
                        }))
                    }),
            )
            .child(
                brush_icon("brush-save", "\u{E74E}", t("결과 저장", "Save result")).on_click(
                    cx.listener(|s, _, _, cx| {
                        if let Err(e) = s.save_brush() {
                            s.fail(e)
                        }
                        cx.notify()
                    }),
                ),
            )
    }
}
