use super::*;

fn toolbar_label(text: &'static str) -> Div {
    row().h(px(34.)).child(label(text))
}

impl Studio {
    pub(super) fn toolbar(&self, cx: &mut Context<Self>) -> Div {
        let caps = self.cat.models.get(self.current).map(Model::capabilities);
        let has_src = self.input.is_some() || self.source_video.is_some();
        // 동영상 재생 화면도 닫기 버튼으로 닫을 수 있게 한다.
        let video_open = self.active_video().is_some();
        let zoomable = !video_open
            && (self.input.is_some() || self.result.is_some())
            && (self.source || !self.video_result)
            && !self.showing_references();
        // Taller input fields must not shift the buttons down when switching previews.
        row()
            .items_start()
            .when(!video_open && self.input.is_some(), |r| r.flex_wrap())
            .flex_none()
            .child(
                icon_button("open", "\u{E8E5}", t("파일 열기", "Open file"))
                    .on_click(cx.listener(|s, _, _, cx| s.open(false, cx))),
            )
            .child(
                icon_button("recent-files", "\u{E81C}", t("최근에 연 파일", "Recent files"))
                    .on_click(cx.listener(|s, _, window, cx| {
                        s.recent_open = true;
                        s.overlay_scroll = ListScroll::default();
                        s.window_focus.focus(window, cx);
                        cx.notify();
                    })),
            )
            .when(has_src || video_open, |r| {
                r.child(
                    close_button("close").on_click(cx.listener(
                        |s, _, _, cx| {
                            s.input(None, cx);
                            cx.notify()
                        },
                    )),
                )
            })
            .when(has_src || self.result.is_some(), |r| {
                // 원본/결과는 하나의 분할 버튼 그룹으로 묶어 보여 준다.
                // 자식 배경은 둥근 테두리 밖으로 잘리지 않으므로 조각에 직접 안쪽 모서리를 준다.
                let has_result = self.result.is_some();
                let mut group = row()
                    .gap(px(0.))
                    .flex_none()
                    .rounded(px(7.))
                    .border_1()
                    .border_color(rgb(BORDER));
                if has_src {
                    let tab = segment("src", t("원본", "Source"), self.source).on_click(
                        cx.listener(|s, _, _, cx| {
                            s.select_preview_tab(true);
                            cx.notify()
                        }),
                    );
                    group = group.child(if has_result {
                        tab.rounded_l(px(6.))
                    } else {
                        tab.rounded(px(6.))
                    });
                }
                if has_result {
                    let tab = segment("result", t("결과", "Result"), !self.source).on_click(
                        cx.listener(|s, _, _, cx| {
                            s.select_preview_tab(false);
                            cx.notify()
                        }),
                    );
                    group = group.child(if has_src {
                        tab.border_l_1().border_color(rgb(BORDER)).rounded_r(px(6.))
                    } else {
                        tab.rounded(px(6.))
                    });
                }
                r.child(group)
            })
            .when(!video_open && self.brush_available(), |r| {
                r.child(
                    widgets::brush_button(self.active_brush().is_some())
                        .on_click(cx.listener(|s, _, _, cx| {
                            if let Err(e) = s.toggle_brush() {
                                s.fail(e)
                            }
                            cx.notify()
                        })),
                )
            })
            .when(!video_open && caps.is_none_or(|c| c.supports_region) && self.region.is_some(), |r| {
                r.child(
                    button(
                        "frame",
                        if self.frame_show {
                            t("☑ 프레임", "☑ Frame")
                        } else {
                            t("☐ 프레임", "☐ Frame")
                        },
                        self.frame_show,
                    )
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.frame_show ^= true;
                        cx.notify()
                    })),
                )
            })
            .when(self.source && caps.is_none_or(|c| c.supports_mask) && !video_open, |r| {
                r.when(self.region.is_some() || self.mask.is_some(), |r| {
                    r.child(
                        button("reset-mask", t("선택 해제", "Clear selection"), false).on_click(
                            cx.listener(|s, _, _, cx| {
                                s.mask = None;
                                s.region = None;
                                cx.notify()
                            }),
                        ),
                    )
                })
            })
            .when(video_open, |r| {
                let model_id = &self.cfg.video_upscale;
                let vsr = model_id.is_empty();
                let name = if vsr { "Kandinsky VSR".to_owned() } else { display_name(model_id) };
                let model_hint = tr!("동영상 업스케일 모델 선택: {}", "Select video upscale model: {}", if vsr { film::VSR_MODEL } else { model_id });
                // Preserve the shared toolbar spacing and wrap on narrow windows.
                r.flex_wrap().child(
                    icon_button(
                        "capture-last-frame",
                        "\u{E722}",
                        t("마지막 프레임 저장", "Capture last frame"),
                    )
                    .on_click(cx.listener(|s, _, _, cx| {
                        if let Err(e) = s.capture_last_frame() {
                            s.fail(e);
                        }
                        cx.notify()
                    })),
                )
                .child(
                    fit_button("video-upscale-model", name, false, 110.)
                        .tooltip(tip(model_hint))
                        .on_click(cx.listener(|s, _, window, cx| {
                            s.open_picker(Page::VideoUpscalers, window, cx)
                        })),
                )
                .when(!vsr, |r| {
                    r.child(toolbar_label(t("배율", "Scale"))).child(
                        div().id("video-upscale-scale").w(px(56.)).flex_none()
                            .tooltip(tip(t("배율: 0 = 모델 기본 배율", "Scale: 0 = native factor")))
                            .child(self.video_upscale_scale.clone())
                    )
                })
                .child(
                    row().flex_none()
                        .child(
                            button("vsr-2x", if vsr { t("업스케일 2×", "Upscale 2×") } else { t("업스케일", "Upscale") }, false)
                                .on_click(cx.listener(|s, _, _, cx| {
                                    if let Err(e) = s.filter_video(true, cx) {
                                        s.fail(e);
                                    }
                                    cx.notify()
                                })),
                        )
                        .child(
                            button("film-2x", t("보간 2×", "Interpolate 2×"), false)
                                .tooltip(tip(t("FILM 프레임 보간 2×", "FILM frame interpolation 2×")))
                                .on_click(cx.listener(|s, _, _, cx| {
                                    if let Err(e) = s.filter_video(false, cx) {
                                        s.fail(e);
                                    }
                                    cx.notify()
                                })),
                        )
                )
            })
            .when(self.input.is_some() && !video_open, |r| {
                let scale_field = self.fields.get("upscale_scale").cloned();
                let full = if self.settings.upscale.is_empty() {
                    String::from(t("업스케일 모델", "Upscale model"))
                } else {
                    self.settings.upscale.clone()
                };
                let model = if self.settings.upscale.is_empty() {
                    full.clone()
                } else {
                    self.settings
                        .upscale
                        .rsplit('/')
                        .next()
                        .unwrap_or_default()
                        .trim_end_matches(".safetensors")
                        .to_string()
                };
                r.child(
                    fit_button("upscale-model", model, false, 100.)
                        .tooltip(tip(full))
                        .on_click(cx.listener(|s, _, window, cx| {
                            s.open_picker(Page::Upscalers, window, cx)
                        })),
                )
                .when_some(scale_field, |r, f| {
                    r.child(toolbar_label(t("배율", "Scale")))
                        .child(div().w(px(40.)).child(f))
                })
                .child(
                    button(
                        "upscale-run",
                        t("업스케일", "Upscale"),
                        !self.settings.upscale.is_empty(),
                    )
                    .on_click(cx.listener(|s, _, _, cx| {
                        if let Err(e) = s.upscale(cx) {
                            s.fail(e)
                        }
                        cx.notify()
                    })),
                )
            })
            .when(
                !video_open && self.input.is_some() && (self.source || !self.video_result),
                |r| {
                    r.child(row().items_start().flex_none().child(toolbar_label("MP"))
                        .child(div().w(px(44.)).child(self.resize_mp.clone()))
                        .child(
                            button("resize-run", t("리사이즈", "Resize"), false).on_click(
                                cx.listener(|s, _, _, cx| {
                                    if let Err(e) = s.resize(cx) {
                                        s.fail(e)
                                    }
                                    cx.notify()
                                }),
                            ),
                        )
                        .child(
                            button("remove-background", t("배경 제거", "Remove BG"), false)
                                .w(px(84.)).px(px(5.))
                                .on_click(cx.listener(|s, _, _, cx| {
                                    if let Err(e) = s.remove_background() {
                                        s.fail(e);
                                    }
                                    cx.notify();
                                })),
                        ))
                },
            )
            .when(zoomable, |r| {
                r.child(div().flex_1()).child(self.zoom_controls(cx))
            })
    }

    pub(super) fn preview_note(&self) -> String {
        let video = self.is_video();
        if self.diagnostics.is_some() || self.mcp_open || self.model_editor.is_some() {
            String::new()
        } else if self.box_active() {
            t("브러시  ·  드래그하여 빨간 사각형 테두리를 그립니다", "Brush  ·  Drag to draw a red rectangle outline").into()
        } else if self.source && self.painting {
            t(
                "브러시  ·  입력 이미지에 검정으로 칠합니다",
                "Brush  ·  Paint black on the input image",
            )
            .into()
        } else if self.active_brush().is_some() {
            t(
                "브러시  ·  문질러 원본을 되살립니다",
                "Brush  ·  Rub to restore the original",
            )
            .into()
        } else if let Some(m) = &self.mask {
            tr!("마스크  ·  {}", "Mask  ·  {}", m.display())
        } else if let Some(m) = self
            .cat
            .models
            .get(self.current)
            .filter(|m| self.region.is_some() && m.crop_edit())
        {
            tr!(
                "{} · 주변을 참고해 선택 영역만 다시 그립니다",
                "{} · Redraw selection using surrounding context",
                match m.family {
                    Family::Anima => "Anima",
                    Family::MossImage => "MOSS",
                    Family::ZImageTurbo => "Z-Image",
                    Family::Krea2 => "Krea 2",
                    _ => "SDXL",
                }
            )
            .into()
        } else if self.region.is_some() {
            t(
                "선택한 영역만 편집합니다",
                "Editing the selected region only",
            )
            .into()
        } else if video && self.source_video.is_some() {
            let model = &self.cat.models[self.current];
            if model.reference() {
                t("<Video 1> 전체 구간 균등 참조 · 소리가 있으면 <Audio 1> 함께 참조", "<Video 1> sampled across the full clip · <Audio 1> when available")
            } else if model.accepts_end_frame() {
                t("동영상 입력 · 첫 프레임과 마지막 프레임 사용", "Video input · first and last frames")
            } else if model.capabilities().input_mode == InputMode::TextToVideo {
                t("동영상을 입력하려면 Wan I2V를 선택하세요", "Select Wan I2V for video input")
            } else {
                t("동영상 입력 · 첫 프레임 사용", "Video input · first frame")
            }.into()
        } else if self.accepts_end_frame() {
            match (&self.input, self.refs.first()) {
                (Some(first), Some(last)) => format!(
                    "{}  ·  {} → {}",
                    t("첫 프레임 → 마지막 프레임", "First → last frame"),
                    first.file_name().unwrap_or_default().to_string_lossy(),
                    last.file_name().unwrap_or_default().to_string_lossy()
                ),
                (Some(first), None) => format!(
                    "I2V  ·  {}",
                    first.file_name().unwrap_or_default().to_string_lossy()
                ),
                _ => t(
                    "T2V  ·  이미지 1장은 시작, 2장은 시작과 끝 프레임",
                    "T2V  ·  Open one image for I2V or two for first and last frames",
                )
                .into(),
            }
        } else if self.reference() && !self.refs.is_empty() {
            tr!(
                "레퍼런스 {}장  ·  선택한 이미지를 모두 사용합니다",
                "{} references  ·  All selected images are used",
                self.refs.len() + 1
            )
        } else if let Some(p) = &self.input {
            format!(
                "{}    {}",
                p.file_name().unwrap().to_string_lossy(),
                if video {
                    ""
                } else {
                    t(
                        "·   원본에서 드래그해 영역 선택",
                        "·   Drag on the source to select a region",
                    )
                }
            )
        } else {
            String::new()
        }
    }
}
