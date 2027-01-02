use super::*;

const GROUP_GAP: f32 = 4.;
const ACTION_RIGHT_PADDING: f32 = 2.;

fn grouped_button_width(width: f32) -> f32 {
    width - 11. + ACTION_RIGHT_PADDING
}

fn action_group(action: Stateful<Div>) -> Div {
    row()
        .flex_none()
        .gap(px(GROUP_GAP))
        .rounded(px(7.))
        .bg(rgb(0x293240))
        .child(action.pr(px(ACTION_RIGHT_PADDING)).rounded_r(px(0.)))
}

fn scale_group(
    width: f32,
    action: Stateful<Div>,
    unit_width: f32,
    field: Option<impl IntoElement>,
    field_width: f32,
) -> (f32, AnyElement) {
    let Some(field) = field else {
        return (width, action.into_any_element());
    };
    (
        grouped_button_width(width) + unit_width + 2. * GROUP_GAP + field_width,
        action_group(action).child(label("×")).child(field).into_any_element(),
    )
}

pub(super) const MORE: &str = "toolbar-more";
const GAP: f32 = 8.;
const ICON: f32 = 34.;

#[derive(Default)]
struct Tools(Vec<(f32, AnyElement)>);

impl FluentBuilder for Tools {}

impl Tools {
    fn item(mut self, width: f32, item: impl IntoElement) -> Self {
        self.0.push((width, item.into_any_element()));
        self
    }

    fn layout(mut self, available: f32, studio: &mut Studio, cx: &mut Context<Studio>) -> Div {
        let mut bar = row().gap(px(GAP)).items_start().flex_none();
        let mut used = self.0.iter().map(|(w, _)| w + GAP).sum::<f32>() - GAP;
        let mut count = self.0.len();
        if used > available {
            used += ICON + GAP;
            while used > available && count > 0 {
                count -= 1;
                used -= self.0[count].0 + GAP;
            }
        }
        let hidden = self.0.split_off(count);
        bar = bar.children(self.0.into_iter().map(|(_, item)| item));
        let open = studio.open_choice == Some(MORE);
        if hidden.is_empty() {
            if open {
                studio.open_choice = None;
            }
            return bar;
        }
        let mut anchor =
            div()
                .relative()
                .flex_none()
                .child(
                    icon_button(MORE, "\u{E712}", t("더 보기", "More")).on_click(cx.listener(
                        move |s, _, _, cx| {
                            s.open_choice = (!open).then_some(MORE);
                            cx.notify();
                        },
                    )),
                );
        if open {
            let width = hidden.iter().map(|(w, _)| *w).fold(0., f32::max);
            let menu = column()
                .w(px(width + 18.))
                .id("toolbar-overflow")
                .absolute()
                .top(px(40.))
                .right_0()
                .items_start()
                .p(px(8.))
                .rounded(px(8.))
                .border_1()
                .border_color(rgb(BORDER))
                .bg(rgb(PANEL))
                .shadow_lg()
                .occlude()
                .on_mouse_down_out(cx.listener(|s, _, _, cx| {
                    s.open_choice = None;
                    cx.notify();
                }))
                .children(hidden.into_iter().map(|(_, item)| item));
            anchor = anchor.child(deferred(menu));
        }
        bar.child(anchor)
    }
}

impl Studio {
    pub(super) fn toolbar(&mut self, window: &Window, cx: &mut Context<Self>) -> Div {
        let caps = self.cat.models.get(self.current).map(Model::capabilities);
        let has_src = self.input.is_some() || self.source_video.is_some();
        // 동영상 재생 화면도 닫기 버튼으로 닫을 수 있게 한다.
        let video_open = self.active_video().is_some();
        let target = self.queue_target();
        let video_filters = target == Some(OutputKind::Video);
        let image_upscale = target == Some(OutputKind::Image);
        let single = !self.showing_references();
        let image_tools = single && !video_open && !(self.source && self.input.as_deref().is_some_and(film::is_audio));
        let zoomable = image_tools
            && (self.input.is_some() || self.result.is_some())
            && (self.source || !self.video_result);
        let style = TextStyle {
            font_family: FONT.into(),
            ..Default::default()
        };
        let text_width = |text: &'static str, size| {
            let line = window
                .text_system()
                .layout_line(text, px(size), &[style.to_run(text.len())], None);
            f32::from(line.width).ceil()
        };
        let button_width = |text| text_width(text, 13.) + 22.;
        let tools = Tools::default()
            .item(
                ICON,
                icon_button("open", "\u{E8E5}", t("파일 열기", "Open file"))
                    .on_click(cx.listener(|s, e: &ClickEvent, _, cx| s.open(e.modifiers().control, cx))),
            )
            .item(
                ICON,
                icon_button("recent-files", "\u{E81C}", t("최근에 연 파일", "Recent files")).on_click(
                    cx.listener(|s, _, window, cx| {
                        s.open_recent(cx);
                        s.overlay_scroll = ListScroll::default();
                        s.window_focus.focus(window, cx);
                        cx.notify();
                    }),
                ),
            )
            .when(has_src || video_open, |r| {
                r.item(
                    ICON,
                    close_button("close").on_click(cx.listener(|s, _, _, cx| {
                        s.merge_inputs.clear();
                        s.input(None, cx);
                        cx.notify()
                    })),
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
                    let tab = segment("src", t("원본", "Source"), self.source).on_click(cx.listener(
                        |s, _, _, cx| {
                            s.select_preview_tab(true);
                            cx.notify()
                        },
                    ));
                    group = group.child(if has_result {
                        tab.rounded_l(px(6.))
                    } else {
                        tab.rounded(px(6.))
                    });
                }
                if has_result {
                    let tab = segment("result", t("결과", "Result"), !self.source).on_click(cx.listener(
                        |s, _, _, cx| {
                            s.select_preview_tab(false);
                            cx.notify()
                        },
                    ));
                    group = group.child(if has_src {
                        tab.border_l_1().border_color(rgb(BORDER)).rounded_r(px(6.))
                    } else {
                        tab.rounded(px(6.))
                    });
                }
                let mut width = 2.;
                if has_src {
                    width += text_width(t("원본", "Source"), 13.) + 24.;
                }
                if has_result {
                    width += text_width(t("결과", "Result"), 13.) + 24. + u8::from(has_src) as f32;
                }
                r.item(width, group)
            })
            .when(self.merge_inputs.len() >= 2, |r| {
                let title = t("합치기", "Merge");
                r.item(button_width(title), button("merge", title, false)
                    .on_click(cx.listener(|s, _, _, cx| {
                        if let Err(e) = s.merge_videos() {
                            s.fail(e);
                        }
                        cx.notify();
                    })))
            })
            .when(image_tools && self.brush_available(), |r| {
                r.item(
                    ICON,
                    widgets::brush_button(self.active_brush().is_some()).on_click(cx.listener(
                        |s, _, _, cx| {
                            s.open_choice = None;
                            if let Err(e) = s.toggle_brush() {
                                s.fail(e)
                            }
                            cx.notify()
                        },
                    )),
                )
            })
            .when(
                !video_open && caps.is_none_or(|c| c.supports_region) && self.region.is_some(),
                |r| {
                    let frame = if self.frame_show {
                        t("☑ 프레임", "☑ Frame")
                    } else {
                        t("☐ 프레임", "☐ Frame")
                    };
                    r.item(
                        button_width(frame),
                        button("frame", frame, self.frame_show).on_click(cx.listener(|s, _, _, cx| {
                            s.open_choice = None;
                            s.frame_show ^= true;
                            cx.notify()
                        })),
                    )
                },
            )
            .when(
                self.source && caps.is_none_or(|c| c.supports_mask) && !video_open,
                |r| {
                    r.when(self.region.is_some() || self.mask.is_some(), |r| {
                        r.item(
                            button_width(t("선택 해제", "Clear selection")),
                            button("reset-mask", t("선택 해제", "Clear selection"), false).on_click(
                                cx.listener(|s, _, _, cx| {
                                    s.open_choice = None;
                                    s.mask = None;
                                    s.region = None;
                                    cx.notify()
                                }),
                            ),
                        )
                    })
                },
            )
            .when(video_open && single && !self.busy, |r| {
                let marks = self.active_video().and_then(|p| self.cut_marks.get(p)).copied().unwrap_or_default();
                let mut r = r;
                for (i, name) in ["A", "B"].into_iter().enumerate() {
                    let title = marks[i].map_or_else(|| name.to_owned(), |v| format!("{name} {v:.2}"));
                    let width = f32::from(window.text_system().layout_line(title.clone(), px(13.),
                        &[style.to_run(title.len())], None).width).ceil() + 22.;
                    r = r.item(width, button(("cut-mark", i), title, marks[i].is_some())
                        .on_click(cx.listener(move |s, _, _, cx| {
                            s.mark_cut(i);
                            cx.notify();
                        })));
                }
                let cut = t("구간 컷", "Cut");
                let r = r.item(button_width(cut), button("cut", cut, false)
                    .on_click(cx.listener(|s, _, _, cx| {
                        if let Err(e) = s.cut_video() { s.fail(e); }
                        cx.notify();
                    })));
                r.item(
                    ICON,
                    icon_button(
                        "capture-last-frame",
                        "\u{E722}",
                        t("마지막 프레임 저장", "Capture last frame"),
                    )
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.open_choice = None;
                        if let Err(e) = s.capture_last_frame() {
                            s.fail(e);
                        }
                        cx.notify()
                    })),
                )
            })
            .when(video_filters || (!self.busy && video_open && single), |r| {
                let rate = self.cfg.interpolation_rate();
                let interpolate = match (video_filters, rate) {
                    (true, film::GimmRate::Double) => t("보간 2× 예약", "Queue Interpolate 2×"),
                    (true, film::GimmRate::Fps60) => t("보간 60 fps 예약", "Queue Interpolate 60 fps"),
                    (false, film::GimmRate::Double) => t("보간 2×", "Interpolate 2×"),
                    (false, film::GimmRate::Fps60) => t("보간 60 fps", "Interpolate 60 fps"),
                };
                let model_id = &self.cfg.video_upscale;
                let vsr = model_id.is_empty();
                let name = if vsr {
                    "Kandinsky VSR".to_owned()
                } else {
                    display_name(model_id)
                };
                let model_hint = tr!(
                    "동영상 업스케일 모델 선택: {}",
                    "Select video upscale model: {}",
                    if vsr { film::VSR_MODEL } else { model_id }
                );
                let title = if video_filters && vsr {
                    t("업스케일 2× 예약", "Queue Upscale 2×")
                } else if video_filters {
                    t("업스케일 예약", "Queue Upscale")
                } else if vsr {
                    t("업스케일 2×", "Upscale 2×")
                } else {
                    t("업스케일", "Upscale")
                };
                let run = button("vsr-2x", title, false).on_click(cx.listener(|s, _, _, cx| {
                    s.open_choice = None;
                    if let Err(e) = s.filter_video(true, cx) {
                        s.fail(e);
                    }
                    cx.notify()
                }));
                let (upscale_width, upscale) = scale_group(
                    button_width(title),
                    run,
                    text_width("×", 12.),
                    (!vsr).then(|| {
                        div()
                            .id("video-upscale-scale")
                            .w(px(56.))
                            .flex_none()
                            .tooltip(tip(t("배율: 0 = 모델 기본 배율", "Scale: 0 = native factor")))
                            .child(self.video_upscale_scale.clone())
                    }),
                    56.,
                );
                r.item(
                    110.,
                    fit_button("video-upscale-model", name, false, 110.)
                        .tooltip(tip(model_hint))
                        .on_click(cx.listener(|s, _, window, cx| {
                            s.open_choice = None;
                            s.open_picker(Page::VideoUpscalers, window, cx)
                        })),
                )
                .item(upscale_width, upscale)
                .item(
                    button_width(interpolate),
                    button("vfi-interpolate", interpolate, false)
                        .tooltip(tip(tr!("{} 프레임 보간 {}", "{} frame interpolation {}", self.cfg.vfi_model.name(), rate.label())))
                        .on_click(cx.listener(|s, _, _, cx| {
                            s.open_choice = None;
                            if let Err(e) = s.filter_video(false, cx) {
                                s.fail(e);
                            }
                            cx.notify()
                        })),
                )
            })
            .when(image_upscale || (!self.busy && image_tools && (self.input.is_some() || self.result.is_some())), |r| {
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
                let title = if image_upscale {
                    t("업스케일 예약", "Queue Upscale")
                } else {
                    t("업스케일", "Upscale")
                };
                let run = button("upscale-run", title, false)
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.open_choice = None;
                        if let Err(e) = s.upscale(cx) {
                            s.fail(e)
                        }
                        cx.notify()
                    }));
                let (upscale_width, upscale) = scale_group(
                    button_width(title),
                    run,
                    text_width("×", 12.),
                    scale_field.map(|f| div().w(px(40.)).flex_none().child(f)),
                    40.,
                );
                r.item(
                    100.,
                    fit_button("upscale-model", model, false, 100.)
                        .tooltip(tip(full))
                        .on_click(cx.listener(|s, _, window, cx| {
                            s.open_choice = None;
                            s.open_picker(Page::Upscalers, window, cx)
                        })),
                )
                .item(upscale_width, upscale)
            })
            .when(
                image_tools && self.input.is_some() && (self.source || !self.video_result),
                |r| {
                    let title = t("리사이즈", "Resize");
                    let run = button("resize-run", title, false).on_click(cx.listener(|s, _, _, cx| {
                        s.open_choice = None;
                        if let Err(e) = s.resize(cx) {
                            s.fail(e)
                        }
                        cx.notify()
                    }));
                    r.item(
                        grouped_button_width(button_width(title))
                            + 44. + text_width("MP", 12.) + 2. * GROUP_GAP + GAP,
                        action_group(run)
                            .child(div().w(px(44.)).flex_none().child(self.resize_mp.clone()))
                            .child(label("MP"))
                            .pr(px(GAP)),
                    )
                    .item(
                        84.,
                        button("remove-background", t("배경 제거", "Remove BG"), false)
                            .w(px(84.))
                            .px(px(5.))
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.open_choice = None;
                                if let Err(e) = s.remove_background() {
                                    s.fail(e);
                                }
                                cx.notify();
                            })),
                    )
                },
            );
        let width =
            f32::from(window.viewport_size().width) - sidebar::SIDEBAR_WIDTH - 2. * layout::PREVIEW_PADDING;
        // 확대 버튼 2개, 트랙, 초기화 버튼과 그 사이 간격.
        let reserved = if zoomable {
            viewport::ZOOM_WIDTH + 2. * GAP
        } else {
            0.
        };
        tools.layout(width - reserved, self, cx).when(zoomable, |r| {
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
        } else if self.mixed_references() && (!self.refs.is_empty() || self.input.is_some()) {
            tr!("참조 파일 {}/12  ·  이미지, 동영상, 오디오", "References {}/12  ·  Images, videos and audio", self.refs.len()+1)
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
