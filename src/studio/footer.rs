use super::*;

#[derive(Clone)]
struct DragMedia(PathBuf);

impl Render for DragMedia {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().bg(rgb(PANEL)).rounded_md().p_2().text_color(rgb(TEXT))
            .child(self.0.file_name().unwrap_or_default().to_string_lossy().into_owned())
    }
}

pub(super) fn draggable(item: Stateful<Div>, path: &PathBuf, cx: &mut Context<Studio>) -> Stateful<Div> {
    let target = path.clone();
    item.on_drag(DragMedia(path.clone()), |drag, _, _, cx| cx.new(|_| drag.clone()))
        .drag_over::<DragMedia>(|style, _, _, _| style.border_2().border_color(rgb(GREEN)))
        .on_drop(cx.listener(move |s, drag: &DragMedia, _, cx| s.sort_inputs(&drag.0, &target, cx)))
}

fn fmt_duration(d: Duration) -> String {
    let secs = d.as_secs();
    let (h, m, s) = (secs / 3600, secs / 60 % 60, secs % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

impl Studio {
    pub(super) fn timing(&self) -> Option<String> {
        let started = self.started?;
        let elapsed = started.elapsed();
        if let Some(job) = &self.generation {
            let left = job.remaining(elapsed.as_secs_f64()).ceil();
            return Some(tr!(
                "경과 {}   ·   남음 약 {}   ·   예상 총 {}",
                "Elapsed {}   ·   Left ~{}   ·   Est. total {}",
                fmt_duration(elapsed),
                fmt_duration(Duration::from_secs_f64(left)),
                fmt_duration(elapsed + Duration::from_secs_f64(left)),
            ));
        }
        if let Some((events::VIDEO_FRAMES, done, total)) = self.progress {
            if total > 0 && let Some((first, since)) = self.video_baseline && done > first {
                let seconds = since.elapsed().as_secs_f64() * f64::from(total.saturating_sub(done))
                    / f64::from(done - first);
                let left = Duration::from_secs_f64(seconds.ceil());
                return Some(tr!(
                    "경과 {}   ·   남음 약 {}   ·   예상 총 {}",
                    "Elapsed {}   ·   Left ~{}   ·   Est. total {}",
                    fmt_duration(elapsed), fmt_duration(left), fmt_duration(elapsed + left),
                ));
            }
            return Some(tr!("경과 {}", "Elapsed {}", fmt_duration(elapsed)));
        }
        let (remain, total) = match self.progress {
            Some((_, done, total)) if done > 0 && total > 0 => {
                let steps = total.saturating_sub(done);
                let remain = elapsed.mul_f64(steps as f64 / done as f64);
                (Some(remain), Some(elapsed + remain))
            }
            _ => (None, None),
        };
        Some(tr!(
            "경과 {}   ·   남음 {}   ·   총 {}",
            "Elapsed {}   ·   Left {}   ·   Total {}",
            fmt_duration(elapsed),
            remain.map_or_else(|| "–".to_string(), fmt_duration),
            total.map_or_else(|| "–".to_string(), fmt_duration),
        ))
    }
    pub(super) fn percent(&self) -> Option<f32> {
        let start = self.started?;
        if let Some(job) = &self.generation {
            return Some(job.percent(start.elapsed().as_secs_f64()));
        }
        Some(match self.progress {
            Some((_, done, total)) if total > 0 => {
                (done as f32 / total as f32 * 100.).clamp(0., 100.)
            }
            Some((events::VIDEO_FRAMES, _, 0)) => return None,
            _ => 0.,
        })
    }

    pub(super) fn percent_label(&self, percent: f32) -> String {
        if let Some((events::VIDEO_FRAMES, done, total)) = self.progress
            && done > 0 && done < total
        {
            if percent < 1. {
                return "<1%".into();
            }
            if percent > 99. {
                return ">99%".into();
            }
        }
        format!("{percent:.0}%")
    }

    pub(super) fn history_strip(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let show_numbers = self.merge_inputs.len() >= 2
            || self.history.iter().filter(|(_, k)| *k == HistoryKind::Video).count() > 1;
        row()
            .flex_none()
            .id("history-strip")
            .track_scroll(&self.history_scroll)
            .overflow_x_scroll()
            .children(self.history.iter().enumerate().map(|(i, (p, kind))| {
                let path = p.clone();
                let video_result = *kind == HistoryKind::VideoResult;
                let video = video_result || *kind == HistoryKind::Video;
                // 선택한 입력과 레퍼런스 이미지 썸네일을 모두 강조한다.
                let active = self.selected_input(p) || self.preview_group.contains(p) || self.active_video() == Some(p);
                let radius = px(6.);
                let border = px(if active { 3. } else { 1. });
                let number = self.merge_inputs.iter().position(|v| v == p);
                draggable(div().id(("history", i)), p, cx).flex_none()
                    .relative()
                    .size(px(46.))
                    .rounded(radius)
                    .cursor_pointer()
                    .overflow_hidden()
                    .border(border)
                    .border_color(rgb(if active { ACCENT } else { BORDER }))
                    .hover(|d| d.border_color(rgb(ACCENT)))
                    .child({
                        // The parent clips to a rectangle. Round the image at the inner border too.
                        let style = |e: Img| {
                            e.size_full()
                                .aspect_square()
                                .rounded(radius - border)
                                .object_fit(ObjectFit::Cover)
                        };
                        let frame = self
                            .source_frame
                            .as_ref()
                            .filter(|(f, _)| f == p)
                            .map(|(_, frame)| frame)
                            .or_else(|| self.thumbs.get(p));
                        match frame {
                            Some(frame) => style(img(frame.clone())).into_any_element(),
                            None if film::is_audio(p) => row().justify_center().size_full()
                                .text_size(px(22.)).child("♫").into_any_element(),
                            None if media::is_avif(p) && self.input.as_ref() == Some(p) => div().into_any_element(),
                            None if video || self.loading_animation(p) => row()
                                .justify_center()
                                .size_full()
                                .text_size(px(16.))
                                .child("▶")
                                .into_any_element(),
                            None => style(img(path.clone())).into_any_element(),
                        }
                    })
                    .when_some(number.filter(|_| show_numbers), |d, n| {
                        d.child(div().absolute().top_0().left_0().bg(rgb(ACCENT)).px_1()
                            .text_color(rgb(BG)).text_size(px(11.)).child((n+1).to_string()))
                    })
                    .when(video, |d| {
                        d.child(
                            div()
                                .absolute()
                                .bottom(px(1.))
                                .right(px(3.))
                                .text_size(px(10.))
                                .text_color(rgb(TEXT))
                                .child("▶"),
                        )
                    })
                    .on_click(cx.listener(move |s, e: &ClickEvent, _, cx| {
                        if s.mixed_references() && (e.modifiers().control || s.selected_input(&path)) {
                            s.toggle_reference(path.clone(), cx);
                        } else if film::is_audio(&path) {
                            s.input(Some(path.clone()), cx);
                        } else if video && e.modifiers().control {
                            s.select_merge_input(&path, cx);
                        } else if video_result {
                            s.show_video(path.clone(), "");
                        } else if video {
                            s.select_source_video(path.clone(), cx);
                        } else if s.reference()
                            && (e.modifiers().control || s.selected_input(&path))
                        {
                            s.toggle_reference(path.clone(), cx);
                        } else if s.selected_input(&path) {
                            s.input(None, cx);
                        } else {
                            s.input(Some(path.clone()), cx);
                        }
                        if s.mixed_references() && s.source && s.refs.is_empty() {
                            s.merge_inputs = s.source_video.iter().cloned().collect();
                        }
                        cx.notify()
                    }))
            }))
            .child(label(t(
                "드래그: 순서 변경 · Ctrl+클릭: 여러 파일 선택",
                "Drag to reorder · Ctrl-click to select multiple files",
            )))
    }

    pub(super) fn footer(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let compact = f32::from(window.viewport_size().width) < 1200.;
        let video = self.is_video();
        let editing = !video && self.input.is_some();
        column()
            .flex_none()
            .p(px(14.))
            .rounded(px(12.))
            .bg(rgb(PANEL))
            .child(
                row()
                    .justify_between()
                    .child(
                        row()
                            .child(label(if compact { t("프롬프트", "Prompt") } else {
                                t("프롬프트   ·   Ctrl + Enter", "Prompt   ·   Ctrl + Enter")
                            }))
                            .child(icon_button("prompt-copy", "\u{E8C8}", t("프롬프트 복사", "Copy prompt"))
                                .w(px(26.)).h(px(24.)).text_size(px(14.))
                                .on_click(cx.listener(|s, _, _, cx| {
                                    let text = s.prompt.read(cx).text();
                                    if !text.is_empty() {
                                        cx.write_to_clipboard(ClipboardItem::new_string(text));
                                    }
                                })))
                            .child(icon_button("prompt-paste", "\u{E77F}", t("프롬프트 붙여넣기", "Paste prompt"))
                                .w(px(26.)).h(px(24.)).text_size(px(14.))
                                .on_click(cx.listener(|s, _, window, cx| {
                                    s.prompt.update(cx, |field, cx| {
                                        field.focus.focus(window, cx);
                                        field.paste(window, cx);
                                    });
                                    cx.notify();
                                })))
                            .child(icon_button("prompt-clear", "\u{E894}", t("프롬프트 지우기", "Clear prompt"))
                                .w(px(26.)).h(px(24.)).text_size(px(14.))
                                .on_click(cx.listener(|s, _, _, cx| {
                                    s.set_prompt(String::new(), cx);
                                })))
                            .child(icon_button(
                                "prompt-resize",
                                if self.prompt_expanded { "\u{E70D}" } else { "\u{E70E}" },
                                if self.prompt_expanded {
                                    t("프롬프트 입력창 접기 (3줄)", "Collapse prompt to 3 lines")
                                } else {
                                    t("프롬프트 입력창 펼치기 (10줄)", "Expand prompt to 10 lines")
                                },
                            )
                            .w(px(26.)).h(px(24.)).text_size(px(14.))
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.prompt_expanded = !s.prompt_expanded;
                                let rows = if s.prompt_expanded { 10 } else { 3 };
                                s.prompt.update(cx, |editor, cx| editor.set_rows(rows, cx));
                                cx.notify();
                            })))
                            .child(
                                button(
                                    "enhance",
                                    if self.enhance {
                                        "☑ Enhance"
                                    } else {
                                        "☐ Enhance"
                                    },
                                    self.enhance,
                                )
                                .h(px(24.))
                                .w(px(96.))
                                .on_click(cx.listener(
                                    |s, _, _, cx| {
                                        s.enhance ^= true;
                                        cx.notify()
                                    },
                                )),
                            )
                            .child(
                                button("enhance-now", t("지금 확장", "Enhance now"), false)
                                    .h(px(24.))
                                    .text_size(px(12.))
                                    .on_click(cx.listener(|s, _, _, cx| {
                                        if let Err(e) = s.enhance_now(cx, false) {
                                            s.fail(e)
                                        }
                                        cx.notify()
                                    })),
                            )
                            .when(self.prompt_undo.is_some() && !self.busy, |r| {
                                r.child(icon_button(
                                    "enhance-retry",
                                    "\u{E72C}",
                                    t("원문으로 다시 확장", "Enhance again from the original prompt"),
                                )
                                .w(px(26.)).h(px(24.)).text_size(px(14.))
                                .on_click(cx.listener(|s, _, _, cx| {
                                    if let Err(e) = s.retry_enhance(cx) {
                                        s.fail(e)
                                    }
                                    cx.notify()
                                })))
                                .child(
                                    button("enhance-undo", t("되돌리기", "Undo"), false)
                                        .h(px(24.))
                                        .text_size(px(12.))
                                        .on_click(cx.listener(|s, _, _, cx| {
                                            if let Some(text) = s.prompt_undo.take() {
                                                s.prompt.update(cx, |field, cx| {
                                                    field.set_text(text, cx)
                                                });
                                            }
                                            cx.notify()
                                        })),
                                )
                            }),
                    )
                    .child(row().child(label(t("연속 생성", "Batch count"))).children(
                        [1u32, 2, 4, 8].into_iter().map(|n| {
                            button(("count", n as usize), n.to_string(), self.count == n)
                                .h(px(24.))
                                .on_click(cx.listener(move |s, _, _, cx| {
                                    s.count = n;
                                    cx.notify()
                                }))
                        }),
                    ))
                    .when(!compact, |r| r.child(
                        label(if video {
                            t("동영상", "Video")
                        } else if self.input.is_some() {
                            t("이미지 편집", "Image edit")
                        } else {
                            t("이미지 생성", "Image generation")
                        })
                        .text_color(rgb(if editing {
                            GREEN
                        } else {
                            ACCENT
                        })),
                    )),
            )
            .child(
                row()
                    .items_end()
                    .child(
                        column()
                            .flex_1()
                            .min_w_0()
                            .child(row()
                                .child(div().flex_1().min_w_0().child(self.prompt.clone()))
                                .child(self.prompt_buttons(cx)))
                            .child(label(t("제외할 내용", "Negative prompt")))
                            .child(self.negative.clone()),
                    )
                    .child(if self.busy {
                        let queued = self.queue.len();
                        column()
                            .w(px(124.))
                            .h(px(88.))
                            .gap(px(6.))
                            .child(
                                button(
                                    "queue",
                                    if queued > 0 {
                                        tr!("＋ 예약  {}", "＋ Queue  {}", queued)
                                    } else {
                                        t("＋ 예약", "＋ Queue").to_string()
                                    },
                                    true,
                                )
                                .w_full()
                                .h(px(41.))
                                .font_weight(FontWeight::BOLD)
                                .on_click(cx.listener(
                                    |s, _, _, cx| {
                                        if let Err(e) = s.enqueue(cx) {
                                            s.fail(e)
                                        }
                                        cx.notify()
                                    },
                                )),
                            )
                            .child(
                                row()
                                    .w_full()
                                    .flex_1()
                                    .gap(px(6.))
                                    .child(
                                        stop_button("generate", t("중지", "Stop"))
                                            .flex_1()
                                            .h_full()
                                            .px(px(2.))
                                            .on_click(cx.listener(|s, _, _, cx| {
                                                s.cancel.store(true, Ordering::Relaxed);
                                                s.set_status(t("취소 요청 중…", "Cancelling…").into());
                                                cx.notify()
                                            })),
                                    )
                                    .child(
                                        stop_button("stop-all", t("전체 중지", "Stop all"))
                                            .flex_1()
                                            .h_full()
                                            .px(px(2.))
                                            .text_size(px(11.))
                                            .on_click(cx.listener(|s, _, _, cx| {
                                                s.queue.clear();
                                                s.cancel.store(true, Ordering::Relaxed);
                                                s.set_status(t("전체 취소 요청 중…", "Cancelling all…").into());
                                                cx.notify()
                                            })),
                                    ),
                            )
                    } else {
                        div().w(px(124.)).h(px(88.)).child(
                            widgets::generate_button(video, editing)
                                .w_full()
                                .h_full()
                                .font_weight(FontWeight::BOLD)
                                .on_click(cx.listener(|s, _, _, cx| {
                                    if let Err(e) = s.run(cx) {
                                        s.fail(e)
                                    }
                                    cx.notify()
                                })),
                        )
                    }),
            )
    }
}
