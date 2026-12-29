use super::*;

impl Studio {
    fn monitor(&self) -> Div {
        let pct = |v: f32| {
            if v.is_finite() {
                format!("{v:.0}%")
            } else {
                "–".into()
            }
        };
        let hot = |v: f32| v.is_finite() && v >= 90.;
        let stat = |name: &'static str, value: String, alert: bool| {
            row()
                .gap(px(3.))
                .flex_none()
                .child(
                    label(name)
                        .text_size(px(11.))
                        .w(px(32.))
                        .whitespace_nowrap(),
                )
                .child(
                    div()
                        .w(px(34.))
                        .text_size(px(11.))
                        .whitespace_nowrap()
                        .text_color(rgb(if alert { 0xff6b6b } else { ACCENT }))
                        .child(value),
                )
        };
        row()
            .gap(px(8.))
            .flex_none()
            .child(stat("CPU", pct(self.stats.cpu), hot(self.stats.cpu)))
            .child(stat("MEM", pct(self.stats.mem), hot(self.stats.mem)))
            .child(stat("GPU", pct(self.stats.gpu), hot(self.stats.gpu)))
            .child(stat("VRAM", pct(self.stats.vram), hot(self.stats.vram)))
            .child(stat(
                "TEMP",
                if self.stats.temp.is_finite() {
                    format!("{:.0}°C", self.stats.temp)
                } else {
                    "–".into()
                },
                hot(self.stats.temp),
            ))
    }

    pub(super) fn header(&self, cx: &mut Context<Self>) -> Div {
        row()
            .flex_none()
            .h(px(60.))
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(BORDER))
            .px(px(20.))
            .justify_between()
            .child(
                row()
                    .id("about-open")
                    .gap(px(11.))
                    .cursor_pointer()
                    .rounded(px(8.))
                    .hover(|s| s.opacity(0.85))
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.about_open = true;
                        cx.notify()
                    }))
                    .child(match self.icon.clone() {
                        Some(icon) => img(icon)
                            .size(px(30.))
                            .rounded(px(7.))
                            .object_fit(ObjectFit::Contain)
                            .into_any_element(),
                        None => div()
                            .bg(rgb(ACCENT))
                            .text_color(rgb(BG))
                            .rounded(px(8.))
                            .px(px(8.))
                            .py(px(5.))
                            .font_weight(FontWeight::BOLD)
                            .child("IW")
                            .into_any_element(),
                    })
                    .child(
                        div()
                            .text_size(px(17.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("ImageWorker"),
                    ),
            )
            .child(
                row()
                    .child(self.monitor())
                    .child(
                        label(if self.enhancing.is_some() {
                            if self.queue.is_empty() {
                                t("●  확장 중", "●  Enhancing").to_string()
                            } else {
                                tr!("●  확장 중 · 예약 {}", "●  Enhancing · {} queued", self.queue.len())
                            }
                        } else if self.busy {
                            if self.queue.is_empty() {
                                t("●  생성 중", "●  Generating").to_string()
                            } else {
                                tr!(
                                    "●  생성 중 · 예약 {}",
                                    "●  Generating · {} queued",
                                    self.queue.len()
                                )
                            }
                        } else if self.warm {
                            t("●  모델 유지 중", "●  Model kept warm").to_string()
                        } else {
                            t("○  대기 중", "○  Idle").to_string()
                        })
                        .text_color(rgb(ACCENT)),
                    )
                    .child(
                        button("clear", t("메모리 정리", "Clear memory"), false).on_click(
                            cx.listener(|s, _, _, cx| {
                                if s.busy {
                                    s.status = t(
                                        "현재 작업이 끝나면 메모리를 정리합니다",
                                        "Will clear memory after the current job finishes",
                                    )
                                    .into()
                                }
                                let _ = s.commands.send(Command::Clear);
                                cx.notify()
                            }),
                        ),
                    )
                    .child(button("lang", t("EN", "KO"), false).on_click(cx.listener(
                        |s, _, _, cx| {
                            let en = !english();
                            s.cfg.lang = Some(if en { "en" } else { "ko" }.into());
                            apply_language(s.cfg.lang.as_deref());
                            if s.cfg_ready
                                && let Err(e) = s.pending_save.save(&s.cfg)
                            {
                                s.fail(e)
                            }
                            // 워커가 이전 언어로 실행 중이면 새 언어로 다시 시작한다.
                            s.warm = false;
                            let _ = s.commands.send(Command::Reset);
                            cx.notify()
                        },
                    )))
                    .child(div().w(px(1.)).h(px(22.)).bg(rgb(BORDER)))
                    .child(
                        button("settings", "⚙", self.settings_open)
                            .w(px(34.))
                            .px(px(0.))
                            .text_size(px(16.))
                            .font_family(ICON_FONT)
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.settings_open ^= true;
                                cx.notify()
                            })),
                    )
                    .child(
                        button("out", "↗", false)
                            .tooltip(tip(t("출력 폴더 열기", "Open output folder")))
                            .on_click(cx.listener(|s, _, _, _| {
                                let path = s.cfg.output_dir();
                                let _ = std::fs::create_dir_all(&path);
                                let _ = std::process::Command::new("explorer.exe").arg(path).spawn();
                            })),
                    ),
            )
    }
}
