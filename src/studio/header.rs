use super::*;

impl Studio {
    fn monitor(&self) -> Div {
        let stat = |name: &'static str, value: f32, unit: &'static str| {
            let (display, fraction, color) = if value.is_finite() {
                (
                    format!("{value:.0}{unit}"),
                    (value / 100.).clamp(0., 1.),
                    if value >= 90. { 0xff6b6b } else { ACCENT },
                )
            } else {
                ("–".into(), 0., ACCENT)
            };
            column()
                .flex_none()
                .gap(px(2.))
                .child(
                    row()
                        .gap(px(3.))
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
                                .text_color(rgb(color))
                                .child(display),
                        ),
                )
                .child(
                    div()
                        .h(px(2.))
                        .bg(rgb(BORDER))
                        .child(div().h_full().w(relative(fraction)).bg(rgb(color))),
                )
        };
        row()
            .gap(px(8.))
            .flex_none()
            .child(stat("CPU", self.stats.cpu, "%"))
            .child(stat("MEM", self.stats.mem, "%"))
            .child(stat("GPU", self.stats.gpu, "%"))
            .child(stat("VRAM", self.stats.vram, "%"))
            .child(stat("TEMP", self.stats.temp, "°C"))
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
                                tr!("● 확장 중 +{}", "● Enhance +{}", self.queue.len())
                            }
                        } else if self.busy {
                            if self.queue.is_empty() {
                                t("●  생성 중", "●  Generating").to_string()
                            } else {
                                tr!("● 생성 중 +{}", "● Generate +{}", self.queue.len())
                            }
                        } else if self.warm {
                            t("●  모델 유지 중", "●  Model warm").to_string()
                        } else {
                            t("○  대기 중", "○  Idle").to_string()
                        })
                        .w(px(96.))
                        .flex_none()
                        .truncate()
                        .text_color(rgb(ACCENT)),
                    )
                    .child(
                        button("clear", t("메모리 정리", "Clear memory"), false)
                            .w(px(104.))
                            .px(px(4.))
                            .on_click(cx.listener(|s, _, _, cx| {
                                if s.commands.send(Command::Clear).is_ok() {
                                    s.set_status(if s.busy {
                                        t("현재 작업이 끝나면 메모리를 정리합니다", "Will clear memory after the current job finishes")
                                    } else {
                                        t("메모리 정리 중…", "Clearing memory…")
                                    }.into());
                                }
                                cx.notify()
                            })),
                    )
                    .child(
                        button("lang", t("EN", "KO"), false)
                            .w(px(40.))
                            .px(px(4.))
                            .on_click(cx.listener(|s, _, _, cx| {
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
                            })),
                    )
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
                                let _ =
                                    std::process::Command::new("explorer.exe").arg(path).spawn();
                            })),
                    ),
            )
    }
}
