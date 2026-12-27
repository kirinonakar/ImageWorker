use super::*;

impl Studio {
    pub(super) fn check_environment(&mut self) {
        if !self.cfg_ready {
            self.diagnostics = Some(
                t(
                    "settings.json 읽기 실패 · 설정 파일을 확인하세요",
                    "Cannot read settings.json · check your settings file",
                )
                .into(),
            );
            return;
        }
        self.diagnostic_seq += 1;
        let seq = self.diagnostic_seq;
        let send = self.events.clone();
        let cfg = self.cfg.clone();
        self.diagnostics = Some(t("환경 확인 중…", "Checking environment…").into());
        thread::spawn(move || {
            let _ = send.send_blocking(Event::Diagnostics(
                seq,
                imageworker::diagnostics::report(&cfg),
            ));
        });
    }

    pub(super) fn diagnostic_panel(&self, report: &str, cx: &mut Context<Self>) -> Div {
        column()
            .flex_1()
            .min_h_0()
            .gap(px(12.))
            .child(
                row()
                    .justify_between()
                    .child(label(t("환경 진단", "Diagnostics")))
                    .child(
                        row()
                            .child(
                                button("diag-refresh", t("다시 검사", "Refresh"), false).on_click(
                                    cx.listener(|s, _, _, cx| {
                                        s.check_environment();
                                        cx.notify();
                                    }),
                                ),
                            )
                            .child(button("diag-copy", t("복사", "Copy"), false).on_click(
                                cx.listener(|s, _, _, cx| {
                                    if let Some(text) = &s.diagnostics {
                                        cx.write_to_clipboard(ClipboardItem::new_string(
                                            text.clone(),
                                        ));
                                    }
                                }),
                            ))
                            .child(button("diag-close", t("닫기", "Close"), false).on_click(
                                cx.listener(|s, _, _, cx| {
                                    s.diagnostics = None;
                                    cx.notify();
                                }),
                            )),
                    ),
            )
            .child(
                column()
                    .id("diag-report")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .gap(px(8.))
                    .children(report.lines().map(|line| {
                        div()
                            .flex_none()
                            .rounded(px(6.))
                            .p(px(10.))
                            .bg(rgb(PANEL))
                            .text_color(rgb(if line.starts_with("[OK]") {
                                0x80d6b0
                            } else {
                                0xffc857
                            }))
                            .child(line.to_owned())
                    })),
            )
    }
}
