use super::*;

const LIMIT: usize = 20;

fn prepend_files(recent: &mut Vec<PathBuf>, paths: &[PathBuf]) {
    for path in paths.iter().rev() {
        recent.retain(|p| p != path);
        recent.insert(0, path.clone());
        recent.truncate(LIMIT);
    }
}

impl Studio {
    pub(super) fn record_files(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) {
        prepend_files(&mut self.cfg.recent_files, paths);
        self.schedule_save(cx);
    }

    fn reopen(&mut self, path: &PathBuf, append: bool, cx: &mut Context<Self>) {
        self.recent_open = false;
        if !path.is_file() {
            self.cfg.recent_files.retain(|p| p != path);
            self.schedule_save(cx);
            self.fail(anyhow::anyhow!(tr!(
                "파일을 찾을 수 없습니다 {}",
                "File not found {}",
                path.display()
            )));
        } else if let Err(e) = self.open_media(std::slice::from_ref(path), append, cx) {
            self.fail(e);
        }
        cx.notify();
    }

    pub(super) fn recent_overlay(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let files = &self.cfg.recent_files;
        let close = cx.listener(|s, _: &ClickEvent, _, cx| {
            s.recent_open = false;
            cx.notify();
        });
        let content = column()
            .id("recent-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .when(files.is_empty(), |d| {
                d.child(label(t("최근에 연 파일이 없습니다", "No recent files")))
            })
            .children(files.iter().enumerate().map(|(i, path)| {
                let name = path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                let full = path.display().to_string();
                let path = path.clone();
                column()
                    .id(("recent-file", i))
                    .flex_none()
                    .gap(px(2.))
                    .p(px(8.))
                    .rounded(px(6.))
                    .cursor_pointer()
                    .hover(|d| d.bg(rgb(BORDER)))
                    .tooltip(tip(full.clone()))
                    .child(div().truncate().child(name))
                    .child(label(full).truncate())
                    .on_click(cx.listener(move |s, e: &ClickEvent, _, cx| s.reopen(&path, e.modifiers().control, cx)))
            }));
        div()
            .id("recent-backdrop")
            .absolute()
            .inset_0()
            .size_full()
            .occlude()
            .flex()
            .items_center()
            .justify_center()
            .bg(rgba(0x00000099))
            .on_click(close)
            .child(
                column()
                    .id("recent-dialog")
                    .w(px(660.))
                    .h(px(460.))
                    .p(px(18.))
                    .bg(rgb(PANEL))
                    .rounded(px(12.))
                    .border_1()
                    .border_color(rgb(BORDER))
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .child(
                        row()
                            .child(
                                div()
                                    .flex_1()
                                    .text_size(px(17.))
                                    .child(t("최근에 연 파일", "Recent files")),
                            )
                            .when(!files.is_empty(), |r| {
                                r.child(
                                    icon_button("recent-clear", widgets::TRASH_ICON, t("목록 지우기", "Clear list"))
                                        .on_click(cx.listener(|s, _, _, cx| {
                                            s.cfg.recent_files.clear();
                                            s.schedule_save(cx);
                                            cx.notify();
                                        })),
                                )
                            })
                            .child(close_button("recent-close").on_click(
                                cx.listener(|s, _, _, cx| {
                                    s.recent_open = false;
                                    cx.notify();
                                }),
                            )),
                    )
                    .child(self.overlay_scroll.wrap(content)),
            )
    }
}

#[core::prelude::v1::test]
fn recent_order_and_limit() {
    let mut files = Vec::new();
    let paths: Vec<_> = (0..25).map(|i| PathBuf::from(format!("{i}.png"))).collect();
    prepend_files(&mut files, &paths);
    assert_eq!(files, paths[..LIMIT]);
    prepend_files(&mut files, &paths[8..10]);
    assert_eq!(&files[..2], &paths[8..10]);
    assert_eq!(files[2], paths[0]);
    assert_eq!(files.len(), LIMIT);
    assert_eq!(files[10], paths[10]);
}
