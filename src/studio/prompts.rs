use super::*;

const HISTORY_LIMIT: usize = 50;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum List {
    History,
    Favorites,
}

impl List {
    fn items(self, cfg: &Config) -> &[String] {
        match self {
            Self::History => &cfg.prompt_history,
            Self::Favorites => &cfg.favorite_prompts,
        }
    }

    fn edit(self, cfg: &mut Config, text: &str, add: bool) {
        let items = match self {
            Self::History => &mut cfg.prompt_history,
            Self::Favorites => &mut cfg.favorite_prompts,
        };
        items.retain(|item| item != text);
        if add {
            items.insert(0, text.to_owned());
            if self == Self::History {
                items.truncate(HISTORY_LIMIT);
            }
        }
    }
}

pub(super) fn read_prompt(path: &std::path::Path) -> Result<String> {
    use std::io::Read;
    const LIMIT: u64 = 1024 * 1024;
    let mut text = String::new();
    std::fs::File::open(path)?
        .take(LIMIT + 1)
        .read_to_string(&mut text)
        .with_context(|| format!("{} (UTF-8)", path.display()))?;
    ensure!(
        text.len() as u64 <= LIMIT,
        "{}",
        t("프롬프트 파일은 1 MB까지 지원합니다", "Prompt files must be 1 MB or smaller")
    );
    let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    ensure!(
        !text.trim().is_empty(),
        "{}",
        t("빈 프롬프트 파일입니다", "Empty prompt file")
    );
    Ok(text)
}

impl Studio {
    pub(super) fn remember_prompt(&mut self, text: &str, cx: &mut Context<Self>) {
        if !self.cfg_ready
            || text.trim().is_empty()
            || self.cfg.prompt_history.first().is_some_and(|p| p == text)
        {
            return;
        }
        List::History.edit(&mut self.cfg, text, true);
        self.schedule_save(cx);
    }

    pub(super) fn set_prompt(&mut self, text: String, cx: &mut Context<Self>) {
        self.prompt.update(cx, |p, cx| p.set_text(text, cx));
        self.prompt_undo = None;
        self.prompt_list = None;
        cx.notify();
    }

    fn update_prompts(&mut self, list: List, text: &str, add: bool, cx: &mut Context<Self>) {
        if !self.cfg_ready || text.trim().is_empty() {
            return;
        }
        let mut updated = self.cfg.clone();
        list.edit(&mut updated, text, add);
        self.save_prompt_lists(updated, cx);
    }

    fn save_prompt_lists(&mut self, updated: Config, cx: &mut Context<Self>) {
        match self.pending_save.save(&updated) {
            Ok(()) => self.cfg = updated,
            Err(e) => {
                self.prompt_list = None;
                self.fail(e);
            }
        }
        cx.notify();
    }

    pub(super) fn prompt_buttons(&self, cx: &mut Context<Self>) -> Div {
        column().flex_none().gap(px(6.)).children(
            [
                (
                    "prompt-history",
                    "\u{E81C}",
                    t("프롬프트 히스토리", "Prompt history"),
                    List::History,
                ),
                (
                    "prompt-favorites",
                    "\u{E734}",
                    t("프롬프트 즐겨찾기", "Favorite prompts"),
                    List::Favorites,
                ),
            ]
            .map(|(id, glyph, title, list)| {
                icon_button(id, glyph, title)
                    .h(px(30.))
                    .on_click(cx.listener(move |s, _, window, cx| {
                        s.prompt_list = Some(list);
                        s.overlay_scroll = ListScroll::default();
                        s.window_focus.focus(window, cx);
                        cx.notify();
                    }))
            }),
        )
    }

    pub(super) fn prompt_overlay(&self, list: List, cx: &mut Context<Self>) -> Stateful<Div> {
        let items = list.items(&self.cfg);
        let history = list == List::History;
        let title = if history {
            t("프롬프트 히스토리", "Prompt history")
        } else {
            t("프롬프트 즐겨찾기", "Favorite prompts")
        };
        let content = column()
            .id(if history {
                "recent-prompts"
            } else {
                "saved-prompts"
            })
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .when(items.is_empty(), |d| {
                d.child(label(t("저장된 프롬프트가 없습니다", "No saved prompts")))
            })
            .children(items.iter().enumerate().map(|(i, text)| {
                let text = SharedString::from(text.clone());
                let apply = text.clone();
                let remove = text.clone();
                let copy = text.clone();
                let favorite = self.cfg.favorite_prompts.iter().any(|p| p == text.as_str());
                row()
                    .id(("prompt-card", i))
                    .flex_none()
                    .rounded(px(8.))
                    .p(px(10.))
                    .bg(rgb(BG))
                    .cursor_pointer()
                    .hover(|style| style.bg(rgb(0x232b36)))
                    .on_click(cx.listener(move |s, _, _, cx| {
                        s.set_prompt(apply.to_string(), cx);
                    }))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_size(px(13.))
                            .child(text.clone()),
                    )
                    .when(history, |r| {
                        r.child(
                            icon_button(
                                format!("prompt-star-{i}"),
                                if favorite { "\u{E735}" } else { "\u{E734}" },
                                if favorite {
                                    t("즐겨찾기 해제", "Remove from favorites")
                                } else {
                                    t("즐겨찾기 저장", "Add to favorites")
                                },
                            )
                            .when(favorite, |d| d.text_color(rgb(0xffc857)))
                            .on_click(cx.listener(move |s, _, _, cx| {
                                cx.stop_propagation();
                                s.update_prompts(List::Favorites, &text, !favorite, cx);
                            })),
                        )
                    })
                    .child(
                        icon_button(
                            format!("prompt-item-copy-{i}"),
                            "\u{E8C8}",
                            t("프롬프트 복사", "Copy prompt"),
                        )
                        .on_click(cx.listener(move |_, _, _, cx| {
                            cx.write_to_clipboard(ClipboardItem::new_string(copy.to_string()));
                            cx.stop_propagation();
                        })),
                    )
                    .child(
                        icon_button(
                            format!("prompt-remove-{i}"),
                            widgets::TRASH_ICON,
                            if history {
                                t("히스토리에서 삭제", "Remove from history")
                            } else {
                                t("즐겨찾기에서 삭제", "Remove from favorites")
                            },
                        )
                        .on_click(cx.listener(move |s, _, _, cx| {
                            cx.stop_propagation();
                            s.update_prompts(list, &remove, false, cx);
                        })),
                    )
            }));
        div()
            .id("prompt-backdrop")
            .absolute()
            .inset_0()
            .size_full()
            .occlude()
            .flex()
            .items_center()
            .justify_center()
            .bg(rgba(0x00000099))
            .on_click(cx.listener(|s, _, _, cx| {
                s.prompt_list = None;
                cx.notify();
            }))
            .child(
                column()
                    .id("prompt-dialog")
                    .w(px(760.))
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
                                    .child(format!("{title}  ·  {}", items.len())),
                            )
                            .when(!history, |r| {
                                let current = self.prompt.read(cx).text();
                                let can_save = self.cfg_ready
                                    && !current.trim().is_empty()
                                    && !items.contains(&current);
                                r.child(
                                    button(
                                        "prompt-save",
                                        t("현재 프롬프트 저장", "Save current prompt"),
                                        can_save,
                                    )
                                    .when(!can_save, |d| d.opacity(0.45))
                                    .on_click(cx.listener(move |s, _, _, cx| {
                                        if can_save {
                                            s.update_prompts(list, &current, true, cx);
                                        }
                                    })),
                                )
                            })
                            .when(history && self.cfg_ready && !items.is_empty(), |r| {
                                r.child(
                                    icon_button(
                                        "prompt-history-clear",
                                        widgets::TRASH_ICON,
                                        t("히스토리 모두 삭제", "Clear all prompt history"),
                                    )
                                    .on_click(cx.listener(|s, _, _, cx| {
                                        let mut updated = s.cfg.clone();
                                        updated.prompt_history.clear();
                                        s.save_prompt_lists(updated, cx);
                                    })),
                                )
                            })
                            .child(close_button("prompt-close").on_click(
                                cx.listener(|s, _, _, cx| {
                                    s.prompt_list = None;
                                    cx.notify();
                                }),
                            )),
                    )
                    .child(self.overlay_scroll.wrap(content)),
            )
    }
}
