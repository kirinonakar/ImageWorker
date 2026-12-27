use super::*;

pub(super) fn app_icon() -> Option<Arc<RenderImage>> {
    let source = image::load_from_memory(include_bytes!("../../app.png"))
        .ok()?
        .to_rgba8();
    let mut image = image::imageops::resize(&source, 64, 64, image::imageops::FilterType::Lanczos3);
    // GPUI render frames are BGRA, matching the video poster conversion.
    for pixel in image.pixels_mut() {
        pixel.0.swap(0, 2);
    }
    Some(Arc::new(RenderImage::new(vec![image::Frame::new(image)])))
}
fn mcp_config() -> String {
    let exe = std::env::current_exe()
        .ok()
        .map(|p| p.with_file_name("iw.exe"))
        .unwrap_or_else(|| PathBuf::from("iw.exe"));
    let command = exe.to_string_lossy().replace('\\', "/");
    serde_json::to_string_pretty(&json!({
        "mcpServers": {
            "imageworker": {
                "command": command,
                "args": ["mcp"]
            }
        }
    }))
    .unwrap_or_default()
}

impl Studio {
    pub(super) fn mcp_panel(&self, cx: &mut Context<Self>) -> Div {
        let config = mcp_config();
        let copy = config.clone();
        column()
            .flex_1()
            .min_h_0()
            .gap(px(12.))
            .child(
                row()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(18.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(t("MCP 설정", "MCP Settings")),
                    )
                    .child(
                        row()
                            .child(button(
                                "mcp-copy",
                                t("JSON 복사", "Copy JSON"),
                                false,
                            )
                            .on_click(
                                cx.listener(move |s, _, _, cx| {
                                    cx.write_to_clipboard(ClipboardItem::new_string(copy.clone()));
                                    s.error = false;
                                    s.status = t(
                                        "MCP 설정 JSON을 클립보드에 복사했습니다",
                                        "Copied MCP settings JSON to clipboard",
                                    )
                                    .into();
                                    cx.notify()
                                }),
                            ))
                            .child(button(
                                "mcp-close",
                                t("닫기", "Close"),
                                false,
                            )
                            .on_click(cx.listener(
                                |s, _, _, cx| {
                                    s.mcp_open = false;
                                    cx.notify()
                                },
                            ))),
                    ),
            )
            .child(label(
                t("MCP 클라이언트의 stdio 서버 설정에 붙여넣습니다. iw.exe는 이 실행 파일과 같은 폴더에 있어야 합니다.",
                "Paste into your MCP client's stdio server settings. iw.exe must sit in the same folder as this executable.",
            )))
            .child(
                div()
                    .id("mcp-json")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .rounded(px(10.))
                    .p(px(14.))
                    .bg(rgb(0x141920))
                    .border_1()
                    .border_color(rgb(BORDER))
                    .font_family("Consolas")
                    .text_size(px(12.))
                    .child(config),
            )
    }
    /// 상단 설정 아이콘의 하위 메뉴. 바깥을 클릭하면 닫힌다.
    pub(super) fn settings_menu(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        div()
            .id("settings-backdrop")
            .absolute()
            .inset_0()
            .size_full()
            .occlude()
            .on_click(cx.listener(|s, _, _, cx| {
                s.settings_open = false;
                cx.notify()
            }))
            .child(
                column()
                    .absolute()
                    .top(px(64.))
                    .right(px(20.))
                    .w(px(208.))
                    .gap(px(4.))
                    .p(px(8.))
                    .rounded(px(10.))
                    .bg(rgb(PANEL))
                    .border_1()
                    .border_color(rgb(BORDER))
                    .child(
                        menu_item("menu-root", t("모델 폴더", "Model folder"), false).on_click(
                            cx.listener(|s, _, _, cx| {
                                s.settings_open = false;
                                s.pick(Pick::Root, cx);
                                cx.notify()
                            }),
                        ),
                    )
                    .child(
                        menu_item("menu-out", t("출력 폴더", "Output folder"), false).on_click(
                            cx.listener(|s, _, _, cx| {
                                s.settings_open = false;
                                s.pick(Pick::Output, cx);
                                cx.notify()
                            }),
                        ),
                    )
                    .child(
                        menu_item("menu-cuda", t("CUDA 경로", "CUDA path"), false).on_click(
                            cx.listener(|s, _, _, cx| {
                                s.settings_open = false;
                                s.pick(Pick::Cuda, cx);
                                cx.notify()
                            }),
                        ),
                    )
                    .child(
                        menu_item("menu-model-files", t("모델 설정", "Model settings"), self.model_editor.is_some())
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.settings_open = false;
                                s.mcp_open = false;
                                s.diagnostics = None;
                                s.open_model_editor(cx);
                                cx.notify()
                            })),
                    )
                    .child(
                        menu_item("menu-mcp", t("MCP 설정", "MCP Settings"), self.mcp_open)
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.settings_open = false;
                                s.model_editor = None;
                                s.diagnostics = None;
                                s.mcp_open = true;
                                cx.notify()
                            })),
                    )
                    .child(
                        menu_item("menu-diagnostics", t("환경 진단", "Diagnostics"), self.diagnostics.is_some())
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.settings_open = false;
                                s.mcp_open = false;
                                s.model_editor = None;
                                s.check_environment();
                                cx.notify()
                            })),
                    ),
            )
    }
    pub(super) fn about_overlay(&self, cx: &mut Context<Self>) -> Div {
        const REPO: &str = "https://github.com/kirinonakar/ImageWorker";
        div()
            .absolute()
            .inset_0()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .bg(rgba(0x000000aa))
            .occlude()
            .child(
                column()
                    .w(px(360.))
                    .items_center()
                    .gap(px(14.))
                    .p(px(26.))
                    .rounded(px(14.))
                    .bg(rgb(PANEL))
                    .border_1()
                    .border_color(rgb(BORDER))
                    .child(match self.icon.clone() {
                        Some(icon) => img(icon)
                            .size(px(72.))
                            .rounded(px(14.))
                            .object_fit(ObjectFit::Contain)
                            .into_any_element(),
                        None => div()
                            .bg(rgb(ACCENT))
                            .text_color(rgb(BG))
                            .rounded(px(14.))
                            .px(px(18.))
                            .py(px(12.))
                            .text_size(px(28.))
                            .font_weight(FontWeight::BOLD)
                            .child("IW")
                            .into_any_element(),
                    })
                    .child(
                        div()
                            .text_size(px(20.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("ImageWorker"),
                    )
                    .child(
                        div()
                            .id("about-github")
                            .cursor_pointer()
                            .text_size(px(13.))
                            .text_color(rgb(ACCENT))
                            .hover(|s| s.text_color(rgb(0x86c1ff)))
                            .child("github.com/kirinonakar/ImageWorker")
                            .on_click(cx.listener(|_, _, _, cx| cx.open_url(REPO))),
                    )
                    .child(
                        button("about-close", t("닫기", "Close"), false)
                            .w_full()
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.about_open = false;
                                cx.notify()
                            })),
                    ),
            )
    }
}
