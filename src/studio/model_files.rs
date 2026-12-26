use super::*;

#[derive(Default)]
pub(super) struct Editor {
    selected: String,
    edits: BTreeMap<String, BTreeMap<String, String>>,
    picking: bool,
}

fn display_order<'a>(
    files: &'a [ModelFile],
    extra_loras: &'a [ModelFile],
) -> impl Iterator<Item = &'a ModelFile> {
    files
        .iter()
        .filter(|r| r.key != "lora")
        .chain(files.iter().filter(|r| r.key == "lora"))
        .chain(extra_loras)
}

fn title(key: &str) -> &str {
    match key {
        "model_path" => "Model · Checkpoint",
        "diffusion_model_path" => "Model · Diffusion",
        "high_noise_diffusion_model_path" => "Model · High noise",
        "llm_path" => "Text encoder",
        "t5xxl_path" => "Text encoder · T5 XXL",
        "clip_l_path" => "CLIP L",
        "clip_g_path" => "CLIP G",
        "vae_path" => "VAE",
        "audio_vae_path" => "Audio VAE",
        "tokenizer" => "Tokenizer",
        "lora" => "LoRA",
        _ if key.starts_with("preset/") => t("저장된 LoRA", "Saved LoRA"),
        _ => key,
    }
}

pub(super) fn availability(ready: bool) -> Div {
    div()
        .flex_none()
        .font_family(ICON_FONT)
        .text_size(px(16.))
        .text_color(rgb(if ready { GREEN } else { 0xff6068 }))
        .child(if ready { "✓" } else { "✕" })
}

impl Studio {
    pub(super) fn open_model_editor(&mut self) {
        if self.model_editor.is_some() {
            return;
        }
        let Some(id) = self
            .cat
            .models
            .get(self.current)
            .map(|m| &m.id)
            .or_else(|| self.cat.combinations.keys().next())
        else {
            return;
        };
        let mut editor = Editor::default();
        editor.selected = id.clone();
        self.model_editor = Some(editor);
    }

    fn pick_component(&mut self, key: String, cx: &mut Context<Self>) {
        let Some(editor) = self.model_editor.as_mut() else {
            return;
        };
        if editor.picking {
            return;
        }
        editor.picking = true;
        let id = editor.selected.clone();
        let root = self.cfg.root.clone();
        let extensions: &[&str] = if key == "tokenizer" {
            &["json"]
        } else {
            &["safetensors", "gguf", "pth"]
        };
        let picker = rfd::AsyncFileDialog::new()
            .set_directory(&root)
            .set_title(title(&key))
            .add_filter(t("모델 파일", "Model files"), extensions);
        cx.spawn(async move |this, cx| {
            let picked = picker.pick_file().await;
            let _ = this.update(cx, |s, cx| {
                let Some(editor) = s.model_editor.as_mut() else {
                    return;
                };
                if !editor.picking || s.cfg.root != root {
                    return;
                }
                editor.picking = false;
                cx.notify();
                let Some(file) = picked else { return };
                let Ok(path) = file.path().strip_prefix(&root) else {
                    s.fail(anyhow::anyhow!(t(
                        "설정된 모델 폴더 안의 파일을 선택하세요",
                        "Choose a file inside the configured model folder"
                    )));
                    return;
                };
                let value = path.to_string_lossy().replace('\\', "/");
                if (key == "lora" || key.starts_with("preset/")) && !value.starts_with("loras/") {
                    s.fail(anyhow::anyhow!(t(
                        "LoRA는 모델 폴더의 loras 안에서 선택하세요",
                        "Choose a LoRA under the model folder’s loras directory"
                    )));
                    return;
                }
                editor.edits.entry(id).or_default().insert(key, value);
            });
        })
        .detach();
    }

    fn save_model_files(&mut self, cx: &mut Context<Self>) -> Result<()> {
        let editor = self.model_editor.as_ref().unwrap();
        if editor.picking {
            return Ok(());
        }
        let selected = editor.selected.clone();
        let edits = &editor.edits;
        let (cfg, cat) = self.cfg.edit_files(&self.cat, edits)?;
        cfg.save()?;
        let current = self.cat.models.get(self.current).map(|m| &m.id);
        let index = cat.models.iter().position(|m| Some(&m.id) == current);
        if let Some(id) = current
            && let Some(changes) = edits.get(id)
        {
            cat.update_loras(&self.cat, id, &mut self.settings, changes);
        }
        self.cat = cat;
        self.cfg = cfg;
        self.current = index.unwrap_or_default();
        if index.is_none() && !self.cat.models.is_empty() {
            self.select(self.current, cx);
        }
        let mut editor = Editor::default();
        if self.cat.combinations.contains_key(&selected) {
            editor.selected = selected;
            self.model_editor = Some(editor);
        } else {
            self.model_editor = None;
            self.open_model_editor();
        }
        self.error = false;
        self.status = t("모델 조합을 저장했습니다", "Model files saved").into();
        Ok(())
    }

    pub(super) fn model_panel(&self, editor: &Editor, cx: &mut Context<Self>) -> Div {
        let mut list = column()
            .id("combos")
            .w(relative(0.34))
            .min_w(px(125.))
            .h_full()
            .overflow_y_scroll();
        for (i, (id, _)) in self.cat.combinations.iter().enumerate() {
            let active = id == &editor.selected;
            let name = id.clone();
            let missing = self.cfg.missing_count(&self.cat, id);
            list = list.child(
                column()
                    .id(("combo", i))
                    .flex_none()
                    .p(px(9.))
                    .rounded(px(7.))
                    .cursor_pointer()
                    .bg(rgb(if active { 0x1d3a57 } else { PANEL }))
                    .hover(|d| d.bg(rgb(0x354455)))
                    .child(
                        row().child(availability(missing == 0)).child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .text_size(px(13.))
                                .child(id.clone()),
                        ),
                    )
                    .when(missing > 0, |d| {
                        d.child(
                            label(tr!("누락 {}개", "{} missing", missing))
                                .text_color(rgb(0xffb66b)),
                        )
                    })
                    .on_click(cx.listener(move |s, _, _, cx| {
                        s.model_editor.as_mut().unwrap().selected = name.clone();
                        cx.notify()
                    })),
            );
        }
        let id = &editor.selected;
        let mut form = column()
            .id("combo-form")
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_y_scroll()
            .child(div().font_weight(FontWeight::SEMIBOLD).child(id.clone()));
        let extra = self.cfg.extra_loras(&self.cat, id);
        for (i, r) in display_order(&self.cat.combinations[id], &extra).enumerate() {
            let edited = editor.edits.get(id).and_then(|e| e.get(&r.key));
            let missing = r.missing && edited.is_none();
            let mut name = title(&r.key).to_owned();
            if edited.is_some() {
                name.push_str(t(" · 변경됨", " · Edited"));
            } else if r.custom {
                name.push_str(t(" · 사용자 지정", " · Custom"));
            }
            if missing {
                name.push_str(&tr!(
                    " · 누락 (기본값 {})",
                    " · Missing (default {})",
                    r.expected
                ));
            }
            let value = edited.unwrap_or(&r.value);
            let caption = if !value.is_empty() {
                value.clone()
            } else if edited.is_some() {
                t("자동 선택", "Automatic").into()
            } else {
                t("파일 선택…", "Choose file…").into()
            };
            let key = r.key.clone();
            let reset = key.clone();
            let pick = row()
                .id(("file-pick", i))
                .flex_1()
                .min_w_0()
                .cursor_pointer()
                .rounded(px(7.))
                .p(px(8.))
                .bg(rgb(0x293240))
                .hover(|d| d.bg(rgb(0x354455)))
                .child(div().flex_1().min_w_0().text_size(px(13.)).child(caption))
                .child(label("…").text_color(rgb(ACCENT)))
                .on_click(cx.listener(move |s, _, _, cx| s.pick_component(key.clone(), cx)));
            let automatic = button(("file-auto", i), t("자동", "Auto"), false).on_click(
                cx.listener(move |s, _, _, cx| {
                    let e = s.model_editor.as_mut().unwrap();
                    e.edits
                        .entry(e.selected.clone())
                        .or_default()
                        .insert(reset.clone(), String::new());
                    cx.notify()
                }),
            );
            form = form.child(
                column()
                    .flex_none()
                    .gap(px(3.))
                    .child(label(name).when(missing, |d| d.text_color(rgb(0xffb66b))))
                    .child(
                        row()
                            .child(pick)
                            .when(!r.key.starts_with("preset/"), |d| d.child(automatic)),
                    ),
            );
        }
        column()
            .flex_1()
            .min_h_0()
            .child(
                row()
                    .justify_between()
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(t("모델 설정", "Model settings")),
                    )
                    .child(
                        row()
                            .child(button("combo-save", t("저장", "Save"), true).on_click(
                                cx.listener(|s, _, _, cx| {
                                    if let Err(e) = s.save_model_files(cx) {
                                        s.fail(e)
                                    }
                                    cx.notify()
                                }),
                            ))
                            .child(button("combo-close", t("닫기", "Close"), false).on_click(
                                cx.listener(|s, _, _, cx| {
                                    s.model_editor = None;
                                    cx.notify()
                                }),
                            )),
                    ),
            )
            .child(label(t(
                "파일명을 눌러 모델 폴더에서 선택하세요. 자동을 누르면 기본 조합으로 돌아갑니다.",
                "Click a filename to browse the model folder. Auto restores default matching.",
            )))
            .child(row().flex_1().min_h_0().child(list).child(form))
    }
}

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn model_file_panel_renders_available_and_missing_models() -> Result<()> {
    let temp = tempfile::tempdir()?;
    for path in ["checkpoints/model.safetensors", "unet/flux1-dev.gguf"] {
        let file = temp.path().join(path);
        std::fs::create_dir_all(file.parent().unwrap())?;
        std::fs::write(file, [])?;
    }
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1280.), px(840.)), |_, cx| {
        cx.new(|cx| {
            let s = Studio::new(cx);
            s.events.close();
            s
        })
    })?;
    app.run_until_parked();
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        s.cfg.root = temp.path().into();
        s.cat = s.cfg.catalog()?;
        let wan = &s.cat.combinations["wan2.2_t2v_turbo"];
        let keys: Vec<_> = display_order(wan, &[]).map(|r| r.key.as_str()).collect();
        assert_eq!(
            keys,
            [
                "diffusion_model_path",
                "high_noise_diffusion_model_path",
                "t5xxl_path",
                "vae_path",
                "lora"
            ]
        );
        s.current = 0;
        s.page = Page::Models;
        s.open_model_editor();
        assert_eq!(
            s.cfg.missing_count(&s.cat, "checkpoints/model.safetensors"),
            0
        );
        assert_eq!(s.cfg.missing_count(&s.cat, "unet/flux1-dev.gguf"), 3);
        assert_eq!(
            s.model_editor.as_ref().unwrap().selected,
            "unet/flux1-dev.gguf"
        );
        cx.notify();
        Ok(())
    })??;
    app.run_until_parked();
    app.update_window(handle.into(), |_, window, cx| window.draw(cx).clear(cx))?;
    Ok(())
}
