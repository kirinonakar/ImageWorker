use super::*;
use video_install::{Package, Weight};

const ADD_UPSCALER: &str = "add-upscaler";

pub(super) struct Editor {
    list_scroll: ListScroll,
    form_scroll: ListScroll,
    search: Field,
    selected: String,
    edits: BTreeMap<String, BTreeMap<String, String>>,
    upscale_preview: Option<(Config, Catalog)>,
    picking: bool,
    package: Option<Package>,
    weights: [Vec<Weight>; Package::ALL.len()],
}

impl Editor {
    fn upscale_catalog<'a>(&'a self, original: &'a Catalog) -> &'a Catalog {
        self.upscale_preview
            .as_ref()
            .map_or(original, |(_, cat)| cat)
    }

    fn file_group(&self) -> &str {
        if self.package == Some(Package::Upscalers) {
            Catalog::UPSCALE_FILES
        } else {
            &self.selected
        }
    }
}

fn display_order<'a>(
    files: &'a [ModelFile],
    trailing: &'a [ModelFile],
) -> impl Iterator<Item = &'a ModelFile> {
    files
        .iter()
        .filter(|r| r.key != "lora")
        .chain(files.iter().filter(|r| r.key == "lora"))
        .chain(trailing)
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
        "ltx_spatial" => t(
            "공간 업스케일러 ×2 (선택)",
            "Spatial upscaler ×2 (optional)",
        ),
        "tokenizer" => "Tokenizer",
        _ if key.starts_with("ae/") => "Kandinsky ImageSR · FLUX AE",
        ADD_UPSCALER => t("업스케일 모델 추가", "Add upscale model"),
        _ if key.starts_with("model/") => t("업스케일 모델", "Upscale model"),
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
    pub(super) fn open_model_editor(&mut self, cx: &mut Context<Self>) {
        if self.model_editor.is_some() {
            return;
        }
        let id = self
            .cat
            .models
            .get(self.current)
            .map(|m| &m.id)
            .or_else(|| self.cat.combinations.keys().next());
        let search = field("", cx);
        cx.observe(&search, |_, _, cx| cx.notify()).detach();
        self.model_editor = Some(Editor {
            list_scroll: ListScroll::default(),
            form_scroll: ListScroll::default(),
            search,
            selected: id.cloned().unwrap_or_default(),
            package: id.is_none().then_some(Package::Vsr),
            weights: Package::ALL.map(|p| p.files(&self.cfg.root)),
            edits: BTreeMap::new(),
            upscale_preview: None,
            picking: false,
        });
    }

    fn pick_component(&mut self, key: String, cx: &mut Context<Self>) {
        let Some(editor) = self.model_editor.as_mut() else {
            return;
        };
        if editor.picking {
            return;
        }
        editor.picking = true;
        let id = editor.file_group().to_owned();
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
                let key = if key == ADD_UPSCALER {
                    let key = format!("model/{value}");
                    if editor
                        .upscale_catalog(&s.cat)
                        .upscale_files
                        .iter()
                        .any(|r| r.key == key || r.value == value)
                        || editor.edits.get(&id).is_some_and(|edits| {
                            edits.contains_key(&key) || edits.values().any(|v| v == &value)
                        })
                    {
                        s.fail(anyhow::anyhow!(t(
                            "이미 등록된 파일입니다",
                            "File already added"
                        )));
                        return;
                    }
                    key
                } else {
                    key
                };
                editor.edits.entry(id).or_default().insert(key, value);
            });
        })
        .detach();
    }

    fn change_upscale_list(&mut self, remove: Option<&str>, cx: &mut Context<Self>) {
        let editor = self.model_editor.as_mut().unwrap();
        let mut cfg = editor
            .upscale_preview
            .as_ref()
            .map_or(&self.cfg, |(cfg, _)| cfg)
            .clone();
        cfg.change_upscale_list(remove);
        let cat = match cfg.catalog() {
            Ok(cat) => cat,
            Err(err) => {
                self.fail(err);
                return;
            }
        };
        if let Some(slot) = remove {
            if let Some(changes) = editor.edits.get_mut(Catalog::UPSCALE_FILES) {
                changes.remove(&format!("model/{slot}"));
                changes.remove(&format!("ae/{slot}"));
            }
        } else {
            editor.edits.remove(Catalog::UPSCALE_FILES);
            editor.form_scroll = ListScroll::default();
        }
        editor.upscale_preview = Some((cfg, cat));
        cx.notify();
    }

    fn save_model_files(&mut self, cx: &mut Context<Self>) -> Result<()> {
        let editor = self.model_editor.as_ref().unwrap();
        if editor.picking {
            return Ok(());
        }
        let selected = editor.selected.clone();
        let package_open = editor.package.is_some();
        let edits = &editor.edits;
        let mut base = self.cfg.clone();
        if let Some((preview, _)) = &editor.upscale_preview {
            base.model_files.remove(Catalog::UPSCALE_FILES);
            if let Some(files) = preview.model_files.get(Catalog::UPSCALE_FILES) {
                base.model_files
                    .insert(Catalog::UPSCALE_FILES.into(), files.clone());
            }
        }
        let (mut cfg, cat) = base.edit_files(&self.cat, edits)?;
        let changed =
            editor.upscale_preview.is_some() || edits.contains_key(Catalog::UPSCALE_FILES);
        if changed {
            if !cat.upscalers.contains_key(&cfg.upscale) {
                cfg.upscale.clear();
            }
            if !cat.upscalers.contains_key(&cfg.video_upscale) {
                cfg.video_upscale.clear();
            }
        }
        self.pending_save.save(&cfg)?;
        let current = self.cat.models.get(self.current).map(|m| &m.id);
        let index = cat.models.iter().position(|m| Some(&m.id) == current);
        if let Some(id) = current
            && let Some(changes) = edits.get(id)
        {
            cat.update_loras(&self.cat, id, &mut self.settings, changes);
        }
        if changed && !cat.upscalers.contains_key(&self.settings.upscale) {
            self.settings.upscale.clear();
        }
        self.cat = cat;
        self.cfg = cfg;
        self.current = index.unwrap_or_default();
        if index.is_none() && !self.cat.models.is_empty() {
            self.select(self.current, cx);
        } else {
            self.prefetch_selected();
        }
        if package_open || self.cat.combinations.contains_key(&selected) {
            let editor = self.model_editor.as_mut().unwrap();
            editor.edits.clear();
            editor.upscale_preview = None;
        } else {
            self.model_editor = None;
            self.open_model_editor(cx);
        }
        self.error = false;
        self.status = t("모델 조합을 저장했습니다", "Model files saved").into();
        Ok(())
    }

    pub(super) fn model_panel(&self, editor: &Editor, cx: &mut Context<Self>) -> Div {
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
                            .when(
                                !self.cat.combinations.is_empty()
                                    || !editor.edits.is_empty()
                                    || editor.upscale_preview.is_some(),
                                |r| {
                                    r.child(button("combo-save", t("저장", "Save"), true).on_click(
                                        cx.listener(|s, _, _, cx| {
                                            if let Err(e) = s.save_model_files(cx) {
                                                s.fail(e)
                                            }
                                            cx.notify()
                                        }),
                                    ))
                                },
                            )
                            .child(close_button("combo-close").on_click(cx.listener(
                                |s, _, _, cx| {
                                    s.model_editor = None;
                                    cx.notify()
                                },
                            ))),
                    ),
            )
            .child(self.combinations_panel(editor, cx))
    }

    fn combinations_panel(&self, editor: &Editor, cx: &mut Context<Self>) -> Div {
        let query = editor.search.read(cx).text().to_lowercase();
        let terms: Vec<_> = query.split_whitespace().collect();
        let upscale_cat = editor.upscale_catalog(&self.cat);
        let models: HashMap<_, _> = self.cat.models.iter().map(|m| (m.id.as_str(), m)).collect();
        let mut found = false;
        let mut list = column().id("combos").flex_1().min_h_0().overflow_y_scroll();
        let video = Package::ALL.into_iter().map(|p| (Some(p), p.name()));
        let combinations = self.cat.combinations.keys().map(|id| (None, id.as_str()));
        for (i, (package, id)) in video.chain(combinations).enumerate() {
            let matches = match package {
                Some(Package::Upscalers) => {
                    let aliases = "업스케일 업스케일러 upscale upscalers";
                    sidebar::matches_search([id, aliases], &terms)
                        || upscale_cat.upscale_files.iter().any(|r| {
                            sidebar::matches_search([id, aliases, &r.value, &r.expected], &terms)
                        })
                        || upscale_cat.upscalers.iter().any(|(name, model)| {
                            sidebar::matches_search([id, aliases, name, &model.arch], &terms)
                        })
                }
                Some(Package::Vsr) => sidebar::matches_search(
                    [id, film::VSR_MODEL, "동영상 업스케일 video upscale"],
                    &terms,
                ),
                Some(Package::Film) => sidebar::matches_search(
                    [id, "film_net_fp32.pt", "프레임 보간 frame interpolation"],
                    &terms,
                ),
                Some(Package::Background) => sidebar::matches_search(
                    [
                        id,
                        "배경 제거 배경제거 RMBG 2.0 RMBG2.safetensors RMBG 3.0 RMBG-3.0-fp8.safetensors RMBG-3.0-nvfp4.safetensors rmbg3_int8_convrot.safetensors Qwen3-VL 4B FLUX.2 VAE BiRefNet-general-epoch_244.pth",
                    ],
                    &terms,
                ),
                None => match models.get(id) {
                    Some(model) => sidebar::matches_model(model, &terms),
                    None => sidebar::matches_search([id], &terms),
                },
            };
            if !matches {
                continue;
            }
            found = true;
            let active = editor.package == package && (package.is_some() || id == editor.selected);
            let name = id.to_owned();
            let missing = match package {
                Some(Package::Upscalers) => {
                    upscale_cat
                        .upscale_files
                        .iter()
                        .filter(|r| r.missing)
                        .count()
                        + usize::from(upscale_cat.upscale_files.is_empty())
                }
                Some(p) => self.video_installs[p as usize]
                    .missing(&self.cfg.root, &editor.weights[p as usize]),
                None => self.cfg.missing_count(&self.cat, id),
            };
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
                                .child(id.to_owned()),
                        ),
                    )
                    .when(missing > 0, |d| {
                        d.child(
                            label(tr!("누락 {}개", "{} missing", missing))
                                .text_color(rgb(0xffb66b)),
                        )
                    })
                    .on_click(cx.listener(move |s, _, _, cx| {
                        let editor = s.model_editor.as_mut().unwrap();
                        editor.form_scroll = ListScroll::default();
                        editor.package = package;
                        if package.is_none() {
                            editor.selected = name.clone();
                        }
                        cx.notify()
                    })),
            );
        }
        if !found {
            list = list.child(label(t("검색 결과가 없습니다", "No matches")));
        }
        let list = column()
            .w(relative(0.34))
            .min_w(px(125.))
            .h_full()
            .child(label(t("모델 검색", "Search models")))
            .child(editor.search.clone())
            .child(editor.list_scroll.wrap(list));
        let upscale = editor.package == Some(Package::Upscalers);
        if let Some(p) = editor.package
            && !upscale
        {
            let form = self.video_form(p, &editor.weights[p as usize], cx);
            return column()
                .flex_1()
                .min_h_0()
                .child(label(self.cfg.root.display().to_string()))
                .child(
                    row()
                        .flex_1()
                        .min_h_0()
                        .child(list)
                        .child(editor.form_scroll.wrap(form).h_full()),
                );
        }
        let id = editor.file_group();
        let heading = if upscale {
            Package::Upscalers.name()
        } else {
            id
        };
        let mut form = column()
            .id("combo-form")
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_y_scroll()
            .child(
                div()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(heading.to_owned()),
            );
        let mut extra = Vec::new();
        if upscale {
            form = form
                .child(label(self.cfg.root.display().to_string()))
                .child(row().flex_none().child(
                    button(ADD_UPSCALER, t("파일 추가…", "Add file…"), true).on_click(
                        cx.listener(|s, _, _, cx| s.pick_component(ADD_UPSCALER.into(), cx)),
                    ),
                ).child(
                    button("reset-upscalers", t("초기화", "Reset"), false)
                        .on_click(cx.listener(|s, _, _, cx| s.change_upscale_list(None, cx))),
                ))
                .child(label(t(
                    "제거해도 파일은 유지됩니다. 초기화하면 자동 검색 목록과 기본 파일로 돌아갑니다.",
                    "Removing a model keeps its file. Reset restores detected models and default files.",
                )));
            if editor.upscale_preview.is_some() {
                form = form.child(
                    label(t(
                        "목록 변경됨 · 저장하면 적용됩니다",
                        "List changed · Save to apply",
                    ))
                    .text_color(rgb(ACCENT)),
                );
            }
            if let Some(edits) = editor.edits.get(id) {
                for (key, value) in edits {
                    if key.starts_with("model/")
                        && !value.is_empty()
                        && !upscale_cat.upscale_files.iter().any(|r| &r.key == key)
                    {
                        extra.push(ModelFile {
                            key: key.clone(),
                            value: value.clone(),
                            expected: value.clone(),
                            missing: false,
                            custom: false,
                        });
                    }
                }
            }
            if upscale_cat.upscale_files.is_empty() && extra.is_empty() {
                form = form.child(label(t(
                    "모델 폴더에서 파일을 선택한 후 저장하세요.",
                    "Choose a file in the model folder and save.",
                )));
            }
        } else {
            extra = self.cfg.extra_loras(&self.cat, id);
        }
        let rows = if upscale {
            display_order(&extra, &upscale_cat.upscale_files)
        } else {
            display_order(&self.cat.combinations[id], &extra)
        };
        for (i, r) in rows.enumerate() {
            let added = upscale && i < extra.len();
            let edited = editor.edits.get(id).and_then(|e| e.get(&r.key));
            let missing = r.missing && edited.is_none();
            let mut name = title(&r.key).to_owned();
            if let Some(slot) = r.key.strip_prefix("model/") {
                if let Some(model) = upscale_cat.upscalers.get(slot) {
                    let usage = if model.video() {
                        t("이미지 · 동영상", "Image · Video")
                    } else {
                        t("이미지", "Image")
                    };
                    name = format!("{} · {usage}", model.arch);
                }
                if r.custom || edited.is_some() {
                    name.push_str(&format!(" · {slot}"));
                }
            }
            if added {
                name = t(
                    "업스케일 모델 · 추가 예정",
                    "Upscale model · Pending addition",
                )
                .into();
            } else if edited.is_some() {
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
                .when(upscale && edited.is_none(), |d| {
                    d.child(availability(!missing))
                })
                .child(div().flex_1().min_w_0().text_size(px(13.)).child(caption))
                .child(label("…").text_color(rgb(ACCENT)))
                .on_click(cx.listener(move |s, _, _, cx| s.pick_component(key.clone(), cx)));
            let action = if added {
                t("취소", "Cancel")
            } else {
                t("자동", "Auto")
            };
            let automatic = button(("file-auto", i), action, false).on_click(cx.listener(
                move |s, _, _, cx| {
                    let e = s.model_editor.as_mut().unwrap();
                    let group = e.file_group().to_owned();
                    let edits = e.edits.entry(group).or_default();
                    if added {
                        edits.remove(&reset);
                    } else {
                        edits.insert(reset.clone(), String::new());
                    }
                    cx.notify()
                },
            ));
            form = form.child(
                column()
                    .flex_none()
                    .gap(px(3.))
                    .child(label(name).when(missing, |d| d.text_color(rgb(0xffb66b))))
                    .child(
                        row()
                            .child(pick)
                            .when(!r.key.starts_with("preset/"), |d| d.child(automatic))
                            .when_some(
                                r.key.strip_prefix("model/").filter(|_| !added),
                                |d, slot| {
                                    let slot = slot.to_owned();
                                    d.child(
                                        button(("remove-upscaler", i), t("제거", "Remove"), false)
                                            .on_click(cx.listener(move |s, _, _, cx| {
                                                s.change_upscale_list(Some(&slot), cx)
                                            })),
                                    )
                                },
                            ),
                    ),
            );
        }
        column()
            .flex_1()
            .min_h_0()
            .child(label(t(
                "파일명을 눌러 모델 폴더에서 선택하세요. 자동을 누르면 기본 조합으로 돌아갑니다.",
                "Click a filename to browse the model folder. Auto restores default matching.",
            )))
            .child(
                row()
                    .flex_1()
                    .min_h_0()
                    .child(list)
                    .child(editor.form_scroll.wrap(form).h_full()),
            )
    }
}

#[cfg(all(test, feature = "render-tests"))]
#[path = "list_scroll_tests.rs"]
mod list_scroll_tests;
