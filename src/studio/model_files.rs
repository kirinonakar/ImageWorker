use super::*;
use video_install::{Package, Weight};

pub(super) struct Editor {
    list_scroll: ListScroll,
    form_scroll: ListScroll,
    search: Field,
    selected: String,
    edits: BTreeMap<String, BTreeMap<String, String>>,
    picking: bool,
    package: Option<Package>,
    weights: [Vec<Weight>; Package::ALL.len()],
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
        "ltx_spatial" => t(
            "공간 업스케일러 ×2 (선택)",
            "Spatial upscaler ×2 (optional)",
        ),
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
        self.pending_save.save(&cfg)?;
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
        } else {
            self.prefetch_selected();
        }
        if self.cat.combinations.contains_key(&selected) {
            self.model_editor.as_mut().unwrap().edits.clear();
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
                            .when(!self.cat.combinations.is_empty(), |r| {
                                r.child(button("combo-save", t("저장", "Save"), true).on_click(
                                    cx.listener(|s, _, _, cx| {
                                        if let Err(e) = s.save_model_files(cx) {
                                            s.fail(e)
                                        }
                                        cx.notify()
                                    }),
                                ))
                            })
                            .child(close_button("combo-close").on_click(
                                cx.listener(|s, _, _, cx| {
                                    s.model_editor = None;
                                    cx.notify()
                                }),
                            )),
                    ),
            )
            .child(self.combinations_panel(editor, cx))
    }

    fn combinations_panel(&self, editor: &Editor, cx: &mut Context<Self>) -> Div {
        let query = editor.search.read(cx).text().to_lowercase();
        let terms: Vec<_> = query.split_whitespace().collect();
        let models: HashMap<_, _> = self.cat.models.iter().map(|m| (m.id.as_str(), m)).collect();
        let mut found = false;
        let mut list = column().id("combos").flex_1().min_h_0().overflow_y_scroll();
        let video = Package::ALL.into_iter().map(|p| (Some(p), p.name()));
        let combinations = self.cat.combinations.keys().map(|id| (None, id.as_str()));
        for (i, (package, id)) in video.chain(combinations).enumerate() {
            let matches = match package {
                Some(Package::Vsr) => sidebar::matches_search(
                    [id, film::VSR_MODEL, "동영상 업스케일 video upscale"],
                    &terms,
                ),
                Some(Package::Film) => sidebar::matches_search(
                    [id, "film_net_fp32.pt", "프레임 보간 frame interpolation"],
                    &terms,
                ),
                Some(Package::Background) => sidebar::matches_search(
                    [id, "배경 제거 배경제거 RMBG 2.0 RMBG2.safetensors BiRefNet-general-epoch_244.pth"],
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
        if let Some(p) = editor.package {
            let form = self.video_form(p, &editor.weights[p as usize], cx);
            return column()
                .flex_1()
                .min_h_0()
                .child(label(self.cfg.root.display().to_string()))
                .child(row().flex_1().min_h_0().child(list).child(
                    editor.form_scroll.wrap(form).h_full(),
                ));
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
            .child(label(t(
                "파일명을 눌러 모델 폴더에서 선택하세요. 자동을 누르면 기본 조합으로 돌아갑니다.",
                "Click a filename to browse the model folder. Auto restores default matching.",
            )))
            .child(row().flex_1().min_h_0().child(list).child(
                editor.form_scroll.wrap(form).h_full(),
            ))
    }
}

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn video_model_rows_switch_right_form() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1100.), px(850.)), |_, cx| {
        cx.new(|cx| {
            let mut s = Studio::with_config(
                Ok(Config {
                    root: tmp.path().into(),
                    output: tmp.path().into(),
                    ..Default::default()
                }),
                cx,
            );
            s.events.close();
            s.cfg_ready = false;
            s.cat.models.clear();
            s.cat.combinations.clear();
            s.cat
                .combinations
                .insert("fixture".into(), Default::default());
            s.open_model_editor(cx);
            s
        })
    })?;
    let rects = |app: &mut HeadlessAppContext, colors: &[u32]| -> Result<Vec<Bounds<Pixels>>> {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            w.painted_quads()
                .iter()
                .filter(|q| {
                    colors
                        .iter()
                        .any(|&c| q.background == solid_background(rgb(c)))
                })
                .map(|q| {
                    let b = q.bounds;
                    Bounds::new(
                        point(px(b.origin.x.0 / scale), px(b.origin.y.0 / scale)),
                        size(px(b.size.width.0 / scale), px(b.size.height.0 / scale)),
                    )
                })
                .collect()
        })
    };
    let click = |app: &mut HeadlessAppContext, position| -> Result<()> {
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            for e in [
                PlatformInput::MouseMove(MouseMoveEvent {
                    position,
                    ..Default::default()
                }),
                PlatformInput::MouseDown(MouseDownEvent {
                    position,
                    button: MouseButton::Left,
                    click_count: 1,
                    ..Default::default()
                }),
                PlatformInput::MouseUp(MouseUpEvent {
                    position,
                    button: MouseButton::Left,
                    click_count: 1,
                    ..Default::default()
                }),
            ] {
                w.dispatch_event(e, cx);
            }
        })?;
        app.run_until_parked();
        Ok(())
    };

    let folder = tmp.path().join("RMBG");
    std::fs::create_dir(&folder)?;
    for (kind, _) in background::ModelKind::ALL {
        std::fs::write(folder.join(kind.file()), [])?;
    }
    let mut cards: Vec<_> = rects(&mut app, &[PANEL, 0x1d3a57])?
        .into_iter()
        .filter(|b| {
            b.origin.x > px(320.)
                && b.size.width > px(150.)
                && b.size.width < px(300.)
                && b.size.height > px(25.)
                && b.size.height < px(100.)
        })
        .collect();
    cards.sort_by_key(|b| b.origin.y);
    cards.dedup();
    assert_eq!(cards.len(), 4, "{cards:?}");
    for (i, expected) in [Some(Package::Vsr), Some(Package::Film), Some(Package::Background), None]
        .into_iter()
        .enumerate()
    {
        click(&mut app, cards[i].center())?;
        handle.update(&mut app, |s, _, _| {
            assert!(s.model_editor.as_ref().unwrap().package == expected)
        })?;
        if expected == Some(Package::Background) {
            let choice = rects(&mut app, &[0x293240, 0x3b475a])?.into_iter()
                .filter(|b| b.origin.x > cards[i].right() && b.size.height == px(34.) && b.size.width == px(124.))
                .min_by_key(|b| b.origin.y)
                .context("BiRefNet model choice")?;
            click(&mut app, choice.center())?;
            handle.update(&mut app, |s, _, _| {
                let cfg: Config = serde_json::from_value(serde_json::to_value(&s.cfg).unwrap()).unwrap();
                assert_eq!(cfg.background_model, "BiRefNet-general-epoch_244.pth");
                assert!(background::ModelKind::selected(&cfg) == Some(background::ModelKind::BiRefNet));
            })?;
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "render-tests"))]
#[path = "list_scroll_tests.rs"]
mod list_scroll_tests;
