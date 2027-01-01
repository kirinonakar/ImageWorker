use super::*;
use video_install::{Package, Weight};

const ADD_ENHANCE: &str = "add-enhance";
const REPLACE_ENHANCE: &str = "replace-enhance/";
const ADD_MODEL: &str = "add-model";
const CATEGORIES: &[(Family, &str)] = &[
    (Family::Anima, "Anima"),
    (Family::QwenImage21, "Qwen Image 2.1"),
    (Family::Sdxl, "SDXL"),
    (Family::Sd15, "SD15"),
    (Family::Flux1, "FLUX.1"),
    (Family::Flux3Klein, "FLUX.3 Klein"),
    (Family::Ideogram46, "Ideogram 4.6"),
    (Family::Krea2, "Krea 2"),
    (Family::Ltx25, "LTX 2.5"),
    (Family::MiniMaxH3, "MiniMax H3"),
    (Family::MiniMaxH3Image, "MiniMax H3 Image"),
    (Family::MossImage, "Moss Image"),
    (Family::Wan22, "Wan 2.2"),
    (Family::ZImageTurbo, "Z-Image Turbo"),
];

enum ListChange {
    Add(String),
    Hide(String),
    Reset,
}

const ADD_UPSCALER: &str = "add-upscaler";

pub(super) struct Editor {
    list_scroll: ListScroll,
    form_scroll: ListScroll,
    search: Field,
    selected: String,
    family: Family,
    edits: BTreeMap<String, BTreeMap<String, String>>,
    preview: Option<(Config, Catalog)>,
    picking: bool,
    show_enhance: bool,
    enhance_model: String,
    enhance_system_prompt: Field,
    enhance_replace_system: bool,
    show_system_prompt: bool,
    package: Option<Package>,
    package_files: BTreeMap<String, String>,
    weights: [Vec<Weight>; Package::ALL.len()],
}

impl Editor {
    fn catalog<'a>(&'a self, original: &'a Catalog) -> &'a Catalog {
        self.preview.as_ref().map_or(original, |(_, cat)| cat)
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
        ADD_ENHANCE => t("프롬프트 확장 모델 추가", "Add Prompt Enhance model"),
        _ if key.starts_with(REPLACE_ENHANCE) => t("프롬프트 확장 모델 변경", "Replace Prompt Enhance model"),
        ADD_MODEL => t("모델 추가", "Add model"),
        ADD_UPSCALER => t("업스케일 모델 추가", "Add upscale model"),
        _ if key.starts_with("model/") => t("업스케일 모델", "Upscale model"),
        "lora" => "LoRA",
        _ if key.starts_with("preset/") => t("저장된 LoRA", "Saved LoRA"),
        _ => key,
    }
}

fn model_list_item(
    id: impl Into<ElementId>,
    name: impl Into<SharedString>,
    active: bool,
    compact: bool,
    missing: Option<usize>,
) -> Stateful<Div> {
    column()
        .id(id)
        .flex_none()
        .px(px(9.))
        .py(px(if compact { 6. } else { 9. }))
        .rounded(px(7.))
        .cursor_pointer()
        .bg(rgb(if active { 0x1d3a57 } else { PANEL }))
        .hover(|d| d.bg(rgb(0x354455)))
        .child(
            row()
                .children(missing.map(|count| availability(count == 0)))
                .child(div().flex_1().min_w_0().text_size(px(13.)).child(name.into()))
                .when_some(missing.filter(|&count| compact && count > 0), |r, count| {
                    r.child(label(count.to_string()).text_color(rgb(0xffb66b)))
                }),
        )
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
        let current = self.cat.models.get(self.current);
        let search = field("", cx);
        cx.observe(&search, |_, _, cx| cx.notify()).detach();
        let enhance_system_prompt = field(&self.cfg.enhance_system_prompt, cx);
        enhance_system_prompt.update(cx, |e, cx| e.set_rows(8, cx));
        cx.observe(&enhance_system_prompt, |_, _, cx| cx.notify()).detach();
        self.model_editor = Some(Editor {
            list_scroll: ListScroll::default(),
            form_scroll: ListScroll::default(),
            search,
            selected: current.map(|m| m.id.clone()).unwrap_or_default(),
            family: current.map_or(Family::Anima, |m| m.family),
            show_enhance: false,
            enhance_model: self.cfg.enhance_model.clone(),
            enhance_system_prompt,
            enhance_replace_system: self.cfg.enhance_replace_system,
            show_system_prompt: false,
            package: None,
            package_files: self.cfg.package_files.clone(),
            weights: Package::ALL.map(|p| p.files(&self.cfg)),
            edits: BTreeMap::new(),
            preview: None,
            picking: false,
        });
    }

    pub(super) fn set_package_file(
        &mut self,
        package: Package,
        key: &str,
        value: Option<String>,
        cx: &mut Context<Self>,
    ) {
        let Some(editor) = self.model_editor.as_mut() else {
            return;
        };
        if let Some(value) = value {
            editor.package_files.insert(key.into(), value);
        } else {
            editor.package_files.remove(key);
        }
        let cfg = Config {
            root: self.cfg.root.clone(),
            package_files: editor.package_files.clone(),
            ..Default::default()
        };
        editor.weights[package as usize] = package.files(&cfg);
        cx.notify();
    }

    pub(super) fn pick_component(&mut self, key: String, cx: &mut Context<Self>) {
        let Some(editor) = self.model_editor.as_mut() else {
            return;
        };
        if editor.picking {
            return;
        }
        editor.picking = true;
        let id = editor.file_group().to_owned();
        let family = editor.family;
        let root = self.cfg.root.clone();
        let package = editor.package.filter(|p| *p != Package::Upscalers);
        let enhance = key == ADD_ENHANCE || key.starts_with(REPLACE_ENHANCE);
        let extensions: &[&str] = if enhance {
            &["safetensors", "gguf"]
        } else if package.is_some() {
            &[key.rsplit('.').next().unwrap()]
        } else if key == "tokenizer" {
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
                if enhance {
                    if let Err(err) = s.change_enhance_list(key.strip_prefix(REPLACE_ENHANCE), Some(value), cx) {
                        s.fail(err);
                    }
                    return;
                }
                if let Some(package) = package {
                    s.set_package_file(package, &key, Some(value), cx);
                    return;
                }
                if key == ADD_MODEL {
                    s.change_model_list(family, ListChange::Add(value), cx);
                    return;
                }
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
                        .catalog(&s.cat)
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

    fn change_model_list(&mut self, family: Family, change: ListChange, cx: &mut Context<Self>) {
        let editor = self.model_editor.as_mut().unwrap();
        let mut cfg = editor
            .preview
            .as_ref()
            .map_or(&self.cfg, |(cfg, _)| cfg)
            .clone();
        match &change {
            ListChange::Add(id) => {
                if editor.catalog(&self.cat).combination_families.get(id) == Some(&family) {
                    self.fail(anyhow::anyhow!(t(
                        "이미 등록된 파일입니다",
                        "File already added"
                    )));
                    return;
                }
                cfg.hidden_models.remove(id);
                cfg.added_models.insert(id.clone(), family);
            }
            ListChange::Hide(id) => {
                cfg.hidden_models.insert(id.clone(), family);
            }
            ListChange::Reset => {
                cfg.hidden_models.retain(|_, f| *f != family);
                cfg.added_models.retain(|_, f| *f != family);
            }
        }
        let cat = match cfg.catalog() {
            Ok(cat) => cat,
            Err(err) => {
                self.fail(err);
                return;
            }
        };
        let previous = editor.preview.as_ref().map_or(&self.cat, |(_, cat)| cat);
        editor.edits.retain(|id, _| {
            id == Catalog::UPSCALE_FILES
                || cat.combination_families.get(id) == previous.combination_families.get(id)
        });
        if let ListChange::Add(id) = change {
            editor
                .search
                .update(cx, |search, cx| search.set_text("", cx));
            editor.form_scroll = ListScroll::default();
            editor.selected = id;
            editor.family = family;
            editor.package = None;
        } else if !cat.combinations.contains_key(&editor.selected) {
            editor.selected.clear();
        }
        editor.preview = Some((cfg, cat));
        cx.notify();
    }

    // Neither path means reset. Changes live in the editor preview until Save.
    fn change_enhance_list(
        &mut self,
        old: Option<&str>,
        new: Option<String>,
        cx: &mut Context<Self>,
    ) -> Result<()> {
        let editor = self.model_editor.as_mut().unwrap();
        let (base, cat) = editor.preview.as_ref()
            .map_or((&self.cfg, &self.cat), |(cfg, cat)| (cfg, cat));
        let mut cfg = base.clone();
        let mut selected = editor.enhance_model.clone();
        if let Some(path) = &new {
            if old.is_some_and(|id| id.eq_ignore_ascii_case(path)) {
                return Ok(());
            }
            ensure!(
                !cat.enhance_models.iter().any(|r| r.value.eq_ignore_ascii_case(path)),
                t("이미 등록된 파일입니다", "File already added")
            );
            ensure!(
                !Catalog::ltx_gemma(std::path::Path::new(path)),
                t("LTX 2.5용 인코더입니다. 확장에는 gemma4_12b_int8_convrot.safetensors를 선택하세요.",
                  "LTX 2.5 encoder. For Enhance, choose gemma4_12b_int8_convrot.safetensors.")
            );
            cfg.enhance_files.insert(path.clone(), true);
        }
        if let Some(id) = old {
            cfg.enhance_files.insert(id.to_owned(), false);
            if selected == id || (selected.is_empty()
                && cat.enhance_choice("").is_some_and(|r| r.value == id))
            {
                selected = new.clone().unwrap_or_default();
            }
        } else if let Some(path) = &new {
            selected.clone_from(path);
        } else {
            cfg.enhance_files.clear();
            selected.clear();
        }
        let cat = cfg.catalog()?;
        if let Some(path) = new {
            ensure!(cat.enhance_choice(&path).is_some(),
                "{} {}", t("모델 파일을 확인하세요", "Check the model file"), path);
        }
        editor.enhance_model = selected;
        editor.preview = Some((cfg, cat));
        cx.notify();
        Ok(())
    }

    fn change_upscale_list(&mut self, remove: Option<&str>, cx: &mut Context<Self>) {
        let editor = self.model_editor.as_mut().unwrap();
        let mut cfg = editor
            .preview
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
        editor.preview = Some((cfg, cat));
        cx.notify();
    }

    fn save_model_files(&mut self, cx: &mut Context<Self>) -> Result<()> {
        let editor = self.model_editor.as_ref().unwrap();
        if editor.picking {
            return Ok(());
        }
        let edits = &editor.edits;
        let mut base = self.cfg.clone();
        base.enhance_model.clone_from(&editor.enhance_model);
        base.enhance_system_prompt = editor.enhance_system_prompt.read(cx).text();
        base.enhance_replace_system = editor.enhance_replace_system;
        base.package_files.clone_from(&editor.package_files);
        for (key, value) in &base.package_files {
            if self.cfg.package_files.get(key) != Some(value) {
                ensure!(
                    base.package_path(key).is_file(),
                    "{} {}",
                    t("파일을 찾을 수 없습니다", "File not found"),
                    value
                );
            }
        }
        if let Some((preview, _)) = &editor.preview {
            base.enhance_files.clone_from(&preview.enhance_files);
            base.hidden_models.clone_from(&preview.hidden_models);
            base.added_models.clone_from(&preview.added_models);
            base.model_files.remove(Catalog::UPSCALE_FILES);
            if let Some(files) = preview.model_files.get(Catalog::UPSCALE_FILES) {
                base.model_files
                    .insert(Catalog::UPSCALE_FILES.into(), files.clone());
            }
        }
        let (mut cfg, cat) = base.edit_files(&self.cat, edits)?;
        let changed = base.model_files.get(Catalog::UPSCALE_FILES)
            != self.cfg.model_files.get(Catalog::UPSCALE_FILES)
            || edits.contains_key(Catalog::UPSCALE_FILES);
        if changed {
            if !cat.upscalers.contains_key(&cfg.upscale) {
                cfg.upscale.clear();
            }
            if !cat.upscalers.contains_key(&cfg.video_upscale) {
                cfg.video_upscale.clear();
            }
        }
        if cfg.enhance_model != self.cfg.enhance_model && !cfg.enhance_model.is_empty() {
            ensure!(
                cat.enhance_choice(&cfg.enhance_model).is_some(),
                "{} {}", t("파일을 찾을 수 없습니다", "File not found"), cfg.enhance_model
            );
        }
        self.pending_save.save(&cfg)?;
        for p in Package::ALL {
            if editor.weights[p as usize]
                .iter()
                .any(|w| cfg.package_files.get(&w.key) != self.cfg.package_files.get(&w.key))
            {
                self.video_installs[p as usize] = Default::default();
            }
        }
        let current = self.cat.models.get(self.current).map(|m| &m.id);
        let index = cat.models.iter().position(|m| {
            self.cat
                .models
                .get(self.current)
                .is_some_and(|old| m.id == old.id && m.family == old.family)
        });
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
        let editor = self.model_editor.as_mut().unwrap();
        editor.edits.clear();
        editor.preview = None;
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
                                    || editor.enhance_model != self.cfg.enhance_model
                                    || editor.enhance_replace_system != self.cfg.enhance_replace_system
                                    || editor.enhance_system_prompt.read(cx).text() != self.cfg.enhance_system_prompt
                                    || editor.package_files != self.cfg.package_files
                                    || !editor.edits.is_empty()
                                    || editor.preview.is_some(),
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
            .child(label(self.cfg.root.display().to_string()).flex_none())
            .child(self.combinations_panel(editor, cx))
    }

    fn enhance_form(&self, editor: &Editor, cat: &Catalog, cx: &mut Context<Self>) -> Stateful<Div> {
        let mut form = column()
            .id("enhance-form")
            .overflow_y_scroll()
            .h_full()
            .flex_1()
            .min_w_0()
            .child(
                div()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("Prompt Enhance"),
            )
            .child(label(t(
                "자동 확장과 지금 확장에 함께 사용합니다.",
                "Used for automatic Enhance and Enhance now.",
            )));
        let replace = editor.enhance_replace_system;
        let status = if editor.enhance_system_prompt.read(cx).text().trim().is_empty() {
            t("기본값", "Default")
        } else if replace {
            t("완전히 대체", "Replace")
        } else {
            t("추가", "Append")
        };
        let title = t("사용자 시스템 프롬프트", "Custom system prompt");
        let marker = if editor.show_system_prompt { "−" } else { "+" };
        form = form.child(
            button("enhance-system-toggle", format!("{marker}  {title} · {status}"), editor.show_system_prompt)
                .h(px(30.)).justify_start()
                .on_click(cx.listener(|s, _, _, cx| {
                    if let Some(editor) = &mut s.model_editor {
                        editor.show_system_prompt = !editor.show_system_prompt;
                        cx.notify();
                    }
                })),
        );
        if editor.show_system_prompt {
            form = form.child(Self::enhance_system_form(editor, cx));
        }
        self.enhance_model_form(form, editor, cat, cx)
    }

    fn enhance_system_form(editor: &Editor, cx: &mut Context<Self>) -> Div {
        let replace = editor.enhance_replace_system;
        let mut modes = row().flex_none();
        for (id, name, value) in [
            ("enhance-append", t("기본 프롬프트에 추가", "Append to default"), false),
            ("enhance-replace", t("완전히 대체", "Replace entirely"), true),
        ] {
            modes = modes.child(button(id, name, replace == value).on_click(
                cx.listener(move |s, _, _, cx| {
                    if let Some(editor) = &mut s.model_editor {
                        editor.enhance_replace_system = value;
                        cx.notify();
                    }
                }),
            ));
        }
        column().flex_none().min_w_0()
            .child(modes)
            .child(editor.enhance_system_prompt.clone())
            .child(label(if replace {
                t("기본 지시를 모두 제외하고 입력한 지시만 사용합니다. 비우면 기본값을 사용합니다.",
                  "Use only your instructions. Leave blank to use the defaults.")
            } else {
                t("모델별 기본 지시 뒤에 추가합니다. 비우면 기본값을 사용합니다.",
                  "Append after model-specific instructions. Leave blank to use the defaults.")
            }))
    }

    fn enhance_model_form(
        &self, mut form: Stateful<Div>, editor: &Editor, cat: &Catalog, cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        form = form.child(
            row().flex_none()
                .child(button(ADD_ENHANCE, t("파일 추가…", "Add file…"), true)
                    .on_click(cx.listener(|s, _, _, cx| s.pick_component(ADD_ENHANCE.into(), cx))))
                .child(button("reset-enhance", t("모델 목록 초기화", "Reset model list"), false)
                    .on_click(cx.listener(|s, _, _, cx| {
                        if let Err(err) = s.change_enhance_list(None, None, cx) {
                            s.fail(err);
                        }
                    }))),
        ).child(label(t(
            "파일명을 눌러 호환되는 Qwen3.5 9B 또는 Gemma 4 12B 모델로 변경하세요. 제거해도 파일은 유지됩니다.",
            "Click a filename to choose a compatible Qwen3.5 9B or Gemma 4 12B model. Removing it keeps the file.",
        )));
        if cat.enhance_models.is_empty() {
            form = form.child(label(t("설치된 모델 없음", "No installed models")));
        }
        let active = cat.enhance_choice(&editor.enhance_model);
        let embedded = active.is_some_and(|r| Catalog::embedded_tokenizer(std::path::Path::new(&r.value)));
        for (i, file) in cat.enhance_models.iter().enumerate() {
            let id = file.value.clone();
            let selected = active.is_some_and(|r| r.value == id);
            let key = format!("{REPLACE_ENHANCE}{id}");
            let remove = id.clone();
            let pick = row()
                .id(("enhance-pick", i))
                .flex_1()
                .min_w_0()
                .cursor_pointer()
                .rounded(px(7.))
                .p(px(8.))
                .bg(rgb(0x293240))
                .hover(|d| d.bg(rgb(0x354455)))
                .child(availability(!file.missing))
                .child(div().flex_1().min_w_0().text_size(px(13.)).child(id.clone()))
                .child(label("…").text_color(rgb(ACCENT)))
                .on_click(cx.listener(move |s, _, _, cx| s.pick_component(key.clone(), cx)));
            form = form.child(
                column().flex_none().gap(px(3.))
                    .child(button(("enhance-model", i), file.expected.clone(), selected)
                        .when(!file.missing, |b| b.on_click(cx.listener(move |s, _, _, cx| {
                            s.model_editor.as_mut().unwrap().enhance_model.clone_from(&id);
                            cx.notify();
                        }))))
                    .child(row().child(pick).child(
                        button(("remove-enhance", i), t("제거", "Remove"), false)
                            .on_click(cx.listener(move |s, _, _, cx| {
                                if let Err(err) = s.change_enhance_list(Some(&remove), None, cx) {
                                    s.fail(err);
                                }
                            })),
                    )),
            );
        }
        if !editor.enhance_model.is_empty() && active.is_none() {
            form = form.child(
                label(format!("{} · {}", t("누락", "Missing"), editor.enhance_model))
                    .text_color(rgb(0xffb66b)),
            );
        }
        form = form
            .child(label(t(
                "모델 폴더의 text_encoders 또는 clip에서 검색합니다.",
                "Scanned under text_encoders and clip.",
            )))
            .child(
                row()
                    .child(availability(embedded || cat.moss_tokenizer.is_some()))
                    .child(label(if embedded { t("Gemma 4 내장 토크나이저", "Built-in Gemma 4 tokenizer") } else { "tokenizer_qwen3.5.json" })),
            );
        form
    }

    fn combinations_panel(&self, editor: &Editor, cx: &mut Context<Self>) -> Div {
        let query = editor.search.read(cx).text().to_lowercase();
        let terms: Vec<_> = query.split_whitespace().collect();
        let cat = editor.catalog(&self.cat);
        let models: HashMap<_, _> = cat.models.iter().map(|m| (m.id.as_str(), m)).collect();
        let mut pinned = Vec::new();
        let mut found = false;
        let mut list = column().id("combos").flex_1().min_h_0().overflow_y_scroll();
        let mut groups = Vec::new();
        for &(family, name) in CATEGORIES {
            let matching: Vec<_> = cat
                .combinations
                .keys()
                .filter(|id| {
                    let model = models.get(id.as_str());
                    let actual = cat
                        .combination_families
                        .get(*id)
                        .copied()
                        .or_else(|| model.map(|m| m.family));
                    actual == Some(family)
                        && (sidebar::matches_search([name, id.as_str()], &terms)
                            || model.is_some_and(|m| sidebar::matches_model(m, &terms)))
                })
                .collect();
            if !matching.is_empty() || sidebar::matches_search([name], &terms) {
                groups.push((None, Some(family), name, matching));
            }
        }
        let packages = Package::ALL
            .into_iter()
            .map(|p| (Some(p), None, p.name(), Vec::new()));
        let mut visible = Vec::new();
        for (i, (package, family, id, items)) in packages.chain(groups).enumerate() {
            let matches = match package {
                Some(Package::Upscalers) => {
                    let aliases = "업스케일 업스케일러 upscale upscalers";
                    sidebar::matches_search([id, aliases], &terms)
                        || cat.upscale_files.iter().any(|r| {
                            sidebar::matches_search([id, aliases, &r.value, &r.expected], &terms)
                        })
                        || cat.upscalers.iter().any(|(name, model)| {
                            sidebar::matches_search([id, aliases, name, &model.arch], &terms)
                        })
                }
                Some(Package::Vsr) => sidebar::matches_search(
                    [id, film::VSR_MODEL, "동영상 업스케일 video upscale"],
                    &terms,
                ),
                Some(Package::Vfi) => sidebar::matches_search(
                    [id, film::FILM_FILE, film::GIMM_FILE, film::SINTEL_FILE, "프레임 보간 frame interpolation"],
                    &terms,
                ),
                Some(Package::Background) => sidebar::matches_search(
                    [
                        id,
                        "배경 제거 배경제거 RMBG 2.0 RMBG2.safetensors RMBG 3.0 RMBG-3.0-fp8.safetensors RMBG-3.0-nvfp4.safetensors rmbg3_int8_convrot.safetensors Qwen3-VL 4B FLUX.2 VAE BiRefNet-general-epoch_244.pth",
                    ],
                    &terms,
                ),
                None => true,
            };
            if !matches {
                continue;
            }
            found = true;
            let active = !editor.show_enhance && editor.package == package
                && family.is_none_or(|f| f == editor.family);
            let name = match package {
                Some(Package::Vsr) => "VSR".into(),
                Some(Package::Vfi) => "VFI".into(),
                Some(Package::Background) => "BG".into(),
                Some(Package::Upscalers) => t("업스케일", "Upscale").into(),
                None => format!("{id}  ·  {}", items.len()),
            };
            let missing = match package {
                Some(Package::Upscalers) => {
                    cat.upscale_files.iter().filter(|r| r.missing).count()
                        + usize::from(cat.upscale_files.is_empty())
                }
                Some(p) => self.video_installs[p as usize]
                    .missing(&self.cfg, &editor.weights[p as usize]),
                None => items
                    .iter()
                    .map(|key| self.cfg.missing_count(cat, key))
                    .sum(),
            };
            let empty = family.is_some() && items.is_empty();
            if active {
                visible = items;
            }
            let item = model_list_item(
                ("combo", i),
                name,
                active,
                package.is_some(),
                (!empty).then_some(missing),
            )
                .when(package.is_none() && missing > 0, |d| {
                    d.child(
                        label(tr!("누락 {}개", "{} missing", missing)).text_color(rgb(0xffb66b)),
                    )
                })
                .on_click(cx.listener(move |s, _, _, cx| {
                    let editor = s.model_editor.as_mut().unwrap();
                    editor.form_scroll = ListScroll::default();
                    editor.show_enhance = false;
                    editor.package = package;
                    if let Some(family) = family {
                        editor.family = family;
                        editor.selected.clear();
                    }
                    cx.notify()
                }));
            if package.is_some() {
                let hint = if missing > 0 {
                    format!("{id} · {}", tr!("누락 {}개", "{} missing", missing))
                } else {
                    id.to_owned()
                };
                pinned.push(item.flex_1().min_w_0().tooltip(tip(hint)));
            } else {
                list = list.child(item);
            }
        }
        let aliases = "Prompt Enhance 프롬프트 확장 향상 Qwen3.5 Gemma4 Gemma 4 12B 사용자 시스템 Custom system prompt";
        let show_entry = sidebar::matches_search([aliases], &terms)
            || cat.enhance_models.iter().any(|r| {
                sidebar::matches_search([aliases, &r.value, &r.expected], &terms)
            });
        if !found && !show_entry {
            list = list.child(label(t("검색 결과가 없습니다", "No matches")));
        }
        let list = column()
            .w(relative(0.34))
            .min_w(px(125.))
            .h_full()
            .child(label(t("모델 검색", "Search models")))
            .child(editor.search.clone())
            .children({
                let mut buttons = pinned.into_iter();
                std::iter::from_fn(move || {
                    let first = buttons.next()?;
                    Some(row().flex_none().child(first).children(buttons.next()))
                })
            })
            .when(show_entry, |d| {
                let ready = cat.enhance_choice(&editor.enhance_model).is_some_and(|r| {
                    cat.moss_tokenizer.is_some() || Catalog::embedded_tokenizer(std::path::Path::new(&r.value))
                });
                d.child(
                    model_list_item(
                        "prompt-enhance",
                        "Prompt Enhance",
                        editor.show_enhance,
                        true,
                        Some(usize::from(!ready)),
                    )
                    .on_click(cx.listener(|s, _, _, cx| {
                        let editor = s.model_editor.as_mut().unwrap();
                        editor.form_scroll = ListScroll::default();
                        editor.package = None;
                        editor.show_enhance = true;
                        cx.notify();
                    })),
                )
            })
            .child(editor.list_scroll.wrap(list));
        let layout = |form| {
            row()
                .flex_1()
                .min_h_0()
                .child(list)
                .child(editor.form_scroll.wrap(form).h_full())
        };
        let upscale = editor.package == Some(Package::Upscalers);
        let special_form = if editor.show_enhance {
            Some(self.enhance_form(editor, cat, cx))
        } else {
            editor.package.filter(|_| !upscale).map(|p| {
                self.video_form(p, &editor.weights[p as usize], &editor.package_files, cx)
            })
        };
        if let Some(form) = special_form {
            return layout(form);
        }
        let id = editor.file_group();
        let heading = if upscale {
            Package::Upscalers.name()
        } else {
            CATEGORIES
                .iter()
                .find(|(f, _)| *f == editor.family)
                .unwrap()
                .1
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
            )
            .child(label(t(
                "파일명을 눌러 모델 폴더에서 선택하세요. 자동을 누르면 기본 조합으로 돌아갑니다.",
                "Click a filename to browse the model folder. Auto restores default matching.",
            )));
        let mut extra = Vec::new();
        if upscale {
            form = form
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
            if editor.preview.is_some() {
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
                        && !cat.upscale_files.iter().any(|r| &r.key == key)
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
            if cat.upscale_files.is_empty() && extra.is_empty() {
                form = form.child(label(t(
                    "모델 폴더에서 파일을 선택한 후 저장하세요.",
                    "Choose a file in the model folder and save.",
                )));
            }
            form = self.component_rows(form, editor, cat, &extra, cx);
        } else {
            let family = editor.family;
            form = form.child(row().flex_none()
                .child(button(ADD_MODEL, t("파일 추가…", "Add file…"), true)
                    .on_click(cx.listener(|s, _, _, cx| s.pick_component(ADD_MODEL.into(), cx))))
                .child(button("reset-models", t("초기화", "Reset"), false)
                    .on_click(cx.listener(move |s, _, _, cx| s.change_model_list(family, ListChange::Reset, cx)))))
                .child(label(t("제거하면 파일은 유지되고 목록에서 숨겨집니다. 초기화하면 이 분류의 자동 검색 목록으로 돌아갑니다.",
                    "Remove hides models without deleting files. Reset restores automatic discovery for this category.")));
            if editor.preview.is_some() {
                form = form.child(
                    label(t(
                        "목록 변경됨 · 저장하면 적용됩니다",
                        "List changed · Save to apply",
                    ))
                    .text_color(rgb(ACCENT)),
                );
            }
            if visible.is_empty() {
                form = form.child(label(t("표시할 모델이 없습니다", "No models to display")));
            }
            if let Some((cfg, _)) = &editor.preview {
                visible.sort_by_key(|key| !cfg.added_models.contains_key(*key));
            }
            for (i, key) in visible.into_iter().enumerate() {
                let expanded = key == id;
                let select = key.clone();
                let remove = key.clone();
                let missing = self.cfg.missing_count(cat, key);
                let mut item = column()
                    .id(("model-entry", i))
                    .flex_1()
                    .min_w_0()
                    .cursor_pointer()
                    .rounded(px(7.))
                    .p(px(8.))
                    .bg(rgb(if expanded { 0x1d3a57 } else { PANEL }))
                    .hover(|d| d.bg(rgb(0x354455)))
                    .child(
                        row()
                            .child(availability(missing == 0))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .text_size(px(13.))
                                    .child(key.clone()),
                            )
                            .child(label(if expanded { "−" } else { "+" })),
                    )
                    .on_click(cx.listener(move |s, _, _, cx| {
                        let e = s.model_editor.as_mut().unwrap();
                        if expanded {
                            e.selected.clear();
                        } else {
                            e.selected.clone_from(&select);
                        }
                        cx.notify();
                    }));
                if missing > 0 {
                    item = item.child(
                        label(tr!("누락 {}개", "{} missing", missing)).text_color(rgb(0xffb66b)),
                    );
                }
                form = form.child(row().flex_none().child(item).child(
                    button(("remove-model", i), t("제거", "Remove"), false).on_click(cx.listener(
                        move |s, _, _, cx| {
                            s.change_model_list(family, ListChange::Hide(remove.clone()), cx)
                        },
                    )),
                ));
                if expanded {
                    let loras = self.cfg.extra_loras(cat, id);
                    form = self.component_rows(form, editor, cat, &loras, cx);
                }
            }
        }
        layout(form)
    }

    fn component_rows(
        &self,
        mut form: Stateful<Div>,
        editor: &Editor,
        cat: &Catalog,
        extra: &[ModelFile],
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let upscale = editor.package == Some(Package::Upscalers);
        let id = editor.file_group();
        let rows = if upscale {
            display_order(extra, &cat.upscale_files)
        } else {
            display_order(&cat.combinations[id], extra)
        };
        for (i, r) in rows.enumerate() {
            let added = upscale && i < extra.len();
            let edited = editor.edits.get(id).and_then(|e| e.get(&r.key));
            let missing = r.missing && edited.is_none();
            let mut name = title(&r.key).to_owned();
            if let Some(slot) = r.key.strip_prefix("model/") {
                if let Some(model) = cat.upscalers.get(slot) {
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
        form
    }
}

#[cfg(all(test, feature = "render-tests"))]
#[path = "list_scroll_tests.rs"]
mod list_scroll_tests;
