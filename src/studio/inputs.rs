use super::*;

#[derive(Clone, Copy)]
pub(super) enum Pick {
    Image { mask: bool, append: bool },
    Root,
    Output,
    Cuda,
}

impl Studio {
    pub(super) fn preview_size(&self, path: &std::path::Path) -> Result<(u32, u32)> {
        if media::is_avif(path) && self.input.as_deref() == Some(path) {
            return self.avif_size.context("AVIF …");
        }
        media::dimensions(path)
    }

    pub(super) fn input_status(&self, path: &std::path::Path) -> String {
        if film::is_audio(path) {
            return path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        }
        if !media::is_avif(path) {
            return size_status("", path);
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        match self.avif_size {
            Some((w, h)) => format!("{name}   ·   {w} × {h} ({}MP)", mp_text(w, h)),
            None => format!("{name} …"),
        }
    }

    /// 하단 썸네일 목록에 경로를 추가한다. 이미 있으면 맨 앞으로 옮긴다.
    pub(super) fn remember(&mut self, path: PathBuf, video_result: bool) {
        self.remember_files(&[path], video_result);
    }

    fn remember_files(&mut self, paths: &[PathBuf], video_result: bool) {
        self.history.retain(|(p, _)| !paths.contains(p));
        self.history.splice(0..0, paths.iter().map(|path| {
            let kind = if video_result {
                HistoryKind::VideoResult
            } else if film::is_audio(path) {
                HistoryKind::Audio
            } else if film::is_video(path) {
                HistoryKind::Video
            } else {
                HistoryKind::Image
            };
            (path.clone(), kind)
        }));
        // Keep every selected input even when new results enter the recent strip.
        let mut recent = 0;
        self.history.retain(|(p, _)| {
            recent += 1;
            recent <= paths.len().max(12) || self.merge_inputs.contains(p) || self.preview_group.contains(p)
                || self.source_video.as_ref() == Some(p) || self.input.as_ref() == Some(p) || self.refs.contains(p)
        });
        self.cut_marks.retain(|p, _| self.history.iter().any(|(h, _)| h == p));
        // 목록에서 밀려난 동영상 썸네일은 버린다.
        self.gallery.retain(|p, _| self.history.iter().any(|(h, _)| h == p));
        self.thumbs
            .retain(|p, _| self.history.iter().any(|(h, _)| h == p));
    }

    pub(super) fn switch_view(&mut self, source: bool) {
        if self.source != source {
            self.brush_end();
            self.painting = false;
            self.brush_hover = None;
            self.brush_slider = None;
            self.overlay_drag = None;
            self.start = None;
            self.source = source;
            self.autoplay();
        }
    }
    /// Only user navigation changes the caption: internal switches must not replace
    /// a mask message, generation progress, or a worker's error.
    pub(super) fn select_preview_tab(&mut self, source: bool) {
        if self.source == source {
            return;
        }
        self.switch_view(source);
        if self.busy || self.error {
            return;
        }
        if source {
            if self.showing_references() && self.preview_group.is_empty() {
                self.show_reference_status();
            } else if let Some(path) = &self.source_video {
                self.status = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            } else if self.showing_references() {
                self.show_reference_status();
            } else if let Some(path) = &self.input {
                self.status = self.input_status(path);
            }
        } else {
            self.status.clone_from(&self.result_status);
        }
    }

    pub(super) fn input(&mut self, path: Option<PathBuf>, cx: &mut Context<Self>) {
        self.remember_player();
        self.source_video = None;
        self.source_seq += 1;
        self.source_frame = None;
        self.avif_size = None;
        self.refs.clear();
        self.preview_group.clear();
        self.source_paint = None;
        self.paint_snapshot = None;
        self.painting = false;
        self.brush_hover = None;
        self.brush_slider = None;
        self.overlay_drag = None;
        match &path {
            Some(p) => self.status = self.input_status(p),
            None => {
                // 입력을 제거하면 미리보기도 닫아 결과 이미지가 남지 않게 한다.
                self.result = None;
                self.result_status.clear();
                self.result_input = None;
                self.video_result = false;
                self.poster = None;
                self.player = None;
                self.status = self
                    .cat
                    .models
                    .get(self.current)
                    .map(|m| m.id.clone())
                    .unwrap_or_default();
            }
        }
        self.input = path;
        self.source = self.input.is_some();
        self.autoplay();
        self.region = None;
        self.mask = None;
        self.start = None;
        self.brush = None;
        self.reset_view();
        if let Some(p) = self.input.clone().filter(|p| !film::is_audio(p)) {
            if media::is_avif(&p) {
                let send = self.events.clone();
                let seq = self.source_seq;
                thread::spawn(move || {
                    let result = media::load_image(&p).map(|frame| {
                        let size = (frame.width(), frame.height());
                        (size, frame.thumbnail(PREVIEW_MAX, PREVIEW_MAX).into_rgba8())
                    });
                    let _ = send.send_blocking(Event::Source(seq, p, result));
                });
            } else {
                self.match_input_aspect(&p, cx);
            }
        }
    }

    pub(super) fn open(&mut self, append: bool, cx: &mut Context<Self>) {
        self.pick(Pick::Image { mask: false, append }, cx)
    }
    pub(super) fn validate_image(path: &std::path::Path) -> Result<()> {
        let ext = path
            .extension()
            .and_then(|x| x.to_str())
            .map(|x| x.to_ascii_lowercase())
            .unwrap_or_default();
        ensure!(
            matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp" | "avif" | "gif"),
            "{}",
            tr!(
                "이미지 파일이 아닙니다 {}",
                "Not an image file {}",
                path.display()
            )
        );
        Ok(())
    }
    pub(super) fn open_files(&mut self, paths: &[PathBuf], append: bool, cx: &mut Context<Self>) {
        let mut media = Vec::new();
        let mut prompt = None;
        for path in paths {
            if is_prompt_file(path) {
                prompt.get_or_insert(path);
            } else if film::is_audio(path) || film::is_video(path) || Self::validate_image(path).is_ok() {
                media.push(path.clone());
            }
        }
        if let Err(e) = self.open_media(&media, append, cx) {
            self.fail(e);
        }
        if let Some(path) = prompt {
            match read_prompt(path) {
                Ok(text) => self.set_prompt(text, cx),
                Err(e) => self.fail(e),
            }
        }
        cx.notify();
    }

    pub(super) fn selected_media(&self) -> Vec<PathBuf> {
        if !self.preview_group.is_empty() {
            return self.preview_group.clone();
        }
        self.source_video.iter().chain(&self.input)
            .chain(self.refs.iter().filter(|_| self.reference())).cloned().collect()
    }

    pub(super) fn open_media(&mut self, paths: &[PathBuf], append: bool, cx: &mut Context<Self>) -> Result<()> {
        if paths.is_empty() { return Ok(()); }
        let mut incoming = Vec::with_capacity(paths.len());
        for path in paths {
            if !film::is_audio(path) && !film::is_video(path) {
                Self::validate_image(path)?;
            }
            if !incoming.contains(path) {
                incoming.push(path.clone());
            }
        }
        // Reference order and newest-first thumbnail order are independent.
        let mut selection = if append { self.selected_media() } else { Vec::new() };
        for path in &incoming {
            if !selection.contains(path) {
                selection.push(path.clone());
            }
        }
        if self.mixed_references() {
            ensure!(self.cat.models[self.current].capabilities().allows_references(selection.len() - 1),
                "{}", t("참조 파일은 총 12개까지 가능합니다", "Select up to 12 reference files"));
        }
        self.remember_files(&incoming, false);
        self.history_scroll.set_offset(Default::default());
        self.apply_media_selection(selection, cx);
        self.record_files(paths, cx);
        Ok(())
    }

    pub(super) fn deselect_panel(&mut self, path: &PathBuf, cx: &mut Context<Self>) {
        let mut selection = self.selected_media();
        selection.retain(|p| p != path);
        self.apply_media_selection(selection, cx);
        cx.notify();
    }

    fn apply_media_selection(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        self.merge_inputs = paths.iter().filter(|p| film::is_video(p)).cloned().collect();
        let Some((first, rest)) = paths.split_first() else {
            self.input(None, cx);
            return;
        };
        if self.source_video.as_ref().or(self.input.as_ref()) != Some(first) {
            self.select_primary(first.clone(), cx);
        } else {
            self.switch_view(true);
            self.brush_end();
            self.painting = false;
        }
        self.refs.clear();
        self.preview_group.clear();
        if rest.is_empty() {
            self.status = if self.source_video.is_some() {
                first.file_name().unwrap_or_default().to_string_lossy().into_owned()
            } else {
                self.input_status(first)
            };
        } else {
            let posters: Vec<_> = self.merge_inputs.iter()
                .filter(|p| *p != first && !self.thumbs.contains_key(*p)).cloned().collect();
            if !posters.is_empty() {
                let send = self.events.clone();
                thread::spawn(move || {
                    for path in posters {
                        if let Ok(frame) = media::video_poster(&path) {
                            let _ = send.send_blocking(Event::Poster(path, frame));
                        }
                    }
                });
            }
            let image_refs = self.merge_inputs.is_empty() && !paths.iter().any(|p| film::is_audio(p))
                && self.reference() && self.cat.models[self.current].capabilities().allows_references(rest.len());
            if self.mixed_references() || image_refs {
                self.refs.extend_from_slice(rest);
            } else {
                self.preview_group = paths;
            }
            self.show_reference_status();
        }
        self.stop_unselected_player();
    }

    pub(super) fn sort_inputs(&mut self, from: &PathBuf, to: &PathBuf, cx: &mut Context<Self>) {
        let index = |p: &PathBuf| self.history.iter().position(|(h, _)| h == p);
        let (Some(a), Some(b)) = (index(from), index(to)) else { return };
        if a == b { return; }
        let item = self.history.remove(a);
        self.history.insert(b, item);
        self.sort_merge_inputs();
        if !self.preview_group.is_empty() {
            self.preview_group.sort_by_key(|p| self.history.iter().position(|(item, _)| item == p));
        }
        if !self.refs.is_empty() && self.selected_input(from) {
            let mut paths: Vec<_> = self.history.iter()
                .filter(|(p, _)| self.selected_input(p)).map(|(p, _)| p.clone()).collect();
            if paths.len() == self.refs.len() + 1 {
                let first = paths.remove(0);
                if self.source_video.as_ref().or(self.input.as_ref()) != Some(&first) {
                    if self.source_video.is_some() && film::is_video(&first) {
                        self.promote_gallery_video(first);
                    } else {
                        self.select_primary(first, cx);
                    }
                }
                self.refs = paths;
                if self.source { self.show_reference_status(); }
            }
        }
        cx.notify();
    }

    pub(super) fn select_merge_input(&mut self, path: &PathBuf, cx: &mut Context<Self>) {
        self.toggle_merge_input(path);
        let Some(first) = self.merge_inputs.first().cloned() else {
            self.preview_group.clear();
            return;
        };
        if self.merge_inputs.len() == 1 {
            self.select_source_video(first, cx);
            return;
        }
        if !self.source || self.source_video.as_ref().is_none_or(|p| !self.merge_inputs.contains(p)) {
            self.select_source_video(first, cx);
        }
        self.preview_group.clone_from(&self.merge_inputs);
        self.stop_unselected_player();
        self.show_reference_status();
    }

    pub(super) fn toggle_merge_input(&mut self, path: &PathBuf) {
        // Start a new selection with the preview, even if it is a generated result.
        if let Some(active) = self.active_video().cloned()
            && &active != path && !self.merge_inputs.contains(&active)
        {
            self.merge_inputs = vec![active];
        }
        if self.merge_inputs.contains(path) {
            self.merge_inputs.retain(|p| p != path);
            return;
        }
        // Keep the numbered strip in click order. A later drag can override it.
        if let Some(last) = self.merge_inputs.last()
            && let Some(from) = self.history.iter().position(|(p, _)| p == path)
            && let Some(after) = self.history.iter().position(|(p, _)| p == last)
        {
            let item = self.history.remove(from);
            self.history.insert(if from < after { after } else { after + 1 }, item);
        }
        self.merge_inputs.push(path.clone());
    }

    fn sort_merge_inputs(&mut self) {
        self.merge_inputs = self.history.iter().filter(|(p, _)| self.merge_inputs.contains(p))
            .map(|(p, _)| p.clone()).collect();
    }

    pub(super) fn select_source_video(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.input(None, cx);
        self.error = false;
        self.status = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        self.source_video = Some(path);
        self.switch_view(true);
    }

    fn select_primary(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if film::is_video(&path) {
            self.select_source_video(path, cx);
        } else {
            self.input(Some(path), cx);
        }
    }

    pub(super) fn set_image(
        &mut self,
        path: PathBuf,
        mask: bool,
        cx: &mut Context<Self>,
    ) -> Result<()> {
        if !mask && film::is_video(&path) {
            self.merge_inputs = vec![path.clone()];
            self.remember(path.clone(), false);
            self.select_source_video(path, cx);
            return Ok(());
        }
        if mask || !film::is_audio(&path) {
            Self::validate_image(&path)?;
        }
        if mask {
            self.status = size_status(t("마스크  ·  ", "Mask  ·  "), &path);
            self.mask = Some(path);
            self.region = None;
            self.switch_view(true);
        } else {
            self.merge_inputs.clear();
            self.remember(path.clone(), false);
            self.input(Some(path), cx);
        }
        Ok(())
    }
    /// 여러 레퍼런스 선택 상태를 상태 표시줄에 반영한다.
    fn show_reference_status(&mut self) {
        if !self.preview_group.is_empty() {
            self.status = tr!("파일 {}개", "{} files", self.preview_group.len());
            return;
        }
        if self.accepts_end_frame() {
            self.status = self.preview_note();
            return;
        }
        let names = self.source_video.iter().chain(&self.input)
            .chain(self.refs.iter())
            .filter_map(|p| p.file_name())
            .map(|n| n.to_string_lossy())
            .collect::<Vec<_>>()
            .join(", ");
        self.status = tr!(
            "참조 파일 {}개  ·  {}",
            "{} references  ·  {}",
            self.refs.len() + 1,
            names
        );
    }
    /// 레퍼런스 이미지 한 장을 선택에 추가하거나 선택에서 해제한다.
    pub(super) fn toggle_reference(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.change_reference(path, cx);
        if self.mixed_references() {
            self.merge_inputs = self.source_video.iter().chain(&self.refs)
                .filter(|p| film::is_video(p)).cloned().collect();
        }
    }

    fn change_reference(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if !self.preview_group.is_empty() {
            if self.preview_group.contains(&path) {
                self.deselect_panel(&path, cx);
            } else {
                let mut selection = self.preview_group.clone();
                selection.push(path);
                self.apply_media_selection(selection, cx);
            }
            return;
        }
        if self.selected_input(&path) {
            if self.refs.is_empty() {
                self.input(None, cx);
                return;
            }
            if self.source_video.as_ref().or(self.input.as_ref()) == Some(&path) {
                let mut remaining = std::mem::take(&mut self.refs);
                let first = remaining.remove(0);
                self.select_primary(first, cx);
                self.refs = remaining;
            } else {
                self.refs.retain(|p| p != &path);
            }
        } else if self.input.is_none() && self.source_video.is_none() {
            self.select_primary(path, cx);
            return;
        } else {
            if self.accepts_end_frame() {
                self.refs.clear();
            } else if let Some(model) = self.cat.models.get(self.current)
                && !model.capabilities().allows_references(self.refs.len() + 1)
            {
                self.status = t("참조 파일 수 한도에 도달했습니다", "Reference file limit reached").into();
                return;
            }
            self.refs.push(path);
        }
        self.stop_unselected_player();
        self.switch_view(true);
        self.brush_end();
        self.painting = false;
        self.region = None;
        self.mask = None;
        self.brush = None;
        self.start = None;
        self.reset_view();
        if self.refs.is_empty() {
            if let Some(p) = &self.source_video {
                self.status = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
            } else if let Some(p) = &self.input {
                self.status = self.input_status(p);
            }
        } else {
            self.show_reference_status();
        }
    }
    // Native dialogs run on their own thread; blocking here re-enters the app loop and crashes.
    pub(super) fn pick(&mut self, kind: Pick, cx: &mut Context<Self>) {
        let image = matches!(kind, Pick::Image { .. });
        if !image && !self.cfg_ready {
            self.fail(anyhow::anyhow!(t(
                "settings.json을 읽을 수 없어 경로를 변경할 수 없습니다",
                "Cannot change paths because settings.json could not be read"
            )));
            cx.notify();
            return;
        }
        let multiple = matches!(kind, Pick::Image { mask: false, .. });
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: image,
            directories: !image,
            multiple,
            prompt: None,
        });
        cx.spawn(async move |this, cx| {
            let mut picked = match rx.await {
                Ok(Ok(Some(paths))) if !paths.is_empty() => paths,
                Ok(Ok(_)) => return,
                Ok(Err(e)) => {
                    let _ = this.update(cx, |s, _| s.fail(e));
                    return;
                }
                Err(_) => return,
            };
            let _ = this.update(cx, |s, cx| {
                if let Pick::Image { mask: false, append } = kind {
                    s.open_files(&picked, append, cx);
                    return;
                }
                let path = picked.pop().unwrap();
                match kind {
                    Pick::Image { mask, .. } => {
                        if let Err(e) = s.set_image(path, mask, cx) {
                            s.fail(e)
                        }
                    }
                    Pick::Root => {
                        s.scan(Some(path));
                        s.error = false;
                        s.status = t("모델 목록을 읽는 중…", "Reading model list…").into();
                    }
                    Pick::Output | Pick::Cuda => {
                        if let Err(e) = s.save_path(kind, path) {
                            s.fail(e);
                        }
                    }
                }
                cx.notify()
            });
        })
        .detach();
    }

    fn save_path(&mut self, kind: Pick, path: PathBuf) -> Result<()> {
        ensure!(self.cfg_ready, "settings.json");
        let mut updated = self.cfg.clone();
        let status = match kind {
            Pick::Output => {
                updated.output = path.clone();
                tr!("출력 폴더  ·  {}", "Output folder  ·  {}", path.display())
            }
            Pick::Cuda => {
                updated.cuda = path.clone();
                let resolved = imageworker::cuda::runtime_dir(&path);
                tr!("CUDA 경로  ·  {}", "CUDA path  ·  {}", resolved.display())
            }
            _ => unreachable!(),
        };
        self.pending_save.save(&updated)?;
        self.cfg = updated;
        if matches!(kind, Pick::Cuda) {
            self.warm = false;
            let _ = self.commands.send(Command::Cuda(path));
        }
        self.error = false;
        self.status = status;
        Ok(())
    }
}

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn paths_preserve_settings_after_scan_failure() -> Result<()> {
    if std::env::var_os("IW_PATH_TEST_CHILD").is_none() {
        let dir = tempfile::tempdir()?;
        let status = std::process::Command::new(std::env::current_exe()?)
            .arg("inputs::paths_preserve_settings_after_scan_failure")
            .env("IMAGEWORKER_HOME", dir.path())
            .env("IW_PATH_TEST_CHILD", "1")
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let settings = Model {
        id: "demo".into(),
        family: Family::Sdxl,
        missing: vec![],
        files: Default::default(),
        preset_lora: None,
    }
    .defaults();
    let mut expected = Config {
        root: home().join("missing"),
        ..Default::default()
    };
    expected.favorites.insert("demo".into());
    expected.presets.insert("demo".into(), settings.clone());
    expected.workflows.insert(
        "saved".into(),
        Workflow {
            model: "demo".into(),
            settings,
            prompt: "sky".into(),
            negative: String::new(),
            count: 1,
            enhance: false,
            landscape: false,
        },
    );
    expected.save()?;
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    loop {
        app.run_until_parked();
        if handle.update(&mut app, |s, _, _| s.error)? {
            break;
        }
        assert!(Instant::now() < deadline, "missing scan error");
        thread::sleep(std::time::Duration::from_millis(10));
    }
    handle.update(&mut app, |s, _, _| -> Result<()> {
        expected.output = home().join("out");
        s.save_path(Pick::Output, expected.output.clone())?;
        assert_eq!(json!(Config::read()?), json!(expected));
        expected.cuda = home().join("cuda");
        s.save_path(Pick::Cuda, expected.cuda.clone())?;
        assert_eq!(json!(Config::read()?), json!(expected));
        Ok(())
    })??;

    // Only the final edit should reach disk, and an immediate save wins over the timer.
    for mp in ["3.25", "4.5"] {
        handle.update(&mut app, |s, _, cx| {
            s.resize_mp.update(cx, |field, cx| field.set_text(mp, cx));
        })?;
        app.run_until_parked();
        app.advance_clock(Duration::from_millis(250));
        app.run_until_parked();
        assert_eq!(Config::read()?.resize_mp, None);
    }
    app.advance_clock(Duration::from_millis(160));
    app.run_until_parked();
    assert_eq!(Config::read()?.resize_mp, Some(4.5));
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        s.remember_prompt("sky", cx);
        s.remember_prompt("sea", cx);
        s.remember_prompt("sky", cx);
        s.save_path(Pick::Output, home().join("changed"))?;
        assert_eq!(Config::read()?.prompt_history, ["sky", "sea"]);
        s.remember_prompt("last", cx);
        Ok(())
    })??;
    app.update_window(handle.into(), |_, w, _| w.remove_window())?;
    app.run_until_parked();
    assert_eq!(Config::read()?.prompt_history[0], "last");

    let file = home().join("settings.json");
    std::fs::write(&file, "{")?;
    let bad = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    bad.update(&mut app, |s, _, _| {
        assert!(s.save_path(Pick::Output, home().join("other")).is_err());
        assert!(s.save_path(Pick::Cuda, home().join("other")).is_err());
    })?;
    assert_eq!(std::fs::read_to_string(file)?, "{");
    Ok(())
}
