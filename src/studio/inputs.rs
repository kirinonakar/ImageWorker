use super::*;

#[derive(Clone, Copy)]
pub(super) enum Pick {
    Image(bool),
    Root,
    Output,
    Cuda,
}

impl Studio {
    /// 하단 썸네일 목록에 경로를 추가한다. 이미 있으면 맨 앞으로 옮긴다.
    pub(super) fn remember(&mut self, path: PathBuf, video: bool) {
        self.history.retain(|(p, _)| p != &path);
        self.history.insert(0, (path, video));
        self.history.truncate(12);
        // 목록에서 밀려난 동영상 썸네일은 버린다.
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
    pub(super) fn input(&mut self, path: Option<PathBuf>, cx: &mut Context<Self>) {
        self.refs.clear();
        self.source_paint = None;
        self.paint_snapshot = None;
        self.painting = false;
        self.brush_hover = None;
        self.brush_slider = None;
        self.overlay_drag = None;
        match &path {
            Some(p) => self.status = size_status("", p),
            None => {
                // 입력을 제거하면 미리보기도 닫아 결과 이미지가 남지 않게 한다.
                self.result = None;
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
        if !self.input.as_ref().is_some_and(|p| media::is_avif(p)) {
            self.source_frame = None;
        } else if let Some(p) = self.input.clone() {
            let send = self.events.clone();
            thread::spawn(move || {
                if let Ok(frame) = media::load_image(&p) {
                    let thumb = frame.thumbnail(PREVIEW_MAX, PREVIEW_MAX).into_rgba8();
                    let _ = send.send_blocking(Event::Source(p, thumb));
                }
            });
        }
        self.reset_view();
        if let Some(p) = self.input.clone() {
            self.match_input_aspect(&p, cx);
        }
    }

    pub(super) fn open(&mut self, mask: bool, cx: &mut Context<Self>) {
        self.pick(Pick::Image(mask), cx)
    }
    fn validate_image(path: &std::path::Path) -> Result<()> {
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
    pub(super) fn set_image(
        &mut self,
        path: PathBuf,
        mask: bool,
        cx: &mut Context<Self>,
    ) -> Result<()> {
        if !mask && film::is_video(&path) {
            self.input(None, cx);
            self.remember(path.clone(), true);
            self.show_video(path, "");
            return Ok(());
        }
        Self::validate_image(&path)?;
        if mask {
            self.status = size_status(t("마스크  ·  ", "Mask  ·  "), &path);
            self.mask = Some(path);
            self.region = None;
            self.switch_view(true);
        } else {
            self.remember(path.clone(), false);
            self.input(Some(path), cx);
        }
        Ok(())
    }
    /// 여러 레퍼런스 이미지를 한 번에 선택했을 때 첫 장을 입력으로 두고 나머지를 보관한다.
    pub(super) fn set_references(
        &mut self,
        paths: Vec<PathBuf>,
        cx: &mut Context<Self>,
    ) -> Result<()> {
        ensure!(
            !paths.is_empty(),
            t("이미지를 선택하세요", "Select an image")
        );
        for path in &paths {
            Self::validate_image(path)?;
        }
        for path in paths.iter().rev() {
            self.remember(path.clone(), false);
        }
        let mut paths = paths.into_iter();
        let first = paths.next().unwrap();
        self.input(Some(first), cx);
        self.refs.extend(paths);
        self.show_reference_status();
        Ok(())
    }
    /// 여러 레퍼런스 선택 상태를 상태 표시줄에 반영한다.
    fn show_reference_status(&mut self) {
        let names = self
            .input
            .iter()
            .chain(self.refs.iter())
            .filter_map(|p| p.file_name())
            .map(|n| n.to_string_lossy())
            .collect::<Vec<_>>()
            .join(", ");
        self.status = tr!(
            "레퍼런스 {}장  ·  {}",
            "{} references  ·  {}",
            self.refs.len() + 1,
            names
        );
    }
    /// 레퍼런스 이미지 한 장을 선택에 추가하거나 선택에서 해제한다.
    pub(super) fn toggle_reference(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.selected_input(&path) {
            if self.refs.is_empty() {
                self.input(None, cx);
                return;
            }
            if self.input.as_ref() == Some(&path) {
                let mut remaining = std::mem::take(&mut self.refs);
                let first = remaining.remove(0);
                self.input(Some(first), cx);
                self.refs = remaining;
            } else {
                self.refs.retain(|p| p != &path);
            }
        } else if self.input.is_none() {
            self.input(Some(path), cx);
            return;
        } else {
            self.refs.push(path);
        }
        self.switch_view(true);
        self.brush_end();
        self.painting = false;
        self.region = None;
        self.mask = None;
        self.brush = None;
        self.start = None;
        self.reset_view();
        if self.refs.is_empty() {
            if let Some(p) = &self.input {
                self.status = size_status("", p);
            }
        } else {
            self.show_reference_status();
        }
    }
    // Native dialogs run on their own thread; blocking here re-enters the app loop and crashes.
    pub(super) fn pick(&mut self, kind: Pick, cx: &mut Context<Self>) {
        let image = matches!(kind, Pick::Image(_));
        let multiple = matches!(kind, Pick::Image(false)) && self.reference();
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
                if matches!(kind, Pick::Image(false)) && picked.len() > 1 && s.reference() {
                    if let Err(e) = s.set_references(picked, cx) {
                        s.fail(e)
                    }
                    cx.notify();
                    return;
                }
                let path = picked.pop().unwrap();
                match kind {
                    Pick::Image(mask) => {
                        if let Err(e) = s.set_image(path, mask, cx) {
                            s.fail(e)
                        }
                    }
                    Pick::Root => {
                        s.scan(Some(path));
                        s.error = false;
                        s.status = t("모델 목록을 읽는 중…", "Reading model list…").into();
                    }
                    Pick::Output => {
                        let mut updated = s.cfg.clone();
                        updated.output = path.clone();
                        match updated.save() {
                            Ok(()) => {
                                s.cfg = updated;
                                s.error = false;
                                s.status =
                                    tr!("출력 폴더  ·  {}", "Output folder  ·  {}", path.display());
                            }
                            Err(e) => s.fail(e),
                        }
                    }
                    Pick::Cuda => {
                        let mut updated = s.cfg.clone();
                        updated.cuda = path.clone();
                        match updated.save() {
                            Ok(()) => {
                                s.cfg = updated;
                                let _ = s.commands.send(Command::Cuda(path.clone()));
                                s.error = false;
                                s.status =
                                    tr!("CUDA 경로  ·  {}", "CUDA path  ·  {}", path.display());
                            }
                            Err(e) => s.fail(e),
                        }
                    }
                }
                cx.notify()
            });
        })
        .detach();
    }
}
