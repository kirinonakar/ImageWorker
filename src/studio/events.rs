use super::*;

/// Video post-processing counts completed frames; total=0 means unknown, not 0%.
pub(super) const VIDEO_FRAMES: &str = "video_frames";

impl Studio {
    pub(super) fn scan(&mut self, root: Option<PathBuf>) {
        self.scan_seq += 1;
        let seq = self.scan_seq;
        let send = self.events.clone();
        // Only commit the requested root on success. Settings can change during the scan.
        let mut cfg = self.cfg.clone();
        thread::spawn(move || {
            if let Some(path) = root {
                cfg.root = path;
            }
            let result = cfg.catalog().map(|cat| (cfg.root, cat));
            let _ = send.send_blocking(Event::Loaded(seq, result));
        });
    }
    /// Read the final saved image once, not the sampler size or the preview thumbnail.
    fn show_image_result(&mut self, path: PathBuf, prefix: &str) {
        self.result_status = size_status(prefix, &path);
        self.status.clone_from(&self.result_status);
        self.result = Some(path.clone());
        self.video_result = false;
        self.poster = None;
        self.player = None;
        self.switch_view(false);
        self.reset_view();
        self.brush = None;
        self.remember(path, false);
    }

    pub(super) fn event(&mut self, event: Event, cx: &mut Context<Self>) {
        match &event {
            Event::Loaded(seq, _) if *seq != self.scan_seq => return,
            Event::Diagnostics(seq, _) if *seq != self.diagnostic_seq || self.diagnostics.is_none() => return,
            _ => {}
        }
        if !matches!(
            event,
            Event::Diagnostics(..) | Event::SeekPreview(..) | Event::VideoInfo(..) | Event::Poster(..) | Event::Source(..) | Event::Cleared | Event::Status(..) | Event::Enhanced(..)
        ) {
            self.error = false;
        }
        match event {
            Event::Status(s) => self.stats = s,
            Event::Enhanced(id, result) => self.finish_enhance(id, result, cx),
            Event::VideoInfo(path, info, frames) => {
                if self.active_video() == Some(&path) {
                    self.video_info = Some(info);
                    self.video_frames = frames;
                }
            }
            Event::Poster(path, mut image) => {
                for pixel in image.pixels_mut() {
                    pixel.0.swap(0, 2);
                }
                let frame = Arc::new(RenderImage::new(vec![image::Frame::new(image)]));
                // 히스토리 썸네일로도 쓴다.
                self.thumbs.insert(path.clone(), frame.clone());
                if self.active_video() == Some(&path) {
                    self.poster = Some(frame);
                }
            }

            Event::Video(seq, path, result) => self.video_ready(seq, path, result, cx),

            Event::Diagnostics(_, report) => self.diagnostics = Some(report),
            Event::Source(seq, path, result) => {
                if seq == self.source_seq && self.input.as_ref() == Some(&path) {
                    let (size, mut image) = match result {
                        Ok(data) => data,
                        Err(e) => {
                            self.fail(e);
                            cx.notify();
                            return;
                        }
                    };
                    self.avif_size = Some(size);
                    if self.source && !self.busy && !self.showing_references() && !self.error && self.mask.is_none() {
                        self.status = self.input_status(&path);
                    }
                    self.match_input_aspect(&path, cx);
                    for pixel in image.pixels_mut() {
                        pixel.0.swap(0, 2);
                    }
                    self.source_frame = Some((
                        path,
                        Arc::new(RenderImage::new(vec![image::Frame::new(image)])),
                    ));
                }
            }
            Event::Loaded(_, Ok((root, cat))) => {
                let root_changed = self.cfg.root != root;
                self.cfg.root = root;
                self.current = cat
                    .models
                    .iter()
                    .position(|m| m.id == self.cfg.last)
                    .unwrap_or_default();
                self.cat = cat;
                self.model_editor = None;
                if self.cat.models.is_empty() {
                    let _ = self.commands.send(Command::Prefetch(Vec::new()));
                    self.error = true;
                    self.status = t("지원하는 모델이 없습니다", "No supported models found").into();
                } else {
                    self.select(self.current, cx);
                    self.status = tr!(
                        "모델 {}개   ·   LoRA {}개",
                        "{} models   ·   {} LoRAs",
                        self.cat.models.len(),
                        self.cat.loras.len()
                    );
                }
                if root_changed && let Err(e) = self.pending_save.save(&self.cfg) {
                    self.fail(e)
                }
            }
            Event::Loaded(_, Err(e)) => self.fail(e),
            Event::Progress(s) => {
                let mut words = s.split_whitespace();
                let stage = words.next().unwrap_or_default();
                if let (Some(job), Some(start)) = (&mut self.generation, self.started) {
                    let done = words.next().and_then(|w| w.parse().ok()).unwrap_or(0);
                    let total = words.next().and_then(|w| w.parse().ok()).unwrap_or(0);
                    job.update(stage, done, total, start.elapsed().as_secs_f64());
                    self.status = job.caption(stage, done, total, &self.loading);
                    cx.notify();
                    return;
                }
                let video_stage = match stage {
                    "vsr_loading" => Some((
                        t("Kandinsky VSR 모델 불러오는 중", "Loading Kandinsky VSR model"), false,
                    )),
                    "vsr_window" => Some((
                        t("Kandinsky VSR 첫 구간 처리 중", "Processing first Kandinsky VSR window"), false,
                    )),
                    "esrgan_loading" => Some((
                        t("업스케일 모델 불러오는 중", "Loading video upscale model"), false,
                    )),
                    "esrgan_window" => Some((
                        t("비디오 업스케일 첫 프레임 처리 중", "Upscaling first video frame"), false,
                    )),
                    "vsr" => Some((t("Kandinsky 비디오 업스케일", "Kandinsky video upscale"), true)),
                    "esrgan" => Some((t("비디오 업스케일", "Video upscale"), true)),
                    "gimm" => Some((t("GIMM 프레임 보간", "GIMM interpolation"), true)),
                    "film" => Some((t("FILM 프레임 보간", "FILM interpolation"), true)),
                    _ => None,
                };
                if let Some((label, count_frames)) = video_stage {
                    let (done, total) = if count_frames {
                        let done = words.next().and_then(|w| w.parse().ok()).unwrap_or(0);
                        let total = words.next().and_then(|w| w.parse().ok()).unwrap_or(0);
                        (done, total)
                    } else {
                        (0, 0)
                    };
                    // Exclude probing, model loading and CUDA warmup from frame throughput.
                    // VSR emits frames in bursts, so time its first window as a whole.
                    if stage == "vsr_window" {
                        self.video_baseline = Some((0, Instant::now()));
                    } else if count_frames && done > 0 {
                        self.video_baseline.get_or_insert_with(|| (done, Instant::now()));
                    }
                    self.progress = Some((VIDEO_FRAMES, done, total));
                    self.status = if !count_frames {
                        label.to_owned()
                    } else if total == 0 {
                        tr!("{}   ·   처리한 프레임: {}", "{}   ·   Frames processed: {}", label, done)
                    } else if words.next() == Some("estimated") {
                        tr!("{}   ·   {} / 약 {} 프레임", "{}   ·   {} / ~{} frames", label, done, total)
                    } else {
                        tr!("{}   ·   {} / {} 프레임", "{}   ·   {} / {} frames", label, done, total)
                    };
                    cx.notify();
                    return;
                }
                let phase = if self.diffusion_upscale && stage != "loading" {
                    // The DGL tile pipeline alternates vae_encode/vae_decode per tile;
                    // keep one steady label while the diffusion upscaler runs.
                    t("업스케일 중", "Upscaling")
                } else {
                    match stage {
                        "sampling" => t("샘플링", "Sampling"),
                        "loading" => t("모델 불러오는 중", "Loading model"),
                        "tiling" => t("타일 처리", "Tiling"),
                        "vae_encode" => t("이미지 인코딩", "Encoding image"),
                        "vae_decode" => t("이미지 디코딩", "Decoding image"),
                        "executing" => t("실행 중", "Running"),
                        _ => t("준비 중", "Preparing"),
                    }
                };
                let done = words.next().and_then(|w| w.parse::<u32>().ok());
                let total = words.next().and_then(|w| w.parse::<u32>().ok());
                let mut text = if stage == "loading" && !self.loading.is_empty() {
                    format!("{phase}   ·   {}", self.loading)
                } else {
                    phase.to_owned()
                };
                if let (Some(current), Some(total)) = (done, total)
                    && total > 0
                {
                    text.push_str(&format!("   {current} / {total}"));
                }
                self.status = text;
                match (done, total) {
                    (Some(done), Some(total)) if total > 0 => {
                        self.progress = Some((phase, done, total));
                    }
                    _ if self.progress.is_some_and(|(p, ..)| p != phase) => self.progress = None,
                    _ => {}
                }
            }
            Event::SeekPreview(seq, time, pixels) => {
                if !self.seek_preview(seq, time, pixels) {
                    return;
                }
            }
            Event::FrameSaved(result) => {
                self.saving_frame = false;
                match result {
                    Ok(path) => {
                        if !self.busy {
                            self.status = tr!("현재 프레임 저장 완료   ·   {}", "Frame saved   ·   {}", path.display());
                        }
                        self.remember(path, false);
                    }
                    Err(e) => self.fail(e),
                }
            }
            Event::VideoExported(result) => {
                let mut completed = None;
                self.busy = false;
                self.started = None;
                self.progress = None;
                match result {
                    Ok(path) if !film::is_video(&path) => {
                        self.status = tr!(
                            "마지막 프레임 저장 완료   ·   {}",
                            "Last frame saved   ·   {}",
                            path.display()
                        );
                        self.remember(path, false);
                    }
                    Ok(path) => {
                        completed = Some(path.clone());
                        self.remember(path.clone(), true);
                        self.result_input = None;
                        self.show_video(path, t("동영상 저장 완료   ·   ", "Video saved   ·   "));
                    }
                    Err(_) if self.cancel.load(Ordering::Relaxed) => {
                        self.status = t("취소됨", "Cancelled").into();
                    }
                    Err(e) => self.fail(e),
                }
                if let Err(e) = self.advance(completed) {
                    self.fail(e)
                }
            }
            Event::Done(result, input, last) => {
                let mut completed = None;
                let elapsed = self.started.map_or(0., |start| start.elapsed().as_secs_f64());
                if let Some(mut job) = self.generation.take()
                    && result.is_ok()
                {
                    job.finish(elapsed);
                    self.previous_generation = Some(job);
                }
                self.busy = !last;
                self.warm = result.is_ok();
                self.progress = None;
                self.started = (!last).then(Instant::now);
                match result {
                    Ok((v, video)) => {
                        let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
                        completed = Some(path.clone());
                        let prefix = tr!(
                            "완료   ·   {:.2}초   ·   Seed {}   ·   ",
                            "Done   ·   {:.2}s   ·   Seed {}   ·   ",
                            elapsed.max(v["seconds"].as_f64().unwrap_or_default()),
                            v["seed"]
                        );
                        self.result_input = input;
                        if video {
                            self.show_video(path.clone(), &prefix);
                            self.remember(path, true);
                        } else {
                            self.show_image_result(path, &prefix);
                        }
                    }
                    Err(e) => self.fail(e),
                }
                // 큐에 남은 작업이 있으면 하나만 꺼내 이어서 실행한다.
                if last && let Err(e) = self.advance(completed) {
                    self.fail(e)
                }
            }
            Event::Upscaled(result, input, from_result) => {
                let mut completed = None;
                self.busy = false;
                self.warm = result.is_ok();
                self.progress = None;
                self.started = None;
                self.diffusion_upscale = false;
                match result {
                    Ok(v) => {
                        let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
                        completed = Some(path.clone());
                        let prefix = tr!(
                            "업스케일 완료   ·   {:.2}초   ·   ",
                            "Upscale done   ·   {:.2}s   ·   ",
                            v["seconds"].as_f64().unwrap_or_default()
                        );
                        // 현재 결과를 업스케일한 경우에는 브러시가 되살릴 원본을 그대로 둔다.
                        if !from_result {
                            self.result_input = Some(input);
                        }
                        self.show_image_result(path, &prefix);
                    }
                    Err(e) => self.fail(e),
                }
                // 큐에 남은 작업이 있으면 하나만 꺼내 이어서 실행한다.
                if let Err(e) = self.advance(completed) {
                    self.fail(e)
                }
            }
            Event::BackgroundRemoved(result, job) => {
                self.previous_generation = None;
                self.warm = result.is_ok();
                self.busy = false;
                self.progress = None;
                self.started = None;
                let prefix = t("배경 제거 완료   ·   ", "Background removed   ·   ");
                match result {
                    Ok(()) if job.replace_input => {
                        self.input(Some(job.output.clone()), cx);
                        self.status = size_status(prefix, &job.output);
                        self.remember(job.output, false);
                    }
                    Ok(()) => {
                        if !job.from_result {
                            self.result_input = Some(job.input);
                        }
                        self.show_image_result(job.output, prefix);
                    }
                    Err(e) => self.fail(e),
                }
                if let Err(e) = self.advance(None) {
                    self.fail(e)
                }
            }
            Event::Resized(result, job) => {
                self.busy = false;
                self.progress = None;
                self.started = None;
                match result {
                    Ok(v) => {
                        let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
                        if job.replace_input {
                            // 동영상 입력 이미지는 리사이즈한 파일을 새 입력으로 삼는다.
                            self.input(Some(path.clone()), cx);
                            self.status =
                                size_status(t("리사이즈 완료   ·   ", "Resize done   ·   "), &path);
                            self.remember(path, false);
                        } else {
                            if !job.from_result {
                                self.result_input = Some(job.input.clone());
                            }
                            self.show_image_result(path, t("리사이즈 완료   ·   ", "Resize done   ·   "));
                        }
                    }
                    Err(e) => self.fail(e),
                }
                if let Err(e) = self.advance(None) {
                    self.fail(e)
                }
            }
            Event::Cleared => {
                self.warm = false;
                if !self.busy && !self.error {
                    self.status = t(
                        "GPU 작업 메모리를 정리했습니다",
                        "Cleared GPU working memory",
                    )
                    .into()
                }
            }
        }
        cx.notify()
    }
    pub(super) fn set_status(&mut self, message: String) {
        self.status = message;
        self.error = false;
    }

    pub(super) fn fail(&mut self, e: anyhow::Error) {
        self.status = format!("{e:#}");
        self.error = true
    }
}

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn stale_scan_and_avif_results_are_ignored() -> Result<()> {
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| {
        cx.new(|cx| Studio::with_config(Err(anyhow::anyhow!("test")), cx))
    })?;
    handle.update(&mut app, |s, _, cx| {
        let root = s.cfg.root.clone();
        s.scan_seq = 2;
        s.error = false;
        s.event(Event::Loaded(1, Ok((root.join("old"), Catalog::default()))), cx);
        s.event(Event::Loaded(1, Err(anyhow::anyhow!("stale"))), cx);
        assert_eq!(s.cfg.root, root);
        assert!(!s.error);
        s.event(Event::Loaded(2, Err(anyhow::anyhow!("current"))), cx);
        assert_eq!(s.status, "current");
        let path = PathBuf::from("test.avif");
        s.input = Some(path.clone());
        s.source_seq = 4;
        s.event(Event::Source(3, path.clone(), Ok(((1, 1), image::RgbaImage::new(1, 1)))), cx);
        assert!(s.avif_size.is_none());
        s.event(Event::Source(4, path.clone(), Ok(((4096, 2048), image::RgbaImage::new(2, 1)))), cx);
        assert_eq!(s.preview_size(&path).unwrap(), (4096, 2048));
        assert!(s.input_status(&path).contains("4096 × 2048"));
        assert!(s.source_frame.is_some());
    })?;
    Ok(())
}

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn normal_captions_clear_previous_error_color() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let first = dir.path().join("one.png");
    let second = dir.path().join("two.png");
    for file in [&first, &second] {
        image::RgbImage::new(96, 64).save(file)?;
    }
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| {
        cx.new(|cx| Studio::with_config(Err(anyhow::anyhow!("initial error")), cx))
    })?;
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        assert!(s.error);
        s.open_media(std::slice::from_ref(&first), false, cx)?;
        assert!(!s.error);
        s.fail(anyhow::anyhow!("failed"));
        s.event(Event::Cleared, cx);
        assert!(s.error);
        assert_eq!(s.status_text(), "failed");
        s.open_media(std::slice::from_ref(&second), true, cx)?;
        assert!(!s.error);
        assert_eq!(s.status_text(), tr!("파일 {}개", "{} files", 2));
        s.fail(anyhow::anyhow!("failed again"));
        s.deselect_panel(&second, cx);
        assert!(!s.error);
        s.fail(anyhow::anyhow!("last error"));
        s.input(None, cx);
        assert!(!s.error);
        Ok(())
    })??;
    Ok(())
}
