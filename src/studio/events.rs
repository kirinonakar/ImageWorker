use super::*;

impl Studio {
    pub(super) fn scan(&self, root: Option<PathBuf>) {
        let send = self.events.clone();
        thread::spawn(move || {
            let _ = send.send_blocking(Event::Loaded((|| {
                let mut cfg = Config::read()?;
                if let Some(path) = root {
                    cfg.root = path;
                }
                let cat = cfg.catalog()?;
                Ok((cfg, cat))
            })()));
        });
    }
    pub(super) fn event(&mut self, event: Event, cx: &mut Context<Self>) {
        if !matches!(
            event,
            Event::Poster(..) | Event::Source(..) | Event::Cleared | Event::Status(..)
        ) {
            self.error = false;
        }
        match event {
            Event::Status(s) => self.stats = s,
            Event::Enhanced(result) => {
                self.busy = false;
                self.progress = None;
                self.started = None;
                let generate = self.enhance_generate.take().unwrap_or(false);
                match result {
                    _ if self.cancel.load(Ordering::Relaxed) => {
                        // Stop may race the last token/event: keep the original prompt and never dispatch.
                        self.prompt_undo = None;
                        self.status = t("취소됨", "Cancelled").into();
                    }
                    Ok(text) if !text.trim().is_empty() => {
                        let text = text.trim().to_string();
                        self.prompt.update(cx, |field, cx| field.set_text(text, cx));
                        if generate {
                            if let Err(e) = self.start(cx) {
                                self.fail(e)
                            }
                        } else {
                            self.status = t("프롬프트를 확장했습니다", "Prompt enhanced").into();
                        }
                    }
                    Ok(_) => {
                        self.prompt_undo = None;
                        self.error = true;
                        self.status = t(
                            "프롬프트 확장 결과가 비어 있습니다",
                            "Prompt enhancement returned nothing",
                        )
                        .into();
                    }
                    Err(e) => {
                        self.prompt_undo = None;
                        self.fail(e)
                    }
                }
            }
            Event::Poster(path, mut image) => {
                for pixel in image.pixels_mut() {
                    pixel.0.swap(0, 2);
                }
                let frame = Arc::new(RenderImage::new(vec![image::Frame::new(image)]));
                // 히스토리 썸네일로도 쓴다.
                self.thumbs.insert(path.clone(), frame.clone());
                if self.result.as_ref() == Some(&path) {
                    self.poster = Some(frame);
                }
            }

            Event::Video(seq, path, result) => self.video_ready(seq, path, result, cx),

            Event::Source(path, mut image) => {
                if self.input.as_ref() == Some(&path) {
                    for pixel in image.pixels_mut() {
                        pixel.0.swap(0, 2);
                    }
                    self.source_frame = Some((
                        path,
                        Arc::new(RenderImage::new(vec![image::Frame::new(image)])),
                    ));
                }
            }
            Event::Loaded(Ok((cfg, cat))) => {
                self.current = cat
                    .models
                    .iter()
                    .position(|m| m.id == cfg.last)
                    .unwrap_or_default();
                self.cfg = cfg;
                let _ = self.commands.send(Command::Cuda(self.cfg.cuda.clone()));
                apply_language(self.cfg.lang.as_deref());
                if let Some(mp) = self.cfg.resize_mp.filter(|v| v.is_finite() && *v > 0.) {
                    self.resize_mp
                        .update(cx, |f, cx| f.set_text(fmt_num(mp), cx));
                }
                self.cat = cat;
                self.model_editor = None;
                if self.cat.models.is_empty() {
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
                if Config::read().is_ok_and(|c| c.root != self.cfg.root)
                    && let Err(e) = self.cfg.save()
                {
                    self.fail(e)
                }
            }
            Event::Loaded(Err(e)) => self.fail(e),
            Event::Progress(s) => {
                let mut words = s.split_whitespace();
                let stage = words.next().unwrap_or_default();
                let phase = if self.diffusion_upscale && stage != "loading" {
                    // The DGL tile pipeline alternates vae_encode/vae_decode per tile;
                    // keep one steady label while the diffusion upscaler runs.
                    t("업스케일 중", "Upscaling")
                } else {
                    match stage {
                        "film" => t("FILM 프레임 보간", "FILM interpolation"),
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
            Event::Interpolated(result) => {
                self.busy = false;
                self.started = None;
                self.progress = None;
                match result {
                    Ok(path) => {
                        self.status = tr!("FILM 2× 완료   ·   {}", "FILM 2× done   ·   {}", path.display());
                        self.remember(path.clone(), true);
                        self.result_input = None;
                        self.show_video(path);
                    }
                    Err(_) if self.cancel.load(Ordering::Relaxed) => {
                        self.status = t("취소됨", "Cancelled").into();
                    }
                    Err(e) => self.fail(e),
                }
                if let Err(e) = self.advance() {
                    self.fail(e)
                }
            }
            Event::Done(result, input, last) => {
                self.busy = !last;
                self.warm = result.is_ok();
                self.progress = None;
                self.started = (!last).then(Instant::now);
                match result {
                    Ok((v, video)) => {
                        let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
                        self.status = tr!(
                            "완료   ·   {:.2}초   ·   Seed {}   ·   {}",
                            "Done   ·   {:.2}s   ·   Seed {}   ·   {}",
                            v["seconds"].as_f64().unwrap_or_default(),
                            v["seed"],
                            path.file_name().unwrap().to_string_lossy()
                        );
                        if video {
                            self.status.push_str(&format!(
                                "   ·   {} frames / {} fps",
                                v["frames"], v["fps"]
                            ));
                        }
                        self.result = Some(path.clone());
                        self.result_input = input;
                        self.video_result = video;
                        self.poster = None;
                        self.player = None;
                        self.switch_view(false);
                        self.reset_view();
                        self.brush = None;
                        if video {
                            let send = self.events.clone();
                            let target = path.clone();
                            thread::spawn(move || {
                                if let Ok(frame) = media::video_poster(&target) {
                                    let _ = send.send_blocking(Event::Poster(target, frame));
                                }
                            });
                        }
                        self.remember(path, video);
                    }
                    Err(e) => self.fail(e),
                }
                // 큐에 남은 작업이 있으면 하나만 꺼내 이어서 실행한다.
                if last && let Err(e) = self.advance() {
                    self.fail(e)
                }
            }
            Event::Upscaled(result, input, from_result) => {
                self.busy = false;
                self.warm = result.is_ok();
                self.progress = None;
                self.started = None;
                self.diffusion_upscale = false;
                match result {
                    Ok(v) => {
                        let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
                        self.status = tr!(
                            "업스케일 완료   ·   {}×{}   ·   {:.2}초   ·   {}",
                            "Upscale done   ·   {}×{}   ·   {:.2}s   ·   {}",
                            v["width"],
                            v["height"],
                            v["seconds"].as_f64().unwrap_or_default(),
                            path.file_name().unwrap().to_string_lossy()
                        );
                        self.result = Some(path.clone());
                        // 현재 결과를 업스케일한 경우에는 브러시가 되살릴 원본을 그대로 둔다.
                        if !from_result {
                            self.result_input = Some(input);
                        }
                        self.video_result = false;
                        self.poster = None;
                        self.player = None;
                        self.switch_view(false);
                        self.reset_view();
                        self.brush = None;
                        self.remember(path, false);
                    }
                    Err(e) => self.fail(e),
                }
                // 큐에 남은 작업이 있으면 하나만 꺼내 이어서 실행한다.
                if let Err(e) = self.advance() {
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
                            self.status = tr!(
                                "리사이즈 완료   ·   {}×{}   ·   {}",
                                "Resize done   ·   {}×{}   ·   {}",
                                v["width"],
                                v["height"],
                                path.file_name().unwrap().to_string_lossy()
                            );
                            self.result = Some(path.clone());
                            if !job.from_result {
                                self.result_input = Some(job.input.clone());
                            }
                            self.video_result = false;
                            self.poster = None;
                            self.player = None;
                            self.switch_view(false);
                            self.reset_view();
                            self.brush = None;
                            self.remember(path, false);
                        }
                    }
                    Err(e) => self.fail(e),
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
    pub(super) fn fail(&mut self, e: anyhow::Error) {
        self.status = format!("{e:#}");
        self.error = true
    }
}
