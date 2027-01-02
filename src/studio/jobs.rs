use super::*;
use imageworker::TextJob;

pub(super) fn parse_video_scale(text: &str) -> Option<f32> {
    text.trim().parse::<f32>().ok().filter(|v| (0.0..=8.0).contains(v))
}

/// 편집 툴바의 Lanczos 리사이즈 작업.
#[derive(Clone, Debug)]
pub(super) struct ResizeJob {
    pub(super) input: PathBuf,
    pub(super) output: PathBuf,
    pub(super) format: String,
    /// 원본 비율로 계산한 픽셀 크기.
    pub(super) width: u32,
    pub(super) height: u32,
    /// 리사이즈 대상이 현재 결과였는지.
    pub(super) from_result: bool,
    /// 결과를 새 결과 이미지 대신 입력 이미지로 삼는다(동영상 입력).
    pub(super) replace_input: bool,
}
pub(super) struct Enhancing {
    id: u64,
    original: String,
    // Manual retries keep the previous preview visible until completion.
    editor_at_start: Option<String>,
    render: Option<Job>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputKind {
    Image,
    Video,
}

impl OutputKind {
    fn render(job: &Job) -> Self {
        if job.model.video() { Self::Video } else { Self::Image }
    }
}

// Freeze settings on click. The preceding worker supplies the actual input path.
pub(super) struct VideoStep {
    filter: film::VideoFilter,
    cfg: Box<Config>,
    output: PathBuf,
    status: String,
}

pub(super) enum Queued {
    AutoEnhance {
        id: u64,
        job: Job,
        rewrite: Box<TextJob>,
    },
    Render {
        job: Job,
        after_enhance: Option<u64>,
    },
    Upscale {
        output: PathBuf,
        format: String,
        upscale: Upscale,
        vram: f64,
        name: String,
    },
    Video(VideoStep),
}
impl Queued {
    fn kind(&self) -> OutputKind {
        match self {
            Self::AutoEnhance { job, .. } | Self::Render { job, .. } => OutputKind::render(job),
            Self::Upscale { .. } => OutputKind::Image,
            Self::Video(_) => OutputKind::Video,
        }
    }

    pub(super) fn output(&self) -> &PathBuf {
        match self {
            Self::AutoEnhance { job, .. } | Self::Render { job, .. } => &job.output,
            Self::Upscale { output, .. } => output,
            Self::Video(step) => &step.output,
        }
    }
}

impl Studio {
    pub(super) fn queue_target(&self) -> Option<OutputKind> {
        if !self.busy {
            return None;
        }
        self.queue.back().map(Queued::kind).or(self.active_output)
    }

    fn generation_input(&mut self) -> Result<Option<PathBuf>> {
        if self.is_video() && self.source_video.is_some() {
            return Ok(self.source_video.clone());
        }
        self.effective_input()
    }

    pub(super) fn run(&mut self, cx: &mut Context<Self>) -> Result<()> {
        ensure!(!self.busy, t("이미 생성 중입니다", "Already generating"));
        if let Some(batch) = self.auto_batch(cx)? {
            self.queue.extend(batch);
            return self.advance(None);
        }
        self.start(cx)
    }

    fn auto_source(&self, cx: &App) -> String {
        let editor = self.prompt.read(cx).text();
        match &self.prompt_undo {
            Some((original, preview)) if editor == *preview => original.clone(),
            _ => editor,
        }
    }

    fn auto_batch(&mut self, cx: &mut Context<Self>) -> Result<Option<Vec<Queued>>> {
        if !self.enhance || self.prompt.read(cx).text().trim().is_empty() {
            return Ok(None);
        }
        let original = self.auto_source(cx);
        let rewrite = self.prepare_enhance(&original, cx)?;
        let jobs = self.jobs(cx)?;
        self.remember_prompt(&original, cx);
        // One rewrite per click. The rest of this batch waits for the same result.
        let id = self.next_enhance_id();
        let mut jobs = jobs.into_iter();
        let mut first = jobs.next().context(t("실행할 작업이 없습니다", "No job to run"))?;
        first.prompt = original;
        let mut batch = vec![Queued::AutoEnhance {
            id,
            job: first,
            rewrite: Box::new(rewrite),
        }];
        batch.extend(jobs.map(|job| Queued::Render {
            job,
            after_enhance: Some(id),
        }));
        Ok(Some(batch))
    }

    fn next_enhance_id(&mut self) -> u64 {
        self.enhance_seq = self.enhance_seq.wrapping_add(1);
        self.enhance_seq
    }

    pub(super) fn enhance_now(&mut self, cx: &mut Context<Self>) -> Result<()> {
        self.start_enhance(self.prompt.read(cx).text(), cx)
    }

    pub(super) fn retry_enhance(&mut self, cx: &mut Context<Self>) -> Result<()> {
        let Some((original, _)) = &self.prompt_undo else {
            return Ok(());
        };
        self.start_enhance(original.clone(), cx)
    }

    fn start_enhance(&mut self, prompt: String, cx: &mut Context<Self>) -> Result<()> {
        ensure!(!self.busy, t("이미 생성 중입니다", "Already generating"));
        let job = self.prepare_enhance(&prompt, cx)?;
        let id = self.next_enhance_id();
        self.dispatch_enhance(id, job, prompt.clone(), Some(self.prompt.read(cx).text()), None)?;
        self.remember_prompt(&prompt, cx);
        Ok(())
    }

    fn prepare_enhance(&mut self, prompt: &str, cx: &mut Context<Self>) -> Result<TextJob> {
        ensure!(
            !prompt.trim().is_empty(),
            t("프롬프트를 입력하세요", "Enter a prompt")
        );
        let s = self.read(cx)?;
        let input = self.generation_input()?;
        let model = self
            .cat
            .models
            .get(self.current)
            .context(t("모델을 선택하세요", "Select a model"))?;
        self.cat.enhance_with_input(
            prompt,
            s.vram,
            model,
            input.as_deref(),
            &self.refs,
            self.region.filter(|_| self.mask.is_none()),
        )
    }

    fn dispatch_enhance(
        &mut self,
        id: u64,
        job: TextJob,
        prompt: String,
        editor_at_start: Option<String>,
        render: Option<Job>,
    ) -> Result<()> {
        self.loading = job
            .llm_path
            .file_name()
            .map(|n| {
                n.to_string_lossy()
                    .trim_end_matches(".safetensors")
                    .to_string()
            })
            .unwrap_or_else(|| "MOSS".into());
        self.cancel.store(false, Ordering::Relaxed);
        self.commands.send(Command::Enhance(id, job))?;
        self.active_output = render.as_ref().map(OutputKind::render);
        self.enhancing = Some(Enhancing {
            id,
            original: prompt,
            editor_at_start,
            render,
        });
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.diffusion_upscale = false;
        self.status = t("프롬프트 확장 중…", "Enhancing prompt…").into();
        Ok(())
    }
    /// 현재 설정으로 실행할 작업 묶음을 만든다.
    pub(super) fn jobs(&mut self, cx: &mut Context<Self>) -> Result<Vec<Job>> {
        let mut s = self.read(cx)?;
        // 업스케일은 편집 모드 툴바에서 독립 실행한다.
        s.upscale.clear();
        let input = self.generation_input()?;
        let model = self
            .cat
            .models
            .get(self.current)
            .context(t("모델을 선택하세요", "Select a model"))?;
        let region = self.region.map(|[x, y, w, h]| {
            let x0 = (x * s.width as f32) as u32;
            let y0 = (y * s.height as f32) as u32;
            [
                x0,
                y0,
                (((x + w) * s.width as f32).ceil() as u32)
                    .min(s.width)
                    .saturating_sub(x0),
                (((y + h) * s.height as f32).ceil() as u32)
                    .min(s.height)
                    .saturating_sub(y0),
            ]
        });
        let prompt = self.prompt.read(cx).text();
        let refs = if model.multiple_inputs() {
            self.refs.clone()
        } else {
            Vec::new()
        };
        let req = Request {
            model: model.id.clone(),
            prompt,
            prompt_file: None,
            negative: self.negative.read(cx).text(),
            input,
            refs,
            mask: self.mask.clone(),
            region,
            settings: serde_json::from_value(json!(s))?,
            output: None,
            output_dir: None,
        };
        let job = req.job(&self.cat, &self.cfg)?;
        let mut jobs = vec![];
        for i in 0..self.count {
            let mut next = job.clone();
            if self.count > 1 {
                next.settings.seed = job
                    .settings
                    .seed
                    .checked_add(i as i64)
                    .context(t("시드 범위 초과", "Seed out of range"))?;
                let stem = job.output.file_stem().unwrap_or_default().to_string_lossy();
                next.output = unique_path(job.output.with_file_name(format!(
                    "{stem}_{:02}.{}",
                    i + 1,
                    next.settings.format
                )));
            }
            jobs.push(next);
        }
        Ok(jobs)
    }
    /// 실행 중일 때 현재 설정을 예약 큐에 넣는다.
    pub(super) fn enqueue(&mut self, cx: &mut Context<Self>) -> Result<()> {
        // Mouse-up on the previous frame's Queue button can arrive just after
        // completion. Don't strand the job in an idle queue or retry a failed rewrite.
        if !self.busy {
            return if self.error || self.cancel.load(Ordering::Relaxed) {
                Ok(())
            } else {
                self.run(cx)
            };
        }
        if let Some(batch) = self.auto_batch(cx)? {
            let queued = batch.len();
            self.queue.extend(batch);
            self.set_status(tr!("확장 후 생성 예약 {}개", "{} queued with enhancement", queued));
            return Ok(());
        }
        let jobs = self.jobs(cx)?;
        let queued = jobs.len();
        // Only the active rewrite's text is deferred. Each click freezes its own
        // model, seed(s), inputs, crop and negative prompt. A new draft stays independent.
        let after_enhance = self
            .enhancing
            .as_ref()
            .filter(|e| {
                e.editor_at_start.as_ref().is_some_and(|editor| {
                    jobs.first().is_some_and(|j| j.prompt.trim() == editor.trim())
                })
            })
            .map(|e| e.id);
        if let Some(job) = jobs.first() {
            self.remember_prompt(&job.prompt, cx);
        }
        self.queue.extend(
            jobs.into_iter()
                .map(|job| Queued::Render { job, after_enhance }),
        );
        self.set_status(if after_enhance.is_some() {
            tr!(
                "확장 완료 후 생성 예약 {}개",
                "{} queued after enhancement",
                queued
            )
        } else {
            tr!("예약 {}개", "{} queued", queued)
        });
        Ok(())
    }

    pub(super) fn finish_enhance(
        &mut self,
        id: u64,
        result: Result<String>,
        cx: &mut Context<Self>,
    ) {
        let Some(run) = self.enhancing.take_if(|e| e.id == id) else {
            return;
        };
        self.active_output = None;
        self.busy = false;
        self.progress = None;
        self.started = None;
        self.error = false;
        let expanded = match result {
            // Stop can race the worker's successful final token.
            _ if self.cancel.load(Ordering::Relaxed) => {
                self.status = t("취소됨", "Cancelled").into();
                None
            }
            Ok(text) if !text.trim().is_empty() => {
                let text = text.trim().to_owned();
                let unchanged = match &run.editor_at_start {
                    Some(editor) => self.prompt.read(cx).text() == *editor,
                    None => self.auto_source(cx) == run.original,
                };
                if unchanged {
                    self.prompt.update(cx, |p, cx| p.set_text(text.clone(), cx));
                    self.prompt_undo = Some((run.original, text.clone()));
                }
                self.status = t("프롬프트를 확장했습니다", "Prompt enhanced").into();
                Some(text)
            }
            Ok(_) => {
                self.fail(anyhow::anyhow!(t(
                    "프롬프트 확장 결과가 비어 있습니다",
                    "Prompt enhancement returned nothing"
                )));
                None
            }
            Err(e) => {
                self.fail(e);
                None
            }
        };
        // Keep independent renders in FIFO order, including their follow-up steps.
        // Drop only this rewrite's reservations if there is no usable result.
        let mut skip_dependents = false;
        self.queue.retain_mut(|q| {
            if matches!(q, Queued::Upscale { .. } | Queued::Video(_)) {
                return !skip_dependents;
            }
            skip_dependents = false;
            if let Queued::Render { job, after_enhance } = q
                && *after_enhance == Some(id)
            {
                let Some(text) = &expanded else {
                    skip_dependents = true;
                    return false;
                };
                job.prompt.clone_from(text);
                *after_enhance = None;
            }
            true
        });
        if let Some(text) = &expanded {
            self.remember_prompt(text, cx);
        }
        let next = match (expanded, run.render) {
            (Some(text), Some(mut job)) => {
                job.prompt = text;
                self.dispatch(vec![job])
            }
            _ => self.advance(None),
        };
        if let Err(e) = next {
            self.fail(e);
        }
    }
    /// 작업 하나를 워커로 보내 실행을 시작한다. 나머지는 큐 맨 앞에 되돌려 둔다.
    pub(super) fn dispatch(&mut self, mut jobs: Vec<Job>) -> Result<()> {
        // 예약해 둔 작업은 실행 시점에 다른 작업이 같은 이름을 이미 썼을 수 있으므로
        // 빈 이름(`_01`, `_02` …)으로 다시 맞춘 뒤 보낸다.
        let mut taken: Vec<PathBuf> = self.queue.iter().map(|j| j.output().clone()).collect();
        for job in &mut jobs {
            job.output = unique_path_avoiding(job.output.clone(), &taken);
            taken.push(job.output.clone());
        }
        let mut rest = VecDeque::from(jobs);
        let first = rest
            .pop_front()
            .context(t("실행할 작업이 없습니다", "No job to run"))?;
        for job in rest.into_iter().rev() {
            self.queue.push_front(Queued::Render {
                job,
                after_enhance: None,
            });
        }
        self.loading = display_name(&first.model.id);
        self.diffusion_upscale = false;
        self.cancel.store(false, Ordering::Relaxed);
        let generation = progress::Generation::new(&first, self.warm, self.previous_generation.as_ref());
        let kind = OutputKind::render(&first);
        self.commands.send(Command::Render(vec![first]))?;
        self.active_output = Some(kind);
        self.generation = Some(generation);
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.status = t("CUDA 준비 중…", "Preparing CUDA…").into();
        Ok(())
    }
    pub(super) fn start(&mut self, cx: &mut Context<Self>) -> Result<()> {
        let jobs = self.jobs(cx)?;
        self.dispatch(jobs)?;
        self.remember_prompt(&self.prompt.read(cx).text(), cx);
        Ok(())
    }
    /// 편집 모드 툴바에서 선택한 이미지를 업스케일한다. 작업 중이면 예약한다.
    pub(super) fn upscale(&mut self, cx: &mut Context<Self>) -> Result<()> {
        ensure!(
            !self.settings.upscale.trim().is_empty(),
            t("업스케일 모델을 선택하세요", "Select an upscale model")
        );
        ensure!(!self.busy || self.queue_target() == Some(OutputKind::Image),
            t("이미지 작업 뒤에 예약하세요", "Queue after an image job"));
        let settings = self.read(cx)?;
        let upscaler = self.cat.upscaler(&self.settings.upscale)?;
        let name = display_name(&self.settings.upscale);
        let format = self.image_output_format().to_owned();
        let output = self.cfg.output_dir().join(format!("iw_{}-up.{format}", file_stamp()));
        let output = std::path::absolute(output)?;
        let upscale = Upscale {
            path: upscaler.path.clone(),
            diffusion: upscaler.diffusion(),
            vae: upscaler.vae.clone(),
            scale: settings.upscale_scale,
        };
        ensure!(
            (0.0..=8.0).contains(&upscale.scale),
            t("업스케일 배율은 0~8 사이여야 합니다", "Upscale factor must be between 0 and 8")
        );
        ensure!(upscale.path.is_file(), "{}", tr!(
            "업스케일 모델을 찾을 수 없습니다 {}", "Upscale model not found {}", upscale.path.display()
        ));
        let vram = settings.vram;
        if self.busy {
            self.queue.push_back(Queued::Upscale { output, format, upscale, vram, name });
            self.set_status(tr!("업스케일 예약 · 대기 {}개", "Upscale queued · {} pending", self.queue.len()));
            return Ok(());
        }
        let from_result = !self.source && self.result.is_some();
        let input = self.displayed_file()?.context(t("업스케일할 이미지가 없습니다", "No image to upscale"))?;
        self.dispatch_upscale(UpscaleJob { input, output, format, upscale, vram }, from_result, name)
    }
    /// 업스케일 작업 하나를 워커로 보내 실행한다.
    fn dispatch_upscale(
        &mut self,
        mut job: UpscaleJob,
        from_result: bool,
        name: String,
    ) -> Result<()> {
        // 예약해 둔 작업이 같은 이름을 쓸 수 있으므로 빈 이름으로 다시 맞춘다.
        let taken: Vec<PathBuf> = self.queue.iter().map(|j| j.output().clone()).collect();
        job.output = unique_path_avoiding(job.output.clone(), &taken);
        job.validate()?;
        self.loading = name;
        self.diffusion_upscale = job.upscale.diffusion;
        self.cancel.store(false, Ordering::Relaxed);
        self.commands.send(Command::Upscale(job, from_result))?;
        self.active_output = Some(OutputKind::Image);
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.status = t("업스케일 준비 중…", "Preparing upscale…").into();
        Ok(())
    }
    /// 예약 큐에서 작업 하나를 꺼내 이어서 실행한다.
    pub(super) fn advance(&mut self, mut completed: Option<PathBuf>) -> Result<()> {
        self.active_output = None;
        if self.cancel.load(Ordering::Relaxed) {
            completed = None;
        }
        // A failed/cancelled step invalidates only its dependent steps.
        let mut failure = None;
        while let Some(next) = self.queue.pop_front() {
            let result = match next {
                Queued::AutoEnhance { id, job, rewrite } => {
                    self.dispatch_enhance(id, *rewrite, job.prompt.clone(), None, Some(job))
                }
                Queued::Render { job, after_enhance: None } => self.dispatch(vec![job]),
                waiting @ Queued::Render { .. } => {
                    self.queue.push_front(waiting);
                    return Ok(());
                }
                Queued::Upscale { output, format, upscale, vram, name } => {
                    let Some(input) = completed.take() else { continue };
                    self.dispatch_upscale(UpscaleJob { input, output, format, upscale, vram }, true, name)
                }
                Queued::Video(step) => {
                    let Some(input) = completed.take() else { continue };
                    self.dispatch_video(step, input)
                }
            };
            match result {
                Ok(()) => return Ok(()),
                Err(e) => {
                    completed = None;
                    failure = Some(e);
                }
            }
        }
        failure.map_or(Ok(()), Err)
    }
    pub(super) fn cut_video(&mut self) -> Result<()> {
        ensure!(!self.busy, t("이미 작업 중입니다", "Already working"));
        let path = self.active_video().context("Open a video")?;
        let [Some(a), Some(b)] = self.cut_marks.get(path).copied().unwrap_or_default() else {
            anyhow::bail!(t("A와 B를 지정하세요", "Set A and B first"));
        };
        ensure!(a < b, t("B는 A보다 뒤여야 합니다", "B must follow A"));
        let output = unique_path(self.cfg.output_dir().join(format!("iw_{}-cut.mp4", file_stamp())));
        self.cancel.store(false, Ordering::Relaxed);
        self.commands.send(Command::CutVideo(path.clone(), a, b, std::path::absolute(output)?))?;
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.status = t("구간 저장 중…", "Saving clip…").into();
        Ok(())
    }

    pub(super) fn merge_videos(&mut self) -> Result<()> {
        ensure!(!self.busy, t("이미 작업 중입니다", "Already working"));
        ensure!(self.merge_inputs.len() >= 2, "Select two videos");
        let output = unique_path(self.cfg.output_dir().join(format!("iw_{}-merge.mp4", file_stamp())));
        self.cancel.store(false, Ordering::Relaxed);
        self.commands.send(Command::MergeVideos(self.merge_inputs.clone(), std::path::absolute(output)?))?;
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.status = t("동영상 합치는 중…", "Merging videos…").into();
        Ok(())
    }

    pub(super) fn capture_last_frame(&mut self) -> Result<()> {
        ensure!(!self.busy, t("이미 작업 중입니다", "Already working"));
        let input = self.active_video().cloned()
            .context(t("동영상을 열어주세요", "Open a video"))?;
        let output = unique_path(self.cfg.output_dir().join(format!("iw_{}-last.png", file_stamp())));
        self.cancel.store(false, Ordering::Relaxed);
        self.commands.send(Command::CaptureLastFrame {
            input,
            output: std::path::absolute(output)?,
        })?;
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.status = t("마지막 프레임 저장 중…", "Saving last frame…").into();
        Ok(())
    }

    pub(super) fn image_output_format(&self) -> &str {
        let format = if self.is_video() { &self.cfg.image_format } else { &self.settings.format };
        match format.as_str() {
            "jpeg" | "webp" => format,
            _ => "png",
        }
    }

    pub(super) fn video_output_format(&self) -> &'static str {
        let format = if self.is_video() { &self.settings.format } else { &self.cfg.video_format };
        media::video_format(format).unwrap_or("mp4")
    }

    pub(super) fn filter_video(&mut self, upscale: bool, cx: &App) -> Result<()> {
        use film::VideoFilter;
        ensure!(!self.busy || self.queue_target() == Some(OutputKind::Video),
            t("동영상 작업 뒤에 예약하세요", "Queue after a video job"));
        let (filter, status) = if !upscale {
            (VideoFilter::Interpolate, tr!("{} 준비 중…", "Preparing {}…", self.cfg.vfi_model.name()))
        } else if self.cfg.video_upscale.is_empty() {
            (VideoFilter::Upscale, t("Kandinsky VSR 준비 중…", "Preparing Kandinsky VSR…").into())
        } else {
            let id = &self.cfg.video_upscale;
            let model = self.cat.upscalers.get(id)
                .filter(|m| m.video())
                .with_context(|| tr!("동영상 업스케일 모델을 다시 선택하세요: {}", "Reselect the video upscale model: {}", id))?;
            ensure!(model.path.is_file(), "{}", tr!("모델 파일을 찾을 수 없습니다: {}", "Model file not found: {}", model.path.display()));
            let scale = parse_video_scale(&self.video_upscale_scale.read(cx).text()).context(t(
                "업스케일 배율은 0~8 사이여야 합니다 (0 = 모델 기본 배율)",
                "Scale must be between 0 and 8 (0 = native factor)",
            ))?;
            (VideoFilter::Esrgan { path: model.path.clone(), scale }, tr!("{} 준비 중…", "Preparing {}…", display_name(id)))
        };
        let suffix = filter.suffix(&self.cfg);
        let format = self.video_output_format();
        let output = self.cfg.output_dir().join(format!("iw_{}-{suffix}.{format}", file_stamp()));
        let step = VideoStep {
            filter,
            cfg: self.cfg.video_config(),
            output: std::path::absolute(output)?,
            status,
        };
        if self.busy {
            self.queue.push_back(Queued::Video(step));
            self.set_status(if upscale {
                tr!("업스케일 예약 · 대기 {}개", "Upscale queued · {} pending", self.queue.len())
            } else {
                tr!("보간 예약 · 대기 {}개", "Interpolation queued · {} pending", self.queue.len())
            });
            return Ok(());
        }
        let input = self.active_video().cloned().context(t("동영상을 열어주세요", "Open a video"))?;
        self.dispatch_video(step, input)
    }

    fn dispatch_video(&mut self, step: VideoStep, input: PathBuf) -> Result<()> {
        let VideoStep { filter, cfg, output, status } = step;
        let taken: Vec<_> = self.queue.iter().map(|j| j.output().clone()).collect();
        let output = unique_path_avoiding(output, &taken);
        self.cancel.store(false, Ordering::Relaxed);
        self.commands.send(Command::VideoFilter { filter, cfg, input, output })?;
        self.active_output = Some(OutputKind::Video);
        self.player = None;
        self.busy = true;
        self.warm = false;
        self.error = false;
        self.started = Some(Instant::now());
        self.video_baseline = None;
        self.progress = Some((super::events::VIDEO_FRAMES, 0, 0));
        self.status = status;
        Ok(())
    }

    /// 편집 툴바에서 현재 이미지를 입력한 MP 크기로 Lanczos 리사이즈한다.
    pub(super) fn resize(&mut self, cx: &mut Context<Self>) -> Result<()> {
        ensure!(!self.busy, t("이미 작업 중입니다", "Already working"));
        let video = self.cat.models.get(self.current).is_some_and(Model::video);
        ensure!(
            !video || self.source,
            t(
                "동영상은 입력 이미지만 리사이즈할 수 있습니다",
                "Only the video input image can be resized"
            )
        );
        let from_result = !self.source && self.result.is_some();
        let source = self
            .displayed_file()?
            .context(t("리사이즈할 이미지가 없습니다", "No image to resize"))?;
        let mp = parse_mp(&self.resize_mp.read(cx).text()).context(t(
            "리사이즈 크기를 MP로 입력하세요 (예: 2)",
            "Enter the resize size in MP (e.g. 2)",
        ))?;
        let (iw, ih) = self.preview_size(&source)?;
        let (width, height) = size_from(mp, iw as f32, ih as f32);
        let format = self.image_output_format().to_owned();
        let output = unique_path(
            self.cfg
                .output_dir()
                .join(format!("iw_{}-resize.{format}", file_stamp())),
        );
        let output = std::path::absolute(output)?;
        std::fs::create_dir_all(output.parent().unwrap())?;
        let job = ResizeJob {
            input: source,
            output,
            format,
            width,
            height,
            from_result,
            replace_input: video,
        };
        self.commands.send(Command::Resize(job))?;
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.status = t("리사이즈 중…", "Resizing…").into();
        Ok(())
    }
}
