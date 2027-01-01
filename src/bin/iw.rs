#[path = "iw/video.rs"]
mod video;

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use imageworker::film::VideoFilter;
use imageworker::{session::Session, *};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    io::{BufRead, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};
use video::{VideoArgs, VideoInput, VideoJob};
#[derive(Parser)]
#[command(version, about = "ImageWorker • native CUDA image and video studio")]
struct Cli {
    #[arg(long, global = true)]
    root: Option<PathBuf>,
    /// Default folder for generated files (overrides settings.json output)
    #[arg(long, global = true)]
    output_dir: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}
#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)] // Parsed once per process.
enum Cmd {
    /// List model IDs, input modes, output type and missing files
    Models,
    /// Show one model's capabilities, defaults and current settings
    ModelDetails {
        model: String,
    },
    Loras,
    Defaults {
        model: String,
    },
    /// Generate, edit (--input), inpaint (--region or --mask) or render video
    Generate {
        #[arg(short, long)]
        model: String,
        /// Literal prompt text
        #[arg(short, long, required_unless_present = "prompt_file", conflicts_with = "prompt_file")]
        prompt: Option<String>,
        /// Read the prompt from a UTF-8 .txt or .md file instead of --prompt
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        #[arg(long, default_value = "")]
        negative: String,
        /// First input file. REF2VA accepts images, videos and audio, FL2VA/LTX both endpoints, Wan I2V the first frame.
        #[arg(short, long)]
        input: Option<PathBuf>,
        /// Start from the last frame of --input video. With --count, continue each previous output.
        #[arg(long)]
        video_last_frame: bool,
        /// Last frame for Pika/MiniMax-H3 FL2VA or LTX 2.5 (use --input for the first frame)
        #[arg(long, requires = "input")]
        end_image: Option<PathBuf>,
        /// Repeat for additional references. REF2VA accepts 12 files total including --input.
        #[arg(long = "ref", requires = "input", conflicts_with = "end_image")]
        refs: Vec<PathBuf>,
        #[arg(long)]
        mask: Option<PathBuf>,
        #[arg(
            long,
            value_delimiter = ',',
            help = "x,y,width,height in output pixels"
        )]
        region: Vec<u32>,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        height: Option<u32>,
        #[arg(long)]
        steps: Option<u32>,
        #[arg(long, allow_negative_numbers = true)]
        seed: Option<i64>,
        #[arg(long)]
        cfg: Option<f64>,
        #[arg(long)]
        strength: Option<f64>,
        #[arg(long)]
        format: Option<String>,
        #[arg(long)]
        fps: Option<u32>,
        #[arg(long)]
        frames: Option<u32>,
        #[arg(long, allow_negative_numbers = true)]
        vram: Option<f64>,
        #[arg(long)]
        sampler: Option<String>,
        #[arg(long)]
        scheduler: Option<String>,
        #[arg(long)]
        tile: bool,
        /// Use Sage 2++ for long sequences and Flash for short ones (may change output)
        #[arg(long)]
        sage: bool,
        /// Combine positive and negative guidance (uses more VRAM)
        #[arg(long)]
        batched_cfg: bool,
        /// SDXL/SD 1.5 second diffusion pass at 1.5x resolution
        #[arg(long)]
        hires_fix: bool,
        #[arg(long, help = "relative filename[:weight], repeatable")]
        lora: Vec<String>,
        #[arg(long)]
        high_lora: Vec<String>,
        #[arg(long, default_value_t = 1)]
        count: u32,
        /// Upscaler id from the upscalers list; applied to the result image
        #[arg(long)]
        upscale: Option<String>,
        /// Total upscale factor; 0 keeps the upscaler's native scale
        #[arg(long)]
        upscale_scale: Option<f32>,
    },
    /// List background removal models, available files and the saved selection
    BackgroundModels,
    /// Remove the background of an image and write a transparent PNG
    #[command(alias = "rmbg")]
    RemoveBackground {
        #[arg(short, long)]
        input: PathBuf,
        /// ID from background-models (defaults to the Studio selection)
        #[arg(short, long)]
        model: Option<String>,
        #[arg(short, long, conflicts_with = "output_dir")]
        output: Option<PathBuf>,
    },
    /// List upscaler model IDs
    Upscalers,
    /// Upscale an image with an upscaler model
    Upscale {
        #[arg(short, long)]
        input: PathBuf,
        #[arg(short, long, help = "Upscaler id from the upscalers list")]
        model: String,
        #[arg(long, default_value_t = 0., help = "Total scale; 0 keeps the model's native scale")]
        scale: f32,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        format: Option<String>,
        #[arg(long, allow_negative_numbers = true)]
        vram: Option<f64>,
    },
    /// Join videos in order into a new MP4
    #[command(alias = "video-merge")]
    Merge(video::MergeArgs),
    /// Save a time range as a new MP4
    #[command(alias = "video-cut")]
    Cut(video::CutArgs),
    /// List video upscaler model IDs
    VideoUpscalers,
    /// Upscale a video with Kandinsky VSR or an ESRGAN/SRVGG/MoSR/DAT/HAT model (MP4, WebP, AVIF or GIF)
    VideoUpscale(VideoArgs),
    /// Interpolate video using the saved VFI settings (FILM 2× or GIMM 2×/60 fps)
    VideoInterpolate(VideoArgs),
    /// Read one JSON request per line, keeping the worker warm
    Batch,
    /// Check local runtime, media tools and model availability
    Doctor,
    /// MCP JSON-RPC over stdio
    Mcp,
    #[command(hide = true)]
    Worker,
    #[command(hide = true)]
    GimmWorker {
        weights: PathBuf,
        #[arg(long)]
        sintel: Option<PathBuf>,
        #[arg(long, default_value_t = 2)]
        interval: u64,
        #[arg(long, default_value_t = 1)]
        step: u64,
        width: i32,
        height: i32,
    },
    #[command(hide = true)]
    FilmWorker { weights: PathBuf, width: i32, height: i32 },
    #[command(hide = true)]
    EsrganWorker { weights: PathBuf, scale: f32, width: u32, height: u32 },
}
fn main() -> Result<()> {
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--background-worker")) {
        apply_language(std::env::var("IMAGEWORKER_LANG").ok().as_deref());
        return background::worker();
    }
    let cli = Cli::parse();
    if let Cmd::GimmWorker { weights, sintel, width, height, interval, step } = cli.cmd {
        return film::gimm_worker(&weights, sintel.as_deref(), width, height, interval, step);
    }
    if let Cmd::FilmWorker { weights, width, height } = cli.cmd {
        return film::worker(&weights, width, height);
    }
    if let Cmd::EsrganWorker { weights, scale, width, height } = cli.cmd {
        return imageworker::engine::video_esrgan_worker(&weights, scale, width, height);
    }
    if matches!(cli.cmd, Cmd::Worker) {
        let lang = std::env::var("IMAGEWORKER_LANG")
            .ok()
            .or_else(|| Config::read().ok().and_then(|c| c.lang));
        apply_language(lang.as_deref());
        return session::worker();
    }
    // CLI output and errors are always English.
    apply_language(Some("en"));
    let doctor = matches!(cli.cmd, Cmd::Doctor);
    let (mut cfg, config_error) = match Config::read() {
        Ok(cfg) => (cfg, None),
        Err(err) if doctor => (Config::default(), Some(err)),
        Err(err) => return Err(err),
    };
    if let Some(root) = cli.root.clone() {
        cfg.root = root
    }
    if let Some(dir) = cli.output_dir.clone() {
        cfg.output = dir
    }
    if doctor {
        println!("{}", diagnostics::report_with_config(&cfg, config_error.as_ref()));
        if config_error.is_some() {
            bail!("Invalid settings.json");
        }
        return Ok(());
    }
    // MCP·배치는 잘못된 모델 폴더에서도 연결을 유지하고 요청 시점에 오류를 돌려준다.
    let mut session = Session::default();
    session.set_cuda(cfg.cuda.clone());
    // Standalone filters can run without scanning the generation catalog.
    match cli.cmd {
        Cmd::Merge(args) => return video::Edit::Merge(args).job(&cfg, None)?.0.run_cli(),
        Cmd::Cut(args) => return video::Edit::Cut(args).job(&cfg, None)?.0.run_cli(),
        Cmd::VideoUpscale(args) => return args.run_cli(VideoFilter::Upscale, &cfg),
        Cmd::VideoInterpolate(args) => return args.run_cli(VideoFilter::Interpolate, &cfg),
        Cmd::BackgroundModels => {
            println!("{}", background::ModelKind::list(&cfg));
            return Ok(());
        }
        Cmd::RemoveBackground { input, model, output } => {
            let job = background::Job::new(&cfg, input, model.as_deref(), output, None)?;
            println!("{}", session.remove_background(&job, &AtomicBool::new(false))?);
            return Ok(());
        }
        _ => {}
    }
    let cat = cfg.catalog();
    match cli.cmd {
        Cmd::VideoUpscalers => {
            println!("{}", json!(video::video_upscalers(&cat?)));
        }
        Cmd::Models => println!("{}", model_list(&cat?)),
        Cmd::ModelDetails { model } => println!("{}", model_details(&cat?, &cfg, &model)?),
        Cmd::Upscalers => {
            let cat = cat?;
            println!("{}", json!(cat.upscalers.keys().collect::<Vec<_>>()))
        }
        Cmd::Upscale {
            input,
            model,
            scale,
            output,
            format,
            vram,
        } => {
            let cat = cat?;
            let job = upscale_job(
                &cat,
                &cfg,
                input,
                &model,
                scale,
                output,
                None,
                format,
                vram.unwrap_or(0.),
            )?;
            println!(
                "{}",
                session.upscale(&job, &AtomicBool::new(false), |s| {
                    eprintln!("{s}");
                    true
                })?
            );
        }
        Cmd::Loras => {
            let cat = cat?;
            println!("{}", json!(cat.loras.keys().collect::<Vec<_>>()))
        }
        Cmd::Defaults { model } => {
            let cat = cat?;
            println!("{}", json!(cat.find(&model)?.defaults()))
        }
        Cmd::Generate {
            model,
            prompt,
            prompt_file,
            negative,
            input,
            video_last_frame,
            end_image,
            refs,
            mask,
            region,
            output,
            width,
            height,
            steps,
            seed,
            cfg: scale,
            strength,
            format,
            fps,
            frames,
            vram,
            sampler,
            scheduler,
            tile,
            sage,
            batched_cfg,
            hires_fix,
            lora,
            high_lora,
            count,
            upscale,
            upscale_scale,
        } => {
            let cat = cat?;
            ensure!(
                (1..=100).contains(&count) && (count == 1 || output.is_none()),
                "count 1..100, explicit output requires count=1"
            );
            ensure!(
                end_image.is_none() || cat.find(&model)?.accepts_end_frame(),
                "--end-image requires Pika/MiniMax-H3 FL2VA or LTX 2.5"
            );
            let region = if region.is_empty() {
                None
            } else {
                Some(
                    region
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("region x,y,w,h"))?,
                )
            };
            let mut settings = std::collections::BTreeMap::new();
            macro_rules! apply {
                ($($v:ident),*) => {
                    $(if let Some(value)=$v {
                        settings.insert(stringify!($v).to_owned(),json!(value));
                    })*
                }
            }
            apply!(
                width, height, steps, strength, format, fps, frames, vram, sampler, scheduler,
                upscale, upscale_scale
            );
            if let Some(x) = scale {
                settings.insert("cfg".into(), json!(x));
            }
            for (k, enabled) in [
                ("tile", tile),
                ("sage", sage),
                ("batched_cfg", batched_cfg),
                ("hires_fix", hires_fix),
            ] {
                if enabled {
                    settings.insert(k.into(), json!(true));
                }
            }
            let mut adapters = vec![];
            for (names, high) in [(lora, false), (high_lora, true)] {
                for spec in names {
                    let (name, w) = spec.rsplit_once(':').unwrap_or((&spec, "1"));
                    adapters.push(Lora {
                        name: name.to_string(),
                        weight: w.parse()?,
                        high,
                    });
                }
            }
            if !adapters.is_empty() {
                settings.insert("loras".into(), json!(adapters));
            }
            if let Some(seed) = seed {
                settings.insert("seed".into(), json!(seed));
            }
            let request = Request {
                model,
                prompt: prompt.unwrap_or_default(),
                prompt_file,
                negative,
                input,
                refs: end_image.into_iter().chain(refs).collect(),
                mask,
                region,
                output,
                output_dir: None,
                settings,
            };
            let (first, mut source) = generation(request, video_last_frame, count > 1, None, &cat, &cfg)?;
            for i in 0..count {
                let mut j = first.clone();
                if i > 0 {
                    // GUI처럼 첫 작업에서 확정된 시드부터 1씩 올린다.
                    j.settings.seed = first
                        .settings
                        .seed
                        .checked_add(i as i64)
                        .context("seed overflow")?;
                    let dir = j.output.parent().map(Path::to_path_buf).unwrap_or_default();
                    j.output = unique_path(dir.join(format!(
                        "iw_{}.{}",
                        file_stamp(),
                        j.settings.format
                    )));
                }
                let result = run_generation(&mut session, &j, source.as_ref(), &AtomicBool::new(false), |s| {
                    eprintln!("{s}");
                    true
                })?;
                println!("{result}");
                if video_last_frame {
                    source = Some(VideoInput::File(j.output));
                }
            }
        }
        Cmd::Batch | Cmd::Mcp => {
            let mcp = matches!(cli.cmd, Cmd::Mcp);
            if mcp {
                process_job::install().context("MCP worker process cleanup")?;
            }
            let mut cat = cat.map_err(|e| format!("{e:#}\n{CATALOG_FIX}"));
            let shared = Arc::new(Shared::new());
            let (tx, rx) = mpsc::channel::<String>();
            let reader = shared.clone();
            thread::spawn(move || input(mcp, reader, tx));
            if mcp {
                let (gpu_tx, gpu_rx) = mpsc::sync_channel::<()>(1);
                let worker = shared.clone();
                let gpu_thread = thread::spawn(move || gpu(session, gpu_rx, worker));
                for line in rx {
                    let req: Value = match serde_json::from_str(&line) {
                        Ok(req) => req,
                        Err(_) => {
                            let error = json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}});
                            shared.send(&error);
                            continue;
                        }
                    };
                    let Some(id) = req.get("id") else {
                        continue;
                    };
                    let cancel = shared.register(id);
                    // Jobs already submitted own their paths. Only refresh future requests.
                    let tool = req["params"]["name"].as_str().unwrap_or_default();
                    if req["method"] == "tools/call"
                        && !matches!(tool, "job_status" | "job_cancel" | "release_memory")
                    {
                        if let Ok(mut saved) = Config::read() {
                            if let Some(root) = &cli.root {
                                saved.root.clone_from(root);
                            }
                            if let Some(dir) = &cli.output_dir {
                                saved.output.clone_from(dir);
                            }
                            cfg = saved;
                        }
                        // Files can appear or disappear without a settings change.
                        if matches!(tool, "models" | "model_details" | "loras" | "upscalers"
                            | "video_upscalers" | "generate" | "upscale")
                        {
                            cat = cfg.catalog().map_err(|e| format!("{e:#}\n{CATALOG_FIX}"));
                        }
                    }
                    if let Some(reply) = rpc(&req, &cat, &cfg, &shared, &gpu_tx, &cancel) {
                        shared.unregister(id);
                        shared.send(&reply);
                    }
                }
                drop(gpu_tx);
                // 클라이언트가 끊겼으므로 긴 백그라운드 작업은 취소하고,
                // 대기 중인 동기 응답을 마저 보낸 뒤 종료한다.
                shared.cancel_background();
                let _ = gpu_thread.join();
            } else {
                let mut previous = None;
                for line in rx {
                    let result = (|| -> Result<Value> {
                        if line == "clear" {
                            session.clear();
                            return Ok(json!({"released":true}));
                        }
                        let prior = previous.take();
                        let (mut request, last) = generation_args(serde_json::from_str(&line)?)?;
                        if last && request.input.as_deref() == Some(Path::new("previous")) {
                            request.input = Some(prior.context("No successful preceding video")?);
                        }
                        let (j, source) = generation(request, last, false, None, catalog(&cat)?, &cfg)?;
                        let result = run_generation(&mut session, &j, source.as_ref(), &AtomicBool::new(false), |_| true)?;
                        previous = j.model.video().then_some(j.output);
                        Ok(result)
                    })()
                    .unwrap_or_else(|e| json!({"error":format!("{e:#}")}));
                    if !shared.try_send(&result) {
                        break;
                    }
                }
            }
        }
        Cmd::BackgroundModels | Cmd::RemoveBackground { .. } | Cmd::Doctor | Cmd::Worker | Cmd::GimmWorker { .. } | Cmd::FilmWorker { .. } | Cmd::EsrganWorker { .. } | Cmd::VideoUpscale(_) | Cmd::VideoInterpolate(_) | Cmd::Merge(_) | Cmd::Cut(_) => unreachable!(),
    }
    Ok(())
}
/// Shared state: stdio writer, request cancellation flags and the job registry.
struct Shared {
    out: Mutex<std::io::Stdout>,
    cancels: Mutex<Cancels>,
    jobs: Mutex<Jobs>,
}
#[derive(Default)]
struct Cancels {
    active: HashMap<String, Arc<AtomicBool>>,
    pending: Vec<String>,
}
const MAX_QUEUED: usize = 32;
const MAX_FINISHED: usize = 128;
const MAX_WAITERS: usize = 64;
const MAX_WAIT_SECONDS: u64 = 60;

// The FIFO worker completes the producer before the consumer runs. Keep its
// outcome alive even when cancellations evict the producer from job history.
type VideoOutcome = Arc<OnceLock<Result<PathBuf, &'static str>>>;

#[derive(Default)]
struct Jobs {
    entries: HashMap<String, JobEntry>,
    queue: VecDeque<GpuJob>,
    finished: VecDeque<String>,
    next: u64,
    changed: Arc<Condvar>,
    waiters: usize,
}
impl Jobs {
    fn remember_finished(&mut self, id: &str) {
        self.finished.push_back(id.to_owned());
        if self.finished.len() > MAX_FINISHED {
            let oldest = self.finished.pop_front().unwrap();
            if self.entries[&oldest].waiters == 0 {
                self.entries.remove(&oldest);
            }
        }
        self.changed.notify_all();
    }

    fn start_next(&mut self) -> Option<GpuJob> {
        let job = self.queue.pop_front()?;
        self.entries.get_mut(&job.id).unwrap().status = "running";
        Some(job)
    }

    fn remove_queued(&mut self, index: usize) -> Option<Value> {
        let job = self.queue.remove(index).unwrap();
        let entry = self.entries.get_mut(&job.id).unwrap();
        entry.cancel.store(true, Ordering::SeqCst);
        entry.status = "cancelled";
        entry.error = Some("Cancelled".into());
        if let Some(outcome) = &entry.video {
            let _ = outcome.set(Err("cancelled"));
        }
        self.remember_finished(&job.id);
        job.request
    }
}

struct JobEntry {
    video: Option<VideoOutcome>,
    waiters: usize,
    status: &'static str,
    stage: String,
    done: i64,
    total: i64,
    result: Option<Value>,
    error: Option<String>,
    cancel: Arc<AtomicBool>,
    output: Option<PathBuf>,
    background: bool,
}
/// One queued GPU task. `request` is the JSON-RPC id of a synchronous call;
/// the GPU thread sends that reply when the task finishes.
struct GpuJob {
    cuda: PathBuf,
    id: String,
    request: Option<Value>,
    token: Option<Value>,
    cancel: Arc<AtomicBool>,
    task: Task,
}
enum Task {
    Generate(Job, Option<VideoInput>),
    Upscale(UpscaleJob),
    RemoveBackground(background::Job),
    Video(VideoJob),
    Release,
}
impl Shared {
    fn new() -> Self {
        Self {
            out: Mutex::new(std::io::stdout()),
            cancels: Mutex::default(),
            jobs: Mutex::default(),
        }
    }
    fn send(&self, value: &Value) {
        // A closed MCP response pipe also ends the session, even if the
        // client still holds a copy of the stdin writer.
        if !self.try_send(value) {
            std::process::exit(0);
        }
    }
    fn try_send(&self, value: &Value) -> bool {
        let mut out = self.out.lock().unwrap_or_else(|e| e.into_inner());
        writeln!(out, "{value}").is_ok() && out.flush().is_ok()
    }
    fn register(&self, id: &Value) -> Arc<AtomicBool> {
        let key = id.to_string();
        let mut cancels = self.cancels.lock().unwrap_or_else(|e| e.into_inner());
        let cancel = Arc::new(AtomicBool::new(false));
        if let Some(index) = cancels.pending.iter().position(|x| *x == key) {
            cancels.pending.remove(index);
            cancel.store(true, Ordering::SeqCst);
        }
        cancels.active.insert(key, cancel.clone());
        cancel
    }
    fn unregister(&self, id: &Value) {
        self.cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active
            .remove(&id.to_string());
    }
    fn cancel(&self, id: &Value) {
        let key = id.to_string();
        let mut cancels = self.cancels.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cancel) = cancels.active.get(&key) {
            cancel.store(true, Ordering::SeqCst);
            let flag = cancel.clone();
            drop(cancels);
            let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            jobs.changed.notify_all();
            if let Some(i) = jobs.queue.iter().position(|j| Arc::ptr_eq(&j.cancel, &flag)) {
                jobs.remove_queued(i);
                drop(jobs);
                self.unregister(id);
            }
        } else {
            if cancels.pending.len() >= 64 {
                cancels.pending.remove(0);
            }
            cancels.pending.push(key);
        }
    }
    /// Queues a GPU task. A background task answers immediately with a job id;
    /// a synchronous task replies from the GPU thread when it finishes.
    fn submit(
        &self,
        gpu: &mpsc::SyncSender<()>,
        cuda: &Path,
        mut task: Task,
        request: &Value,
        background: bool,
        token: Option<Value>,
        cancel: &Arc<AtomicBool>,
    ) -> Result<Option<Value>> {
        let (job_cancel, reply, token) = if background {
            (Arc::new(AtomicBool::new(false)), None, None)
        } else {
            (cancel.clone(), Some(request.clone()), token)
        };
        let id = {
            let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            if cancel.load(Ordering::SeqCst) {
                drop(jobs);
                self.unregister(request);
                return Ok(None);
            }
            ensure!(jobs.queue.len() < MAX_QUEUED,
                "GPU queue full ({MAX_QUEUED} waiting). Retry after a job starts or is cancelled.");
            // The channel only wakes the worker. A pending wake also covers this
            // job because the worker drains the queue under the same mutex.
            if let Err(mpsc::TrySendError::Disconnected(())) = gpu.try_send(()) {
                bail!("GPU worker thread stopped");
            }
            // 자동 파일명이 같은 초에 겹치지 않도록 대기·실행 중인 작업 경로를 피한다.
            let taken: Vec<PathBuf> = jobs
                .entries
                .values()
                .filter(|e| e.status == "queued" || e.status == "running")
                .filter_map(|e| e.output.clone())
                .collect();
            let output = match &mut task {
                Task::Generate(job, _) => {
                    job.output = unique_path_avoiding(job.output.clone(), &taken);
                    Some(job.output.clone())
                }
                Task::RemoveBackground(job) => {
                    job.output = unique_path_avoiding(job.output.clone(), &taken);
                    Some(job.output.clone())
                }
                Task::Upscale(job) => {
                    job.output = unique_path_avoiding(job.output.clone(), &taken);
                    Some(job.output.clone())
                }
                Task::Video(job) => {
                    job.reserve_output(&taken)?;
                    Some(job.output.clone())
                }
                Task::Release => None,
            };
            jobs.next += 1;
            let id = format!("job{}", jobs.next);
            jobs.entries.insert(
                id.clone(),
                JobEntry {
                    video: (matches!(&task, Task::Video(_))
                        || matches!(&task, Task::Generate(j, _) if j.model.video()))
                    .then(VideoOutcome::default),
                    waiters: 0,
                    status: "queued",
                    stage: String::new(),
                    done: 0,
                    total: 0,
                    result: None,
                    error: None,
                    cancel: job_cancel.clone(),
                    output,
                    background,
                },
            );
            jobs.queue.push_back(GpuJob {
                cuda: cuda.to_owned(),
                id: id.clone(),
                request: reply,
                token,
                cancel: job_cancel,
                task,
            });
            id
        };
        Ok(background.then(|| json!({"job_id": id, "status": "queued"})))
    }
    fn video_input(&self, id: &str) -> Result<VideoInput> {
        let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let previous;
        let id = if id == "previous" {
            ensure!(jobs.next > 0, "No previous job");
            previous = format!("job{}", jobs.next);
            &previous
        } else {
            id
        };
        let entry = jobs
            .entries
            .get(id)
            .with_context(|| format!("Job not found {id}"))?;
        let outcome = entry
            .video
            .clone()
            .with_context(|| format!("{id} is not a video job"))?;
        ensure!(
            !matches!(entry.status, "error" | "cancelled"),
            "Input job {id} ended with status {}",
            entry.status
        );
        Ok(VideoInput::Job(id.to_owned(), outcome))
    }

    fn poll(
        self: &Arc<Self>,
        id: &str,
        seconds: u64,
        request: &Value,
        cancel: &Arc<AtomicBool>,
    ) -> Result<Option<Value>> {
        ensure!(
            seconds <= MAX_WAIT_SECONDS,
            "wait_seconds must be 0..={MAX_WAIT_SECONDS}"
        );
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let entry = jobs
            .entries
            .get(id)
            .with_context(|| format!("Job not found {id}"))?;
        if seconds == 0 || !matches!(entry.status, "queued" | "running") {
            return Self::snapshot(&jobs, id).map(Some);
        }
        ensure!(
            jobs.waiters < MAX_WAITERS,
            "Too many pending job_status calls"
        );
        let shared = self.clone();
        let (key, request, cancel) = (id.to_owned(), request.clone(), cancel.clone());
        // Keep dispatch responsive to new jobs, status calls and cancellation.
        thread::Builder::new().spawn(move || {
            let jobs = shared.jobs.lock().unwrap_or_else(|e| e.into_inner());
            let changed = jobs.changed.clone();
            let (mut jobs, _) = changed
                .wait_timeout_while(jobs, Duration::from_secs(seconds), |jobs| {
                    !cancel.load(Ordering::SeqCst)
                        && matches!(jobs.entries[&key].status, "queued" | "running")
                })
                .unwrap_or_else(|e| e.into_inner());
            let result = Self::snapshot(&jobs, &key);
            jobs.waiters -= 1;
            let entry = jobs.entries.get_mut(&key).unwrap();
            entry.waiters -= 1;
            if entry.waiters == 0
                && !matches!(entry.status, "queued" | "running")
                && !jobs.finished.contains(&key)
            {
                jobs.entries.remove(&key);
            }
            drop(jobs);
            shared.unregister(&request);
            if !cancel.load(Ordering::SeqCst) {
                shared.send(&reply_text(&request, result));
            }
        })?;
        jobs.waiters += 1;
        jobs.entries.get_mut(id).unwrap().waiters += 1;
        Ok(None)
    }

    #[cfg(test)]
    fn status(&self, id: &str) -> Result<Value> {
        Self::snapshot(&self.jobs.lock().unwrap(), id)
    }

    fn snapshot(jobs: &Jobs, id: &str) -> Result<Value> {
        let entry = jobs
            .entries
            .get(id)
            .context(format!("Job not found {id}"))?;
        let mut value = json!({
            "job_id": id,
            "status": entry.status,
            "stage": entry.stage,
            "done": entry.done,
            "total": entry.total,
            "cancel_requested": entry.cancel.load(Ordering::SeqCst),
        });
        value["queue_length"] = json!(jobs.queue.len());
        value["queue_limit"] = json!(MAX_QUEUED);
        if let Some(i) = jobs.queue.iter().position(|job| job.id == id) {
            value["queue_position"] = json!(i + 1);
            let source = match &jobs.queue[i].task {
                Task::Video(task) => Some(&task.input),
                Task::Generate(_, source) => source.as_ref(),
                _ => None,
            };
            if let Some(VideoInput::Job(parent, _)) = source
            {
                value["input_job_id"] = json!(parent);
            }
        }
        if let Some(result) = &entry.result {
            if let Some(path) = result.get("path") {
                value["path"] = path.clone();
            }
            value["result"] = result.clone();
        }
        if let Some(output) = &entry.output {
            value["output"] = json!(output);
        }
        if let Some(error) = &entry.error {
            value["error"] = json!(error);
        }
        Ok(value)
    }
    fn cancel_job(&self, id: &str) -> Result<Value> {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let entry = jobs.entries.get(id).context(format!("Job not found {id}"))?;
        if entry.status == "running" {
            entry.cancel.store(true, Ordering::SeqCst);
        }
        let request = jobs.queue.iter().position(|j| j.id == id)
            .and_then(|i| jobs.remove_queued(i));
        let entry = &jobs.entries[id];
        let reply = json!({
            "job_id": id,
            "status": entry.status,
            "cancel_requested": entry.cancel.load(Ordering::SeqCst),
        });
        drop(jobs);
        if let Some(request) = request {
            self.unregister(&request);
        }
        Ok(reply)
    }
    /// Cancels queued and running background jobs when the client disconnects.
    fn cancel_background(&self) {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for entry in jobs.entries.values() {
            if entry.background && entry.status == "running" {
                entry.cancel.store(true, Ordering::SeqCst);
            }
        }
        for i in (0..jobs.queue.len()).rev() {
            if jobs.queue[i].request.is_none() {
                jobs.remove_queued(i);
            }
        }
    }
    /// Worker progress callback: records progress for `job_status` and forwards
    /// it as `notifications/progress`. Session handles cancellation independently.
    fn progress<'a>(
        &'a self,
        id: &'a str,
        token: Option<&'a Value>,
    ) -> impl FnMut(&str) -> bool + 'a {
        let mut count = 0u64;
        move |line| {
            let mut words = line.split_whitespace();
            let stage = words.next().unwrap_or_default();
            let done = words.next().and_then(|w| w.parse::<i64>().ok()).unwrap_or(0);
            let total = words.next().and_then(|w| w.parse::<i64>().ok()).unwrap_or(0);
            if let Some(entry) = self
                .jobs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entries
                .get_mut(id)
            {
                entry.stage = stage.to_owned();
                entry.done = done;
                entry.total = total;
            }
            if let Some(token) = token {
                count += 1;
                let message = if total > 0 {
                    format!("{stage} {done} / {total}")
                } else if matches!(stage, "vsr" | "esrgan" | "film" | "gimm") {
                    format!("{stage} {done} frames processed")
                } else {
                    stage.to_owned()
                };
                self.send(&json!({
                    "jsonrpc":"2.0",
                    "method":"notifications/progress",
                    "params":{"progressToken":token,"progress":count,"message":message}
                }));
            }
            true
        }
    }
    /// Runs one queued task on the owning GPU thread and stores its outcome.
    fn execute(&self, session: &mut Session, job: GpuJob) {
        if job.cancel.load(Ordering::SeqCst) {
            self.complete(&job, Err(anyhow::anyhow!("Cancelled")));
            return;
        }
        session.set_cuda(job.cuda.clone());
        let result = match &job.task {
            Task::Generate(task, source) => {
                run_generation(
                    session, task, source.as_ref(),
                    &job.cancel,
                    self.progress(&job.id, job.token.as_ref()),
                )
            }
            Task::RemoveBackground(task) => session.remove_background(task, &job.cancel),
            Task::Upscale(task) => {
                session.upscale(
                    task,
                    &job.cancel,
                    self.progress(&job.id, job.token.as_ref()),
                )
            }
            Task::Video(task) => {
                // The standalone worker needs this GPU; do not retain a previous model in VRAM.
                if task.needs_gpu() { session.clear(); }
                task.run(&job.cancel, self.progress(&job.id, job.token.as_ref()))
            }
            Task::Release => {
                session.clear();
                Ok(json!({"released": true}))
            }
        };
        self.complete(&job, result);
    }
    fn complete(&self, job: &GpuJob, result: Result<Value>) {
        let cancelled = job.cancel.load(Ordering::SeqCst) && result.is_err();
        let status = match &result {
            Ok(_) => "done",
            Err(_) if cancelled => "cancelled",
            Err(_) => "error",
        };
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = jobs.entries.get_mut(&job.id) {
            entry.status = status;
            if let Some(outcome) = &entry.video {
                let _ = outcome.set(match &result {
                    Ok(value) => value["path"]
                        .as_str()
                        .map(PathBuf::from)
                        .ok_or("missing output path"),
                    Err(_) => Err(status),
                });
            }
            match &result {
                Ok(value) => entry.result = Some(value.clone()),
                Err(e) => entry.error = Some(format!("{e:#}")),
            }
            jobs.remember_finished(&job.id);
        }
        drop(jobs);
        if let Some(request) = &job.request {
            self.unregister(request);
            if status != "cancelled" {
                self.send(&reply_text(request, result));
            }
        }
    }
}
/// Dedicated GPU thread: owns the worker session and runs queued tasks in order.
fn gpu(mut session: Session, rx: mpsc::Receiver<()>, shared: Arc<Shared>) {
    while rx.recv().is_ok() {
        loop {
            let job = shared.jobs.lock().unwrap_or_else(|e| e.into_inner()).start_next();
            let Some(job) = job else { break };
            shared.execute(&mut session, job);
        }
    }
}
/// Reads stdin on its own thread so `ping` and cancellation stay responsive
/// while the main loop dispatches GPU work.
fn input(mcp: bool, shared: Arc<Shared>, tx: mpsc::Sender<String>) {
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if mcp && let Ok(req) = serde_json::from_str::<Value>(&line) {
            match req["method"].as_str().unwrap_or("") {
                "ping" => {
                    if let Some(id) = req.get("id") {
                        shared.send(&json!({"jsonrpc":"2.0","id":id,"result":{}}));
                    }
                    continue;
                }
                "notifications/cancelled" => {
                    if let Some(id) = req["params"].get("requestId") {
                        shared.cancel(id);
                    }
                    continue;
                }
                _ => {}
            }
        }
        if tx.send(line).is_err() {
            break;
        }
    }
    drop(tx);
    if mcp {
        // Allow short piped requests to flush, but bound shutdown even if the
        // dispatcher is still busy or a GPU worker stops responding.
        thread::sleep(Duration::from_secs(1));
        std::process::exit(0);
    }
}
fn reply_text(id: &Value, result: Result<Value>) -> Value {
    let failed = result.is_err();
    let text = match result {
        Ok(value) => value.to_string(),
        Err(e) => format!("{e:#}"),
    };
    json!({"jsonrpc":"2.0","id":id,"result":{"content":[{"type":"text","text":text}],"isError":failed}})
}
fn model_list(cat: &Catalog) -> Value {
    Value::Array(cat.models.iter().map(model_summary).collect())
}

fn model_details(cat: &Catalog, cfg: &Config, id: &str) -> Result<Value> {
    let model = cat.find(id)?;
    let mut details = model_summary(model);
    details["capabilities"] = json!(model.capabilities());
    details["defaults"] = json!(model.defaults());
    details["settings"] = json!(cfg.settings(model));
    Ok(details)
}

fn model_summary(m: &Model) -> Value {
    let inputs = m.capabilities().inputs();
    json!({
        "id":m.id, "family":m.family, "missing":m.missing,
        "output":if m.video() {"video"} else {"image"}, "edit":m.edit_badge(), "inputs":inputs
    })
}

fn tools() -> Value {
    let empty = json!({"type":"object","properties":{},"additionalProperties":false});
    let size = json!({"type":"integer","minimum":64,"maximum":4096,
        "description":"Pixels. Use even dimensions for video. Model padding is removed after generation."});
    let output = json!({"type":"string","description":"New file. Extension sets or must match format (.jpg = jpeg)."});
    let output_dir = json!({"type":"string","description":"Auto-name here or in default folder. Excludes output."});
    let background =
        json!({"type":"boolean","description":"Return job_id for job_status."});
    let vram = json!({"type":"number","minimum":-32,"maximum":128,"description":"GiB, 0 = auto."});
    let scale = json!({"type":"number","minimum":0,"maximum":8,"description":"0 = native. Kandinsky ImageSR: 0 (2x), 1, 2, 4."});
    let props = json!({
        "width":size, "height":size,
        "steps":{"type":"integer","minimum":1,"maximum":200},
        "cfg":{"type":"number","minimum":0,"maximum":50},
        "seed":{"type":"integer","minimum":-1,"description":"-1 random, otherwise fixed."},
        "strength":{"type":"number","exclusiveMinimum":0,"maximum":1,"description":"Lower preserves more input detail."},
        "format":{"type":"string","description":"Image: png/jpeg/webp. Video: mp4/webp/avif/gif."},
        "frames":{"type":"integer","minimum":2,"maximum":481,"description":"Video: width*height*frames <= 512000000. LTX 2.5 requires 8n+1, e.g. 33."},
        "fps":{"type":"integer","minimum":1,"maximum":60},
        "sampler":{"type":"string","minLength":1}, "scheduler":{"type":"string","minLength":1},
        "vram":vram, "tile":{"type":"boolean","description":"VAE tiling saves VRAM."},
        "sage":{"type":"boolean","description":"Sage 2++ with Flash fallback."},
        "batched_cfg":{"type":"boolean","description":"Uses more VRAM."},
        "hires_fix":{"type":"boolean","description":"SDXL/SD 1.5 only: second pass at 1.5x."},
        "loras":{"type":"array","description":"Names from loras. high: Wan 2.2 high-noise only.",
            "items":{"type":"object","required":["name","weight"],"properties":{
                "name":{"type":"string"},"weight":{"type":"number","minimum":-4,"maximum":4},"high":{"type":"boolean"}
            }}},
        "upscale":{"type":"string","description":"Post-process image with ID from upscalers."},
        "upscale_scale":scale
    });
    let generate_description = concat!(
        "Generate with an ID from models. Images return path and seed. Videos default to background. ",
        "Edits require input. For local edits use mask or region (required for inpaint)."
    );
    let video_schema = json!({
        "type":"object","required":["input"],"additionalProperties":false,"properties":{
            "input":{"type":"string","minLength":1,"description":"Local video (including animated GIF, WebP or AVIF) path or session video job_id. Jobs chain on success and default to background."},
            "output":{"type":"string","description":"New .mp4, .webp, .avif or .gif file."},
            "format":{"type":"string","enum":imageworker::media::VIDEO_FORMATS},
            "output_dir":output_dir,"background":background
        }
    });
    let mut video_upscale_schema = video_schema.clone();
    video_upscale_schema["properties"]["model"] = json!({"type":"string","description":"ID from video_upscalers. Default: kandinsky-vsr (temporal 2x)."});
    video_upscale_schema["properties"]["scale"] = json!({"type":"number","minimum":0,"maximum":8,"description":"0 or omitted uses native scale. VSR supports only 2x."});
    json!({"tools":[
        {"name":"video_upscale","description":"Enlarge video at the original frame rate. Returns MP4 with optional audio, animated WebP, AVIF or GIF.","inputSchema":video_upscale_schema},
        {"name":"video_upscalers","description":"List video upscaler IDs.","inputSchema":empty},
        {"name":"video_merge","description":"Join paths or video job IDs in order into a new MP4.","inputSchema":{
            "type":"object","required":["inputs"],"additionalProperties":false,"properties":{
                "inputs":{"type":"array","minItems":2,"items":{"type":"string","minLength":1}},
                "output":{"type":"string"},"output_dir":output_dir,"background":background}}},
        {"name":"video_cut","description":"Save [start,end) seconds from a video path or job ID as a new MP4.","inputSchema":{
            "type":"object","required":["input","start","end"],"additionalProperties":false,"properties":{
                "input":{"type":"string","minLength":1},"start":{"type":"number","minimum":0},"end":{"type":"number","exclusiveMinimum":0},
                "output":{"type":"string"},"output_dir":output_dir,"background":background}}},
        {"name":"video_interpolate","description":"Interpolate using saved VFI settings (FILM 2× or GIMM 2×/60 fps). Returns MP4 with optional audio, animated WebP, AVIF or GIF.","inputSchema":video_schema},
        {"name":"models","description":"Choose an ID with missing: [] and matching output and inputs. Use model_details for settings.","inputSchema":empty},
        {"name":"model_details","description":"Get defaults and current settings for one model.","inputSchema":{
            "type":"object","required":["model"],"additionalProperties":false,"properties":{"model":{"type":"string","minLength":1,"description":"ID from models."}}
        }},
        {"name":"loras","description":"List names for settings.loras.","inputSchema":empty},
        {"name":"background_models","description":"List background removal IDs, availability, missing files and the saved selection.","inputSchema":empty},
        {"name":"remove_background","description":"Remove an image background on CUDA. Returns a transparent PNG at original resolution with path, model, width and height.","inputSchema":{
            "type":"object","required":["input"],"additionalProperties":false,"properties":{
                "input":{"type":"string","description":"Local image path."},
                "model":{"type":"string","description":"ID from background_models. Omit to use the Studio selection."},
                "output":{"type":"string","description":"New .png path. Excludes output_dir."},
                "output_dir":output_dir,"background":background
            }
        }},
        {"name":"upscalers","description":"List IDs for upscale or settings.upscale.","inputSchema":empty},
        {"name":"release_memory","description":"Unload this session's GPU worker.","inputSchema":empty},
        {"name":"job_status","description":"Poll or wait for done (result.path), error or cancelled. Timeout returns current status.","inputSchema":{
            "type":"object","required":["job_id"],"additionalProperties":false,"properties":{"job_id":{"type":"string"},"wait_seconds":{"type":"integer","minimum":0,"maximum":MAX_WAIT_SECONDS,"default":0}}
        }},
        {"name":"job_cancel","description":"Cancel a queued or running job.","inputSchema":{
            "type":"object","required":["job_id"],"additionalProperties":false,"properties":{"job_id":{"type":"string"}}
        }},
        {"name":"upscale","description":"Enlarge an image with an ID from upscalers. Returns path and size.","inputSchema":{
            "type":"object","required":["input","model"],"additionalProperties":false,"properties":{
                "input":{"type":"string","description":"Absolute local image path."},"model":{"type":"string"},"scale":scale,
                "output":output,"output_dir":output_dir,"format":{"type":"string","enum":["png","jpeg","webp"]},
                "vram":vram,"background":background
            }
        }},
        {"name":"generate","description":generate_description,"inputSchema":{
            "type":"object","required":["model"],"additionalProperties":false,"properties":{
                "model":{"type":"string"},"prompt":{"type":"string","minLength":1,"description":"Literal text. Provide either prompt or prompt_file."},
                "prompt_file":{"type":"string","minLength":1,"description":"Absolute local UTF-8 .txt or .md file (up to 1 MiB) instead of prompt."},
                "negative":{"type":"string","description":"Blank uses default negative prompt."},
                "input":{"type":"string","description":"Local path or video job_id. Local image for edits, first reference (<Picture 1>) or first frame. REF2VA accepts an image, video or audio file. Other video inputs supply FL2VA/LTX endpoints or Wan I2V first frame. Required for Wan I2V, omit for T2V."},
                "video_last_frame":{"type":"boolean","description":"Use the last frame of input video as the starting image. A session video job_id in input implies this mode, even while queued. Set input to 'previous' with true to use the immediately preceding job. Requires first_frame support."},
                "refs":{"type":"array","items":{"type":"string"},"description":"Extra paths after input. REF2VA accepts 12 files total in any mix of images, videos and audio. Number <Picture N> and <Video N> separately. Embedded audio tracks precede standalone files in <Audio N> order. FL2VA/LTX take one last frame."},
                "mask":{"type":"string","description":"Local mask path. White edits, black preserves, gray blends."},
                "region":{"type":"array","items":{"type":"integer","minimum":0},"minItems":4,"maxItems":4,
                    "description":"[x,y,w,h] within output pixels, w,h > 0."},
                "output":output,"output_dir":output_dir,"background":background,
                "settings":{"type":"object","description":"Preset overrides. Set both dimensions for exact size.","properties":props,"additionalProperties":false}
            }
        }}
    ]})
}
/// 잘못된 모델 폴더를 만났을 때 함께 안내할 수정 방법.
const CATALOG_FIX: &str = "Fix: set the model folder in ImageWorker (Model Folder toolbar button) or pass --root <models folder> (MCP args example: [\"--root\", \"<models folder>\", \"mcp\"]).";
/// Scanned catalog, or the model folder error with instructions to fix it.
fn catalog(cat: &Result<Catalog, String>) -> Result<&Catalog> {
    cat.as_ref().map_err(|e| anyhow::anyhow!("{e}"))
}
fn rpc(
    req: &Value,
    cat: &Result<Catalog, String>,
    cfg: &Config,
    shared: &Arc<Shared>,
    gpu: &mpsc::SyncSender<()>,
    cancel: &Arc<AtomicBool>,
) -> Option<Value> {
    let id = req.get("id")?;
    let mut reply = json!({"jsonrpc":"2.0","id":id});
    reply["result"] = match req["method"].as_str().unwrap_or("") {
        "initialize" => {
            let version = req["params"]["protocolVersion"]
                .as_str()
                .filter(|v| {
                    matches!(
                        *v,
                        "2024-11-05" | "2025-03-26" | "2025-06-18" | "2025-11-25"
                    )
                })
                .unwrap_or("2025-06-18");
            json!({"protocolVersion":version,"capabilities":{"tools":{}},"serverInfo":{"name":"imageworker","version":env!("CARGO_PKG_VERSION")}})
        }
        "ping" => json!({}),
        "tools/list" => tools(),
        "tools/call" => {
            let token = req["params"]["_meta"].get("progressToken").cloned();
            let result = (|| -> Result<Option<Value>> {
                let args = &req["params"]["arguments"];
                match req["params"]["name"].as_str().unwrap_or("") {
                    "models" => Ok(Some(model_list(catalog(cat)?))),
                    "model_details" => Ok(Some(model_details(
                        catalog(cat)?,
                        cfg,
                        args["model"].as_str().context("model is required")?,
                    )?)),
                    "loras" => {
                        let cat = catalog(cat)?;
                        Ok(Some(json!(cat.loras.keys().collect::<Vec<_>>())))
                    }
                    "video_upscalers" => {
                        Ok(Some(json!(video::video_upscalers(catalog(cat)?))))
                    }
                    "upscalers" => {
                        let cat = catalog(cat)?;
                        Ok(Some(json!(cat.upscalers.keys().collect::<Vec<_>>())))
                    }
                    "job_status" => {
                        let job_id = args["job_id"].as_str().context("job_id is required")?;
                        let seconds = match args.get("wait_seconds") {
                            Some(v) => v
                                .as_u64()
                                .context("wait_seconds must be a non-negative integer")?,
                            None => 0,
                        };
                        shared.poll(job_id, seconds, id, cancel)
                    }
                    "job_cancel" => {
                        let job_id = args["job_id"].as_str().context("job_id is required")?;
                        Ok(Some(shared.cancel_job(job_id)?))
                    }
                    "background_models" => Ok(Some(background::ModelKind::list(cfg))),
                    "remove_background" => {
                        #[derive(serde::Deserialize)]
                        #[serde(deny_unknown_fields)]
                        struct Args {
                            input: PathBuf,
                            model: Option<String>,
                            output: Option<PathBuf>,
                            output_dir: Option<PathBuf>,
                            #[serde(default)]
                            background: bool,
                        }
                        let args: Args = serde_json::from_value(args.clone())?;
                        let job = background::Job::new(
                            cfg, args.input, args.model.as_deref(), args.output, args.output_dir,
                        )?;
                        shared.submit(gpu, &cfg.cuda, Task::RemoveBackground(job), id, args.background, token, cancel)
                    }
                    "upscale" => {
                        let background = args["background"].as_bool().unwrap_or(false);
                        let mut input = args.clone();
                        if let Some(map) = input.as_object_mut() {
                            map.remove("background");
                        }
                        #[derive(serde::Deserialize)]
                        #[serde(deny_unknown_fields)]
                        struct Args {
                            input: PathBuf,
                            model: String,
                            #[serde(default)]
                            scale: f32,
                            output: Option<PathBuf>,
                            output_dir: Option<PathBuf>,
                            format: Option<String>,
                            #[serde(default)]
                            vram: f64,
                        }
                        let args: Args = serde_json::from_value(input)?;
                        let job = upscale_job(
                            catalog(cat)?,
                            cfg,
                            args.input,
                            &args.model,
                            args.scale,
                            args.output,
                            args.output_dir,
                            args.format,
                            args.vram,
                        )?;
                        shared.submit(gpu, &cfg.cuda, Task::Upscale(job), id, background, token, cancel)
                    }
                    name @ ("video_merge" | "video_cut") => {
                        let edit = if name == "video_merge" {
                            video::Edit::Merge(serde_json::from_value(args.clone())?)
                        } else {
                            video::Edit::Cut(serde_json::from_value(args.clone())?)
                        };
                        let (job, background) = edit.job(cfg, Some(shared))?;
                        shared.submit(gpu, &cfg.cuda, Task::Video(job), id, background, token, cancel)
                    }
                    name @ ("video_upscale" | "video_interpolate") => {
                        let args: VideoArgs = serde_json::from_value(args.clone())?;
                        let filter = if name == "video_upscale" {
                            VideoFilter::Upscale
                        } else {
                            VideoFilter::Interpolate
                        };
                        let parent = args.input.to_str().filter(|id| is_job_id(id));
                        let job = match parent {
                            Some(key) => args.with_input(filter, cfg, shared.video_input(key)?)?,
                            None => args.job(filter, cfg)?,
                        };
                        shared.submit(
                            gpu,
                            &cfg.cuda,
                            Task::Video(job),
                            id,
                            args.background.unwrap_or(parent.is_some()),
                            token,
                            cancel,
                        )
                    }
                    "release_memory" => shared.submit(gpu, &cfg.cuda, Task::Release, id, false, token, cancel),
                    "generate" => {
                        let mut input = args.clone();
                        if let Some(map) = input.as_object_mut() {
                            map.remove("background");
                        }
                        let (request, last) = generation_args(input)?;
                        let (job, source) = generation(request, last, false, Some(shared), catalog(cat)?, cfg)?;
                        let background = args["background"]
                            .as_bool()
                            .unwrap_or_else(|| job.model.video());
                        shared.submit(gpu, &cfg.cuda, Task::Generate(job, source), id, background, token, cancel)
                    }
                    _ => bail!("unknown tool"),
                }
            })();
            return Some(match result {
                Ok(Some(value)) => reply_text(id, Ok(value)),
                Ok(None) => return None,
                Err(e) => reply_text(id, Err(e)),
            });
        }
        _ => {
            return Some(
                json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"Method not found"}}),
            );
        }
    };
    Some(reply)
}
fn is_job_id(id: &str) -> bool {
    id.strip_prefix("job")
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

fn generation_args(mut args: Value) -> Result<(Request, bool)> {
    let last = args.as_object_mut()
        .and_then(|map| map.remove("video_last_frame"))
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or(false);
    Ok((serde_json::from_value(args)?, last))
}

fn generation(
    request: Request, last: bool, multiple: bool, server: Option<&Shared>,
    cat: &Catalog, cfg: &Config,
) -> Result<(Job, Option<VideoInput>)> {
    let input = request.input.as_deref();
    let source = if let Some(shared) = server
        && let Some(id) = input.and_then(Path::to_str)
        && (is_job_id(id) || (last && id == "previous"))
    {
        Some(shared.video_input(id)?)
    } else if last && let Some(path) = input.filter(|p| film::is_video(p)) {
        ensure!(path.is_file(), "Video not found: {}", path.display());
        Some(VideoInput::File(std::path::absolute(path)?))
    } else {
        ensure!(!last || multiple, "video_last_frame requires a video input");
        None
    };
    let job = request.prepare(cat, cfg, source.is_some())?;
    if last || source.is_some() {
        ensure!(
            matches!(job.model.capabilities().input_mode,
                InputMode::ImageToVideo | InputMode::FirstFrame | InputMode::Endpoints),
            "video_last_frame requires a model supporting first_frame");
    }
    Ok((job, source))
}

fn run_generation(
    session: &mut Session, job: &Job, source: Option<&VideoInput>,
    cancel: &AtomicBool, update: impl FnMut(&str) -> bool,
) -> Result<Value> {
    let Some(source) = source else {
        return session.run(job, cancel, update);
    };
    let path = source.resolve()?;
    let dir = tempfile::tempdir()?;
    let frame = dir.path().join("last.png");
    film::capture_last_frame(path, &frame, cancel)?;
    let mut prepared = job.clone();
    prepared.input = Some(frame);
    session.run(&prepared, cancel, update)
}

/// Builds an upscale job the same way for the CLI and MCP tools.
#[allow(clippy::too_many_arguments)]
fn upscale_job(
    cat: &Catalog,
    cfg: &Config,
    input: PathBuf,
    model: &str,
    scale: f32,
    output: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    format: Option<String>,
    vram: f64,
) -> Result<UpscaleJob> {
    ensure!(
        !(output.is_some() && output_dir.is_some()),
        "Specify either output or output_dir"
    );
    let upscaler = cat.upscaler(model)?;
    let format = match format {
        Some(f) => f.to_ascii_lowercase(),
        None => output
            .as_ref()
            .and_then(|p| p.extension())
            .and_then(|x| x.to_str())
            .map(|x| {
                if x.eq_ignore_ascii_case("jpg") {
                    "jpeg".to_string()
                } else {
                    x.to_ascii_lowercase()
                }
            })
            .unwrap_or_else(|| "png".into()),
    };
    let dir = output_dir.unwrap_or_else(|| cfg.output_dir());
    let output = output.unwrap_or_else(|| {
        unique_path(dir.join(format!("iw_{}-up.{format}", file_stamp())))
    });
    let job = UpscaleJob {
        input: std::path::absolute(input)?,
        output: std::path::absolute(output)?,
        format,
        upscale: Upscale {
            path: upscaler.path.clone(),
            diffusion: upscaler.diffusion(),
            vae: upscaler.vae.clone(),
            scale,
        },
        vram,
    };
    job.validate()?;
    Ok(job)
}

#[cfg(test)]
mod queue_tests {
    use super::*;

    #[test]
    fn background_commands_and_queue() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cfg = Config { root: dir.path().into(), output: dir.path().into(), ..Default::default() };
        let input = dir.path().join("source.png");
        std::fs::write(&input, [])?;
        std::fs::create_dir(dir.path().join("RMBG"))?;
        std::fs::write(dir.path().join("RMBG/RMBG2.safetensors"), [])?;
        assert!(Cli::try_parse_from(["iw", "remove-background", "-i", "in.png", "-m", "rmbg2"]).is_ok());
        assert!(Cli::try_parse_from(["iw", "remove-background", "-i", "in.png", "-o", "out.png", "--output-dir", "dir"]).is_err());
        let shared = Arc::new(Shared::new());
        let (tx, _rx) = mpsc::sync_channel(1);
        let cat = Ok(Catalog::default());
        let call = |name: &str, args: Value| -> Result<Value> {
            let req = json!({"id":1,"method":"tools/call","params":{"name":name,"arguments":args}});
            let reply = rpc(&req, &cat, &cfg, &shared, &tx, &Arc::default()).context("deferred")?;
            let body = &reply["result"]["content"][0]["text"];
            ensure!(reply["result"]["isError"] == false, "{body}");
            Ok(serde_json::from_str(body.as_str().unwrap())?)
        };
        let models = call("background_models", json!({}))?;
        assert_eq!(models.as_array().unwrap().len(), 5);
        assert_eq!(models[0]["selected"], true);
        assert_eq!(models[0]["available"], true);
        assert_eq!(models[2]["available"], false);
        for args in [
            json!({"input":input,"model":"unknown"}),
            json!({"input":input,"model":"rmbg3-int8"}),
            json!({"input":input,"output":"opaque.jpg"}),
            json!({"input":input,"output":"out.png","output_dir":"dir"}),
        ] {
            assert!(call("remove_background", args).is_err());
        }
        let args = json!({"input":input,"background":true,"output":dir.path().join("cutout.png")});
        let a = call("remove_background", args.clone())?;
        let b = call("remove_background", args)?;
        let status = |j: &Value| call("job_status", json!({"job_id":j["job_id"]}));
        assert_eq!(status(&a)?["status"], "queued");
        assert_ne!(status(&a)?["output"], status(&b)?["output"]);
        call("job_cancel", json!({"job_id":a["job_id"]}))?;
        assert_eq!(status(&a)?["status"], "cancelled");
        Ok(())
    }

    #[test]
    fn mcp_models_and_video_pipeline() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let cfg = Config {
            cuda: temp.path().join("cuda"),
            root: temp.path().into(),
            output: temp.path().into(),
            ..Default::default()
        };
        let mut catalog = Catalog::default();
        for (id, family) in [
            ("wan_t2v", Family::Wan22),
            ("photo", Family::Sdxl),
            ("demo_InPaint", Family::Sdxl),
            ("qwen", Family::QwenImage21),
            ("pika_h3_flex_ref2va", Family::MiniMaxH3),
            ("wan_i2v", Family::Wan22),
        ] {
            catalog.models.push(Model {
                id: id.into(),
                family,
                files: Default::default(),
                missing: vec![],
                preset_lora: None,
            });
        }
        let cat = Ok(catalog);
        let shared = Arc::new(Shared::new());
        let (tx, _rx) = mpsc::sync_channel(1);
        let call = |name: &str, args: Value| -> Result<Value> {
            let req = json!({"id":1,"method":"tools/call","params":{"name":name,"arguments":args}});
            let reply = rpc(&req, &cat, &cfg, &shared, &tx, &Arc::default()).context("deferred")?;
            let body = &reply["result"]["content"][0]["text"];
            ensure!(reply["result"]["isError"] == false, "{body}");
            Ok(serde_json::from_str(body.as_str().unwrap())?)
        };
        let list = call("models", json!({}))?;
        assert!(list[0].get("files").is_none());
        assert_eq!(list[0]["inputs"], json!(["text"]));
        for (model, expected) in list.as_array().unwrap().iter().zip([false, false, true, true, false, false]) {
            assert_eq!(model["edit"], expected, "{}", model["id"]);
            let details = call("model_details", json!({"model":model["id"]}))?;
            assert_eq!(details["edit"], expected);
            let caps = &details["capabilities"];
            assert_eq!(caps["supports_mask"], model["output"] == "image");
            if model["id"] == "pika_h3_flex_ref2va" {
                assert_eq!(caps["max_references"], 11);
                assert_eq!(caps["accepts_reference_audio"], true);
            }
        }
        assert!(list[0].get("settings").is_none() && list[0].get("defaults").is_none());
        let details = call("model_details", json!({"model":"wan_t2v"}))?;
        assert!(details["settings"].is_object() && details["defaults"].is_object());
        let generate = || call("generate", json!({"model":"wan_t2v","prompt":"waves"}));
        let file = temp.path().join("prompt.MD");
        std::fs::write(&file, "\u{feff}```text\r\n# 파도\r\nwaves\r\n```\r\n")?;
        assert!(call("generate", json!({"model":"wan_t2v","prompt":"other","prompt_file":file})).is_err());
        let first = call("generate", json!({"model":"wan_t2v","prompt_file":file}))?;
        std::fs::remove_file(&file)?;
        let second = call("video_upscale", json!({"input":first["job_id"]}))?;
        let third = call("video_interpolate", json!({"input":second["job_id"]}))?;
        assert_eq!(
            call(
                "job_status",
                json!({"job_id":third["job_id"],"wait_seconds":0})
            )?["queue_position"],
            3
        );
        assert!(call("job_status", json!({"job_id":"job1","wait_seconds":-1})).is_err());
        let next = || shared.jobs.lock().unwrap().start_next().unwrap();
        let producer = next();
        assert_eq!(producer.cuda, cfg.cuda);
        let Task::Generate(job, _) = &producer.task else { unreachable!() };
        assert_eq!(job.prompt, "# 파도\nwaves");
        let path = temp.path().join("render.mp4");
        std::fs::write(&path, [])?;
        shared.complete(&producer, Ok(json!({"path":path})));
        let upscale = next();
        let Task::Video(task) = &upscale.task else {
            unreachable!()
        };
        assert_eq!(task.input.resolve()?, path);
        shared.complete(&upscale, Err(anyhow::anyhow!("filter failed")));
        shared.execute(&mut Session::default(), next());
        assert!(
            shared.status("job3")?["error"]
                .as_str()
                .unwrap()
                .contains("job2")
        );
        assert!(call("video_interpolate", json!({"input":"job999"})).is_err());
        let parent = generate()?;
        let child = call("video_interpolate", json!({"input":parent["job_id"]}))?;
        shared.cancel_job(parent["job_id"].as_str().unwrap())?;
        shared.execute(&mut Session::default(), next());
        assert!(
            shared.status(child["job_id"].as_str().unwrap())?["error"]
                .as_str()
                .unwrap()
                .contains("cancelled")
        );
        let producer = generate()?;
        let continuation = |input: &Value, last: bool| call("generate", json!({
            "model":"wan_i2v", "prompt":"more waves", "input":input, "video_last_frame":last
        }));
        let child = continuation(&json!("previous"), true)?;
        let first_job = next();
        assert_eq!(first_job.id, producer["job_id"]);
        shared.complete(&first_job, Ok(json!({"path":path})));
        let second_job = next();
        assert_eq!(second_job.id, child["job_id"]);
        let Task::Generate(job, Some(source)) = &second_job.task else { unreachable!() };
        assert!(job.input.is_none());
        assert_eq!(source.resolve()?, path);
        shared.complete(&second_job, Ok(json!({"path":path})));
        assert!(call("generate", json!({
            "model":"wan_t2v", "prompt":"waves", "input":path, "video_last_frame":true
        })).is_err());
        let parent = generate()?;
        let child = continuation(&json!("previous"), true)?;
        let grandchild = call("generate", json!({
            "model":"wan_i2v", "prompt":"sunset", "input":child["job_id"]
        }))?;
        let child_id = child["job_id"].as_str().unwrap();
        let grandchild_id = grandchild["job_id"].as_str().unwrap();
        assert_eq!(shared.status(child_id)?["input_job_id"], parent["job_id"]);
        assert_eq!(shared.status(grandchild_id)?["input_job_id"], child_id);
        shared.cancel_job(parent["job_id"].as_str().unwrap())?;
        shared.execute(&mut Session::default(), next());
        shared.execute(&mut Session::default(), next());
        assert!(shared.status(child_id)?["error"].as_str().unwrap().contains("cancelled"));
        assert!(shared.status(grandchild_id)?["error"].as_str().unwrap().contains(child_id));
        assert!(continuation(&json!("job999"), true).is_err());
        let photo = call(
            "generate",
            json!({"model":"photo","prompt":"tree","background":true}),
        )?;
        assert!(continuation(&photo["job_id"], true).is_err());
        assert!(call("video_upscale", json!({"input":photo["job_id"]})).is_err());
        Ok(())
    }

    #[test]
    fn cancelling_a_long_poll_leaves_the_job_queued() -> Result<()> {
        let shared = Arc::new(Shared::new());
        let (tx, _rx) = mpsc::sync_channel(1);
        shared.submit(&tx, Path::new(""), Task::Release, &json!(1), true, None, &Arc::default())?;
        let request = json!(2);
        let flag = shared.register(&request);
        assert!(
            shared
                .poll("job1", MAX_WAIT_SECONDS + 1, &request, &flag)
                .is_err()
        );
        assert!(shared.poll("job1", 30, &request, &flag)?.is_none());
        shared.cancel(&request);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while shared.cancels.lock().unwrap().active.contains_key("2") {
            assert!(std::time::Instant::now() < deadline, "waiter did not exit");
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(shared.jobs.lock().unwrap().waiters, 0);
        assert_eq!(shared.status("job1")?["status"], "queued");
        shared.cancel_job("job1")?;
        let reply = shared
            .poll("job1", 30, &json!(3), &Arc::default())?
            .unwrap();
        assert_eq!(reply["status"], "cancelled");
        Ok(())
    }

    #[test]
    fn waiting_limit_cancellation_and_retention_are_independent() -> Result<()> {
        let shared = Shared::new();
        let (tx, _rx) = mpsc::sync_channel(1);
        let submit = || -> Result<String> {
            let reply = shared.submit(&tx, Path::new(""), Task::Release, &json!(1), true, None,
                &Arc::new(AtomicBool::new(false)))?.unwrap();
            Ok(reply["job_id"].as_str().unwrap().to_owned())
        };
        let first = submit()?;
        let running = shared.jobs.lock().unwrap().start_next().unwrap();
        let mut ids = Vec::new();
        for _ in 0..MAX_QUEUED {
            ids.push(submit()?);
        }
        assert!(submit().unwrap_err().to_string().contains("queue full"));
        assert_eq!(shared.status(&ids[1])?["queue_position"], 2);
        shared.cancel_job(&ids[0])?;
        assert_eq!(shared.status(&ids[1])?["queue_position"], 1);
        for _ in 0..MAX_FINISHED {
            let id = submit()?;
            shared.cancel_job(&id)?;
        }
        assert!(shared.status(&ids[0]).is_err());
        assert_eq!(shared.status(&first)?["status"], "running");
        assert_eq!(shared.status(&ids[1])?["queue_length"], MAX_QUEUED - 1);
        let request = json!(42);
        let flag = shared.register(&request);
        shared.submit(&tx, Path::new(""), Task::Release, &request, false, None, &flag)?;
        shared.cancel(&request);
        assert!(shared.cancels.lock().unwrap().active.is_empty());
        submit()?;
        shared.complete(&running, Ok(json!({})));
        assert_eq!(shared.status(&first)?["status"], "done");
        shared.cancel_background();
        let jobs = shared.jobs.lock().unwrap();
        assert!(jobs.queue.is_empty());
        assert_eq!(jobs.entries.len(), MAX_FINISHED);
        Ok(())
    }
}
