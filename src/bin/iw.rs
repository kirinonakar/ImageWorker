use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use imageworker::{session::Session, *};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    io::{BufRead, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
};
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
    Models,
    Loras,
    Defaults {
        model: String,
    },
    /// Generate, edit (--input), inpaint (--region or --mask) or render video
    Generate {
        #[arg(short, long)]
        model: String,
        #[arg(short, long)]
        prompt: String,
        #[arg(long, default_value = "")]
        negative: String,
        #[arg(short, long)]
        input: Option<PathBuf>,
        /// Last frame for Pika/MiniMax-H3 FL2VA or LTX 2.5 (use --input for the first frame)
        #[arg(long, requires = "input")]
        end_image: Option<PathBuf>,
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
        /// Use Blackwell NVFP4 attention (may change the image)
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
    /// Read one JSON request per line, keeping the worker warm
    Batch,
    /// MCP JSON-RPC over stdio
    Mcp,
    #[command(hide = true)]
    Worker,
    #[command(hide = true)]
    FilmWorker { weights: PathBuf, width: i32, height: i32 },
}
fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Cmd::FilmWorker { weights, width, height } = cli.cmd {
        return film::worker(&weights, width, height);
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
    let mut cfg = Config::read()?;
    if let Some(root) = cli.root {
        cfg.root = root
    }
    if let Some(dir) = cli.output_dir {
        cfg.output = dir
    }
    // MCP·배치는 잘못된 모델 폴더에서도 연결을 유지하고 요청 시점에 오류를 돌려준다.
    let cat = cfg.catalog();
    let mut session = Session::default();
    session.set_cuda(cfg.cuda.clone());
    match cli.cmd {
        Cmd::Models => {
            let cat = cat?;
            println!("{}", serde_json::to_string_pretty(&cat.models)?)
        }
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
                session.upscale(&job, |s| {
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
            negative,
            input,
            end_image,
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
            let first = Request {
                model,
                prompt,
                negative,
                input,
                refs: end_image.into_iter().collect(),
                mask,
                region,
                output,
                output_dir: None,
                settings,
            }
            .job(&cat, &cfg)?;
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
                println!(
                    "{}",
                    session.run(&j, &AtomicBool::new(false), |s| {
                        eprintln!("{s}");
                        true
                    })?
                );
            }
        }
        Cmd::Batch | Cmd::Mcp => {
            let mcp = matches!(cli.cmd, Cmd::Mcp);
            let cat = cat.map_err(|e| format!("{e:#}\n{CATALOG_FIX}"));
            let shared = Arc::new(Shared::new());
            let (tx, rx) = mpsc::channel::<String>();
            let reader = shared.clone();
            thread::spawn(move || input(mcp, reader, tx));
            if mcp {
                let (gpu_tx, gpu_rx) = mpsc::channel::<GpuJob>();
                let worker = shared.clone();
                let gpu_thread = thread::spawn(move || gpu(session, gpu_rx, worker));
                for line in rx {
                    let req: Value = match serde_json::from_str(&line) {
                        Ok(req) => req,
                        Err(_) => {
                            let error = json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}});
                            if !shared.send(&error) {
                                break;
                            }
                            continue;
                        }
                    };
                    let Some(id) = req.get("id") else {
                        continue;
                    };
                    let cancel = shared.register(id);
                    if let Some(reply) = rpc(&req, &cat, &cfg, &shared, &gpu_tx, &cancel) {
                        shared.unregister(id);
                        if !shared.send(&reply) {
                            break;
                        }
                    }
                }
                drop(gpu_tx);
                // 클라이언트가 끊겼으므로 긴 백그라운드 작업은 취소하고,
                // 대기 중인 동기 응답을 마저 보낸 뒤 종료한다.
                shared.cancel_background();
                let _ = gpu_thread.join();
            } else {
                for line in rx {
                    let result = (|| -> Result<Value> {
                        if line == "clear" {
                            session.clear();
                            return Ok(json!({"released":true}));
                        }
                        let j = serde_json::from_str::<Request>(&line)?.job(catalog(&cat)?, &cfg)?;
                        session.run(&j, &AtomicBool::new(false), |_| true)
                    })()
                    .unwrap_or_else(|e| json!({"error":format!("{e:#}")}));
                    if !shared.send(&result) {
                        break;
                    }
                }
            }
        }
        Cmd::Worker | Cmd::FilmWorker { .. } => unreachable!(),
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
#[derive(Default)]
struct Jobs {
    entries: HashMap<String, JobEntry>,
    order: VecDeque<String>,
    next: u64,
}
struct JobEntry {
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
    id: String,
    request: Option<Value>,
    token: Option<Value>,
    cancel: Arc<AtomicBool>,
    task: Task,
}
enum Task {
    Generate(Job),
    Upscale(UpscaleJob),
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
    fn send(&self, value: &Value) -> bool {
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
        gpu: &mpsc::Sender<GpuJob>,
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
            // 자동 파일명이 같은 초에 겹치지 않도록 대기·실행 중인 작업 경로를 피한다.
            let taken: Vec<PathBuf> = jobs
                .entries
                .values()
                .filter(|e| e.status == "queued" || e.status == "running")
                .filter_map(|e| e.output.clone())
                .collect();
            let output = match &mut task {
                Task::Generate(job) => {
                    job.output = unique_path_avoiding(job.output.clone(), &taken);
                    Some(job.output.clone())
                }
                Task::Upscale(job) => {
                    job.output = unique_path_avoiding(job.output.clone(), &taken);
                    Some(job.output.clone())
                }
                Task::Release => None,
            };
            jobs.next += 1;
            let id = format!("job{}", jobs.next);
            jobs.order.push_back(id.clone());
            jobs.entries.insert(
                id.clone(),
                JobEntry {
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
            while jobs.order.len() > 128 {
                let Some(old) = jobs.order.front().cloned() else {
                    break;
                };
                let finished = jobs
                    .entries
                    .get(&old)
                    .is_some_and(|e| e.status != "queued" && e.status != "running");
                if !finished {
                    break;
                }
                jobs.order.pop_front();
                jobs.entries.remove(&old);
            }
            id
        };
        let job = GpuJob {
            id: id.clone(),
            request: reply,
            token,
            cancel: job_cancel,
            task,
        };
        if gpu.send(job).is_err() {
            if let Some(entry) = self
                .jobs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entries
                .get_mut(&id)
            {
                entry.status = "error";
                entry.error = Some("GPU worker thread stopped".into());
            }
            bail!("GPU worker thread stopped");
        }
        Ok(background.then(|| json!({"job_id": id, "status": "queued"})))
    }
    fn status(&self, id: &str) -> Result<Value> {
        let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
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
        let entry = jobs
            .entries
            .get_mut(id)
            .context(format!("Job not found {id}"))?;
        if entry.status == "queued" || entry.status == "running" {
            entry.cancel.store(true, Ordering::SeqCst);
            if entry.status == "queued" {
                entry.status = "cancelled";
                entry.error = Some("Cancelled".into());
            }
        }
        Ok(json!({
            "job_id": id,
            "status": entry.status,
            "cancel_requested": entry.cancel.load(Ordering::SeqCst),
        }))
    }
    /// Cancels queued and running background jobs when the client disconnects.
    fn cancel_background(&self) {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for entry in jobs.entries.values_mut() {
            if !entry.background || (entry.status != "queued" && entry.status != "running") {
                continue;
            }
            entry.cancel.store(true, Ordering::SeqCst);
            if entry.status == "queued" {
                entry.status = "cancelled";
                entry.error = Some("Cancelled".into());
            }
        }
    }
    /// Worker progress callback: records progress for `job_status` and forwards
    /// it as `notifications/progress`; returns false when the job is cancelled.
    fn progress<'a>(
        &'a self,
        id: &'a str,
        token: Option<&'a Value>,
        cancel: Option<&'a Arc<AtomicBool>>,
    ) -> impl FnMut(&str) -> bool + 'a {
        let mut count = 0u64;
        move |line| {
            if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
                return false;
            }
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
        if let Some(entry) = self
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .get_mut(&job.id)
        {
            entry.status = "running";
        }
        let result = match &job.task {
            Task::Generate(task) => {
                session.run(
                    task,
                    &job.cancel,
                    self.progress(&job.id, job.token.as_ref(), None),
                )
            }
            Task::Upscale(task) => {
                session.upscale(
                    task,
                    self.progress(&job.id, job.token.as_ref(), Some(&job.cancel)),
                )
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
        if let Some(entry) = self
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .get_mut(&job.id)
        {
            entry.status = status;
            match &result {
                Ok(value) => entry.result = Some(value.clone()),
                Err(e) => entry.error = Some(format!("{e:#}")),
            }
        }
        if let Some(request) = &job.request {
            self.unregister(request);
            if status != "cancelled" {
                self.send(&reply_text(request, result));
            }
        }
    }
}
/// Dedicated GPU thread: owns the worker session and runs queued tasks in order.
fn gpu(mut session: Session, rx: mpsc::Receiver<GpuJob>, shared: Arc<Shared>) {
    while let Ok(job) = rx.recv() {
        shared.execute(&mut session, job);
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
}
fn reply_text(id: &Value, result: Result<Value>) -> Value {
    let failed = result.is_err();
    let text = match result {
        Ok(value) => value.to_string(),
        Err(e) => format!("{e:#}"),
    };
    json!({"jsonrpc":"2.0","id":id,"result":{"content":[{"type":"text","text":text}],"isError":failed}})
}
fn tools() -> Value {
    let empty = json!({"type":"object","properties":{},"additionalProperties":false});
    let mut props = json!({});
    for k in ["width", "height"] {
        props[k] = json!({"type":"integer","minimum":64,"maximum":4096,"multipleOf":2,"description":"Final output pixels, 64-4096. LTX 2.5 with the spatial x2 model accepts even dimensions; without it, use multiples of 32. For other models use multiples of 16."})
    }
    for k in ["steps", "seed", "frames", "fps"] {
        props[k] = json!({"type":"integer"})
    }
    for k in ["strength", "vram", "cfg", "upscale_scale"] {
        props[k] = json!({"type":"number"})
    }
    for k in ["format", "sampler", "scheduler", "upscale"] {
        props[k] = json!({"type":"string"})
    }
    props["tile"] = json!({"type":"boolean"});
    props["sage"] = json!({"type":"boolean"});
    props["batched_cfg"] = json!({"type":"boolean"});
    props["hires_fix"] = json!({"type":"boolean"});
    props["loras"] = json!({"type":"array","items":{"type":"object","required":["name","weight"],"properties":{"name":{"type":"string"},"weight":{"type":"number"},"high":{"type":"boolean"}}}});
    let generate_description = concat!(
        "Create or edit a local image or video. For editing supply input path. ",
        "For Pika H3 Flex REF2VA and MiniMax-H3 REF2VA, pass the first reference image in input and additional images in refs in order ",
        "(official limit: 9 images total, 1 + up to 8). These are references, not first/last frames. ",
        "Use local image file paths, preferably absolute paths accessible to the server, not URLs or base64. ",
        "Mention <Picture 1>, <Picture 2>, etc. in the prompt to identify references in input-then-refs order. ",
        r#"Example: {"model":"pika_h3_flex_ref2va","prompt":"The character in <Picture 1> walks through the scene in <Picture 2>.","input":"D:/images/character.png","refs":["D:/images/scene.png"]}. "#,
        "For FL2VA (Pika/MiniMax-H3) and LTX 2.5, input is the first frame and refs contains at most one last frame. ",
        "Mask white edits, black preserves. Region is [x,y,w,h] at output resolution. ",
        "Output size is settings.width x settings.height in pixels, each 64-4096. Use multiples of 16 except for LTX 2.5: even sizes with the spatial x2 model, multiples of 32 without it. For LTX x2, both endpoints guide both passes and padding is cropped off before export. Video models also require width*height*frames <= 512000000. ",
        "Omitted width or height uses the model default, saved preset, or input image size. output is the destination file; output_dir is the destination folder for auto-named files. ",
        "Image png/jpeg/webp, video mp4/webp/avif. background true queues the job and returns a job_id immediately; poll job_status for progress and the result path. Returns output path and seed."
    );
    json!({"tools":[
    {"name":"models","description":"List model IDs, missing components, defaults and current settings. Returns the model folder error and how to fix it when the folder is invalid","inputSchema":empty},
    {"name":"loras","description":"List LoRA IDs relative to the shared models directory","inputSchema":empty},
    {"name":"upscalers","description":"List upscaler model IDs (ESRGAN, MoSR, Kandinsky ImageSR) relative to the shared models directory","inputSchema":empty},
    {"name":"release_memory","description":"Unload this session's GPU worker","inputSchema":empty},
    {"name":"job_status","description":"Progress and result of a queued or finished GPU job. Returns status (queued, running, done, error, cancelled), stage, done, total and, when finished, the result with its output path.","inputSchema":{"type":"object","required":["job_id"],"additionalProperties":false,"properties":{
    "job_id":{"type":"string"}
    }}},
    {"name":"job_cancel","description":"Cancel a queued or running GPU job","inputSchema":{"type":"object","required":["job_id"],"additionalProperties":false,"properties":{
    "job_id":{"type":"string"}
    }}},
    {"name":"upscale","description":"Upscale a local image with an upscaler model. scale 0 uses the model's native scale (RealESRGAN is 4x); Kandinsky ImageSR accepts 0 (2x), 1, 2 or 4. background true queues the job and returns a job_id immediately; poll job_status. Returns output path and dimensions.","inputSchema":{"type":"object","required":["input","model"],"additionalProperties":false,"properties":{
    "input":{"type":"string"},"model":{"type":"string"},"scale":{"type":"number"},"output":{"type":"string"},"output_dir":{"type":"string"},"format":{"type":"string"},"vram":{"type":"number"},"background":{"type":"boolean"}
    }}},
    {"name":"generate","description":generate_description,"inputSchema":{"type":"object","required":["model","prompt"],"additionalProperties":false,"properties":{
    "model":{"type":"string"},"prompt":{"type":"string"},"negative":{"type":"string"},"input":{"type":"string","description":"Local image file path (preferably absolute; not a URL or base64). For Pika H3 Flex REF2VA and MiniMax-H3 REF2VA this is the first reference (<Picture 1>), followed by refs. For FL2VA and LTX 2.5 this is the first video frame. For other image models, this is the primary input image."},
    "refs":{"type":"array","items":{"type":"string","description":"Local image file path accessible to the server (not a URL or base64)."},"description":"Additional images, in order; input is required when refs is nonempty. Pika H3 Flex REF2VA and MiniMax-H3 REF2VA: up to 8 additional references (9 total including input, the official model limit); refs[0] is <Picture 2>, refs[1] is <Picture 3>, etc. These are references, not video endpoints. For Pika/MiniMax-H3 FL2VA and LTX 2.5, provide at most one last-frame image here. Other reference-image models accept additional references according to their own capabilities."},"mask":{"type":"string"},"region":{"type":"array","items":{"type":"integer"},"minItems":4,"maxItems":4},"output":{"type":"string"},"output_dir":{"type":"string"},"background":{"type":"boolean"},"settings":{"type":"object","properties":props,"additionalProperties":false}
    }}}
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
    gpu: &mpsc::Sender<GpuJob>,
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
                    "models" => {
                        let cat = catalog(cat)?;
                        Ok(Some(Value::Array(
                            cat.models
                                .iter()
                                .map(|m| {
                                    json!({
                                        "id":m.id, "family":m.family, "missing":m.missing,
                                        "defaults":m.defaults(), "settings":cfg.settings(m)
                                    })
                                })
                                .collect(),
                        )))
                    }
                    "loras" => {
                        let cat = catalog(cat)?;
                        Ok(Some(json!(cat.loras.keys().collect::<Vec<_>>())))
                    }
                    "upscalers" => {
                        let cat = catalog(cat)?;
                        Ok(Some(json!(cat.upscalers.keys().collect::<Vec<_>>())))
                    }
                    "job_status" => {
                        let job_id = args["job_id"].as_str().context("job_id is required")?;
                        Ok(Some(shared.status(job_id)?))
                    }
                    "job_cancel" => {
                        let job_id = args["job_id"].as_str().context("job_id is required")?;
                        Ok(Some(shared.cancel_job(job_id)?))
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
                        shared.submit(gpu, Task::Upscale(job), id, background, token, cancel)
                    }
                    "release_memory" => shared.submit(gpu, Task::Release, id, false, token, cancel),
                    "generate" => {
                        let background = args["background"].as_bool().unwrap_or(false);
                        let mut input = args.clone();
                        if let Some(map) = input.as_object_mut() {
                            map.remove("background");
                        }
                        let job = serde_json::from_value::<Request>(input)?.job(catalog(cat)?, cfg)?;
                        shared.submit(gpu, Task::Generate(job), id, background, token, cancel)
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
