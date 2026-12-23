use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use imageworker::{session::Session, *};
use serde_json::{Value, json};
use std::{
    io::{BufRead, Write},
    path::PathBuf,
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
        /// SDXL second diffusion pass at 1.5x resolution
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
}
fn main() -> Result<()> {
    let cli = Cli::parse();
    if matches!(cli.cmd, Cmd::Worker) {
        return session::worker();
    }
    let mut cfg = Config::read()?;
    if let Some(root) = cli.root {
        cfg.root = root
    }
    if let Some(dir) = cli.output_dir {
        cfg.output = dir
    }
    let cat = Catalog::scan(&cfg.root)?;
    let mut session = Session::default();
    session.set_cuda(cfg.cuda.clone());
    match cli.cmd {
        Cmd::Models => println!("{}", serde_json::to_string_pretty(&cat.models)?),
        Cmd::Upscalers => println!("{}", json!(cat.upscalers.keys().collect::<Vec<_>>())),
        Cmd::Upscale {
            input,
            model,
            scale,
            output,
            format,
            vram,
        } => {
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
        Cmd::Loras => println!("{}", json!(cat.loras.keys().collect::<Vec<_>>())),
        Cmd::Defaults { model } => println!("{}", json!(cat.find(&model)?.defaults())),
        Cmd::Generate {
            model,
            prompt,
            negative,
            input,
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
            ensure!(
                (1..=100).contains(&count) && (count == 1 || output.is_none()),
                "count 1..100, explicit output requires count=1"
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
            for i in 0..count {
                if let Some(seed) = seed {
                    settings.insert(
                        "seed".into(),
                        json!(if seed == -1 {
                            -1
                        } else {
                            seed.checked_add(i as i64).context("seed overflow")?
                        }),
                    );
                }
                let j = Request {
                    model: model.clone(),
                    prompt: prompt.clone(),
                    negative: negative.clone(),
                    input: input.clone(),
                    mask: mask.clone(),
                    region,
                    output: output.clone(),
                    output_dir: None,
                    settings: settings.clone(),
                }
                .job(&cat, &cfg)?;
                println!(
                    "{}",
                    session.run(&j, |s| {
                        eprintln!("{s}");
                        true
                    })?
                );
            }
        }
        Cmd::Batch | Cmd::Mcp => {
            let mcp = matches!(cli.cmd, Cmd::Mcp);
            let shared = Arc::new(Rpc::new());
            let (tx, rx) = mpsc::channel::<String>();
            let reader = shared.clone();
            thread::spawn(move || input(mcp, reader, tx));
            for line in rx {
                if !mcp {
                    let result = (|| -> Result<Value> {
                        if line == "clear" {
                            session.clear();
                            return Ok(json!({"released":true}));
                        }
                        let j = serde_json::from_str::<Request>(&line)?.job(&cat, &cfg)?;
                        session.run(&j, |_| true)
                    })()
                    .unwrap_or_else(|e| json!({"error":format!("{e:#}")}));
                    if !shared.send(&result) {
                        break;
                    }
                    continue;
                }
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
                let id = req.get("id").cloned();
                let cancel = match &id {
                    Some(id) => match shared.begin(id) {
                        Some(cancel) => Some(cancel),
                        // Cancelled while queued: MCP receivers do not reply.
                        None => continue,
                    },
                    None => None,
                };
                let reply = rpc(&req, &cat, &cfg, &mut session, &shared, cancel.as_ref());
                let cancelled = cancel.as_ref().is_some_and(|c| c.load(Ordering::SeqCst));
                if let Some(reply) = reply
                    && !cancelled
                    && !shared.send(&reply)
                {
                    break;
                }
                if let Some(id) = &id {
                    shared.end(id);
                }
            }
        }
        Cmd::Worker => unreachable!(),
    }
    Ok(())
}
/// Shared stdio state: the input reader answers `ping` and records
/// `notifications/cancelled` while the main loop is busy with a request.
struct Rpc {
    out: Mutex<std::io::Stdout>,
    state: Mutex<State>,
}
#[derive(Default)]
struct State {
    active: Option<Value>,
    cancel: Option<Arc<AtomicBool>>,
    cancelled: Vec<Value>,
}
impl Rpc {
    fn new() -> Self {
        Self {
            out: Mutex::new(std::io::stdout()),
            state: Mutex::default(),
        }
    }
    fn send(&self, value: &Value) -> bool {
        let mut out = self.out.lock().unwrap_or_else(|e| e.into_inner());
        writeln!(out, "{value}").is_ok() && out.flush().is_ok()
    }
    /// Marks a request as active; returns None when it was cancelled while queued.
    fn begin(&self, id: &Value) -> Option<Arc<AtomicBool>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(index) = state.cancelled.iter().position(|x| x == id) {
            state.cancelled.remove(index);
            return None;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        state.active = Some(id.clone());
        state.cancel = Some(cancel.clone());
        Some(cancel)
    }
    fn end(&self, id: &Value) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.active.as_ref() == Some(id) {
            state.active = None;
            state.cancel = None;
        }
    }
    fn cancel(&self, id: &Value) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.active.as_ref() == Some(id) {
            if let Some(cancel) = &state.cancel {
                cancel.store(true, Ordering::SeqCst);
            }
        } else if !state.cancelled.contains(id) {
            state.cancelled.push(id.clone());
            if state.cancelled.len() > 64 {
                state.cancelled.remove(0);
            }
        }
    }
}
/// Reads stdin on its own thread so `ping` and cancellation stay responsive
/// while the main loop waits for the GPU worker.
fn input(mcp: bool, rpc: Arc<Rpc>, tx: mpsc::Sender<String>) {
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if mcp && let Ok(req) = serde_json::from_str::<Value>(&line) {
            match req["method"].as_str().unwrap_or("") {
                "ping" => {
                    if let Some(id) = req.get("id") {
                        rpc.send(&json!({"jsonrpc":"2.0","id":id,"result":{}}));
                    }
                    continue;
                }
                "notifications/cancelled" => {
                    if let Some(id) = req["params"].get("requestId") {
                        rpc.cancel(id);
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
/// Forwards worker progress as `notifications/progress` and stops the job when
/// the client cancels the active request.
fn progress<'a>(
    rpc: &'a Rpc,
    token: Option<&'a Value>,
    cancel: Option<&'a Arc<AtomicBool>>,
) -> impl FnMut(&str) -> bool + 'a {
    let mut count = 0u64;
    move |line| {
        if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return false;
        }
        if let Some(token) = token {
            count += 1;
            let mut words = line.split_whitespace();
            let stage = words.next().unwrap_or_default();
            let done = words.next().unwrap_or_default();
            let total = words.next().unwrap_or_default();
            let message = if total.is_empty() || total == "0" {
                stage.to_owned()
            } else {
                format!("{stage} {done} / {total}")
            };
            rpc.send(&json!({
                "jsonrpc":"2.0",
                "method":"notifications/progress",
                "params":{"progressToken":token,"progress":count,"message":message}
            }));
        }
        true
    }
}
fn tools() -> Value {
    let empty = json!({"type":"object","properties":{},"additionalProperties":false});
    let mut props = json!({});
    for k in ["width", "height", "steps", "seed", "frames", "fps"] {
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
    json!({"tools":[
    {"name":"models","description":"List model IDs, missing components, defaults and current settings","inputSchema":empty},
    {"name":"loras","description":"List LoRA IDs relative to the shared models directory","inputSchema":empty},
    {"name":"upscalers","description":"List upscaler model IDs (ESRGAN, MoSR, Kandinsky ImageSR) relative to the shared models directory","inputSchema":empty},
    {"name":"release_memory","description":"Unload this session's GPU worker","inputSchema":empty},
    {"name":"upscale","description":"Upscale a local image with an upscaler model. scale 0 uses the model's native scale (RealESRGAN is 4x); Kandinsky ImageSR accepts 0 (2x), 1, 2 or 4. Returns output path and dimensions.","inputSchema":{"type":"object","required":["input","model"],"additionalProperties":false,"properties":{
    "input":{"type":"string"},"model":{"type":"string"},"scale":{"type":"number"},"output":{"type":"string"},"output_dir":{"type":"string"},"format":{"type":"string"},"vram":{"type":"number"}
    }}},
    {"name":"generate","description":"Create or edit a local image or video. For editing supply input path. Mask white edits, black preserves. Region is [x,y,w,h] at output resolution. output is the destination file; output_dir is the destination folder for auto-named files. Image png/jpeg/webp, video mp4/webp/avif. Returns output path and seed.","inputSchema":{"type":"object","required":["model","prompt"],"additionalProperties":false,"properties":{
    "model":{"type":"string"},"prompt":{"type":"string"},"negative":{"type":"string"},"input":{"type":"string"},"mask":{"type":"string"},"region":{"type":"array","items":{"type":"integer"},"minItems":4,"maxItems":4},"output":{"type":"string"},"output_dir":{"type":"string"},"settings":{"type":"object","properties":props,"additionalProperties":false}
    }}}
    ]})
}
fn rpc(
    req: &Value,
    cat: &Catalog,
    cfg: &Config,
    session: &mut Session,
    out: &Arc<Rpc>,
    cancel: Option<&Arc<AtomicBool>>,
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
            let token = req["params"]["_meta"].get("progressToken");
            let result = (|| -> Result<Value> {
                match req["params"]["name"].as_str().unwrap_or("") {
                    "models" => Ok(Value::Array(
                        cat.models
                            .iter()
                            .map(|m| {
                                json!({
                                    "id":m.id, "family":m.family, "missing":m.missing,
                                    "defaults":m.defaults(), "settings":cfg.settings(m)
                                })
                            })
                            .collect(),
                    )),
                    "loras" => Ok(json!(cat.loras.keys().collect::<Vec<_>>())),
                    "upscalers" => Ok(json!(cat.upscalers.keys().collect::<Vec<_>>())),
                    "upscale" => {
                        let args = &req["params"]["arguments"];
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
                        let args: Args = serde_json::from_value(args.clone())?;
                        let job = upscale_job(
                            cat,
                            cfg,
                            args.input,
                            &args.model,
                            args.scale,
                            args.output,
                            args.output_dir,
                            args.format,
                            args.vram,
                        )?;
                        session.upscale(&job, progress(out, token, cancel))
                    }
                    "release_memory" => {
                        session.clear();
                        Ok(json!({"released":true}))
                    }
                    "generate" => {
                        let args = &req["params"]["arguments"];
                        let job = serde_json::from_value::<Request>(args.clone())?.job(cat, cfg)?;
                        session.run(&job, progress(out, token, cancel))
                    }
                    _ => bail!("unknown tool"),
                }
            })();
            let failed = result.is_err();
            let text = match result {
                Ok(v) => v.to_string(),
                Err(e) => format!("{e:#}"),
            };
            json!({"content":[{"type":"text","text":text}],"isError":failed})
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
        "output과 output_dir 중 하나만 지정하세요"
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
