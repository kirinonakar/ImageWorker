use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use imageworker::{session::Session, *};
use serde_json::{Value, json};
use std::{
    io::{BufRead, Write},
    path::PathBuf,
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
        #[arg(long, help = "relative filename[:weight], repeatable")]
        lora: Vec<String>,
        #[arg(long)]
        high_lora: Vec<String>,
        #[arg(long, default_value_t = 1)]
        count: u32,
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
    match cli.cmd {
        Cmd::Models => println!("{}", serde_json::to_string_pretty(&cat.models)?),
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
            lora,
            high_lora,
            count,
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
                width, height, steps, strength, format, fps, frames, vram, sampler, scheduler
            );
            if let Some(x) = scale {
                settings.insert("cfg".into(), json!(x));
            }
            for (k, enabled) in [("tile", tile), ("sage", sage), ("batched_cfg", batched_cfg)] {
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
            for line in std::io::stdin().lock().lines() {
                let line = line?;
                let result = if mcp {
                    match serde_json::from_str::<Value>(&line) {
                        Ok(req) => {
                            let Some(response) = rpc(&req, &cat, &cfg, &mut session) else {
                                continue;
                            };
                            response
                        }
                        Err(_) => {
                            json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}})
                        }
                    }
                } else {
                    (|| -> Result<Value> {
                        if line == "clear" {
                            session.clear();
                            return Ok(json!({"released":true}));
                        }
                        let j = serde_json::from_str::<Request>(&line)?.job(&cat, &cfg)?;
                        session.run(&j, |_| true)
                    })()
                    .unwrap_or_else(|e| json!({"error":format!("{e:#}")}))
                };
                println!("{result}");
                std::io::stdout().flush()?;
            }
        }
        Cmd::Worker => unreachable!(),
    }
    Ok(())
}
fn tools() -> Value {
    let empty = json!({"type":"object","properties":{},"additionalProperties":false});
    let mut props = json!({});
    for k in ["width", "height", "steps", "seed", "frames", "fps"] {
        props[k] = json!({"type":"integer"})
    }
    for k in ["strength", "vram", "cfg"] {
        props[k] = json!({"type":"number"})
    }
    for k in ["format", "sampler", "scheduler"] {
        props[k] = json!({"type":"string"})
    }
    props["tile"] = json!({"type":"boolean"});
    props["sage"] = json!({"type":"boolean"});
    props["batched_cfg"] = json!({"type":"boolean"});
    props["loras"] = json!({"type":"array","items":{"type":"object","required":["name","weight"],"properties":{"name":{"type":"string"},"weight":{"type":"number"},"high":{"type":"boolean"}}}});
    json!({"tools":[
    {"name":"models","description":"List model IDs, missing components, defaults and current settings","inputSchema":empty},
    {"name":"loras","description":"List LoRA IDs relative to the shared models directory","inputSchema":empty},
    {"name":"release_memory","description":"Unload this session's GPU worker","inputSchema":empty},
    {"name":"generate","description":"Create or edit a local image or video. For editing supply input path. Mask white edits, black preserves. Region is [x,y,w,h] at output resolution. output is the destination file; output_dir is the destination folder for auto-named files. Image png/jpeg/webp, video mp4/webp/avif. Returns output path and seed.","inputSchema":{"type":"object","required":["model","prompt"],"additionalProperties":false,"properties":{
    "model":{"type":"string"},"prompt":{"type":"string"},"negative":{"type":"string"},"input":{"type":"string"},"mask":{"type":"string"},"region":{"type":"array","items":{"type":"integer"},"minItems":4,"maxItems":4},"output":{"type":"string"},"output_dir":{"type":"string"},"settings":{"type":"object","properties":props,"additionalProperties":false}
    }}}
    ]})
}
fn rpc(req: &Value, cat: &Catalog, cfg: &Config, session: &mut Session) -> Option<Value> {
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
                    "release_memory" => {
                        session.clear();
                        Ok(json!({"released":true}))
                    }
                    "generate" => {
                        let args = &req["params"]["arguments"];
                        let job = serde_json::from_value::<Request>(args.clone())?.job(cat, cfg)?;
                        session.run(&job, |_| true)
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
