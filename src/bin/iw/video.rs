//! CLI/MCP adapters for the local video filters used in the studio.
use anyhow::{Result, ensure};
use imageworker::{Config, file_stamp, film::VideoFilter, unique_path_avoiding};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};
use windows_sys::Win32::System::Console::{CTRL_BREAK_EVENT, CTRL_C_EVENT, SetConsoleCtrlHandler};

#[derive(clap::Args, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct VideoArgs {
    /// Existing local video or animated GIF, WebP or AVIF
    #[arg(short, long)]
    pub(super) input: PathBuf,
    /// Video output format (mp4, webp, avif, gif). Must match --output when supplied.
    #[arg(long)]
    format: Option<String>,
    /// New MP4, animated WebP, AVIF or GIF file (otherwise auto-named in the output folder)
    #[arg(short, long, conflicts_with = "output_dir")]
    output: Option<PathBuf>,
    /// Video upscaler ID (default kandinsky-vsr); video-upscale only
    #[arg(short, long)]
    model: Option<String>,
    /// Per-frame upscale factor (0 = native); Kandinsky VSR is fixed at 2x
    #[arg(long)]
    scale: Option<f32>,
    // CLI uses the global --output-dir; MCP supplies this per call.
    #[arg(skip)]
    output_dir: Option<PathBuf>,
    #[arg(skip)]
    #[serde(default)]
    pub(super) background: Option<bool>,
}

#[derive(clap::Args, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct MergeArgs {
    /// Videos in playback order
    #[arg(short = 'i', long = "input", alias = "inputs", num_args = 1.., required = true)]
    inputs: Vec<PathBuf>,
    #[arg(short, long, conflicts_with = "output_dir")]
    output: Option<PathBuf>,
    #[arg(skip)]
    output_dir: Option<PathBuf>,
    #[arg(skip)]
    background: Option<bool>,
}

#[derive(clap::Args, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CutArgs {
    #[arg(short, long)]
    input: PathBuf,
    /// Start time in seconds
    #[arg(long, alias = "a")]
    start: f64,
    /// End time in seconds
    #[arg(long, alias = "b")]
    end: f64,
    #[arg(short, long, conflicts_with = "output_dir")]
    output: Option<PathBuf>,
    #[arg(skip)]
    output_dir: Option<PathBuf>,
    #[arg(skip)]
    background: Option<bool>,
}

pub(super) enum Edit {
    Merge(MergeArgs),
    Cut(CutArgs),
}

enum Operation {
    Filter(VideoFilter),
    Merge(Vec<VideoInput>),
    Cut(f64, f64),
}

impl Edit {
    pub(super) fn job(self, cfg: &Config, shared: Option<&super::Shared>) -> Result<(VideoJob, bool)> {
        let mut chained = false;
        let mut resolve = |path: PathBuf| -> Result<VideoInput> {
            if let Some(server) = shared
                && let Some(id) = path.to_str()
                && id.strip_prefix("job").is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            {
                chained = true;
                return server.video_input(id);
            }
            let input = VideoInput::File(std::path::absolute(path)?);
            input.resolve()?;
            Ok(input)
        };
        let (input, operation, suffix, output, dir, background) = match self {
            Self::Merge(args) => {
                ensure!(args.inputs.len() >= 2, "Select at least two videos");
                let mut paths = args.inputs.into_iter();
                let first = resolve(paths.next().unwrap())?;
                let others = paths.map(resolve).collect::<Result<Vec<_>>>()?;
                (first, Operation::Merge(others), "merge", args.output, args.output_dir, args.background)
            }
            Self::Cut(args) => {
                ensure!(args.start >= 0. && args.start < args.end && args.end.is_finite(), "Expected 0 <= start < end");
                (resolve(args.input)?, Operation::Cut(args.start, args.end), "cut", args.output, args.output_dir, args.background)
            }
        };
        ensure!(output.is_none() || dir.is_none(), "Specify either output or output_dir");
        let auto_name = output.is_none();
        let output = output.unwrap_or_else(|| dir.unwrap_or_else(|| cfg.output_dir())
            .join(format!("iw_{}-{suffix}.mp4", file_stamp())));
        ensure!(output.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("mp4")), "Expected .mp4 output");
        let mut job = VideoJob {
            operation, root: cfg.root.clone(), cuda: cfg.cuda.clone(), input,
            output: std::path::absolute(output)?, auto_name,
        };
        job.reserve_output(&[])?;
        Ok((job, background.unwrap_or(chained)))
    }
}

pub(super) struct VideoJob {
    operation: Operation,
    root: PathBuf,
    cuda: PathBuf,
    pub(super) input: VideoInput,
    pub(super) output: PathBuf,
    auto_name: bool,
}

pub(super) enum VideoInput {
    File(PathBuf),
    Job(String, super::VideoOutcome),
}

impl VideoInput {
    pub(super) fn resolve(&self) -> Result<&std::path::Path> {
        let path = match self {
            Self::File(path) => path,
            Self::Job(id, outcome) => match outcome.get() {
                Some(Ok(path)) => path,
                Some(Err(status)) => anyhow::bail!("Input job {id} ended with status {status}"),
                None => anyhow::bail!("Input job {id} has not finished"),
            },
        };
        ensure!(path.is_file(), "Input file not found: {}", path.display());
        Ok(path)
    }
}

/// IDs accepted by the video upscaler, unlike the image catalog which also
/// contains diffusion upscalers not suitable for a per-frame stream.
pub(super) fn video_upscalers(cat: &imageworker::Catalog) -> Vec<&str> {
    std::iter::once("kandinsky-vsr")
        .chain(cat.upscalers.iter().filter(|(_, model)| model.video()).map(|(id, _)| id.as_str()))
        .collect()
}

impl VideoArgs {
    pub(super) fn job(&self, filter: VideoFilter, cfg: &Config) -> Result<VideoJob> {
        self.with_input(
            filter,
            cfg,
            VideoInput::File(std::path::absolute(&self.input)?),
        )
    }

    pub(super) fn with_input(
        &self,
        filter: VideoFilter,
        cfg: &Config,
        input: VideoInput,
    ) -> Result<VideoJob> {
        ensure!(
            self.output.is_none() || self.output_dir.is_none(),
            "Specify either output or output_dir"
        );
        if matches!(input, VideoInput::File(_)) {
            input.resolve()?;
        }
        ensure!(
            cfg.root.is_dir(),
            "Model folder not found: {}. Set the model folder in ImageWorker or use --root.",
            cfg.root.display()
        );
        let filter = match filter {
            VideoFilter::Interpolate => {
                ensure!(self.model.is_none() && self.scale.is_none(), "model and scale are only supported by video-upscale");
                VideoFilter::Interpolate
            }
            VideoFilter::Upscale => {
                let id = self.model.as_deref().unwrap_or("kandinsky-vsr");
                let scale = self.scale.unwrap_or(0.0);
                ensure!((0.0..=8.0).contains(&scale), "Upscale scale must be between 0 and 8");
                if id.eq_ignore_ascii_case("kandinsky-vsr") {
                    ensure!(scale == 0.0 || scale == 2.0, "Kandinsky VSR supports only 2x scaling");
                    VideoFilter::Upscale
                } else {
                    let cat = cfg.catalog()?;
                    let model = cat.upscaler(id)?;
                    ensure!(model.video(), "Video upscaling requires an ESRGAN/SRVGG/MoSR/DAT/HAT model or kandinsky-vsr");
                    VideoFilter::Esrgan { path: model.path.clone(), scale }
                }
            }
            other => other,
        };
        let requested = self.format.as_deref().map(|f| {
            imageworker::media::video_format(f).ok_or_else(|| anyhow::anyhow!("Expected mp4, webp, avif or gif"))
        }).transpose()?;
        let output = if let Some(path) = &self.output {
            let extension = path.extension().and_then(|ext| ext.to_str())
                .and_then(imageworker::media::video_format)
                .ok_or_else(|| anyhow::anyhow!("Video output must be a new .mp4, .webp, .avif or .gif file"))?;
            ensure!(requested.is_none_or(|f| f == extension), "Video format and output extension disagree");
            path.clone()
        } else {
            let format = requested.or_else(|| imageworker::media::video_format(&cfg.video_format)).unwrap_or("mp4");
            self.output_dir.clone().unwrap_or_else(|| cfg.output_dir())
                .join(format!("iw_{}-{}.{format}", file_stamp(), filter.suffix()))
        };
        let output = std::path::absolute(output)?;
        let mut job = VideoJob {
            operation: Operation::Filter(filter),
            root: cfg.root.clone(),
            cuda: cfg.cuda.clone(),
            input,
            output,
            auto_name: self.output.is_none(),
        };
        job.reserve_output(&[])?;
        Ok(job)
    }

    pub(super) fn run_cli(&self, filter: VideoFilter, cfg: &Config) -> Result<()> {
        self.job(filter, cfg)?.run_cli()
    }
}

impl VideoJob {
    pub(super) fn needs_gpu(&self) -> bool {
        matches!(self.operation, Operation::Filter(_))
    }

    pub(super) fn run_cli(self) -> Result<()> {
        // Handle Ctrl+C in the parent so run_filter can reap its hidden CUDA
        // worker and FFmpeg processes and drop the unfinished temporary video.
        static STOP: AtomicBool = AtomicBool::new(false);
        unsafe extern "system" fn on_signal(event: u32) -> i32 {
            if matches!(event, CTRL_C_EVENT | CTRL_BREAK_EVENT) {
                STOP.store(true, Ordering::Relaxed);
                1
            } else {
                0
            }
        }
        let job = self;
        // A noninteractive caller without a console can still run the filter.
        let installed = unsafe { SetConsoleCtrlHandler(Some(on_signal), 1) != 0 };
        let result = job.run(&STOP, |s| {
            eprintln!("{s}");
            true
        });
        if installed {
            unsafe {
                SetConsoleCtrlHandler(Some(on_signal), 0);
            }
        }
        println!("{}", result?);
        Ok(())
    }
}

impl VideoJob {
    pub(super) fn reserve_output(&mut self, taken: &[PathBuf]) -> Result<()> {
        if self.auto_name {
            self.output = unique_path_avoiding(self.output.clone(), taken);
        } else {
            ensure!(
                !self.output.exists(),
                "File already exists: {}",
                self.output.display()
            );
            ensure!(
                !taken
                    .iter()
                    .any(|p| p.as_os_str().eq_ignore_ascii_case(self.output.as_os_str())),
                "Output reserved by another job: {}",
                self.output.display()
            );
        }
        Ok(())
    }

    pub(super) fn run(
        &self,
        stop: &AtomicBool,
        mut progress: impl FnMut(&str) -> bool + Send,
    ) -> Result<Value> {
        let start = Instant::now();
        let input = self.input.resolve()?;
        let filter = match &self.operation {
            Operation::Merge(rest) => {
                let mut paths = vec![input.to_owned()];
                for item in rest { paths.push(item.resolve()?.to_owned()); }
                imageworker::film::merge_videos(&paths, &self.output, stop)?;
                return Ok(json!({"path":self.output,"seconds":start.elapsed().as_secs_f64()}));
            }
            Operation::Cut(a,b) => {
                imageworker::film::cut_video(input, *a, *b, &self.output, stop)?;
                return Ok(json!({"path":self.output,"seconds":start.elapsed().as_secs_f64()}));
            }
            Operation::Filter(filter) => filter,
        };
        let info = filter.clone().run(
            &self.root,
            &self.cuda,
            input,
            &self.output,
            stop,
            |s| progress(&s),
        )?;
        Ok(json!({
            "path": self.output,
            "width": info.width,
            "height": info.height,
            "frame_rate": info.frame_rate,
            "seconds": start.elapsed().as_secs_f64()
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_outputs_are_unique_and_explicit_names_are_never_changed() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().to_owned();
        let cfg = Config {
            root: root.clone(),
            output: root.clone(),
            ..Config::default()
        };
        let input = root.join("source.mp4");
        std::fs::write(&input, [])?;
        let mut args = VideoArgs {
            input: input.clone(),
            output_dir: None,
            output: None,
            format: None,
            model: None,
            scale: None,
            background: None,
        };
        let mut job = args.job(VideoFilter::Upscale, &cfg)?;
        let first = job.output.clone();
        job.reserve_output(&[first.clone()])?;
        assert_ne!(job.output, first);
        assert_eq!(job.output.extension().unwrap(), "mp4");
        args.format = Some("webp".into());
        assert_eq!(args.job(VideoFilter::Upscale, &cfg)?.output.extension().unwrap(), "webp");
        args.output = Some(root.join("smooth.AVIF"));
        assert!(args.job(VideoFilter::Interpolate, &cfg).is_err());
        args.format = None;
        assert!(args.job(VideoFilter::Interpolate, &cfg).is_ok());
        args.output = Some(input);
        assert!(args.job(VideoFilter::Interpolate, &cfg).is_err());
        args.output = Some(root.join("wrong.webm"));
        assert!(args.job(VideoFilter::Interpolate, &cfg).is_err());
        args.output = Some(first.clone());
        let mut explicit = args.job(VideoFilter::Interpolate, &cfg)?;
        assert!(explicit.reserve_output(&[first]).is_err());
        args.output_dir = Some(root);
        assert!(args.job(VideoFilter::Interpolate, &cfg).is_err());
        Ok(())
    }

    #[test]
    fn video_model_options_and_native_scale_are_validated() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let folder = root.join("upscale_models");
        std::fs::create_dir(&folder)?;
        let esrgan = folder.join("test.pth");
        std::fs::write(&esrgan, [])?;
        // Catalog detects pth by extension and diffusion models by header/name.
        let cfg = Config { root: root.into(), output: root.into(), ..Default::default() };
        let input = root.join("source.mkv");
        std::fs::write(&input, [])?;
        let cat = cfg.catalog()?;
        let models = video_upscalers(&cat);
        assert_eq!(models, ["kandinsky-vsr", "upscale_models/test.pth"]);
        let mut args = VideoArgs {
            input,
            output: None,
            format: None,
            model: None,
            scale: None,
            output_dir: None,
            background: None,
        };
        assert!(matches!(
            args.job(VideoFilter::Upscale, &cfg)?.operation,
            Operation::Filter(VideoFilter::Upscale)
        ));
        args.scale = Some(4.);
        assert!(args.job(VideoFilter::Upscale, &cfg).is_err());
        args.model = Some("upscale_models/test.pth".into());
        let Operation::Filter(VideoFilter::Esrgan { path, scale }) = args.job(VideoFilter::Upscale, &cfg)?.operation else {
            anyhow::bail!("ESRGAN was not resolved")
        };
        assert_eq!(path, std::path::absolute(esrgan)?);
        assert_eq!(scale, 4.);
        args.scale = Some(f32::NAN);
        assert!(args.job(VideoFilter::Upscale, &cfg).is_err());
        args.scale = None;
        assert!(args.job(VideoFilter::Interpolate, &cfg).is_err());
        Ok(())
    }
}
