//! CLI/MCP adapters for the same two local video filters used in the studio.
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
    /// Existing local video
    #[arg(short, long)]
    input: PathBuf,
    /// New H.264 MP4 file (otherwise auto-named in the output folder)
    #[arg(short, long, conflicts_with = "output_dir")]
    output: Option<PathBuf>,
    // CLI uses the global --output-dir; MCP supplies this per call.
    #[arg(skip)]
    output_dir: Option<PathBuf>,
    #[arg(skip)]
    #[serde(default)]
    pub(super) background: bool,
}

pub(super) struct VideoJob {
    filter: VideoFilter,
    root: PathBuf,
    cuda: PathBuf,
    input: PathBuf,
    pub(super) output: PathBuf,
    auto_name: bool,
}

impl VideoArgs {
    pub(super) fn job(&self, filter: VideoFilter, cfg: &Config) -> Result<VideoJob> {
        ensure!(
            self.output.is_none() || self.output_dir.is_none(),
            "Specify either output or output_dir"
        );
        let input = std::path::absolute(&self.input)?;
        ensure!(input.is_file(), "Input file not found: {}", input.display());
        ensure!(
            cfg.root.is_dir(),
            "Model folder not found: {}. Set the model folder in ImageWorker or use --root.",
            cfg.root.display()
        );
        let output = self.output.clone().unwrap_or_else(|| {
            self.output_dir
                .clone()
                .unwrap_or_else(|| cfg.output_dir())
                .join(format!("iw_{}-{}.mp4", file_stamp(), filter.suffix()))
        });
        let output = std::path::absolute(output)?;
        ensure!(
            output
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4")),
            "Video output must be a new .mp4 file"
        );
        let mut job = VideoJob {
            filter,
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
        // Handle Ctrl+C in the parent so run_filter can reap its hidden CUDA
        // worker and FFmpeg processes and drop the unfinished temporary MP4.
        static STOP: AtomicBool = AtomicBool::new(false);
        unsafe extern "system" fn on_signal(event: u32) -> i32 {
            if matches!(event, CTRL_C_EVENT | CTRL_BREAK_EVENT) {
                STOP.store(true, Ordering::Relaxed);
                1
            } else {
                0
            }
        }
        let job = self.job(filter, cfg)?;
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
        let info = self.filter.run(
            &self.root,
            &self.cuda,
            &self.input,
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
            background: false,
        };
        let mut job = args.job(VideoFilter::Upscale, &cfg)?;
        let first = job.output.clone();
        job.reserve_output(&[first.clone()])?;
        assert_ne!(job.output, first);
        assert_eq!(job.output.extension().unwrap(), "mp4");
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
}
