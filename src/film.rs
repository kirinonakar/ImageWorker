use anyhow::{Context, Result, ensure};
use std::{
    io::{BufRead, BufReader, Read, Seek},
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::Duration,
};

pub fn is_video(path: &Path) -> bool {
    path.extension()
        .and_then(|x| x.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "mp4"
                    | "mkv"
                    | "mov"
                    | "avi"
                    | "webm"
                    | "m4v"
                    | "flv"
                    | "wmv"
                    | "ts"
                    | "mts"
                    | "m2ts"
                    | "mpg"
                    | "mpeg"
            )
        })
}

fn python() -> PathBuf {
    if let Some(path) = std::env::var_os("IW_FILM_PYTHON") {
        return path.into();
    }
    let portable = PathBuf::from(r"D:\ComfyUI_windows_portable\python_embeded\python.exe");
    if portable.is_file() {
        portable
    } else {
        "python.exe".into()
    }
}

pub fn interpolate(
    root: &Path,
    input: &Path,
    output: &Path,
    stop: &AtomicBool,
    progress: impl Fn(String) -> bool + Send,
) -> Result<()> {
    let weights = ["etcs", "vfi", "film", "checkpoints/film", ""]
        .into_iter()
        .map(|dir| root.join(dir).join("film_net_fp32.pt"))
        .find(|p| p.is_file())
        .context("FILM: missing models/etcs/film_net_fp32.pt")?;
    let dir = output.parent().context("Missing output directory")?;
    std::fs::create_dir_all(dir)?;
    let tmp = tempfile::Builder::new()
        .suffix(".mp4")
        .tempfile_in(dir)?
        .into_temp_path();
    let mut errors = tempfile::tempfile()?;
    let mut child = Command::new(python())
        .creation_flags(0x08000000)
        .args(["-I", "-X", "utf8", "-c", include_str!("film.py")])
        .arg(input)
        .arg(&tmp)
        .arg(weights)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(errors.try_clone()?)
        .spawn()
        .context("FILM: set IW_FILM_PYTHON to Python with PyTorch")?;
    let stdout = child.stdout.take().unwrap();
    let status = thread::scope(|scope| {
        scope.spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if !progress(line) {
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
            }
        });
        loop {
            if stop.load(Ordering::Relaxed) {
                drop(child.stdin.take());
            }
            if let Some(status) = child.try_wait()? {
                break std::io::Result::Ok(status);
            }
            thread::sleep(Duration::from_millis(100));
        }
    })?;
    ensure!(!stop.load(Ordering::Relaxed), "FILM cancelled");
    if !status.success() {
        errors.rewind()?;
        let mut log = String::new();
        errors.read_to_string(&mut log)?;
        anyhow::bail!("FILM: {}", log.lines().last().unwrap_or("Worker failed"));
    }
    tmp.persist_noclobber(output)?;
    Ok(())
}
