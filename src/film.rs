use anyhow::{Context, Result, ensure};
use std::{
    io::{BufRead, BufReader, Read, Seek},
    os::windows::process::CommandExt,
    path::Path,
    process::{Child, Command, Stdio},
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

pub fn worker(weights: &Path, width: i32, height: i32) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    let path: Vec<u16> = weights.as_os_str().encode_wide().chain([0]).collect();
    let dll = std::env::current_exe()?.with_file_name("stable-diffusion.dll");
    // The DLL reads stdin and writes stdout only in this dedicated process.
    unsafe {
        let lib =
            libloading::Library::new(dll).context("Cannot load stable-diffusion.dll or CUDA")?;
        let filter =
            lib.get::<unsafe extern "C" fn(*const u16, i32, i32) -> i32>(b"sd_film_filter")?;
        ensure!(filter(path.as_ptr(), width, height) == 0, "FILM failed");
    }
    Ok(())
}

struct Video {
    width: u32,
    height: u32,
    rate: String,
    total: u64,
}

fn probe(input: &Path) -> Result<Video> {
    let info = Command::new("ffprobe")
        .creation_flags(0x08000000)
        .args([
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-show_streams",
            "-of",
            "json",
        ])
        .arg(input)
        .output()
        .context("FILM requires ffprobe on PATH")?;
    ensure!(
        info.status.success(),
        "ffprobe: {}",
        String::from_utf8_lossy(&info.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&info.stdout)?;
    let video = &json["streams"][0];
    let mut width = video["width"].as_u64().context("No video stream")?;
    let mut height = video["height"].as_u64().context("Missing video height")?;
    ensure!(
        (1..=8192).contains(&width) && (1..=8192).contains(&height),
        "Unsupported FILM dimensions"
    );
    for entry in video["side_data_list"].as_array().into_iter().flatten() {
        if entry["rotation"].as_i64().unwrap_or(0).rem_euclid(180) == 90 {
            std::mem::swap(&mut width, &mut height);
        }
    }
    let rate = ["avg_frame_rate", "r_frame_rate"]
        .into_iter()
        .find_map(|key| {
            let (n, d) = video[key].as_str()?.split_once('/')?;
            let (n, d) = (n.parse::<u32>().ok()?, d.parse::<u32>().ok()?);
            (n > 0 && d > 0).then(|| format!("{}/{d}", u64::from(n) * 2))
        })
        .context("Invalid video frame rate")?;
    Ok(Video {
        width: width as u32,
        height: height as u32,
        rate,
        total: video["nb_frames"]
            .as_str()
            .and_then(|n| n.parse().ok())
            .unwrap_or(0),
    })
}

// Keep the pipes bounded. Dropping the pipeline on any error or cancellation
// reaps every child before the temporary MP4 is removed.
struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub fn capture_last_frame(input: &Path, output: &Path, stop: &AtomicBool) -> Result<()> {
    let dir = output.parent().context("Missing output directory")?;
    std::fs::create_dir_all(dir)?;
    // Decode through EOF in presentation order. Retry from the beginning if
    // seeking near EOF fails or lands beyond the video in a longer audio track.
    for seek in [true, false] {
        let tmp = tempfile::Builder::new()
            .suffix(".png")
            .tempfile_in(dir)?
            .into_temp_path();
        let mut cmd = Command::new("ffmpeg");
        cmd.creation_flags(0x08000000)
            .args(["-nostdin", "-v", "error", "-xerror", "-y"]);
        if seek {
            cmd.args(["-sseof", "-1"]);
        }
        let mut child = Process(
            cmd.arg("-i")
                .arg(input)
                .args(["-map", "0:V:0", "-fps_mode", "passthrough", "-update", "1"])
                .arg(&tmp)
                .spawn()
                .context(crate::tr!(
                    "FFmpeg가 PATH에 필요합니다",
                    "FFmpeg must be on PATH"
                ))?,
        );
        let status = loop {
            ensure!(!stop.load(Ordering::Relaxed), "Cancelled");
            if let Some(status) = child.0.try_wait()? {
                break status;
            }
            thread::sleep(Duration::from_millis(25));
        };
        if status.success() && tmp.metadata()?.len() > 0 {
            tmp.persist_noclobber(output)?;
            return Ok(());
        }
    }
    anyhow::bail!(crate::tr!(
        "마지막 프레임을 읽지 못했습니다",
        "Could not decode the last frame"
    ))
}

pub fn find_weights(root: &Path) -> Result<std::path::PathBuf> {
    const NAME: &str = "film_net_fp32.pt";
    // Prefer the usual locations when several model collections are present.
    for dir in ["etcs", "vfi", "film", "checkpoints/film", ""] {
        let path = root.join(dir).join(NAME);
        if path.is_file() {
            return Ok(path);
        }
    }
    walkdir::WalkDir::new(root)
        .sort_by_file_name()
        .into_iter()
        .filter_map(Result::ok)
        .find(|e| e.file_type().is_file() && e.file_name().eq_ignore_ascii_case(NAME))
        .map(|e| e.into_path())
        .with_context(|| {
            crate::tr!(
                "모델 폴더에서 film_net_fp32.pt를 찾지 못했습니다: {}",
                "Missing film_net_fp32.pt under {}",
                root.display()
            )
        })
}
pub fn interpolate(
    exe: &Path,
    root: &Path,
    cuda: &Path,
    input: &Path,
    output: &Path,
    stop: &AtomicBool,
    progress: impl Fn(String) -> bool + Send,
) -> Result<()> {
    let weights = find_weights(root)?;
    let Video {
        width,
        height,
        rate,
        total,
    } = probe(input)?;
    let dir = output.parent().context("Missing output directory")?;
    std::fs::create_dir_all(dir)?;
    let tmp = tempfile::Builder::new()
        .suffix(".mp4")
        .tempfile_in(dir)?
        .into_temp_path();
    let mut errors = tempfile::tempfile()?;
    let ffmpeg = || -> Result<Command> {
        let mut cmd = Command::new("ffmpeg");
        cmd.creation_flags(0x08000000)
            .args(["-nostdin", "-v", "error", "-xerror"])
            .stderr(errors.try_clone()?);
        Ok(cmd)
    };
    let mut decoder = Process(
        ffmpeg()?
            .arg("-i")
            .arg(input)
            .args([
                "-map",
                "0:V:0",
                "-fps_mode",
                "passthrough",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .context("FILM decoder")?,
    );
    let cuda = if cuda.as_os_str().is_empty() {
        Path::new(crate::session::DEFAULT_CUDA)
    } else {
        cuda
    };
    let mut paths = vec![cuda.to_owned()];
    paths.extend(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    ));
    let mut filter = Process(
        Command::new(exe)
            .creation_flags(0x08000000)
            .env("PATH", std::env::join_paths(paths)?)
            .arg("film-worker")
            .arg(weights)
            .arg(width.to_string())
            .arg(height.to_string())
            .stdin(decoder.0.stdout.take().unwrap())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("FILM CUDA worker")?,
    );
    let pix = if (width | height) % 2 == 0 {
        "yuv420p"
    } else {
        "yuv444p"
    };
    let encoder = Process(
        ffmpeg()?
            .args([
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                &format!("{width}x{height}"),
                "-framerate",
                &rate,
                "-i",
                "pipe:0",
                "-i",
            ])
            .arg(input)
            .args([
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-pix_fmt",
                pix,
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
            ])
            .arg(&tmp)
            .stdin(filter.0.stdout.take().unwrap())
            .stdout(Stdio::null())
            .spawn()
            .context("FILM encoder")?,
    );
    let stderr = filter.0.stderr.take().unwrap();
    let ok = thread::scope(|scope| -> Result<bool> {
        let log = scope.spawn(move || {
            let mut diagnostic = String::new();
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if let Some(frame) = line.strip_prefix("frame ") {
                    if !progress(format!("film {frame} {total}")) {
                        stop.store(true, Ordering::Relaxed);
                        break;
                    }
                } else if diagnostic.len() < 4096 {
                    diagnostic.push_str(&line);
                    diagnostic.push('\n');
                }
            }
            diagnostic
        });
        // Own processes inside the scope so a cancelled worker closes stderr
        // before the reader thread is joined.
        let mut pipeline = [decoder, filter, encoder];
        loop {
            ensure!(!stop.load(Ordering::Relaxed), "FILM cancelled");
            let mut complete = true;
            for child in &mut pipeline {
                match child.0.try_wait()? {
                    Some(status) if !status.success() => {
                        for child in &mut pipeline {
                            let _ = child.0.kill();
                        }
                        let message = log.join().unwrap_or_default();
                        errors.rewind()?;
                        let mut detail = String::new();
                        errors.by_ref().take(2048).read_to_string(&mut detail)?;
                        anyhow::bail!("FILM ({status}): {message}{detail}");
                    }
                    None => complete = false,
                    _ => {}
                }
            }
            if complete {
                log.join()
                    .map_err(|_| anyhow::anyhow!("FILM progress failed"))?;
                return Ok(!stop.load(Ordering::Relaxed));
            }
            thread::sleep(Duration::from_millis(50));
        }
    })?;
    ensure!(ok, "FILM cancelled");
    tmp.persist_noclobber(output)?;
    Ok(())
}
