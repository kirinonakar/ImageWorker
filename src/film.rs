use crate::media::animation::{Animation, animated};
use anyhow::{Context, Result, ensure};
use std::{
    io::{BufRead, BufReader, Read, Seek},
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{atomic::{AtomicBool, Ordering}, mpsc},
    thread,
    time::Duration,
};

mod merge;
pub use merge::{cut_video, merge_videos};

pub fn is_audio(path: &Path) -> bool {
    path.extension().and_then(|s| s.to_str()).is_some_and(|ext| matches!(
        ext.to_ascii_lowercase().as_str(),
        "wav" | "mp3" | "flac" | "m4a" | "aac" | "ogg" | "oga" | "opus" | "wma" | "aif" | "aiff" | "ac3"
    ))
}

pub fn is_video(path: &Path) -> bool {
    animated(path) || path.extension()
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

pub const FILM_BYTES: u64 = 137_905_674;
pub const FILM_SHA256: &str = "10aadc0d25ad586e3af7dd7703f75ec1186fbfe2e11c0d219d30ecfe2db10aa3";

pub const SINTEL_FILE: &str = "etcs/flowformer_sintel_fp32.safetensors";
pub const SINTEL_BYTES: u64 = 64_932_100;
pub const SINTEL_SHA256: &str = "09beaae9b20b924881da175993d0e59535e88beec87363c3a1164184bb914310";

pub const GIMM_FILE: &str = "etcs/gimmvfi_f_arb_lpips_fp32.safetensors";
pub const GIMM_BYTES: u64 = 122_632_368;
pub const GIMM_SHA256: &str = "d4da52e7eb636987e0b11c7697bcd35ac4d2172d0227df425e23c1db740fce52";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Vfi {
    #[default]
    Film,
    Gimm,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FlowFormer {
    Embedded,
    #[default]
    Sintel,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum GimmRate {
    #[default]
    #[serde(rename = "2x")]
    Double,
    #[serde(rename = "60fps")]
    Fps60,
}

impl GimmRate {
    pub fn label(self) -> &'static str {
        match self {
            Self::Double => "2×",
            Self::Fps60 => "60 fps",
        }
    }
}

impl Vfi {
    pub fn name(self) -> &'static str {
        match self {
            Self::Film => "FILM",
            Self::Gimm => "GIMM",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Film => FILM_FILE,
            Self::Gimm => GIMM_FILE,
        }
    }
}

fn verified_checkpoint(path: &Path, name: &str, size: u64, hash: &str) -> Result<Vec<u8>> {
    use sha2::{Digest, Sha256};
    ensure!(path.metadata()?.len() == size, "Invalid {name} checkpoint size: {}", path.display());
    let data = std::fs::read(path)?;
    let digest: String = Sha256::digest(&data).iter().map(|b| format!("{b:02x}")).collect();
    ensure!(digest == hash, "Unexpected {name} checkpoint: {}", path.display());
    Ok(data)
}

pub fn gimm_worker(weights: &Path, sintel: Option<&Path>, width: i32, height: i32, interval: u64, step: u64) -> Result<()> {
    let data = verified_checkpoint(weights, "GIMM-F", GIMM_BYTES, GIMM_SHA256)?;
    let flow = sintel
        .map(|path| verified_checkpoint(path, "FlowFormer Sintel", SINTEL_BYTES, SINTEL_SHA256))
        .transpose()?;
    let (ptr, len) = flow.as_ref().map_or((std::ptr::null(), 0), |v| (v.as_ptr(), v.len()));
    let lib = crate::upscale::sr_library()?;
    type Filter = unsafe extern "C" fn(*const u8, usize, *const u8, usize, i32, i32, u64, u64) -> i32;
    let filter = unsafe { lib.get::<Filter>(b"gimm_timed_filter")? };
    let status = unsafe {
        filter(data.as_ptr(), data.len(), ptr, len, width, height, interval, step)
    };
    ensure!(status == 0, "GIMM failed");
    Ok(())
}

pub fn worker(weights: &Path, width: i32, height: i32) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    if std::env::var("IW_FILM_CUDNN").as_deref() != Ok("0") {
        match accelerated_worker(weights, width, height) {
            Ok(0) => return Ok(()),
            Ok(1) => anyhow::bail!("FILM failed after starting the video stream"),
            Ok(_) => eprintln!("FILM CUDA initialization failed, using GGML"),
            Err(err) => eprintln!("Using GGML FILM: {err:#}"),
        }
    }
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

// The optional DLL may decline before reading stdin. Once it consumes a
// frame, errors must abort the job rather than silently dropping frames.
fn accelerated_worker(weights: &Path, width: i32, height: i32) -> Result<i32> {
    ensure!((1..=8192).contains(&width) && (1..=8192).contains(&height), "Invalid FILM dimensions");
    let pixels = (width as u64).next_multiple_of(64) * (height as u64).next_multiple_of(64);
    let free = crate::sysmon::available_vram().unwrap_or_default();
    ensure!(pixels <= 4_194_304 && free >= (2 << 30) + pixels * 3072, "Insufficient FILM workspace");
    let lib = crate::upscale::sr_library()?;
    type Filter = unsafe extern "C" fn(*const u8, usize, i32, i32) -> i32;
    let filter = unsafe { lib.get::<Filter>(b"film_filter")? };
    let data = verified_checkpoint(weights, "FILM", FILM_BYTES, FILM_SHA256)?;
    Ok(unsafe { filter(data.as_ptr(), data.len(), width, height) })
}

struct Video {
    width: u32,
    height: u32,
    timing: (String, u64, u64),
    total: u64,
    estimated: bool,
    color: crate::media::video_color::SdrColor,
}

// MPEG-PS, TS and MKV often omit nb_frames. Bound the extra decoding
// pass so a long clip can start promptly, and reap ffprobe on cancellation.
pub fn count_frames(input: &Path, stop: &AtomicBool) -> Option<u64> {
    let mut child = Process(
        Command::new("ffprobe")
            .creation_flags(0x08000000)
            .args(["-v", "error", "-select_streams", "V:0", "-count_frames",
                   "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1"])
            .arg(input)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn().ok()?,
    );
    let start = std::time::Instant::now();
    while !stop.load(Ordering::Relaxed) && start.elapsed() < Duration::from_secs(2) {
        if let Some(status) = child.0.try_wait().ok()? {
            if !status.success() { return None; }
            let mut text = String::new();
            child.0.stdout.take()?.read_to_string(&mut text).ok()?;
            return text.trim().parse().ok().filter(|&n| n > 0);
        }
        thread::sleep(Duration::from_millis(20));
    }
    None
}

fn estimate_frames(json: &serde_json::Value, fps: f64) -> u64 {
    [&json["streams"][0]["duration"], &json["format"]["duration"]]
        .into_iter()
        .filter_map(|v| v.as_str()?.parse::<f64>().ok())
        .map(|seconds| (seconds * fps).round())
        .find(|n| (1.0..=f64::from(u32::MAX)).contains(n))
        .unwrap_or_default() as u64
}

// The GIMM worker advances by "step" ticks per output frame. One source
// interval is "interval" ticks, so fractional rates never accumulate drift.
fn timing(n: u64, d: u64, mode: Option<GimmRate>) -> (String, u64, u64) {
    match mode {
        None => (format!("{n}/{d}"), 1, 1),
        Some(GimmRate::Double) => (format!("{}/{d}", 2 * n), 2, 1),
        Some(GimmRate::Fps60) => ("60/1".into(), 60 * d, n),
    }
}

fn probe(input: &Path, mode: Option<GimmRate>, stop: &AtomicBool) -> Result<Video> {
    let info = Command::new("ffprobe")
        .creation_flags(0x08000000)
        .args([
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-show_streams",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
        ])
        .arg(input)
        .output()
        .context("Video processing requires ffprobe on PATH")?;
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
        "Unsupported video dimensions"
    );
    for entry in video["side_data_list"].as_array().into_iter().flatten() {
        if entry["rotation"].as_i64().unwrap_or(0).rem_euclid(180) == 90 {
            std::mem::swap(&mut width, &mut height);
        }
    }
    let (n, d) = ["avg_frame_rate", "r_frame_rate"]
        .into_iter()
        .find_map(|key| {
            let (n, d) = video[key].as_str()?.split_once('/')?;
            let (n, d) = (n.parse::<u32>().ok()?, d.parse::<u32>().ok()?);
            (n > 0 && d > 0).then_some((n, d))
        })
        .context("Invalid video frame rate")?;
    // Progress counts input frames regardless of the output rate.
    let exact = video["nb_frames"].as_str()
        .and_then(|n| n.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .or_else(|| count_frames(input, stop));
    ensure!(!stop.load(Ordering::Relaxed), "Video processing cancelled");
    let total = exact.unwrap_or_else(|| estimate_frames(&json, f64::from(n) / f64::from(d)));
    Ok(Video {
        width: width as u32,
        height: height as u32,
        timing: timing(n.into(), d.into(), mode),
        color: crate::media::video_color::SdrColor::from_stream(video)?,
        total,
        estimated: exact.is_none() && total > 0,
    })
}

// Keep the pipes bounded. Dropping the pipeline on any error or cancellation
// reaps every child before the temporary video is removed.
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
    if animated(input) {
        let clip = Animation::open(input, u32::MAX)?;
        for (i, frame) in (clip.frames)().take(clip.count).enumerate() {
            ensure!(!stop.load(Ordering::Relaxed), "Cancelled");
            let (pixels, _) = frame?;
            if i + 1 == clip.count {
                return crate::media::save_image(output, "png", pixels);
            }
        }
        anyhow::bail!("Missing last animation frame");
    }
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

pub const FILM_FILE: &str = "etcs/film_net_fp32.pt";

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
#[derive(Debug, serde::Serialize)]
pub struct FilterOutput {
    pub width: u32,
    pub height: u32,
    /// Exact output rate, including fractional source rates.
    pub frame_rate: String,
}

#[derive(Clone, Debug)]
pub enum VideoFilter {
    Upscale,
    Interpolate,
    Esrgan { path: PathBuf, scale: f32 },
}

impl VideoFilter {
    pub fn suffix(&self, cfg: &crate::Config) -> &'static str {
        match self {
            Self::Upscale => "vsr2x",
            Self::Interpolate if cfg.interpolation_rate() == GimmRate::Fps60 => "gimm60fps",
            Self::Interpolate if cfg.vfi_model == Vfi::Gimm => "gimm2x",
            Self::Interpolate => "film2x",
            Self::Esrgan { .. } => "esrgan",
        }
    }

    pub fn run(
        self,
        cfg: &crate::Config,
        input: &Path,
        output: &Path,
        stop: &AtomicBool,
        progress: impl FnMut(String) -> bool + Send,
    ) -> Result<FilterOutput> {
        ensure!(!stop.load(Ordering::Relaxed), "Video processing cancelled");
        let exe = std::env::current_exe()?;
        match self {
            Self::Upscale => upscale(
                &exe.with_file_name("iw-vsr.exe"),
                cfg,
                input,
                output,
                stop,
                progress,
            ),
            Self::Esrgan { path, scale } => {
                ensure!((0.0..=8.0).contains(&scale), "Upscale scale must be between 0 and 8");
                ensure!(path.is_file(), "Upscale model not found: {}", path.display());
                let mut cmd = crate::cuda::command(&exe.with_file_name("iw.exe"), &cfg.cuda)?;
                cmd.arg("esrgan-worker").arg(path).arg(scale.to_string());
                run_filter(cmd, input, output, "esrgan", None, stop, progress)
            }
            Self::Interpolate => interpolate(
                &exe.with_file_name("iw.exe"),
                cfg,
                input,
                output,
                stop,
                progress,
            ),
        }
    }
}

pub fn interpolate(
    exe: &Path,
    cfg: &crate::Config,
    input: &Path,
    output: &Path,
    stop: &AtomicBool,
    progress: impl FnMut(String) -> bool + Send,
) -> Result<FilterOutput> {
    let model = cfg.vfi_model;
    let weights = cfg.package_path(model.key());
    ensure!(weights.is_file(), "Missing {} model: {}", model.name(), weights.display());
    let mut cmd = crate::cuda::command(exe, &cfg.cuda)?;
    let stage = match model {
        Vfi::Film => "film",
        Vfi::Gimm => "gimm",
    };
    cmd.arg(format!("{stage}-worker")).arg(weights);
    if model == Vfi::Gimm && cfg.gimm_flowformer == FlowFormer::Sintel {
        let sintel = cfg.package_path(SINTEL_FILE);
        ensure!(sintel.is_file(), "Missing GIMM FlowFormer Sintel model: {}", sintel.display());
        cmd.arg("--sintel").arg(sintel);
    }
    run_filter(cmd, input, output, stage, Some(cfg.interpolation_rate()), stop, progress)
}

pub const VSR_MODEL: &str = "Kandinsky-6.0-VSR-2.0-distilled2steps-Q8_0.gguf";
pub const VSR_VAE: &str = "vae/kandinsky6_vsr2_kvae_bf16.safetensors";
pub const VSR_LATENT: &str =
    "latent_upscale_models/kandinsky6_vsr2_latent_upscaler_x2_x4_bf16.safetensors";

pub fn vsr_key(folder: &str, name: &str) -> String {
    if folder.is_empty() { name.into() } else { format!("{folder}/{name}") }
}

pub const VSR_FILES: [(&str, &str, u64); 3] = [
    ("unet", VSR_MODEL, 1_517_321_824),
    ("", VSR_VAE, 3_477_800_286),
    ("", VSR_LATENT, 7_308_101_968),
];

pub fn upscale(
    exe: &Path,
    cfg: &crate::Config,
    input: &Path,
    output: &Path,
    stop: &AtomicBool,
    progress: impl FnMut(String) -> bool + Send,
) -> Result<FilterOutput> {
    let mut cmd = crate::cuda::command(exe, &cfg.cuda)?;
    // The native kernels expect the exact tensor layouts in the pinned release.
    // Reject partial downloads before mapping the weights in the worker.
    for (folder, name, size) in VSR_FILES {
        let path = cfg.package_path(&vsr_key(folder, name));
        let meta = path.metadata().with_context(|| {
            crate::tr!(
                "Kandinsky VSR 모델을 찾지 못했습니다: {}",
                "Missing Kandinsky VSR model: {}",
                path.display()
            )
        })?;
        ensure!(
            meta.is_file() && meta.len() == size,
            "{}",
            crate::tr!(
                "Kandinsky VSR 모델 파일 크기가 맞지 않습니다: {}",
                "Unexpected Kandinsky VSR model size: {}",
                path.display()
            )
        );
        cmd.arg(path);
    }
    run_filter(cmd, input, output, "vsr", None, stop, progress)
}

fn run_filter(
    mut cmd: Command,
    input: &Path,
    output: &Path,
    stage: &'static str,
    mode: Option<GimmRate>,
    stop: &AtomicBool,
    mut progress: impl FnMut(String) -> bool + Send,
) -> Result<FilterOutput> {
    let format = output.extension().and_then(|e| e.to_str())
        .and_then(crate::media::video_format)
        .context("Expected .mp4, .webp, .avif or .gif video output")?;
    let scale = if stage == "vsr" { 2 } else { 1 };

    let mut frames = None;
    let video = if animated(input) {
        let clip = Animation::open(input, u32::MAX)?;
        let info = clip.info;
        ensure!((1..=8192).contains(&info.width) && (1..=8192).contains(&info.height), "Unsupported animation dimensions");
        ensure!(info.duration > 0. && info.fps.is_finite(), "Invalid animation timing");
        frames = Some(clip.frames);
        Video {
            width: info.width,
            height: info.height,
            timing: match mode {
                Some(GimmRate::Fps60) => timing(clip.count as u64 * 1_000_000,
                    (f64::from(info.duration) * 1_000_000.).round().max(1.) as u64, mode),
                Some(GimmRate::Double) => (format!("{:.8}", info.fps * 2.), 2, 1),
                None => (format!("{:.8}", info.fps), 1, 1),
            },
            total: clip.count as u64,
            estimated: false,
            color: clip.color?,
        }
    } else {
        probe(input, mode, stop)?
    };
    let Video {
        width,
        height,
        timing: (rate, interval, step),
        total,
        estimated,
        color,
    } = video;
    if stage == "gimm" {
        cmd.arg("--interval").arg(interval.to_string()).arg("--step").arg(step.to_string());
    }
    let (out_w, out_h) = (width * scale, height * scale);
    if stage == "vsr" {
        let w = width.next_multiple_of(16).max(256);
        let h = height.next_multiple_of(16).max(256);
        ensure!(
            w * h <= 1920 * 1088,
            "{}",
            crate::tr!(
                "VSR 입력 크기는 16픽셀 정렬 후 최대 2.09 MP입니다 ({}×{})",
                "VSR input exceeds 2.09 MP after alignment ({}×{})",
                w,
                h
            )
        );
    }
    ensure!(
        out_w <= 8192 && out_h <= 8192,
        "Output too large: {out_w}×{out_h}"
    );
    let dir = output.parent().context("Missing output directory")?;
    std::fs::create_dir_all(dir)?;
    let tmp = tempfile::Builder::new()
        .suffix(&format!(".{format}"))
        .tempfile_in(dir)?
        .into_temp_path();
    let errors = tempfile::tempfile()?;
    let mut error_reader = errors.try_clone()?;
    let ffmpeg = || -> Result<Command> {
        let mut cmd = Command::new("ffmpeg");
        cmd.creation_flags(0x08000000)
            .args(["-nostdin", "-v", "error", "-xerror"])
            .stderr(errors.try_clone()?);
        Ok(cmd)
    };
    // Animated images have no audio. Feed one composited pass directly to the
    // worker so FFmpeg cannot substitute an AVIF cover or skip WebP frames.
    let animation = frames.is_some();
    let mut decoder = if animation {
        None
    } else {
        Some(Process(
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
                .context("Video decoder")?,
        ))
    };
    let mut filter = Process(
        cmd.creation_flags(0x08000000)
            .arg(width.to_string())
            .arg(height.to_string())
            .stdin(decoder.as_mut().map_or_else(Stdio::piped, |d| d.0.stdout.take().unwrap().into()))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("Video CUDA worker")?,
    );
    let stderr = filter.0.stderr.take().unwrap();
    let (size_tx, size_rx) = mpsc::channel();
    // ESRGAN determines its native scale from the loaded model, not its name.
    // Read size and phase events while still polling cancellation. The raw
    // decoder and worker pipes stay bounded if the encoder isn't started yet.
    let outcome = thread::scope(|scope| -> Result<(u32, u32)> {
        let log = scope.spawn(move || {
            let mut diagnostic = String::new();
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                let event = if let Some(frame) = line.strip_prefix("frame ") {
                    frame.parse::<u64>().ok().map(|n| {
                        if estimated {
                            // An underestimated duration must not report completion early.
                            let bound = total.max(n.saturating_add(1));
                            format!("{stage} {n} {bound} estimated")
                        } else {
                            format!("{stage} {n} {total}")
                        }
                    })
                } else if line == "phase loading" {
                    Some(format!("{stage}_loading 0 0"))
                } else if line == "phase first_window" {
                    Some(format!("{stage}_window 0 {total}"))
                } else if stage == "esrgan" && let Some(size) = line.strip_prefix("size ") {
                    let mut parts = size.split_whitespace();
                    if let (Some(w), Some(h)) = (parts.next().and_then(|v| v.parse::<u32>().ok()), parts.next().and_then(|v| v.parse::<u32>().ok())) {
                        let _ = size_tx.send((w, h));
                    }
                    continue;
                } else {
                    diagnostic.push_str(&line);
                    diagnostic.push('\n');
                    if diagnostic.len() > 4096 {
                        diagnostic.drain(..diagnostic.ceil_char_boundary(diagnostic.len() - 4096));
                    }
                    None
                };
                if let Some(event) = event && !progress(event) {
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
            }
            diagnostic
        });
        let writer = frames.map(|frames| {
            let mut stdin = filter.0.stdin.take().unwrap();
            scope.spawn(move || -> Result<()> {
                use std::io::Write;
                let mut written = 0;
                for frame in frames().take(total as usize) {
                    ensure!(!stop.load(Ordering::Relaxed), "Cancelled");
                    let pixels = image::DynamicImage::ImageRgba8(frame?.0).into_rgb8();
                    stdin.write_all(pixels.as_raw())?;
                    written += 1;
                }
                ensure!(written == total, "Incomplete animation");
                Ok(())
            })
        });
        let mut pipeline = vec![filter];
        pipeline.extend(decoder);
        let result = (|| -> Result<(u32, u32)> {
            let (out_w, out_h) = if stage == "esrgan" {
                loop {
                    ensure!(!stop.load(Ordering::Relaxed), "Video processing cancelled");
                    match size_rx.recv_timeout(Duration::from_millis(50)) {
                        Ok(size) => break size,
                        Err(mpsc::RecvTimeoutError::Disconnected) => anyhow::bail!("ESRGAN worker failed before reporting output size"),
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                    }
                    for (i, child) in pipeline.iter_mut().enumerate() {
                        if let Some(status) = child.0.try_wait()? {
                            ensure!(status.success() && i != 0, "Video worker ({status}) before output size");
                        }
                    }
                }
            } else { (out_w, out_h) };
            ensure!((1..=8192).contains(&out_w) && (1..=8192).contains(&out_h), "Output too large: {out_w}x{out_h}");
            let pix = if (out_w | out_h) % 2 == 0 {
                "yuv420p"
            } else {
                "yuv444p"
            };
            let mut encode = ffmpeg()?;
            encode
                .args([
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    &format!("{out_w}x{out_h}"),
                    "-framerate",
                    &rate,
                    "-i",
                    "pipe:0",
                ]);
            if !animation && format == "mp4" {
                encode.arg("-i").arg(input);
            }
            encode.args(["-map", "0:v:0"]);
            if !animation && format == "mp4" {
                encode.args(["-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k"]);
            }
            crate::media::video_encoder(&mut encode, format, &color, None, pix)?;
            let encoder = Process(
                encode
                    .arg(&tmp)
                    .stdin(pipeline[0].0.stdout.take().unwrap())
                    .stdout(Stdio::null())
                    .spawn()
                    .context("Video encoder")?,
            );
            pipeline.push(encoder);
            loop {
                ensure!(!stop.load(Ordering::Relaxed), "Video processing cancelled");
                let mut complete = true;
                for child in &mut pipeline {
                    match child.0.try_wait()? {
                        Some(status) => ensure!(status.success(), "{stage} ({status})"),
                        None => complete = false,
                    }
                }
                if complete { return Ok((out_w, out_h)); }
                thread::sleep(Duration::from_millis(50));
            }
        })();
        // On startup errors or cancellation kill the entire bounded pipeline
        // before joining the stderr reader; it cannot wait on a live worker.
        drop(pipeline);
        let diagnostic = log.join().map_err(|_| anyhow::anyhow!("Video progress failed"))?;
        ensure!(!stop.load(Ordering::Relaxed), "Video processing cancelled");
        if let Some(writer) = writer {
            let decoded = writer.join().map_err(|_| anyhow::anyhow!("Animation decoder failed"))?;
            if result.is_ok() { decoded?; }
        }
        result.map_err(|err| {
            let mut detail = String::new();
            let _ = error_reader.rewind().and_then(|_| error_reader.by_ref().take(2048).read_to_string(&mut detail));
            anyhow::anyhow!("{err:#}: {diagnostic}{detail}")
        })
    });
    let (out_w, out_h) = match outcome {
        Ok(size) => size,
        Err(err) => {
            // Windows may briefly retain the encoder's file mapping/handle
            // after process termination. Retry our own staging file before
            // marking the job cancelled; TempPath's Drop alone ignores errors.
            for _ in 0..20 {
                match std::fs::remove_file(&tmp) {
                    Ok(()) => {},
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
                    Err(_) => {},
                }
                if !tmp.exists() { break; }
                thread::sleep(Duration::from_millis(50));
            }
            if tmp.exists() {
                return Err(err.context(format!("Could not remove incomplete temporary video: {}", tmp.display())));
            }
            return Err(err);
        }
    };
    tmp.persist_noclobber(output)?;
    Ok(FilterOutput {
        width: out_w,
        height: out_h,
        frame_rate: rate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vfi_selection_survives_save_and_job_snapshot() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut cfg = crate::Config::default();
        cfg.root = dir.path().into();
        let mut legacy = serde_json::to_value(&cfg)?;
        legacy.as_object_mut().unwrap().remove("vfi_model");
        legacy.as_object_mut().unwrap().remove("gimm_flowformer");
        legacy.as_object_mut().unwrap().remove("gimm_rate");
        let old: crate::Config = serde_json::from_value(legacy)?;
        assert_eq!(old.vfi_model, Vfi::Film);
        assert_eq!(old.gimm_flowformer, FlowFormer::Sintel);
        assert_eq!(old.gimm_rate, GimmRate::Double);
        assert_eq!(VideoFilter::Interpolate.suffix(&old), "film2x");
        cfg.gimm_rate = GimmRate::Fps60;
        assert_eq!(cfg.interpolation_rate(), GimmRate::Double);
        cfg.vfi_model = Vfi::Gimm;
        cfg.gimm_flowformer = FlowFormer::Embedded;
        cfg.save_to(dir.path())?;
        let job = crate::Config::read_from(dir.path())?.video_config();
        assert_eq!(job.vfi_model, Vfi::Gimm);
        assert_eq!(job.gimm_flowformer, FlowFormer::Embedded);
        assert_eq!(job.package_path(job.vfi_model.key()), dir.path().join(GIMM_FILE));
        assert_eq!(job.interpolation_rate(), GimmRate::Fps60);
        assert_eq!(VideoFilter::Interpolate.suffix(&job), "gimm60fps");
        Ok(())
    }

    #[test]
    fn exact_gimm_rates() {
        let fixed = Some(GimmRate::Fps60);
        assert_eq!(timing(24, 1, fixed), ("60/1".into(), 60, 24));
        assert_eq!(timing(24000, 1001, fixed), ("60/1".into(), 60060, 24000));
        assert_eq!(timing(30, 1, fixed), ("60/1".into(), 60, 30));
        assert_eq!(timing(24, 1, Some(GimmRate::Double)), ("48/1".into(), 2, 1));
    }

    #[test]
    fn duration_fallback_uses_input_rate_and_rejects_invalid_durations() {
        let mut metadata = serde_json::json!({
            "streams": [{"duration":"10.01"}], "format":{"duration":"12"}
        });
        assert_eq!(estimate_frames(&metadata, 30000. / 1001.), 300);
        metadata["streams"][0]["duration"] = "N/A".into();
        assert_eq!(estimate_frames(&metadata, 30.), 360);
        metadata["format"]["duration"] = "NaN".into();
        assert_eq!(estimate_frames(&metadata, 30.), 0);
    }
}
