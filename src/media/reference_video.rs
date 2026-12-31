use super::{VideoInfo, VideoStream};
use anyhow::{Context, Result, ensure};
use std::{
    io::{BufRead, BufReader, Read},
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, SystemTime},
};

pub(crate) struct ReferenceVideo {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
    pub audio: Option<Vec<u8>>,
}

struct Timeline {
    times: Vec<f64>,
    duration: f64,
}

// Monitor the child independently of blocking pipe reads (including sparse selections).
fn monitored<T>(
    child: &mut Child,
    cancel: &AtomicBool,
    read: impl FnOnce() -> Result<T>,
) -> Result<T> {
    thread::scope(|scope| {
        let (tx, rx) = mpsc::channel();
        let watch = scope.spawn(move || -> Result<()> {
            loop {
                if cancel.load(Ordering::Relaxed) {
                    let _ = child.kill();
                    let _ = child.wait();
                    anyhow::bail!("Cancelled");
                }
                if let Some(status) = child.try_wait()? {
                    ensure!(status.success(), "Media process exited with {status}");
                    return Ok(());
                }
                match rx.recv_timeout(Duration::from_millis(20)) {
                    Ok(false) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Ok(());
                    }
                    _ => {}
                }
            }
        });
        let value = read();
        let _ = tx.send(value.is_ok());
        let status = watch.join().expect("media process monitor");
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        let value = value?;
        status?;
        Ok(value)
    })
}

fn pipe<T>(
    tool: &str,
    path: &Path,
    args: &[&str],
    cancel: &AtomicBool,
    read: impl FnOnce(ChildStdout) -> Result<T>,
) -> Result<T> {
    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
    let mut child = Command::new(tool)
        .creation_flags(0x08000000)
        .args(["-v", "error"])
        .args(args)
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .with_context(|| format!("REF2VA requires {tool} on PATH"))?;
    let stdout = child.stdout.take().context("media stdout")?;
    monitored(&mut child, cancel, || read(stdout))
}

#[derive(PartialEq)]
struct Revision(PathBuf, u64, SystemTime, Option<SystemTime>);
impl Revision {
    fn read(path: &Path) -> Result<Self> {
        let meta = path.metadata()?;
        Ok(Self(
            std::path::absolute(path)?,
            meta.len(),
            meta.modified()?,
            meta.created().ok(),
        ))
    }
}

struct Source {
    info: VideoInfo,
    audio: bool,
    timeline: Timeline,
}

// Keep metadata for the last clip only. Never retain decoded pixels or sound.
static LAST: Mutex<Option<(Revision, Arc<Source>)>> = Mutex::new(None);

impl Source {
    fn open(path: &Path, cancel: &AtomicBool) -> Result<Arc<Self>> {
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        Self::open_cached(path, cancel, &LAST)
    }

    fn open_cached(path: &Path, cancel: &AtomicBool, cache: &Mutex<Option<(Revision, Arc<Source>)>>) -> Result<Arc<Self>> {
        let revision = Revision::read(path)?;
        if let Some((key, source)) = &*cache.lock().unwrap()
            && *key == revision
        {
            return Ok(source.clone());
        }
        let meta: serde_json::Value = pipe(
            "ffprobe",
            path,
            &[
                "-show_entries",
                "stream=width,height,codec_type,codec_name,nb_frames,time_base,avg_frame_rate,start_pts,duration_ts:stream_disposition=attached_pic",
                "-of",
                "json",
            ],
            cancel,
            |out| Ok(serde_json::from_reader(BufReader::new(out))?),
        )?;
        let streams = meta["streams"].as_array().context("Missing streams")?;
        let video = streams
            .iter()
            .find(|s| s["codec_type"] == "video" && s["disposition"]["attached_pic"] != 1)
            .context("Missing video")?;
        let audio = streams.iter().any(|s| s["codec_type"] == "audio");
        let dimension = |key: &str| {
            video[key]
                .as_u64()
                .filter(|n| (16..=16384).contains(n))
                .map(|n| n as u32)
                .context("Invalid video dimensions")
        };
        let fps = ratio(&video["avg_frame_rate"]).unwrap_or(24.) as f32;
        let timeline = match Timeline::constant(path, video, cancel) {
            Some(t) => t,
            None => Timeline::probe(path, fps.max(1.), cancel)?,
        };
        let info = VideoInfo {
            width: dimension("width")?,
            height: dimension("height")?,
            fps,
            duration: timeline.duration as f32,
        };
        let source = Arc::new(Self {
            info,
            audio,
            timeline,
        });
        if Revision::read(path)? == revision && source.timeline.times.len() <= 1_000_000 {
            *cache.lock().unwrap() = Some((revision, source.clone()));
        }
        Ok(source)
    }
}

pub(super) fn ratio(value: &serde_json::Value) -> Option<f64> {
    let (a, b) = value.as_str()?.split_once('/')?;
    let n = a.parse::<f64>().ok()? / b.parse::<f64>().ok()?;
    (n.is_finite() && n > 0.).then_some(n)
}

impl Timeline {
    // Verify every presentation slot without decoding frames. B frames arrive in
    // decode order. A missing, duplicate or irregular PTS requires the VFR path.
    fn constant(path: &Path, video: &serde_json::Value, cancel: &AtomicBool) -> Option<Self> {
        if !matches!(video["codec_name"].as_str()?, "h264" | "hevc") {
            return None;
        }
        let count = video["nb_frames"].as_str()?.parse::<usize>().ok()?;
        let duration = video["duration_ts"].as_i64()?;
        if !(2..=1_000_000).contains(&count) || duration <= 0 || duration % count as i64 != 0 {
            return None;
        }
        let start = video["start_pts"].as_i64()?;
        let step = duration / count as i64;
        let unit = ratio(&video["time_base"])?;
        let mut seen = vec![false; count];
        let mut times = vec![0.; count];
        pipe(
            "ffprobe",
            path,
            &[
                "-select_streams",
                "V:0",
                "-show_entries",
                "packet=pts,duration,flags",
                "-of",
                "compact=p=1:nk=1",
            ],
            cancel,
            |out| {
                for line in BufReader::new(out).lines() {
                    let line = line?;
                    let mut fields = line.split('|');
                    if fields.next() != Some("packet") {
                        continue;
                    }
                    let pts = fields.next().context("PTS")?.parse::<i64>()?;
                    let delta = pts.checked_sub(start).context("PTS overflow")?;
                    ensure!(
                        delta >= 0
                            && delta < duration
                            && delta % step == 0
                            && fields.next().context("duration")?.parse::<i64>()? == step
                            && !fields.next().context("flags")?.contains(['D', 'C']),
                        "Irregular packet"
                    );
                    let index = (delta / step) as usize;
                    ensure!(!seen[index], "Duplicate PTS");
                    seen[index] = true;
                    // Match ffprobe's six decimal places, including nearest-frame ties.
                    times[index] = (pts as f64 * unit * 1e6).round() / 1e6;
                }
                Ok(())
            },
        )
        .ok()?;
        if !seen.iter().all(|v| *v) {
            return None;
        }
        let duration = times[count - 1] - times[0] + (step as f64 * unit * 1e6).round() / 1e6;
        Some(Self { times, duration })
    }

    fn probe(path: &Path, fps: f32, cancel: &AtomicBool) -> Result<Self> {
        pipe(
            "ffprobe",
            path,
            &[
                "-select_streams",
                "V:0",
                "-show_entries",
                "frame=best_effort_timestamp_time,duration_time",
                "-of",
                "compact=p=1:nk=1",
            ],
            cancel,
            |out| {
                let mut times = Vec::new();
                let mut step = 1. / f64::from(fps);
                let output = BufReader::new(out);
                for line in output.lines() {
                    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
                    let line = line?;
                    let Some(frame) = line.strip_prefix("frame|") else {
                        continue;
                    };
                    let mut fields = frame.split('|');
                    let time = fields
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                        .filter(|s| s.is_finite())
                        .unwrap_or_else(|| times.last().map_or(0., |t| t + step));
                    step = fields
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                        .filter(|s| s.is_finite() && *s > 0.)
                        .unwrap_or(step);
                    times.push(time.max(times.last().copied().unwrap_or(time)));
                }
                ensure!(!times.is_empty(), "Could not read video timestamps");
                let duration = times[times.len() - 1] - times[0] + step;
                Ok(Self { times, duration })
            },
        )
    }

    fn indices(&self, frames: u32) -> Result<Vec<usize>> {
        let available = frames.min((self.duration * 24.).round() as u32);
        ensure!(
            available >= 5,
            "{}",
            crate::tr!(
                "참조 동영상과 출력에 최소 5프레임(24 fps)이 필요합니다",
                "Reference and output need at least 5 frames at 24 fps"
            )
        );
        let count = (5 + (available - 5) / 17 * 17) as usize;
        let last = self.times.len() - 1;
        let start = self.times[0];
        Ok((0..count)
            .map(|i| {
                if i == 0 {
                    return 0;
                }
                if i == count - 1 {
                    return last;
                }
                let t = start + (self.times[last] - start) * i as f64 / (count - 1) as f64;
                let right = self.times.partition_point(|&pts| pts < t).min(last);
                if right > 0 && t - self.times[right - 1] <= self.times[right] - t {
                    right - 1
                } else {
                    right
                }
            })
            .collect())
    }

    fn audio(&self, path: &Path, count: usize, cancel: &AtomicBool) -> Result<Vec<u8>> {
        let rate = ReferenceVideo::RATE;
        let samples = (count * rate as usize + 12) / 24;
        // Align the soundtrack to the video start, including delayed audio.
        // Chain atempo factors <= 2 to preserve pitch without skipping samples.
        let mut filter = format!(
            "asetpts=PTS-({:.9})/TB,aresample={rate}:async=1:first_pts=0,apad,atrim=duration={:.9}",
            self.times[0], self.duration
        );
        let mut tempo = self.duration * 24. / count as f64;
        while tempo > 2. {
            filter.push_str(",atempo=2");
            tempo /= 2.;
        }
        filter.push_str(&format!(
            ",atempo={tempo:.9},apad,atrim=end_sample={samples}"
        ));
        decode_sound(path, &filter, Some(samples), cancel)
    }
}

fn decode_sound(path: &Path, filter: &str, samples: Option<usize>, cancel: &AtomicBool) -> Result<Vec<u8>> {
    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
    let mut child = Command::new("ffmpeg")
        .creation_flags(0x08000000)
        .args(["-nostdin", "-v", "error", "-copyts", "-i"])
        .arg(path)
        .args([
            "-map", "0:a:0", "-af", filter, "-ac", "2", "-f", "f32le", "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut out = child.stdout.take().context("audio stdout")?;
    monitored(&mut child, cancel, || {
        let mut bytes = Vec::with_capacity(samples.unwrap_or_default() * 8);
        out.read_to_end(&mut bytes)?;
        ensure!(!bytes.is_empty() && samples.is_none_or(|n| bytes.len() == n * 8), "Reference audio decode failed");
        Ok(bytes)
    })
}

impl ReferenceVideo {
    pub fn decode_audio(path: &Path, cancel: &AtomicBool) -> Result<Vec<u8>> {
        decode_sound(path, &format!("aresample={}", Self::RATE), None, cancel)
    }

    pub const RATE: u32 = 32000;

    pub fn decode(path: &Path, frames: u32, cancel: &AtomicBool) -> Result<Self> {
        if super::animation::animated(path) {
            return Self::animation(path, frames, cancel);
        }
        let source = Source::open(path, cancel)?;
        let indices = source.timeline.indices(frames)?;
        thread::scope(|scope| {
            let audio = source
                .audio
                .then(|| scope.spawn(|| source.timeline.audio(path, indices.len(), cancel)));
            let mut clip = Self::pixels(path, &source.info, &indices, cancel)?;
            if let Some(audio) = audio {
                clip.audio = Some(audio.join().expect("reference audio")?);
            }
            ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
            Ok(clip)
        })
    }

    fn animation(path: &Path, frames: u32, cancel: &AtomicBool) -> Result<Self> {
        let clip = super::animation::Animation::open(path, 1024)?;
        // Build presentation times without retaining the decoded canvases.
        let mut decoded = (clip.frames)();
        let mut times = Vec::with_capacity(clip.count);
        let mut duration = 0.;
        for i in 0..clip.count {
            ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
            times.push(duration);
            // WebP exposes individual delays only while compositing frames.
            let delay = match &clip.delays {
                Some(delays) => delays[i],
                None => decoded.next().context("Incomplete animation")??.1,
            };
            duration += f64::from(delay);
        }
        let indices = Timeline { times, duration }.indices(frames)?;
        let mut selected = indices.iter().peekable();
        let mut pixels = Vec::new();
        let (mut width, mut height) = (0, 0);
        for (i, frame) in decoded.take(clip.count).enumerate() {
            ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
            let (rgba, _) = frame?;
            if selected.peek() == Some(&&i) {
                let rgb = image::DynamicImage::ImageRgba8(rgba).into_rgb8();
                (width, height) = rgb.dimensions();
                while selected.next_if_eq(&&i).is_some() {
                    pixels.extend_from_slice(rgb.as_raw());
                }
            }
        }
        ensure!(selected.next().is_none(), "Incomplete animation");
        Ok(Self { width, height, pixels, audio: None })
    }

    fn pixels(
        path: &Path,
        info: &VideoInfo,
        indices: &[usize],
        cancel: &AtomicBool,
    ) -> Result<Self> {
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        let mut unique = indices.to_vec();
        unique.dedup();
        // Keep the FFmpeg expression tree shallow even at the 481-frame limit.
        let selection = unique
            .chunks(24)
            .map(|chunk| {
                let terms = chunk
                    .iter()
                    .map(|n| format!("eq(n,{n})"))
                    .collect::<Vec<_>>();
                format!("({})", terms.join("+"))
            })
            .collect::<Vec<_>>()
            .join("+");
        let mut stream =
            VideoStream::open_impl(path, info, 1024, 0., None, false, Some(&selection))?;
        let (width, height) = (stream.width, stream.height);
        let stride = (width * height * 3) as usize;
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(stride * indices.len())?;
        monitored(&mut stream.child, cancel, || {
            for (i, &index) in indices.iter().enumerate() {
                ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
                let offset = pixels.len();
                if i > 0 && indices[i - 1] == index {
                    pixels.extend_from_within(offset - stride..);
                } else {
                    pixels.resize(offset + stride, 0);
                    stream
                        .stdout
                        .read_exact(&mut pixels[offset..])
                        .with_context(|| format!("Missing reference video frame {index}"))?;
                }
            }
            Ok(())
        })?;
        Ok(Self {
            width,
            height,
            pixels,
            audio: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evenly_spaced_reference_timestamps() -> Result<()> {
        let clip = Timeline {
            times: (0..120).map(|i| i as f64 / 24.).collect(),
            duration: 5.,
        };
        for (output, expected) in [(124, 107), (56, 56)] {
            let indices = clip.indices(output)?;
            assert_eq!(indices.len(), expected);
            for (i, n) in indices.into_iter().enumerate() {
                let ideal = i as f64 * 119. / (expected - 1) as f64;
                assert!((n as f64 - ideal).abs() <= 0.5);
            }
        }
        let vfr = Timeline {
            times: vec![3., 3.01, 3.02, 3.25, 3.5, 3.75, 4.],
            duration: 1.1,
        };
        assert_eq!(vfr.indices(5)?, [0, 3, 4, 5, 6]);
        Ok(())
    }

    #[test]
    fn cancel_while_waiting_for_output() -> Result<()> {
        let mut child = Command::new("ffmpeg")
            .creation_flags(0x08000000)
            .args([
                "-nostdin",
                "-v",
                "error",
                "-re",
                "-f",
                "lavfi",
                "-i",
                "color=s=64x64:d=10",
                "-f",
                "null",
                "-",
            ])
            .stdout(Stdio::piped())
            .spawn()?;
        let mut pipe = child.stdout.take().unwrap();
        let stop = AtomicBool::new(false);
        let start = std::time::Instant::now();
        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(Duration::from_millis(100));
                stop.store(true, Ordering::Relaxed);
            });
            assert!(monitored(&mut child, &stop, || Ok(pipe.read(&mut [0])?)).is_err());
        });
        assert!(start.elapsed() < Duration::from_secs(3));
        assert!(child.try_wait()?.is_some());
        Ok(())
    }

    #[test]
    fn full_clip_includes_final_frame_and_late_sound() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tail.mp4");
        // Only the last frame is blue. Only the final half second has sound.
        assert!(
            Command::new("ffmpeg")
                .creation_flags(0x08000000)
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=red:s=96x64:r=24:d=5",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=650:duration=0.5",
                    "-vf",
                    "drawbox=color=blue:t=fill:enable='eq(n,119)'",
                    "-c:v",
                    "libx264",
                    "-video_track_timescale",
                    "12288",
                    "-af",
                    "adelay=4500:all=1"
                ])
                .arg(&path)
                .status()?
                .success()
        );
        let stop = AtomicBool::new(false);
        // Other parallel decoding tests may replace the global one-entry cache.
        let cache = Mutex::new(None);
        let source = Source::open_cached(&path, &stop, &cache)?;
        let meta = serde_json::json!({"codec_name":"h264","nb_frames":"120","time_base":"1/12288",
            "duration_ts":61440,"start_pts":0});
        let fast = Timeline::constant(&path, &meta, &stop).context("Missing CFR timeline")?;
        let exact = Timeline::probe(&path, 24., &stop)?;
        assert_eq!(fast.times, exact.times);
        assert_eq!(source.timeline.times, exact.times);
        assert_eq!(source.timeline.duration, exact.duration);
        assert!(Arc::ptr_eq(&source, &Source::open_cached(&path, &stop, &cache)?));
        for (frames, count) in [(124, 107), (56, 56)] {
            let clip = ReferenceVideo::decode(&path, frames, &stop)?;
            let stride = 96 * 64 * 3;
            assert_eq!(clip.pixels.len(), count * stride);
            assert!(clip.pixels[0] > 200 && clip.pixels[(count - 1) * stride + 2] > 200);
            let bytes = clip.audio.context("Missing audio")?;
            assert_eq!(bytes.len(), (count * 32000 + 12) / 24 * 8);
            let peak = |data: &[u8]| {
                data.chunks_exact(4)
                    .map(|s| f32::from_le_bytes(s.try_into().unwrap()).abs())
                    .fold(0f32, f32::max)
            };
            assert!(peak(&bytes[..bytes.len() / 2]) < 0.001);
            assert!(peak(&bytes[bytes.len() / 8 * 7..]) > 0.02);
        }
        // Replace the same path with a silent VFR clip containing an interior gap.
        assert!(
            Command::new("ffmpeg")
                .creation_flags(0x08000000)
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=s=96x64:r=24:d=5",
                    "-vf",
                    "select='not(between(n,30,48))'",
                    "-fps_mode",
                    "vfr",
                    "-c:v",
                    "libx264",
                    "-video_track_timescale",
                    "12288"
                ])
                .arg(&path)
                .status()?
                .success()
        );
        let replaced = Source::open_cached(&path, &stop, &cache)?;
        assert!(!Arc::ptr_eq(&source, &replaced));
        assert!(!replaced.audio);
        assert!(Timeline::constant(&path, &meta, &stop).is_none());
        assert_eq!(
            replaced.timeline.times,
            Timeline::probe(&path, 24., &stop)?.times
        );
        assert_eq!(replaced.timeline.times.len(), 101);
        Ok(())
    }
}
