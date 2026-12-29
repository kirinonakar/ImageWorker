use super::{VideoStream, video_info};
use anyhow::{Context, Result, ensure};
use std::{
    io::{BufRead, BufReader},
    os::windows::process::CommandExt,
    path::Path,
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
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

impl Timeline {
    // Probe presentation timestamps rather than using container duration (which
    // can include an audio tail) or assuming a constant source frame rate.
    fn probe(path: &Path, fps: f32, cancel: &AtomicBool) -> Result<Self> {
        let mut child = Command::new("ffprobe")
            .creation_flags(0x08000000)
            .args([
                "-v",
                "error",
                "-select_streams",
                "V:0",
                "-show_entries",
                "frame=best_effort_timestamp_time,duration_time",
                "-of",
                "compact=p=1:nk=1",
            ])
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .context("REF2VA requires ffprobe on PATH")?;
        let mut times = Vec::new();
        let mut step = 1. / f64::from(fps);
        let output = BufReader::new(child.stdout.take().context("ffprobe stdout")?);
        let result = (|| -> Result<()> {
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
            Ok(())
        })();
        if result.is_err() {
            let _ = child.kill();
        }
        let status = child.wait()?;
        result?;
        ensure!(
            status.success() && !times.is_empty(),
            "Could not read video timestamps"
        );
        let duration = times[times.len() - 1] - times[0] + step;
        Ok(Self { times, duration })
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

    fn audio(&self, path: &Path, count: usize) -> Result<Option<Vec<u8>>> {
        let probe = Command::new("ffprobe")
            .creation_flags(0x08000000)
            .args([
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
            ])
            .arg(path)
            .output()?;
        ensure!(probe.status.success(), "Could not probe reference audio");
        if probe.stdout.is_empty() {
            return Ok(None);
        }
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
        let out = Command::new("ffmpeg")
            .creation_flags(0x08000000)
            .args(["-nostdin", "-v", "error", "-copyts", "-i"])
            .arg(path)
            .args([
                "-map", "0:a:0", "-af", &filter, "-ac", "2", "-f", "f32le", "pipe:1",
            ])
            .output()?;
        ensure!(
            out.status.success() && out.stdout.len() == samples * 8,
            "Reference audio decode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Ok(Some(out.stdout))
    }
}

impl ReferenceVideo {
    pub const RATE: u32 = 32000;

    pub fn decode(path: &Path, frames: u32, cancel: &AtomicBool) -> Result<Self> {
        let info = video_info(path)?;
        let timeline = Timeline::probe(path, info.fps, cancel)?;
        let indices = timeline.indices(frames)?;
        let mut unique = indices.clone();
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
            VideoStream::open_impl(path, &info, 1024, 0., None, false, Some(&selection))?;
        let (width, height) = (stream.width, stream.height);
        let stride = (width * height * 3) as usize;
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(stride * indices.len())?;
        for (i, &index) in indices.iter().enumerate() {
            ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
            let offset = pixels.len();
            if i > 0 && indices[i - 1] == index {
                pixels.extend_from_within(offset - stride..);
            } else {
                pixels.resize(offset + stride, 0);
                ensure!(
                    stream.read_frame(&mut pixels[offset..])?,
                    "Missing reference video frame {index}"
                );
            }
        }
        ensure!(
            stream.child.wait()?.success(),
            "FFmpeg reference video decode failed"
        );
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        let audio = timeline.audio(path, indices.len())?;
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        Ok(Self {
            width,
            height,
            pixels,
            audio,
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
                    "-af",
                    "adelay=4500:all=1"
                ])
                .arg(&path)
                .status()?
                .success()
        );
        let stop = AtomicBool::new(false);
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
        Ok(())
    }
}
