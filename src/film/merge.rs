use super::{Process, *};

pub fn merge_videos(inputs: &[PathBuf], output: &Path, stop: &AtomicBool) -> Result<()> {
    ensure!(inputs.len() >= 2, "Select at least two videos");
    let mut cmd = Command::new("ffmpeg");
    cmd.creation_flags(0x08000000)
        .args(["-nostdin", "-v", "error", "-xerror", "-y"]);
    let mut clips = Vec::new();
    for input in inputs {
        ensure!(!stop.load(Ordering::Relaxed), "Cancelled");
        let info = crate::media::video_metadata(input)?.0;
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
            .arg(input)
            .stdin(Stdio::null())
            .output()
            .context("ffprobe must be on PATH")?;
        ensure!(probe.status.success(), "Cannot probe {}", input.display());
        clips.push((info, !probe.stdout.is_empty()));
        cmd.args(["-threads", "2", "-i"]).arg(input);
    }
    let first = &clips[0].0;
    let (w, h) = (
        first.width.next_multiple_of(2),
        first.height.next_multiple_of(2),
    );
    let fps = first.fps;
    let audio = clips.iter().any(|(_, sound)| *sound);
    let mut graph = String::new();
    let mut labels = String::new();
    for (i, (info, sound)) in clips.iter().enumerate() {
        graph.push_str(&format!("[{i}:V:0]setpts=PTS-STARTPTS,scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},format=yuv420p[v{i}];"));
        labels.push_str(&format!("[v{i}]"));
        if audio {
            let duration = info.duration;
            ensure!(
                duration.is_finite() && duration > 0.,
                "Unknown duration for {}",
                inputs[i].display()
            );
            // Supply silence for missing audio so later clips stay in sync.
            if *sound {
                graph.push_str(&format!("[{i}:a:0]asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo,apad,"));
            } else {
                graph.push_str("anullsrc=r=48000:cl=stereo,");
            }
            graph.push_str(&format!("atrim=duration={duration}[a{i}];"));
            labels.push_str(&format!("[a{i}]"));
        }
    }
    graph.push_str(&format!(
        "{labels}concat=n={}:v=1:a={}[out]",
        inputs.len(),
        u8::from(audio)
    ));
    if audio {
        graph.push_str("[sound]");
    }
    cmd.args([
        "-filter_complex",
        &graph,
        "-map",
        "[out]",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "veryfast",
    ]);
    if audio {
        cmd.args(["-map", "[sound]", "-c:a", "aac", "-b:a", "192k"]);
    }
    export(cmd, output, stop)
}

pub fn cut_video(
    input: &Path,
    start: f64,
    end: f64,
    output: &Path,
    stop: &AtomicBool,
) -> Result<()> {
    ensure!(
        start >= 0. && end.is_finite() && start < end,
        "Expected 0 <= start < end in seconds"
    );
    let info = crate::media::video_metadata(input)?.0;
    ensure!(
        info.duration <= 0. || end <= info.duration as f64 + 0.001,
        "End exceeds video duration"
    );
    let mut cmd = Command::new("ffmpeg");
    cmd.creation_flags(0x08000000)
        .args([
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-y",
            "-ss",
            &start.to_string(),
            "-i",
        ])
        .arg(input)
        .args([
            "-t",
            &(end - start).to_string(),
            "-map",
            "0:V:0",
            "-map",
            "0:a:0?",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-abort_on",
            "empty_output_stream",
        ]);
    export(cmd, output, stop)
}

fn export(mut cmd: Command, output: &Path, stop: &AtomicBool) -> Result<()> {
    ensure!(!stop.load(Ordering::Relaxed), "Cancelled");
    let dir = output.parent().context("Missing output directory")?;
    std::fs::create_dir_all(dir)?;
    let tmp = tempfile::Builder::new()
        .suffix(".mp4")
        .tempfile_in(dir)?
        .into_temp_path();
    let mut log = tempfile::tempfile()?;
    let mut child = Process(
        cmd.args(["-movflags", "+faststart"])
            .arg(&tmp)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(log.try_clone()?)
            .spawn()?,
    );
    loop {
        ensure!(!stop.load(Ordering::Relaxed), "Cancelled");
        if let Some(status) = child.0.try_wait()? {
            if !status.success() {
                log.rewind()?;
                let mut error = String::new();
                log.take(4096).read_to_string(&mut error)?;
                anyhow::bail!("FFmpeg {status}: {error}");
            }
            tmp.persist_noclobber(output)?;
            return Ok(());
        }
        thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_and_cut_preserve_order_and_reject_invalid_ranges() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let inputs = [dir.path().join("red.mp4"), dir.path().join("blue.mp4")];
        for (path, source) in inputs
            .iter()
            .zip(["color=red:s=96x64:r=10:d=1", "color=blue:s=64x96:r=20:d=1"])
        {
            let status = Command::new("ffmpeg")
                .creation_flags(0x08000000)
                .args(["-v", "error", "-f", "lavfi", "-i", source])
                .arg(path)
                .status()?;
            ensure!(status.success(), "Could not create fixture");
        }
        let stop = AtomicBool::new(false);
        let merged = dir.path().join("merged.mp4");
        let clip = dir.path().join("clip.mp4");
        merge_videos(&inputs, &merged, &stop)?;
        let info = crate::media::video_metadata(&merged)?.0;
        assert_eq!((info.width, info.height), (96, 64));
        assert!((info.duration - 2.).abs() < 0.01);
        assert!(cut_video(&merged, 1., 0., &clip, &stop).is_err());
        assert!(!clip.exists());
        cut_video(&merged, 1., 1.5, &clip, &stop)?;
        assert!((crate::media::video_metadata(&clip)?.0.duration - 0.5).abs() < 0.01);
        for (path, channel) in [(&merged, 0), (&clip, 2)] {
            let frame = crate::media::video_poster(path)?;
            assert!(frame.get_pixel(frame.width() / 2, frame.height() / 2)[channel] > 220);
        }
        Ok(())
    }
}
