use anyhow::Result;
use imageworker::film;

#[test]
fn capture_uses_the_final_video_frame_even_with_trailing_audio() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for duration in ["2", "4"] {
        let input = dir.path().join(format!("clip-{duration}.mp4"));
        let output = input.with_extension("png");
        assert!(
            std::process::Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=black:s=96x64:r=8:d=2,drawbox=color=white:t=fill:enable='eq(n,15)'",
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("anullsrc=d={duration}")
                ])
                .arg(&input)
                .status()?
                .success()
        );
        film::capture_last_frame(&input, &output, &false.into())?;
        let frame = image::open(output)?.to_rgb8();
        assert_eq!(frame.dimensions(), (96, 64));
        assert!(frame.as_raw().iter().all(|&v| v > 240));
    }
    Ok(())
}

#[test]
fn film_weights_follow_the_selected_root() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("models");
    let nested = root.join("video/weights/film_net_fp32.pt");
    std::fs::create_dir_all(nested.parent().unwrap())?;
    std::fs::write(dir.path().join("film_net_fp32.pt"), [])?;
    assert!(film::find_weights(&root).is_err());
    std::fs::write(&nested, [])?;
    assert_eq!(film::find_weights(&root)?, nested);
    let preferred = root.join("etcs/film_net_fp32.pt");
    std::fs::create_dir_all(preferred.parent().unwrap())?;
    std::fs::write(&preferred, [])?;
    assert_eq!(film::find_weights(&root)?, preferred);
    Ok(())
}

#[test]
#[ignore = "requires CUDA, iw-vsr.exe and the Kandinsky VSR model bundle"]
fn kandinsky_video() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("video.mp4");
    // 114 frames exercise two full windows and one final frame beyond their union.
    let root = std::path::PathBuf::from(std::env::var_os("IW_MODEL_ROOT").unwrap());
    assert!(
        std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=160x96:r=24000/1001:d=4.75",
                "-f",
                "lavfi",
                "-i",
                "sine=d=4.75"
            ])
            .arg(&input)
            .status()?
            .success()
    );
    let scale = 2u32;
    let output = dir.path().join(format!("out{scale}.mp4"));
    let events = std::sync::Mutex::new(Vec::new());
    film::upscale(
        std::path::Path::new("target/release/iw-vsr.exe"),
        &root,
        std::path::Path::new(""),
        &input,
        &output,
        &false.into(),
        |s| {
            eprintln!("{s}");
            events.lock().unwrap().push(s);
            true
        },
    )?;
    let events = events.into_inner().unwrap();
    assert_eq!(&events[..2], &["vsr_loading 0 0", "vsr_window 0 114"]);
    assert_eq!(events.last().unwrap(), "vsr 114 114");
    let probe = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-show_streams", "-of", "json"])
        .arg(&output)
        .output()?;
    let data: serde_json::Value = serde_json::from_slice(&probe.stdout)?;
    let video = &data["streams"][0];
    assert_eq!(video["width"], 160 * scale);
    assert_eq!(video["height"], 96 * scale);
    assert_eq!(video["nb_frames"], "114");
    assert_eq!(video["avg_frame_rate"], "24000/1001");
    assert_eq!(data["streams"][1]["codec_type"], "audio");

    // Check spatial correspondence too: raw RGB must reach FFmpeg byte-for-byte.
    let last_frame = |video: &std::path::Path, name: &str| -> Result<_> {
        let path = dir.path().join(name);
        film::capture_last_frame(video, &path, &false.into())?;
        Ok(image::open(path)?
            .resize_exact(160, 96, image::imageops::FilterType::Triangle)
            .to_rgb8())
    };
    let reference = last_frame(&input, "source.png")?;
    let result = last_frame(&output, "result.png")?;
    let error: usize = reference
        .iter()
        .zip(result.iter())
        .map(|(a, b)| a.abs_diff(*b) as usize)
        .sum();
    assert!(error / reference.len() < 35, "Corrupt VSR output");

    Ok(())
}

#[test]
fn vsr_is_not_an_image_upscaler() {
    assert!(imageworker::upscaler_architecture(std::path::Path::new(film::VSR_MODEL)).is_none());
}

/// Exercise the packaged streaming worker with a model supplied locally.
#[test]
#[ignore = "requires CUDA, a release build, and IW_ESRGAN_ID from video-upscalers"]
fn esrgan_video_counts_missing_total() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = std::env::var("IW_MODEL_ROOT")?;
    let model = std::env::var("IW_ESRGAN_ID")?;
    let input = dir.path().join("source.mkv");
    let output = dir.path().join("out.mp4");
    assert!(std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-f", "lavfi", "-i", "testsrc2=s=96x64:r=10:d=0.6",
            "-f", "lavfi", "-i", "sine=d=0.6", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"])
        .arg(&input).status()?.success());
    let result = std::process::Command::new("target/release/iw.exe")
        .args(["--root", &root, "video-upscale", "-m", &model, "--scale", "1.5", "-i"])
        .arg(&input).arg("-o").arg(&output).output()?;
    let events = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{events}");
    assert!(events.contains("esrgan_loading 0 0"));
    assert!(events.contains("esrgan_window 0 6"));
    assert!(events.contains("esrgan 6 6"));
    let probe = std::process::Command::new("ffprobe")
        .args(["-v", "error", "-show_streams", "-of", "json"]).arg(output).output()?;
    let data: serde_json::Value = serde_json::from_slice(&probe.stdout)?;
    let video = &data["streams"][0];
    assert_eq!(video["width"], 144);
    assert_eq!(video["height"], 96);
    assert_eq!(video["nb_frames"], "6");
    assert_eq!(video["avg_frame_rate"], "10/1");
    assert_eq!(video["color_space"], "bt709");
    assert_eq!(data["streams"][1]["codec_name"], "aac");
    Ok(())
}

/// Native tile progress must never inject even a single byte into RGB stdout.
#[test]
#[ignore = "requires CUDA, a release build, and IW_ESRGAN_ID"]
fn esrgan_worker_writes_exact_rgb_on_tiled_video() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let model = std::path::PathBuf::from(std::env::var("IW_MODEL_ROOT")?)
        .join(std::env::var("IW_ESRGAN_ID")?);
    let (w, h) = (480usize, 288usize);
    let raw = dir.path().join("frames.rgb");
    let mut data = vec![0u8; w * h * 3 * 2];
    for (index, pixel) in data.chunks_exact_mut(3).enumerate() {
        let x = index % w;
        let y = (index / w) % h;
        let frame = index / (w * h);
        pixel.copy_from_slice(&[(x % 251) as u8, (y % 247) as u8, (frame * 180 + 15) as u8]);
    }
    std::fs::write(&raw, data)?;
    let mut paths = vec![std::path::PathBuf::from(imageworker::session::DEFAULT_CUDA)];
    paths.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()));
    let env = std::env::join_paths(paths)?;
    for legacy in ["0", "1"] {
        let out = std::process::Command::new("target/release/iw.exe")
            .arg("esrgan-worker").arg(&model).args(["2", "480", "288"])
            .env("PATH", &env).env("IW_ESRGAN_LEGACY", legacy)
            .stdin(std::process::Stdio::from(std::fs::File::open(&raw)?))
            .output()?;
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        assert!(log.contains("size 960 576"));
        assert!(log.contains("frame 2"));
        assert_eq!(out.stdout.len(), w * 2 * h * 2 * 3 * 2, "RGB frame stream has extra bytes");
        // Each frame is independently processed; hashes/blue values must differ.
        let split = out.stdout.len() / 2;
        let frame_blue = |bytes: &[u8]| bytes.iter().skip(2).step_by(3).map(|&b| u64::from(b)).sum::<u64>() / (w * 2 * h * 2) as u64;
        assert!(frame_blue(&out.stdout[..split]) + 100 < frame_blue(&out.stdout[split..]));
    }
    Ok(())
}

#[test]
#[ignore = "requires release iw, CUDA, cuDNN and IW_MODEL_ROOT"]
fn film_cudnn_reuses_features_and_preserves_originals() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var_os("IW_MODEL_ROOT").unwrap());
    let weights = film::find_weights(&root)?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("frames.rgb");
    let (w, h) = (191usize, 107usize);
    let frame = w * h * 3;
    let mut raw = vec![0u8; 6 * frame];
    for (i, pixel) in raw.chunks_exact_mut(3).enumerate() {
        let x = i % w;
        let y = (i / w) % h;
        let t = i / (w * h);
        pixel.copy_from_slice(&[(x + 7*t) as u8, (2*y + t) as u8,
            if x.abs_diff(50 + t*6) < 17 && y.abs_diff(45) < 18 { 255 } else { 0 }]);
    }
    std::fs::write(&path, &raw)?;
    let run = |enabled: &str| -> Result<Vec<u8>> {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_iw"))
            .arg("film-worker").arg(&weights)
            .arg(w.to_string()).arg(h.to_string())
            .env("IW_FILM_CUDNN", enabled)
            .stdin(std::fs::File::open(&path)?).output()?;
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        assert_eq!(log.contains("FILM cuDNN FP16"), enabled == "1", "{log}");
        assert!(log.contains("frame 6"));
        assert_eq!(out.stdout.len(), raw.len() * 2);
        Ok(out.stdout)
    };
    let reference = run("0")?;
    let fast = run("1")?;
    for (i, pair) in fast.chunks_exact(2*frame).enumerate() {
        let src = &raw[i*frame..(i+1)*frame];
        assert!(src == &pair[..frame]);
        if i == 5 {
            assert!(src == &pair[frame..]);
        } else {
            let start = (2*i+1)*frame;
            let error: u64 = pair[frame..].iter().zip(&reference[start..start+frame])
                .map(|(&x,&y)| u64::from(x.abs_diff(y))).sum();
            assert!(error < frame as u64, "midpoint {i} MAE exceeds 1");
        }
    }
    Ok(())
}
