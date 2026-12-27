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
    film::upscale(
        std::path::Path::new("target/release/iw-vsr.exe"),
        &root,
        std::path::Path::new(""),
        &input,
        &output,
        &false.into(),
        |s| {
            eprintln!("{s}");
            true
        },
    )?;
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
