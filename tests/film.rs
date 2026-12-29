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
