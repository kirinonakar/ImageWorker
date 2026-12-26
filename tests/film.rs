use anyhow::Result;
use imageworker::film;
use std::{path::Path, process::Command, sync::atomic::AtomicBool};

#[test]
fn video_extensions() {
    assert!(film::is_video(Path::new("clip.MP4")));
    assert!(film::is_video(Path::new("video.mkv")));
    assert!(!film::is_video(Path::new("source.png")));
}

#[test]
#[ignore = "requires IW_FILM_ROOT, native FILM DLL, weights, CUDA, FFmpeg and ffprobe"]
fn film_audio_and_cancel() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var_os("IW_FILM_ROOT").unwrap());
    let exe = Path::new(env!("CARGO_BIN_EXE_iw"));
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("원본 영상.mp4");
    let dest = dir.path().join("film.mp4");
    assert!(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=256x144:rate=16:duration=1",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=d=1",
                "-c:v",
                "libx264",
                "-c:a",
                "aac"
            ])
            .arg(&src)
            .status()?
            .success()
    );
    film::interpolate(
        exe,
        &root,
        Path::new(""),
        &src,
        &dest,
        &AtomicBool::new(false),
        |_| true,
    )?;
    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-show_streams", "-of", "json"])
        .arg(&dest)
        .output()?;
    let streams = &serde_json::from_slice::<serde_json::Value>(&probe.stdout)?["streams"];
    assert_eq!(streams[0]["nb_frames"], "32");
    assert_eq!(streams[0]["r_frame_rate"], "32/1");
    assert_eq!(streams[0]["width"], 256);
    assert_eq!(streams[0]["height"], 144);
    assert_eq!(streams[1]["codec_type"], "audio");
    let stop = AtomicBool::new(false);
    assert!(
        film::interpolate(
            exe,
            &root,
            Path::new(""),
            &src,
            &dir.path().join("cancelled.mp4"),
            &stop,
            |_| false
        )
        .is_err()
    );
    assert!(stop.into_inner());
    assert_eq!(dir.path().read_dir()?.count(), 2);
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
