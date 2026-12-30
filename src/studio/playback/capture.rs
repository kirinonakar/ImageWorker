use super::*;
use std::os::windows::process::CommandExt;

impl Studio {
    pub(super) fn capture_current_frame(&mut self, start: f32, index: u64, cx: &mut Context<Self>) {
        let Some(input) = self.active_video().cloned() else {
            return;
        };
        if self.saving_frame {
            return;
        }
        let dir = self.cfg.output_dir();
        let send = self.events.clone();
        self.saving_frame = true;
        if !self.busy {
            self.error = false;
            self.status = t("현재 프레임 저장 중…", "Saving current frame…").into();
        }
        thread::spawn(move || {
            let result = save_frame(&input, &dir, start, index);
            let _ = send.send_blocking(Event::FrameSaved(result));
        });
        cx.notify();
    }
}

// Replay the same seek and count decoded frames, independent of the playback
// timer and of the reduced resolution used for the preview.
fn save_frame(
    input: &std::path::Path,
    dir: &std::path::Path,
    start: f32,
    index: u64,
) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let output = unique_path(dir.join(format!("iw_{}-frame.png", file_stamp())));
    if media::animation::animated(input) {
        let frame = media::animation::Animation::open(input, u32::MAX)?.frame_at(start, index)?;
        media::save_image(&output, "png", frame)?;
        return Ok(output);
    }
    let tmp = tempfile::NamedTempFile::new_in(dir)?;
    let mut cmd = std::process::Command::new("ffmpeg");
    cmd.creation_flags(0x08000000)
        .args(["-nostdin", "-v", "error"]);
    if start > 0. {
        cmd.args(["-ss", &format!("{start:.3}")]);
    }
    let result = cmd
        .arg("-i")
        .arg(input)
        .args([
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            &format!("trim=start_frame={index}"),
            "-frames:v",
            "1",
            "-c:v",
            "png",
            "-f",
            "image2pipe",
            "pipe:1",
        ])
        .stdout(tmp.as_file().try_clone()?)
        .output()?;
    ensure!(
        result.status.success() && tmp.as_file().metadata()?.len() > 0,
        "{} {}",
        t("현재 프레임 저장 실패", "Could not save current frame"),
        String::from_utf8_lossy(&result.stderr).trim()
    );
    tmp.persist_noclobber(&output)?;
    Ok(output)
}

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn capture_after_seek() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let video = dir.path().join("test.mp4");
    assert!(
        std::process::Command::new("ffmpeg")
            .creation_flags(0x08000000)
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=960x540:rate=8:duration=1"
            ])
            .arg(&video)
            .status()?
            .success()
    );
    let folder = dir.path().join("frames");
    let info = media::video_info(&video)?;
    let mut stream = media::VideoStream::open(&video, &info, 960, 0.)?;
    let mut expected = vec![0; 960 * 540 * 3];
    for n in 0u64..8 {
        assert!(stream.read_frame(&mut expected)?);
        if n == 0 || n == 4 || n == 7 {
            let saved = save_frame(
                &video,
                &folder,
                if n == 0 { 0. } else { 0.5 },
                n.saturating_sub(4),
            )?;
            let frame = image::open(saved)?.into_rgb8();
            assert_eq!(frame.dimensions(), (960, 540));
            assert!(frame.as_raw() == &expected, "wrong pixels at frame {n}");
        }
    }
    assert_eq!(std::fs::read_dir(folder)?.count(), 3);
    Ok(())
}
