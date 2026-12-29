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

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn drag_video_seek_bar() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("test.mp4");
    assert!(
        std::process::Command::new("ffmpeg")
            .creation_flags(0x08000000)
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=96x64:rate=8:duration=1",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=44100:cl=stereo:d=1",
                "-vf",
                "select='not(eq(n,5))'",
                "-fps_mode",
                "vfr"
            ])
            .arg(&path)
            .status()?
            .success()
    );
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    let (tx, rx) = async_channel::unbounded();
    handle.update(&mut app, |s, _, _| -> Result<()> {
        s.events = tx;
        s.source = true;
        s.source_video = Some(path.clone());
        s.video_info = Some(media::video_info(&path)?);
        Ok(())
    })??;
    let dispatch = |app: &mut HeadlessAppContext, event| -> Result<()> {
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            w.dispatch_event(event, cx);
        })?;
        Ok(())
    };
    dispatch(
        &mut app,
        PlatformInput::MouseMove(MouseMoveEvent::default()),
    )?;
    let track = handle.update(&mut app, |s, _, _| s.seek_track.get())?;
    assert!(track.size.width > px(10.));
    let target = track.center();
    dispatch(
        &mut app,
        PlatformInput::MouseDown(MouseDownEvent {
            position: point(track.origin.x + px(2.), target.y),
            button: MouseButton::Left,
            click_count: 1,
            ..Default::default()
        }),
    )?;
    dispatch(
        &mut app,
        PlatformInput::MouseMove(MouseMoveEvent {
            position: target,
            pressed_button: Some(MouseButton::Left),
            ..Default::default()
        }),
    )?;
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        assert!(s.player.is_none());
        let target = s.seek_drag.as_ref().unwrap().time;
        assert!((target - 0.5).abs() < 0.01);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !s
            .seek_drag
            .as_ref()
            .unwrap()
            .preview
            .as_ref()
            .is_some_and(|(time, _)| *time == target)
        {
            ensure!(Instant::now() < deadline, "No live preview while dragging");
            while let Ok(event) = rx.try_recv() {
                s.event(event, cx);
            }
            thread::sleep(Duration::from_millis(5));
        }
        Ok(())
    })??;
    dispatch(
        &mut app,
        PlatformInput::MouseUp(MouseUpEvent {
            position: target,
            button: MouseButton::Left,
            click_count: 1,
            ..Default::default()
        }),
    )?;
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        assert!(s.seek_drag.is_none());
        let seq = s.player_seq;
        let deadline = Instant::now() + Duration::from_secs(5);
        while s.still(seq, cx) {
            ensure!(Instant::now() < deadline, "No frame after seek");
            while let Ok(event) = rx.try_recv() {
                s.event(event, cx);
            }
            thread::sleep(Duration::from_millis(5));
        }
        let player = s.player.as_ref().unwrap();
        assert!(!player.playing && player.frame.is_some());
        assert!((player.position() - 0.5).abs() < 0.01);
        let (start, index) = player.capture_position().unwrap();
        assert_eq!(index, 0);
        s.cfg.output = dir.path().join("output");
        s.capture_current_frame(start, index, cx);
        let deadline = Instant::now() + Duration::from_secs(5);
        while s.saving_frame {
            ensure!(Instant::now() < deadline, "No capture after seek");
            while let Ok(event) = rx.try_recv() {
                s.event(event, cx);
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(s.history[0].0.is_file() && s.history[0].1 == HistoryKind::Image);
        assert_eq!(s.active_video(), Some(&path));
        // Paused seek already consumed one frame. Resume must hold it for
        // the timestamp gap (frame 5 was deliberately omitted).
        assert!(s.player.as_ref().unwrap().audio_file.is_some());
        assert!(s.player.as_ref().unwrap().audio.is_none());
        s.toggle_play(&path, cx);
        s.tick(s.player_seq, s.tick_seq, cx);
        let player = s.player.as_ref().unwrap();
        assert_eq!(player.displayed_frames, 1);
        assert!(player.clock.is_some());
        let (next_pts, delay) = player
            .pending_frame
            .as_ref()
            .map(|p| (p.end, p.delay))
            .unwrap();
        assert!((next_pts - delay - 0.75).abs() < 0.002);
        thread::sleep(Duration::from_millis(60));
        s.tick(s.player_seq, s.tick_seq, cx);
        let player = s.player.as_ref().unwrap();
        if let Some(pos) = player.audio.as_ref().and_then(Audio::position) {
            assert!((pos - player.position()).abs() < 0.06);
        }
        assert_eq!(player.displayed_frames, 1);
        s.toggle_play(&path, cx);
        // Click and release without pumping events: the old frame must stay
        // visible until the requested frame replaces it, never the poster.
        let previous = s.player.as_ref().unwrap().frame.clone().unwrap();
        let click = point(track.origin.x + track.size.width * 0.25, target.y);
        s.begin_seek(click, cx);
        let seek_seq = s.player_seq;
        s.drag_seek(click, true, cx);
        let player = s.player.as_ref().unwrap();
        assert!(Arc::ptr_eq(player.frame.as_ref().unwrap(), &previous));
        let start = player.stream_start;
        assert!(!s.seek_preview(seek_seq, 0., image::RgbaImage::new(96, 64)));
        assert!(s.seek_preview(seek_seq, start, image::RgbaImage::new(96, 64)));
        assert!(!Arc::ptr_eq(
            s.player.as_ref().unwrap().frame.as_ref().unwrap(),
            &previous
        ));
        s.toggle_play(&path, cx);
        s.begin_seek(target, cx);
        assert!(!s.player.as_ref().unwrap().playing);
        s.drag_seek(point(track.origin.x - px(10.), target.y), true, cx);
        let player = s.player.as_ref().unwrap();
        assert!(player.playing);
        assert!(player.frame.is_some());
        assert_eq!(player.position(), 0.);
        assert!(!s.seek_preview(seek_seq, 0., image::RgbaImage::new(96, 64)));
        while s.player.as_ref().unwrap().displayed_frames == 0 {
            ensure!(Instant::now() < deadline, "Playback did not resume");
            while let Ok(event) = rx.try_recv() {
                s.event(event, cx);
            }
            s.tick(s.player_seq, s.tick_seq, cx);
            thread::sleep(Duration::from_millis(5));
        }
        // Seek again while the clock is running.
        s.begin_seek(target, cx);
        s.drag_seek(target, true, cx);
        let deadline = Instant::now() + Duration::from_secs(5);
        while s.player.as_ref().unwrap().displayed_frames == 0 {
            ensure!(Instant::now() < deadline, "No frame after playing seek");
            while let Ok(event) = rx.try_recv() {
                s.event(event, cx);
            }
            let p = s.player.as_ref().unwrap();
            assert!(p.audio.is_none() && p.clock.is_none());
            s.tick(s.player_seq, s.tick_seq, cx);
            thread::sleep(Duration::from_millis(5));
        }
        let p = s.player.as_ref().unwrap();
        assert!((p.position() - 0.5).abs() < 0.002);
        thread::sleep(Duration::from_millis(150));
        s.tick(s.player_seq, s.tick_seq, cx);
        let p = s.player.as_ref().unwrap();
        let audio = p.audio.as_ref().and_then(Audio::position);
        if let Some(pos) = audio {
            assert!((pos - p.position()).abs() < 0.06);
        }
        // Simulate a delayed UI timer with no audio device. The 0.75 and
        // 0.875 frames must both be consumed on this tick, including for capture.
        let p = s.player.as_mut().unwrap();
        p.audio = None;
        p.clock = Some((Instant::now() - Duration::from_millis(420), 0.5));
        s.tick(s.player_seq, s.tick_seq, cx);
        assert_eq!(
            s.player.as_ref().unwrap().capture_position(),
            Some((0.5, 2))
        );
        Ok(())
    })??;
    Ok(())
}
