use super::*;

#[core::prelude::v1::test]
fn video_filter_status_reports_phases_and_counts_without_a_fake_percentage() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(980.), px(850.)), |_, cx| {
        cx.new(|cx| {
            let s = Studio::with_config(Ok(Config {
                root: dir.path().into(),
                output: dir.path().into(),
                ..Default::default()
            }), cx);
            s.events.close();
            s
        })
    })?;
    handle.update(&mut app, |s, _, cx| {
        s.busy = true;
        s.started = Some(Instant::now());
        for (stage, ko, en) in [
            ("vsr_loading 0 0", "Kandinsky VSR 모델 불러오는 중", "Loading Kandinsky VSR model"),
            ("vsr_window 0 100000", "Kandinsky VSR 첫 구간 처리 중", "Processing first Kandinsky VSR window"),
            ("esrgan_loading 0 0", "업스케일 모델 불러오는 중", "Loading video upscale model"),
            ("esrgan_window 0 100000", "비디오 업스케일 첫 프레임 처리 중", "Upscaling first video frame"),
        ] {
            s.event(Event::Progress(stage.into()), cx);
            assert!([ko, en].contains(&s.status_text().as_str()));
            assert!(s.percent().is_none());
            assert!(!s.timing().unwrap().contains('·'), "only elapsed time is known");
        }
        // With no count or usable duration, keep showing real counters.
        for stage in ["vsr", "esrgan", "film"] {
            for count in [1, 48, 96] {
                s.event(Event::Progress(format!("{stage} {count} 0")), cx);
                assert!(s.status_text().ends_with(&format!(": {count}")));
                assert!(s.percent().is_none());
            }
        }
        for (done, shown) in [(48, "<1%"), (50000, "50%"), (99999, ">99%"), (100000, "100%")] {
            s.event(Event::Progress(format!("vsr {done} 100000")), cx);
            assert!(s.status_text().contains(&format!("{done} / 100000")));
            assert_eq!(s.percent_label(s.percent().unwrap()), shown);
        }
        // A missing nb_frames on MPEG-PS can be recovered before the worker starts.
        s.started = Some(Instant::now() - Duration::from_secs(25));
        s.video_baseline = Some((1, Instant::now() - Duration::from_secs(10)));
        s.event(Event::Progress("esrgan 1457 2913".into()), cx);
        assert_eq!(s.percent_label(s.percent().unwrap()), "50%");
        assert!(s.status_text().contains("1457 / 2913"));
        let timing = s.timing().unwrap();
        assert!(timing.contains("00:25") && timing.contains("00:11") && timing.contains("00:36"), "{timing}");
        s.event(Event::Progress("esrgan 1500 3000 estimated".into()), cx);
        assert!(s.status_text().contains("약 3000") || s.status_text().contains("~3000"));
    })?;
    Ok(())
}

#[core::prelude::v1::test]
fn generated_file_status_uses_saved_pixels_and_follows_preview_tabs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("source.png");
    image::RgbImage::new(512, 512).save(&input)?;
    let (tx, rx) = mpsc::channel();
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(980.), px(850.)), |_, cx| {
        cx.new(|cx| {
            let mut s = Studio::with_config(
                Ok(Config {
                    root: dir.path().into(),
                    output: dir.path().into(),
                    ..Default::default()
                }),
                cx,
            );
            s.events.close();
            s.commands = tx;
            s
        })
    })?;
    handle.update(&mut app, |s, _, cx| {
        s.cat.models = vec![Model {
            id: "fixture".into(),
            family: Family::Sdxl,
            files: Default::default(),
            missing: vec![],
            preset_lora: None,
        }];
        s.prompt.update(cx, |p, cx| p.set_text("fixture", cx));
        s.settings.format = "png".into();
        cx.notify();
    })?;
    app.run_until_parked();
    // Click the actual Generate button with no source image and intercept its worker command.
    app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let scale = w.scale_factor();
        let generate = w
            .painted_quads()
            .into_iter()
            .find(|q| {
                (q.bounds.size.width.0 / scale - 124.).abs() < 1.
                    && (q.bounds.size.height.0 / scale - 88.).abs() < 1.
                    && q.background == solid_background(rgb(ACCENT))
            })
            .expect("Generate");
        let c = generate.bounds.center();
        let position = point(px(c.x.0 / scale), px(c.y.0 / scale));
        for event in [
            PlatformInput::MouseMove(MouseMoveEvent {
                position,
                ..Default::default()
            }),
            PlatformInput::MouseDown(MouseDownEvent {
                position,
                button: MouseButton::Left,
                click_count: 1,
                ..Default::default()
            }),
            PlatformInput::MouseUp(MouseUpEvent {
                position,
                button: MouseButton::Left,
                click_count: 1,
                ..Default::default()
            }),
        ] {
            w.dispatch_event(event, cx);
        }
    })?;
    let Command::Render(mut batch) = rx.try_recv()? else {
        anyhow::bail!("no Generate job")
    };
    let output = batch.remove(0).output;
    image::RgbImage::new(1344, 768).save(&output)?;
    let name = output.file_name().unwrap().to_string_lossy();
    let generated = format!("{name}   ·   1344 × 768 (0.98MP)");
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        assert!(s.busy);
        assert!(s.status_text().contains("1 / "));
        assert!(!s.timing().unwrap().contains('–'));
        s.event(Event::Progress("loading 100 100".into()), cx);
        s.event(Event::Progress("preparing 0 0".into()), cx);
        assert!(s.status_text().contains("2 / "));
        assert!(!s.timing().unwrap().contains('–'));
        // Metadata may describe the sampling canvas rather than the final crop/hires output.
        s.event(
            Event::Done(
                Ok((
                    json!({"path":output,"seed":47219,"seconds":2.5,"width":640,"height":448}),
                    false,
                )),
                None,
                true,
            ),
            cx,
        );
        assert!(!s.source && !s.busy);
        assert!(s.timing().is_none());
        let done = s.status_text();
        assert!(done.ends_with(&generated), "{done}");
        assert!(done.contains("47219") && done.contains("2.50"));
        s.set_image(input.clone(), false, cx)?;
        assert_eq!(s.status_text(), "source.png   ·   512 × 512 (0.25MP)");
        s.select_preview_tab(false);
        assert_eq!(s.status_text(), done);
        s.select_preview_tab(true);
        assert_eq!(s.status_text(), "source.png   ·   512 × 512 (0.25MP)");
        // Switching images while a job is running must leave its progress/error alone.
        s.busy = true;
        s.event(Event::Progress("sampling 1 6".into()), cx);
        let progress = s.status_text();
        s.select_preview_tab(false);
        assert_eq!(s.status_text(), progress);
        s.busy = false;
        s.fail(anyhow::anyhow!("fixture error"));
        s.select_preview_tab(true);
        assert_eq!(s.status_text(), "fixture error");
        let up = dir.path().join("up.png");
        image::RgbImage::new(768, 1024).save(&up)?;
        s.event(
            Event::Upscaled(
                Ok(json!({"path":up,"width":32,"height":32,"seconds":0.2})),
                input.clone(),
                false,
            ),
            cx,
        );
        let status = s.status_text();
        assert!(
            status.ends_with("up.png   ·   768 × 1024 (0.75MP)") && !status.contains("32×32"),
            "{status}"
        );
        let small = dir.path().join("small.png");
        image::RgbImage::new(384, 512).save(&small)?;
        s.event(
            Event::Resized(
                Ok(json!({"path":small,"width":1,"height":1})),
                jobs::ResizeJob {
                    input: up,
                    output: small,
                    format: "png".into(),
                    width: 384,
                    height: 512,
                    from_result: true,
                    replace_input: false,
                },
            ),
            cx,
        );
        assert!(
            s.status_text()
                .ends_with("small.png   ·   384 × 512 (0.19MP)")
        );
        s.input(None, cx);
        assert!(s.result_status.is_empty());
        Ok(())
    })??;
    Ok(())
}
