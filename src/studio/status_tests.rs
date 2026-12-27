use super::*;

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
