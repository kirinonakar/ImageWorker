use super::*;

// Inspect the actual painted checkbox (beside the MP field, above the aspect selector),
// including its active color, instead of just asserting the width comparison in isolation.
fn checkbox(
    app: &mut HeadlessAppContext,
    handle: WindowHandle<Studio>,
) -> Result<(Point<Pixels>, bool)> {
    app.run_until_parked();
    app.update_window(handle.into(), |_, window, cx| {
        window.draw(cx).clear(cx);
        let scale = window.scale_factor();
        let quads = window.painted_quads();
        let swatch = quads
            .iter()
            .find(|q| {
                q.background == solid_background(rgb(0x1d3a57))
                    && q.bounds.size.width.0 <= 23. * scale
                    && q.bounds.size.height.0 <= 23. * scale
            })
            .expect("ratio diagram")
            .bounds
            .center();
        let ratio = quads
            .iter()
            .find(|q| {
                q.background == solid_background(rgb(0x2b3544))
                    && q.bounds.size.width.0 > 200. * scale
                    && q.bounds.contains(&swatch)
            })
            .expect("ratio selector")
            .bounds;
        let top = ratio.origin.y.0;
        let right = ratio.origin.x.0 + ratio.size.width.0;
        let button = quads
            .iter()
            .find(|q| {
                let b = q.bounds;
                (b.origin.x.0 + b.size.width.0 - right).abs() < 2. * scale
                    && (b.size.height.0 - 34. * scale).abs() < 1.1 * scale
                    && ((-2. * scale)..(12. * scale))
                        .contains(&(top - b.origin.y.0 - b.size.height.0))
            })
            .expect("landscape checkbox");
        let center = button.bounds.center();
        let on = [ACCENT, 0x86c1ff]
            .iter()
            .any(|&c| button.background == solid_background(rgb(c)));
        assert!(
            on || [0x293240, 0x3b475a]
                .iter()
                .any(|&c| button.background == solid_background(rgb(c)))
        );
        (point(px(center.x.0 / scale), px(center.y.0 / scale)), on)
    })
}
fn click(
    app: &mut HeadlessAppContext,
    handle: WindowHandle<Studio>,
    position: Point<Pixels>,
) -> Result<()> {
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
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            w.dispatch_event(event, cx);
        })?;
    }
    app.run_until_parked();
    Ok(())
}

#[core::prelude::v1::test]
fn landscape_follows_output_pixels() -> Result<()> {
    if std::env::var_os("IW_TEST_LANDSCAPE_CHILD").is_none() {
        let dir = tempfile::tempdir()?;
        let status = std::process::Command::new(std::env::current_exe()?)
            .arg("dimension_tests::landscape_follows_output_pixels")
            .env("IW_TEST_LANDSCAPE_CHILD", "1")
            .env("IMAGEWORKER_HOME", dir.path())
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    let root = home().join("models");
    let model = root.join("checkpoints/SDXL/demo.safetensors");
    std::fs::create_dir_all(model.parent().unwrap())?;
    std::fs::write(model, [])?;
    Config {
        root,
        size: Some(SizeChoice {
            mp: 1.,
            ratio: [16., 9.],
            landscape: false,
        }),
        ..Config::default()
    }
    .save()?;
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    let deadline = Instant::now() + Duration::from_secs(5);
    while handle.update(&mut app, |s, _, _| s.cat.models.is_empty())? {
        assert!(Instant::now() < deadline, "catalog did not load");
        app.run_until_parked();
        thread::sleep(Duration::from_millis(5));
    }
    let check = |app: &mut HeadlessAppContext, want: (u32, u32)| -> Result<Point<Pixels>> {
        let (pos, checked) = checkbox(app, handle)?;
        let actual = handle.update(app, |s, _, cx| s.read(cx))??;
        assert_eq!((actual.width, actual.height), want, "generation dimensions");
        assert_eq!(checked, want.0 > want.1, "visible checkbox at {want:?}");
        Ok(pos)
    };
    let (w, h) = size_from(1., 16., 9.);
    let mut pos = check(&mut app, (w, h))?; // true startup despite old, false flag
    click(&mut app, handle, pos)?;
    pos = check(&mut app, (h, w))?;
    click(&mut app, handle, pos)?;
    check(&mut app, (w, h))?; // inverse swaps exactly; no accumulated 32px rounding
    let edit = |app: &mut HeadlessAppContext, ratio: bool, text: &str| -> Result<()> {
        handle.update(app, |s, _, cx| {
            let editor = if ratio { &s.ratio } else { &s.mp };
            editor.update(cx, |f, cx| f.set_text(text, cx));
        })?;
        app.run_until_parked();
        Ok(())
    };
    edit(&mut app, true, "2:3")?;
    check(&mut app, size_from(1., 2., 3.))?;
    edit(&mut app, true, "21:9")?;
    check(&mut app, size_from(1., 21., 9.))?;
    edit(&mut app, true, "1.04:1")?;
    edit(&mut app, false, "0.05")?;
    let square = size_from(0.05, 1.04, 1.);
    assert_eq!(
        square.0, square.1,
        "this nominally wide ratio rounds to a square"
    );
    pos = check(&mut app, square)?;
    click(&mut app, handle, pos)?;
    assert_eq!(
        handle.update(&mut app, |s, _, _| s.open_choice)?,
        Some("ratio")
    );
    check(&mut app, square)?;
    click(&mut app, handle, pos)?;
    assert_eq!(handle.update(&mut app, |s, _, _| s.open_choice)?, None);
    click(&mut app, handle, pos)?;
    // A wide preset remains reachable from a square without having to fake a checked state.
    let option = app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let scale = w.scale_factor();
        let mut rows: Vec<_> = w
            .painted_quads()
            .into_iter()
            .filter(|q| {
                [0x232b36, 0x1d3a57]
                    .iter()
                    .any(|&c| q.background == solid_background(rgb(c)))
                    && q.bounds.size.width.0 > 200. * scale
            })
            .map(|q| q.bounds)
            .collect();
        rows.sort_by_key(|b| b.origin.y);
        rows.dedup();
        let center = rows[1].center(); // 5:4 after 1:1
        point(px(center.x.0 / scale), px(center.y.0 / scale))
    })?;
    click(&mut app, handle, option)?;
    check(&mut app, size_from(0.05, 5., 4.))?;
    // Input matching uses the actual source pixels; opening this image alone is not a size change.
    let path = home().join("portrait.png");
    image::RgbImage::new(320, 512).save(&path)?;
    handle.update(&mut app, |s, _, cx| {
        s.input = Some(path);
        s.match_input_size(cx);
        cx.notify()
    })?;
    check(&mut app, (320, 512))?;
    assert!(!Config::read()?.size.unwrap().landscape);
    // A video model's preset bypasses the shared portrait size. Its exact
    // settings may be multiples of 16, not 32 as in the MP picker.
    handle.update(&mut app, |s, _, cx| {
        s.input = None;
        let mut model = s.cat.models[0].clone();
        model.id = "video-fixture".into();
        model.family = Family::Wan22;
        let mut settings = model.defaults();
        (settings.width, settings.height) = (848, 464);
        s.cfg.presets.insert(model.id.clone(), settings);
        s.cat.models.push(model);
        s.select(1, cx);
        cx.notify()
    })?;
    pos = check(&mut app, (848, 464))?;
    click(&mut app, handle, pos)?;
    check(&mut app, (464, 848))?;
    Ok(())
}
