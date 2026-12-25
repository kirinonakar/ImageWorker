use super::*;
use gpui_renderer_wgpu::WgpuHeadlessRenderer;

#[core::prelude::v1::test]
fn stop_button_colors() -> Result<()> {
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(|cx| {
        let s = Studio::new(cx);
        s.events.close();
        s
    }))?;
    app.run_until_parked();
    let paint = |app: &mut HeadlessAppContext| app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let color = |value| {
            let mut bounds: Vec<_> = w.painted_quads().into_iter()
                .filter(|q| q.background == solid_background(rgb(value)))
                .map(|q| q.bounds)
                .collect();
            bounds.sort_by(|a,b| a.origin.x.0.total_cmp(&b.origin.x.0));
            bounds.dedup();
            bounds
        };
        (color(STOP_RED), color(STOP_HOVER), w.scale_factor())
    });
    let (normal, hover, _) = paint(&mut app)?;
    assert!(normal.is_empty() && hover.is_empty(), "idle Generate is not red");
    handle.update(&mut app, |s, _, cx| {
        s.busy = true;
        cx.notify()
    })?;
    let (normal, hover, scale) = paint(&mut app)?;
    assert_eq!(normal.len(), 2, "Stop and Stop all must both be red");
    assert!(hover.is_empty());
    assert_eq!(normal[0].size.height, normal[1].size.height);
    assert_eq!(normal[0].origin.y, normal[1].origin.y);
    let center = normal[0].center();
    let position = point(px(center.x.0 / scale), px(center.y.0 / scale));
    app.update_window(handle.into(), |_, w, cx| {
        w.dispatch_event(PlatformInput::MouseMove(MouseMoveEvent { position, ..Default::default() }), cx);
    })?;
    let (normal, hover, _) = paint(&mut app)?;
    assert_eq!(normal.len(), 1);
    assert_eq!(hover.len(), 1, "hover stays in the red palette");
    app.update_window(handle.into(), |_, w, cx| {
        for event in [
            PlatformInput::MouseDown(MouseDownEvent { position, button: MouseButton::Left, click_count: 1, ..Default::default() }),
            PlatformInput::MouseUp(MouseUpEvent { position, button: MouseButton::Left, click_count: 1, ..Default::default() }),
        ] {
            w.dispatch_event(event, cx);
        }
    })?;
    assert!(handle.update(&mut app, |s, _, _| s.cancel.load(Ordering::Relaxed))?);
    Ok(())
}

#[core::prelude::v1::test]
fn header_button_heights() -> Result<()> {
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(|cx| {
        let s = Studio::new(cx);
        s.events.close();
        s
    }))?;
    app.run_until_parked();
    app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let scale = w.scale_factor();
        let mut buttons: Vec<_> = w.painted_quads().into_iter()
            .filter(|q| q.bounds.origin.y.0 < 60. * scale
                && q.background == solid_background(rgb(0x293240)))
            .map(|q| q.bounds)
            .collect();
        buttons.sort_by(|a, b| a.origin.x.0.total_cmp(&b.origin.x.0));
        buttons.dedup();
        // Clear memory, language, settings and output folder share one toolbar row.
        assert_eq!(buttons.len(), 4, "header buttons: {buttons:?}");
        for b in &buttons {
            assert_eq!(b.size.height.0, 34. * scale, "header heights: {buttons:?}");
            assert_eq!(b.origin.y, buttons[0].origin.y, "header alignment: {buttons:?}");
        }
    })?;
    Ok(())
}

#[core::prelude::v1::test]
fn history_thumbnail_reclick() -> Result<()> {
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(|cx| {
        let s = Studio::new(cx);
        s.events.close(); // Ignore the user's model catalog; use deterministic fixtures.
        s
    }))?;
    app.run_until_parked();
    let tmp = tempfile::tempdir()?;
    let paths = ["a.png", "b.png"].map(|name| tmp.path().join(name));
    for path in &paths {
        image::RgbImage::new(64, 64).save(path)?;
    }
    handle.update(&mut app, |s, _, cx| {
        s.current = 0;
        s.cat.models = vec![Model {
            id: "test-ref".into(), family: Family::QwenImage21,
            files: Default::default(), missing: vec![], preset_lora: None,
        }];
        s.history = paths.iter().map(|p| (p.clone(), false)).collect();
        s.result = Some(paths[1].clone()); // Closing the last input must not reveal a stale result.
        cx.notify()
    })?;

    // Hit the actual painted thumbnails. Their positions can change with the toolbar/preview.
    let click = |app: &mut HeadlessAppContext, index: usize, control: bool, expected: &[usize]| -> Result<()> {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            let mut tiles: Vec<_> = w.painted_quads().into_iter().filter(|q| {
                q.bounds.size.width.0 == 46. * scale && q.bounds.size.height.0 == 46. * scale
                    && q.border_widths.top.0 > 0.
            }).map(|q| q.bounds.center()).collect();
            tiles.sort_by(|a,b| a.x.0.total_cmp(&b.x.0));
            tiles.dedup(); // GPUI can paint separate border quads for one tile.
            assert_eq!(tiles.len(), paths.len(), "history thumbnails: {tiles:?}");
            let p = tiles[index];
            let position = point(px(p.x.0 / scale), px(p.y.0 / scale));
            let modifiers = Modifiers { control, ..Default::default() };
            for event in [
                PlatformInput::MouseMove(MouseMoveEvent { position, modifiers, ..Default::default() }),
                PlatformInput::MouseDown(MouseDownEvent { position, modifiers, button: MouseButton::Left, click_count: 1, ..Default::default() }),
                PlatformInput::MouseUp(MouseUpEvent { position, modifiers, button: MouseButton::Left, click_count: 1 }),
            ] {
                w.dispatch_event(event, cx);
            }
        })?;
        handle.update(app, |s, _, _| {
            let selection: Vec<_> = s.input.iter().chain(&s.refs).collect();
            assert_eq!(selection, expected.iter().map(|&n| &paths[n]).collect::<Vec<_>>());
            assert_eq!(s.source, !expected.is_empty());
            if expected.is_empty() {
                assert!(s.result.is_none());
            }
            assert!(s.history.iter().map(|(p, _)| p).eq(paths.iter()));
        })?;
        Ok(())
    };
    click(&mut app, 0, false, &[0])?;
    click(&mut app, 1, true, &[0, 1])?;
    click(&mut app, 1, false, &[0])?; // remove an extra reference
    click(&mut app, 1, true, &[0, 1])?;
    click(&mut app, 0, false, &[1])?; // promote the remaining reference
    click(&mut app, 1, false, &[])?;  // close the last image
    click(&mut app, 0, false, &[0])?;
    click(&mut app, 0, true, &[])?;   // also works without releasing Ctrl
    handle.update(&mut app, |s, _, _| s.cat.models[0].family = Family::Sdxl)?;
    click(&mut app, 0, false, &[0])?;
    click(&mut app, 1, false, &[1])?; // unselected thumbnail replaces the input
    click(&mut app, 1, false, &[])?;  // ordinary (non-reference) model
    assert!(paths.iter().all(|p| p.is_file()));
    Ok(())
}

/// Run from a disposable directory containing this test exe + the shipping
/// iw.exe/DLL/tokenizer and settings.json pointing at existing local weights.
/// Never open user images or write to the actual app's settings/history.
#[core::prelude::v1::test]
#[ignore = "requires local Qwen3.5-9B weights, shipping iw.exe and an idle CUDA GPU"]
fn live_enhance_selected_pixels() -> Result<()> {
    let mut app = HeadlessAppContext::with_platform(
        gpui_platform::current_platform(true).text_system(),
        Arc::new(()),
        || Ok(Some(Box::new(WgpuHeadlessRenderer::new()?))),
    );
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        app.run_until_parked();
        if handle.update(&mut app, |s, _, _| !s.cat.models.is_empty())? { break }
        ensure!(Instant::now() < deadline, "Model catalog not loaded");
        thread::sleep(Duration::from_millis(20));
    }
    let tmp = tempfile::tempdir()?;
    let image = tmp.path().join("input.png");
    for (rgb, expected) in [([255,0,0], "red"), ([0,0,255], "blue")] {
        image::RgbImage::from_pixel(256,256,image::Rgb(rgb)).save(&image)?;
        handle.update(&mut app, |s, _, cx| -> Result<()> {
            s.current = s.cat.models.iter().position(|m| !m.video()).unwrap();
            s.input(Some(image.clone()), cx);
            s.prompt.update(cx, |f, cx| f.set_text("Add a small white star in the center. Specify the existing background color and keep it unchanged.",cx));
            s.enhance_now(cx, false)
        })??;
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            app.run_until_parked();
            let (busy,error,status,result) = handle.update(&mut app, |s, _, cx| {
                (s.busy,s.error,s.status.clone(),s.prompt.read(cx).text())
            })?;
            if !busy {
                ensure!(!error && result.to_lowercase().contains(expected), "Enhance now: {status}: {result}");
                println!("GUI {expected}: {result}");
                break
            }
            ensure!(Instant::now() < deadline, "Enhance timed out: {status}");
            thread::sleep(Duration::from_millis(20));
        }
    }
    Ok(())
}

#[core::prelude::v1::test]
fn layout() -> Result<()> {
    let mut test = HeadlessAppContext::with_platform(
        // Use the same DirectWrite glyph formats as the Windows app.
        gpui_platform::current_platform(true).text_system(),
        Arc::new(()),
        || Ok(Some(Box::new(WgpuHeadlessRenderer::new()?))),
    );
    let handle = test.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    let capture = |test: &mut HeadlessAppContext, name: &str| -> Result<()> {
        test.run_until_parked();
        test.update_window(handle.into(), |_, w, cx| w.draw(cx).clear(cx))?;
        let image = test.capture_screenshot(handle.into())?;
        image::imageops::thumbnail(&image, 1240, 850).save(format!("target/{name}.png"))?;
        assert!(image.pixels().any(|p| p[2] > 190 && p[0] < 150));
        Ok(())
    };
    capture(&mut test, "studio")?;
    handle.update(&mut test, |s, _, cx| {
        s.page = Page::Models;
        cx.notify()
    })?;
    capture(&mut test, "models")?;
    let temp = tempfile::tempdir()?;
    let file = temp.path().join("preview.png");
    image::RgbImage::from_fn(512, 512, |x, y| {
        image::Rgb([(x / 2) as u8, (y / 2) as u8, 147])
    })
    .save(&file)?;
    handle.update(&mut test, |s, w, cx| {
        s.page = Page::Controls;
        s.settings.format = "webp".into();
        assert_eq!(s.read(cx).unwrap().format, "webp");
        s.input(Some(file), cx);
        s.prompt.update(cx, |f, cx| {
            f.replace_text_in_range(None, "푸른 바다 · Red lighthouse", w, cx);
            assert_eq!(f.text(), "푸른 바다 · Red lighthouse");
        });
        cx.notify()
    })?;
    capture(&mut test, "input")?;
    let b = handle.update(&mut test, |s, _, _| s.bounds.get())?;
    assert!(b.size.width > px(100.));
    let from = b.origin + point(b.size.width * 0.25, b.size.height * 0.25);
    let to = b.origin + point(b.size.width * 0.75, b.size.height * 0.75);
    for e in [
        PlatformInput::MouseMove(MouseMoveEvent {
            position: from,
            ..Default::default()
        }),
        PlatformInput::MouseDown(MouseDownEvent {
            position: from,
            button: MouseButton::Left,
            click_count: 1,
            ..Default::default()
        }),
        PlatformInput::MouseMove(MouseMoveEvent {
            position: to,
            pressed_button: Some(MouseButton::Left),
            ..Default::default()
        }),
        PlatformInput::MouseUp(MouseUpEvent {
            position: to,
            button: MouseButton::Left,
            click_count: 1,
            ..Default::default()
        }),
    ] {
        test.update_window(handle.into(), |_, w, cx| {
            w.dispatch_event(e, cx);
        })?;
    }
    capture(&mut test, "selection")?;
    let job = handle.update(&mut test, |s, _, cx| -> Result<Job> {
        assert_eq!(s.region, Some([0.25, 0.25, 0.5, 0.5]));
        // Use the same region-to-job path as Generate, without loading a model.
        s.cat.models = vec![Model {
            id: "test-sdxl".into(),
            family: Family::Sdxl,
            files: Default::default(),
            missing: vec![],
            preset_lora: None,
        }];
        s.current = 0;
        s.cfg.output = temp.path().into();
        let generation = s.jobs(cx)?.remove(0);

        // Actual Enhance now and pre-Generate dispatch, using the selection
        // produced by the mouse drag above. No model/GPU needed for this test.
        std::fs::create_dir_all(temp.path().join("text_encoders"))?;
        std::fs::create_dir_all(temp.path().join("tokenizers"))?;
        std::fs::write(temp.path().join("text_encoders/qwen3.5_9b_int8_convrot.safetensors"), [])?;
        std::fs::write(temp.path().join("tokenizers/tokenizer_qwen3.5.json"), [])?;
        let models = std::mem::take(&mut s.cat.models);
        s.cat = Catalog::scan(temp.path())?;
        s.cat.models = models;
        let original = s.prompt.read(cx).text();
        let (commands, rx) = mpsc::channel();
        s.commands = commands;
        for generate in [false, true] {
            if generate {
                s.enhance = true;
                s.run(cx)?;
            } else {
                s.enhance_now(cx, false)?;
            }
            let Command::Enhance(text) = rx.try_recv()? else { anyhow::bail!("no Enhance dispatch") };
            assert_eq!(text.images, vec![s.input.clone().unwrap()]);
            assert_eq!(text.region, Some([0.25, 0.25, 0.5, 0.5]));
            assert!(text.system.starts_with(EnhanceMode::Edit.system_prompt()));
            s.cancel.store(true, Ordering::Relaxed);
            s.event(Event::Enhanced(Ok("Late caption".into())), cx);
            assert_eq!(s.prompt.read(cx).text(), original);
            assert!(!s.busy && rx.try_recv().is_err());
        }
        Ok(generation)
    })??;
    let (w, h) = (job.settings.width, job.settings.height);
    assert_eq!(job.region, Some([w / 4, h / 4, w / 2, h / 2]));
    let inputs = media::Inputs::new(&job)?;
    let (w, h) = inputs.rgb.as_ref().unwrap().dimensions();
    let made = image::RgbImage::from_pixel(w, h, image::Rgb([240; 3]));
    let result = media::flatten_image(&inputs, made.into())?.into_rgb8();
    let source = image::open(job.input.unwrap())?.into_rgb8();
    assert_eq!(result.dimensions(), (512, 512));
    for (x, y, p) in result.enumerate_pixels() {
        if !(128..384).contains(&x) || !(128..384).contains(&y) {
            assert_eq!(*p, source[(x, y)]);
        }
    }
    assert_eq!(result[(128, 256)], source[(128, 256)]);
    assert!((source[(141, 256)][2]..240).contains(&result[(141, 256)][2]));
    assert_eq!(result[(256, 256)].0, [240; 3]);
    Ok(())
}
