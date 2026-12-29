use super::*;
use gpui_renderer_wgpu::WgpuHeadlessRenderer;

#[path = "../tests/fixtures/orientation.rs"]
mod orientation_fixture;

#[path = "studio/dropdown_tests.rs"]
mod dropdown_tests;
#[path = "studio/dimension_tests.rs"]
mod dimension_tests;

#[path = "studio/status_tests.rs"]
mod status_tests;
#[path = "studio/video_selector_tests.rs"]
mod video_selector_tests;

#[path = "studio/enhance_queue_tests.rs"]
mod enhance_queue_tests;

#[core::prelude::v1::test]
fn oriented_source_fits_window_and_brush_paints_displayed_corner() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let photo = tmp.path().join("portrait.jpg");
    let quadrants = orientation_fixture::quadrants();
    orientation_fixture::write(&photo, &quadrants, 6)?;
    let original_file = std::fs::read(&photo)?;
    let raw = image::open(&photo)?.into_rgb8();
    assert_eq!(raw.dimensions(), (160, 96));
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1420.), px(900.)), |_, cx| cx.new(|cx| {
        let s = Studio::new(cx);
        s.events.close();
        s
    }))?;
    app.run_until_parked();
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        s.cat.models = vec![Model {
            id: "fixture".into(), family: Family::QwenImage21,
            files: Default::default(), missing: vec![], preset_lora: None,
        }];
        s.cfg.output = tmp.path().join("out");
        s.prompt.update(cx, |p, cx| p.set_text("fixture", cx));
        s.set_image(photo.clone(), false, cx)?;
        cx.notify();
        Ok(())
    })??;
    let click = |app: &mut HeadlessAppContext, pos| -> Result<()> {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            for event in [
                PlatformInput::MouseMove(MouseMoveEvent { position: pos, ..Default::default() }),
                PlatformInput::MouseDown(MouseDownEvent { position: pos, button: MouseButton::Left, click_count: 1, ..Default::default() }),
                PlatformInput::MouseUp(MouseUpEvent { position: pos, button: MouseButton::Left, click_count: 1, ..Default::default() }),
            ] { w.dispatch_event(event, cx); }
        })?;
        Ok(())
    };
    app.run_until_parked();
    let button = app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let scale = w.scale_factor();
        let quads = w.painted_quads();
        let tab = quads.iter().find(|q| q.background == solid_background(rgb(ACCENT))
            && q.bounds.size.height.0 == 32. * scale).expect("Source tab").bounds;
        let right = tab.origin.x.0 + tab.size.width.0;
        let center = quads.iter().filter(|q| q.background == solid_background(rgb(0x293240))
            && (q.bounds.center().y.0 - tab.center().y.0).abs() < scale
            && q.bounds.origin.x.0 >= right).min_by(|a,b| a.bounds.origin.x.0.total_cmp(&b.bounds.origin.x.0))
            .expect("Brush button").bounds.center();
        point(px(center.x.0 / scale), px(center.y.0 / scale))
    })?;
    let bounds = handle.update(&mut app, |s, _, _| {
        let b = s.bounds.get();
        let (aw, ah) = s.area.get();
        let (bw, bh) = (f32::from(b.size.width), f32::from(b.size.height));
        assert!(bw > 1. && bh > 1.);
        assert!((bw / bh - 96. / 160.).abs() < 0.01, "portrait layout, not raw landscape");
        assert!(bw <= aw + 1. && bh <= ah + 1.);
        assert!((bw-aw).abs() < 1. || (bh-ah).abs() < 1., "fit uses the available space");
        b
    })?;
    click(&mut app, button)?;
    app.run_until_parked();
    let target = handle.update(&mut app, |s, _, _| {
        let brush = s.active_brush().unwrap();
        assert_eq!(brush.size(), (96., 160.));
        assert_eq!(brush.composite().into_rgb8()[(0, 0)], raw[(0, 95)]);
        let frame = brush.frame.as_bytes(0).unwrap();
        assert_eq!(&frame[..4], &[raw[(0, 95)][2], raw[(0, 95)][1], raw[(0, 95)][0], 255]);
        let b = s.bounds.get();
        assert_eq!(b, bounds);
        point(b.origin.x + b.size.width * (10. / 96.), b.origin.y + b.size.height * (145. / 160.))
    })?;
    click(&mut app, target)?;
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        assert_eq!(s.source_paint.as_ref().unwrap().stroke_count(), 1);
        let path = s.jobs(cx)?.remove(0).input.unwrap();
        let painted = image::open(&path)?.into_rgb8();
        assert_eq!(painted.dimensions(), (96, 160));
        assert_eq!(painted[(10, 145)].0, [0, 0, 0], "click paints the displayed lower-left corner");
        assert_eq!(painted[(85, 145)], raw[(145, 10)], "untouched lower-right stays rotated");
        assert_eq!(painted[(10, 10)], raw[(10, 85)], "untouched upper-left stays rotated");
        assert_eq!(media::load_image(&path)?.into_rgb8(), painted, "painted snapshot is not rotated again");
        s.save_brush()?;
        assert_eq!(media::load_image(&s.history[0].0)?.into_rgb8(), painted);
        Ok(())
    })??;
    assert_eq!(std::fs::read(&photo)?, original_file);
    Ok(())
}

#[core::prelude::v1::test]
fn source_brush_click_drag_and_job_pixels() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let source = tmp.path().join("source.png");
    let other = tmp.path().join("other.png");
    let base = image::Rgba([190, 120, 58, 255]);
    let mut pixels = image::RgbaImage::from_pixel(100, 100, base);
    pixels.put_pixel(0, 0, image::Rgba([9, 8, 7, 0]));
    pixels.save(&source)?;
    image::RgbImage::from_pixel(100, 100, image::Rgb([20, 60, 200])).save(&other)?;
    let before = std::fs::read(&source)?;
    for entry in ["text_encoders/qwen3.5_9b_int8-test.gguf", "tokenizers/tokenizer_qwen3.5.json"] {
        let path = tmp.path().join(entry);
        std::fs::create_dir_all(path.parent().unwrap())?;
        std::fs::write(path, [])?;
    }
    let (tx, rx) = mpsc::channel();
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1420.), px(900.)), |_, cx| cx.new(|cx| {
        let mut s = Studio::new(cx);
        s.events.close();
        s.commands = tx; // Capture exactly what the UI sends; never run a model.
        s
    }))?;
    app.run_until_parked();
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        s.cat = Catalog::scan(tmp.path())?;
        s.cat.models = vec![Model {
            id: "fixture".into(), family: Family::QwenImage21,
            files: Default::default(), missing: vec![], preset_lora: None,
        }];
        s.cfg.output = tmp.path().join("out");
        s.prompt.update(cx, |p, cx| p.set_text("edit", cx));
        s.set_image(source.clone(), false, cx)?;
        assert!(s.source && s.result.is_none());
        assert_eq!(s.brush_opacity(), 1.);
        assert_eq!(s.effective_input()?.as_ref(), Some(&source));
        cx.notify();
        Ok(())
    })??;
    app.run_until_parked();
    // Click the real Brush control immediately to the right of the selected Source tab.
    let brush_button = app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let scale = w.scale_factor();
        let quads = w.painted_quads();
        let tab = quads.iter().find(|q| q.background == solid_background(rgb(ACCENT))
            && q.bounds.size.height.0 == 32. * scale).expect("Source tab").bounds;
        let right = tab.origin.x.0 + tab.size.width.0;
        let b = quads.iter().filter(|q| q.background == solid_background(rgb(0x293240))
            && (q.bounds.center().y.0 - tab.center().y.0).abs() < scale
            && q.bounds.origin.x.0 >= right).min_by(|a,b| a.bounds.origin.x.0.total_cmp(&b.bounds.origin.x.0))
            .expect("Brush button").bounds.center();
        point(px(b.x.0 / scale), px(b.y.0 / scale))
    })?;
    let gesture = |app: &mut HeadlessAppContext, from, to| -> Result<()> {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            for e in [
                PlatformInput::MouseMove(MouseMoveEvent { position: from, ..Default::default() }),
                PlatformInput::MouseDown(MouseDownEvent { position: from, button: MouseButton::Left, click_count: 1, ..Default::default() }),
                PlatformInput::MouseMove(MouseMoveEvent { position: to, pressed_button: Some(MouseButton::Left), ..Default::default() }),
                PlatformInput::MouseUp(MouseUpEvent { position: to, button: MouseButton::Left, click_count: 1, ..Default::default() }),
            ] { w.dispatch_event(e, cx); }
        })?;
        Ok(())
    };
    gesture(&mut app, brush_button, brush_button)?;
    let (from, to) = handle.update(&mut app, |s, _, _| {
        assert!(s.painting, "the UI button starts black paint before any result");
        let b = s.bounds.get();
        let p = |x, y| point(b.origin.x + b.size.width * x, b.origin.y + b.size.height * y);
        (p(0.35, 0.65), p(0.65, 0.65))
    })?;
    gesture(&mut app, from, to)?;
    let first = handle.update(&mut app, |s, _, cx| -> Result<PathBuf> {
        assert!(s.region.is_none(), "brush drag must not start a crop");
        let p = s.active_brush().unwrap();
        assert_eq!(p.stroke_count(), 1);
        let i = (65 * 100 + 50) * 4;
        assert_eq!(&p.frame.as_bytes(0).unwrap()[i..i + 4], &[0, 0, 0, 255]);
        let path = s.jobs(cx)?.remove(0).input.unwrap();
        assert_ne!(path, source);
        let painted = image::open(&path)?.into_rgba8();
        assert_eq!(painted.get_pixel(50, 65).0, [0, 0, 0, 255]);
        assert_eq!(painted.get_pixel(50, 20), &base);
        assert_eq!(painted.get_pixel(0, 0).0, [9, 8, 7, 0]);
        s.save_brush()?;
        let saved = &s.history[0].0;
        assert!(saved.starts_with(&s.cfg.output));
        assert_eq!(image::open(saved)?.into_rgba8(), painted);
        Ok(path)
    })??;
    gesture(&mut app, brush_button, brush_button)?;
    gesture(&mut app, from, point(to.x, to.y + px(12.)))?;
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        assert!(!s.painting);
        assert_eq!(s.displayed_file()?, Some(first.clone()));
        let crop = s.jobs(cx)?.remove(0);
        assert!(crop.region.is_some(), "turning off the brush allows crop drags again");
        assert_eq!(crop.input.as_ref(), Some(&first));
        s.resize(cx)?;
        let Command::Resize(resize) = rx.try_recv()? else { panic!("expected Resize"); };
        assert_eq!(resize.input, first);
        s.busy = false;
        s.toggle_reference(other.clone(), cx);
        assert!(s.showing_references());
        let job = s.jobs(cx)?.remove(0);
        assert_eq!(job.input.as_ref(), Some(&first));
        assert_eq!(job.refs, vec![other.clone()]);
        s.enhance_now(cx, false)?;
        let Command::Enhance(_, text) = rx.try_recv()? else { panic!("expected Enhance"); };
        assert_eq!(text.images, vec![first.clone(), other.clone()]);
        s.busy = false;
        s.toggle_brush()?;
        assert!(!s.showing_references(), "only the main image receives paint");
        let bounds = s.bounds.get();
        let pos = point(bounds.origin.x + bounds.size.width * 0.5, bounds.origin.y + bounds.size.height * 0.2);
        let track = s.brush_opacity_track.get();
        assert!(track.size.width > px(0.));
        s.brush_slide(1, track.center());
        assert!((s.brush_opacity() - 0.5).abs() < 0.001);
        s.brush_begin(pos);
        s.brush_end();
        let second = s.effective_input()?.unwrap();
        assert_ne!(first, second);
        assert_eq!(image::open(&second)?.into_rgba8().get_pixel(50, 20).0, [95, 60, 29, 255]);
        assert_eq!(image::open(&first)?.into_rgba8().get_pixel(50, 20), &base, "queued jobs use immutable snapshots");
        s.brush_undo();
        s.brush_undo();
        assert_eq!(s.effective_input()?.as_ref(), Some(&source));
        // An earlier queued job and its restore source retain the submitted pixels.
        assert_eq!(image::open(&first)?.into_rgba8().get_pixel(50, 65).0, [0, 0, 0, 255]);
        s.result_input = Some(first.clone());
        s.result = Some(other.clone());
        s.switch_view(false);
        s.toggle_brush()?;
        assert_eq!(s.brush_opacity(), 0.3, "result restoration starts at 30%, independent of source paint");
        s.brush_begin(pos);
        s.brush_end();
        let restored = s.active_brush().unwrap().composite().into_rgb8();
        assert_eq!(restored.get_pixel(50, 20).0, [71, 78, 157], "result brush restores 30% of the original color");
        assert_eq!(restored.get_pixel(1, 1).0, [20, 60, 200]);
        s.brush_slide(1, point(track.origin.x + track.size.width, track.origin.y));
        assert_eq!(s.brush_opacity(), 1.);
        s.brush_begin(pos);
        s.brush_end();
        assert_eq!(s.active_brush().unwrap().composite().into_rgb8()[(50, 20)].0, [190, 120, 58]);
        s.switch_view(true);
        assert!((s.brush_opacity() - 0.5).abs() < 0.001);
        s.switch_view(false);
        assert_eq!(s.brush_opacity(), 1., "changing tabs keeps the user's result setting");
        s.input(Some(other.clone()), cx);
        assert!(s.source_paint.is_none() && !s.painting);
        Ok(())
    })??;
    assert_eq!(std::fs::read(source)?, before, "brush, jobs and Save never overwrite the original");
    Ok(())
}

/// Run from a disposable directory containing this test exe + the shipping
/// iw.exe/DLL/tokenizer and settings.json pointing at existing local weights.
/// Never open user images or write to the actual app's settings/history.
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
        s.stats = sysmon::Status {
            cpu: 50., mem: 89., gpu: 90., vram: f32::NAN, temp: 105.,
        };
        cx.notify();
    })?;
    let monitor_left = |test: &mut HeadlessAppContext| test.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let scale = w.scale_factor();
        let mut bars = w.painted_quads().into_iter().filter(|q| {
            q.bounds.top().0 < 60. * scale && q.bounds.size.height.0 == 2. * scale
                && (q.background == solid_background(rgb(ACCENT))
                    || q.background == solid_background(rgb(0xff6b6b)))
        }).collect::<Vec<_>>();
        bars.sort_by(|a, b| a.bounds.left().0.total_cmp(&b.bounds.left().0));
        assert_eq!(bars.len(), 4, "missing readings leave the track empty");
        for (bar, (fraction, color)) in bars.iter().zip([
            (0.50, ACCENT), (0.89, ACCENT), (0.90, 0xff6b6b), (1., 0xff6b6b),
        ]) {
            assert!(bar.background == solid_background(rgb(color)));
            assert!((bar.bounds.size.width.0 - 69. * scale * fraction).abs() <= 1.);
        }
        bars[0].bounds.left()
    });
    let idle_left = monitor_left(&mut test)?;
    for (warm, busy) in [(true, false), (false, true)] {
        handle.update(&mut test, |s, _, cx| {
            s.warm = warm;
            s.busy = busy;
            cx.notify();
        })?;
        assert_eq!(monitor_left(&mut test)?, idle_left, "status shifted the monitor");
    }
    handle.update(&mut test, |s, _, cx| {
        s.busy = false;
        s.page = Page::Models;
        cx.notify()
    })?;
    capture(&mut test, "models")?;
    test.update_window(handle.into(), |_, w, cx| {
        let scale = w.scale_factor();
        let back = w.painted_quads().iter().find(|q|
            q.background == solid_background(rgb(0x293240))
                && q.bounds.size.width.0 == 34. * scale
                && q.bounds.size.height.0 == 34. * scale
                && q.bounds.right().0 < 322. * scale
        ).expect("square Back icon in the model picker").bounds.center();
        let position = point(px(back.x.0 / scale), px(back.y.0 / scale));
        for e in [
            PlatformInput::MouseMove(MouseMoveEvent { position, ..Default::default() }),
            PlatformInput::MouseDown(MouseDownEvent { position, button: MouseButton::Left, click_count: 1, ..Default::default() }),
            PlatformInput::MouseUp(MouseUpEvent { position, button: MouseButton::Left, click_count: 1, ..Default::default() }),
        ] { w.dispatch_event(e, cx); }
    })?;
    assert!(handle.update(&mut test, |s, _, _| s.page == Page::Controls)?);
    for page in [Page::Models, Page::Workflows, Page::Loras, Page::Upscalers, Page::VideoUpscalers] {
        for query in ["", "test"] {
            handle.update(&mut test, |s, w, cx| {
                s.open_picker(page, w, cx);
                if !query.is_empty() {
                    s.search.update(cx, |field, cx| field.set_text(query, cx));
                }
            })?;
            test.run_until_parked();
            test.update_window(handle.into(), |_, w, cx| {
                w.draw(cx).clear(cx);
                w.dispatch_keystroke(Keystroke::parse("escape").unwrap(), cx);
            })?;
            assert!(handle.update(&mut test, |s, _, _| s.page == Page::Controls)?);
        }
    }
    let temp = tempfile::tempdir()?;
    let file = temp.path().join("preview.png");
    image::RgbImage::from_fn(512, 512, |x, y| {
        image::Rgb([(x / 2) as u8, (y / 2) as u8, 147])
    })
    .save(&file)?;
    handle.update(&mut test, |s, w, cx| {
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
            let Command::Enhance(id, text) = rx.try_recv()? else { anyhow::bail!("no Enhance dispatch") };
            assert_eq!(text.images, vec![s.input.clone().unwrap()]);
            assert_eq!(text.region, Some([0.25, 0.25, 0.5, 0.5]));
            assert!(text.system.starts_with(EnhanceMode::Edit.system_prompt()));
            s.cancel.store(true, Ordering::Relaxed);
            s.event(Event::Enhanced(id, Ok("Late caption".into())), cx);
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

#[path = "studio/prompt_tests.rs"]
mod prompt_tests;

#[core::prelude::v1::test]
fn recent_files_toolbar_reopens_source() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let photo = dir.path().join("recent.png");
    image::RgbImage::new(64, 64).save(&photo)?;
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        s.cfg_ready = false;
        s.cfg.recent_files.clear();
        s.open_media(std::slice::from_ref(&photo), cx)?;
        s.input(None, cx);
        Ok(())
    })??;
    dimension_tests::click(&mut app, handle, point(px(399.), px(95.)))?;
    assert!(handle.update(&mut app, |s, _, _| s.recent_open)?);
    dimension_tests::click(&mut app, handle, point(px(490.), px(280.)))?;
    handle.update(&mut app, |s, _, _| {
        assert!(!s.recent_open);
        assert_eq!(s.input.as_ref(), Some(&photo));
        assert_eq!(s.cfg.recent_files, [photo]);
    })?;
    Ok(())
}

#[core::prelude::v1::test]
fn history_thumbnail_corners() -> Result<()> {
    let mut app = HeadlessAppContext::with_platform(
        gpui_platform::current_platform(true).text_system(),
        Arc::new(()),
        || Ok(Some(Box::new(WgpuHeadlessRenderer::new()?))),
    );
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    handle.update(&mut app, |s, _, cx| {
        s.cfg_ready = false;
        for (name, width, height) in [("wide.png", 128, 64), ("tall.png", 64, 128)] {
            let pixels = image::RgbaImage::from_pixel(width, height, image::Rgba([255; 4]));
            let frame = Arc::new(RenderImage::new(vec![image::Frame::new(pixels)]));
            s.thumbs.insert(name.into(), frame);
            s.history.push((name.into(), HistoryKind::Image));
        }
        s.input = Some("wide.png".into());
        cx.notify();
    })?;
    app.run_until_parked();
    let (scale, mut frames) = app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let scale = w.scale_factor();
        let frames = w.painted_quads().into_iter().map(|q| q.bounds)
            .filter(|b| b.size.width.0 == 46. * scale && b.size.height.0 == 46. * scale)
            .collect::<Vec<_>>();
        (scale, frames)
    })?;
    frames.sort_by_key(|b| b.left());
    frames.dedup();
    assert_eq!(frames.len(), 2);
    let image = app.capture_screenshot(handle.into())?;
    for (frame, border) in frames.iter().zip([3., 1.]) {
        let x = frame.left().0 as u32;
        let y = frame.top().0 as u32;
        let end = frame.size.width.0 as u32 - 1;
        let inset = (border * scale).round() as u32;
        assert!(image.get_pixel(x + end / 2, y + end / 2)[0] > 240);
        for dx in [inset, end - inset] {
            for dy in [inset, end - inset] {
                let pixel = image.get_pixel(x + dx, y + dy);
                assert!(pixel[0] < 180, "image leaked at {dx},{dy}: {pixel:?}");
            }
        }
    }
    Ok(())
}
