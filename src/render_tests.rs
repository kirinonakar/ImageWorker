use super::*;
use gpui_renderer_wgpu::WgpuHeadlessRenderer;

#[path = "studio/dimension_tests.rs"]
mod dimension_tests;

#[path = "studio/enhance_queue_tests.rs"]
mod enhance_queue_tests;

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
#[path = "studio/prompt_tests.rs"]
mod prompt_tests;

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

#[core::prelude::v1::test]
fn narrow_toolbar_keeps_zoom_and_opens_more() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let source = tmp.path().join("source.png");
    image::RgbImage::new(100, 100).save(&source)?;
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(980.), px(650.)), |_, cx| cx.new(Studio::new))?;
    handle.update(&mut app, |s, _, cx| {
        s.events.close();
        s.cat.models.clear();
        s.set_image(source, false, cx)
    })??;
    let draw = |app: &mut HeadlessAppContext| {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| w.draw(cx).clear(cx))?;
        handle.update(app, |s, _, _| s.zoom_track.get())
    };
    let track = draw(&mut app)?;
    assert_eq!(track.size.width, px(150.));
    assert_eq!(track.right(), px(980. - 18. - 58. - 6.));
    handle.update(&mut app, |s, _, cx| {
        s.region = Some([0.1, 0.1, 0.8, 0.8]);
        cx.notify();
    })?;
    assert_eq!(draw(&mut app)?, track);
    let more = app.update_window(handle.into(), |_, w, _| {
        let scale = w.scale_factor();
        w.painted_quads()
            .iter()
            .filter_map(|q| {
                let b = q.bounds;
                let p = point(px(b.center().x.0 / scale), px(b.center().y.0 / scale));
                (b.size.width.0 == 34. * scale
                    && b.size.height.0 == 34. * scale
                    && (p.y - track.center().y).abs() <= px(1.)
                    && p.x < track.left())
                .then_some(p)
            })
            .max_by_key(|p| p.x)
            .unwrap()
    })?;
    dimension_tests::click(&mut app, handle, more)?;
    assert_eq!(draw(&mut app)?, track);
    assert_eq!(
        handle.update(&mut app, |s, _, _| s.open_choice)?,
        Some(toolbar::MORE)
    );
    app.update_window(handle.into(), |_, w, cx| {
        let scale = w.scale_factor();
        assert!(
            w.painted_quads().iter().any(|q| {
                let b = q.bounds;
                b.size.width.0 == 84. * scale
                    && b.size.height.0 == 34. * scale
                    && b.origin.x.0 > 322. * scale
                    && px(b.origin.y.0 / scale) > track.bottom()
            }),
            "background removal should be in the popup"
        );
        w.dispatch_keystroke(Keystroke::parse("escape").unwrap(), cx);
    })?;
    assert_eq!(handle.update(&mut app, |s, _, _| s.open_choice)?, None);
    dimension_tests::click(&mut app, handle, more)?;
    draw(&mut app)?;
    let model = app.update_window(handle.into(), |_, w, _| {
        let scale = w.scale_factor();
        w.painted_quads()
            .iter()
            .find_map(|q| {
                let b = q.bounds;
                (b.size.width.0 == 100. * scale
                    && b.size.height.0 == 34. * scale
                    && b.origin.x.0 > 322. * scale
                    && px(b.origin.y.0 / scale) > track.bottom())
                .then(|| point(px(b.center().x.0 / scale), px(b.center().y.0 / scale)))
            })
            .expect("upscale model in the popup")
    })?;
    dimension_tests::click(&mut app, handle, model)?;
    handle.update(&mut app, |s, _, _| {
        assert!(s.page == Page::Upscalers);
        assert!(s.open_choice.is_none());
    })?;
    Ok(())
}
