use super::*;

#[core::prelude::v1::test]
fn video_upscaler_selector_dispatches_only_on_run_and_keeps_image_preset() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("short.mp4");
    let (tx, rx) = mpsc::channel();
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(980.), px(850.)), |_, cx| {
        cx.new(|cx| {
            let mut s = Studio::with_config(Ok(Config {
                root: tmp.path().into(), output: tmp.path().into(),
                ..Default::default()
            }), cx);
            s.events.close();
            s.cfg_ready = false; // Don't modify any real preset.
            s.commands = tx;
            s.source = true;
            s.source_video = Some(input.clone());
            s.result = Some(tmp.path().join("previous.mp4"));
            s.video_result = true;
            s.settings.upscale = "image-only".into();
            for (id, arch) in [("01-ESRGAN", "esrgan"), ("02-MoSR", "mosr"), ("03-ImageSR", "kandinsky"), ("04-SRVGG", "srvgg")] {
                let path = tmp.path().join(id);
                std::fs::write(&path, []).unwrap(); // Only intercept the command; no worker/GPU is run.
                s.cat.upscalers.insert(id.into(), Upscaler { path, arch: arch.into(), vae: None });
            }
            s
        })
    })?;
    let rects = |app: &mut HeadlessAppContext, colors: &[u32]| -> Result<Vec<Bounds<Pixels>>> {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            w.painted_quads().iter()
                .filter(|q| colors.iter().any(|&c| q.background == solid_background(rgb(c))))
                .map(|q| {
                    let b = q.bounds;
                    Bounds::new(point(px(b.origin.x.0 / scale), px(b.origin.y.0 / scale)),
                                size(px(b.size.width.0 / scale), px(b.size.height.0 / scale)))
                })
                .collect()
        })
    };
    let click = |app: &mut HeadlessAppContext, position| -> Result<()> {
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            for e in [
                PlatformInput::MouseMove(MouseMoveEvent { position, ..Default::default() }),
                PlatformInput::MouseDown(MouseDownEvent { position, button: MouseButton::Left, click_count: 1, ..Default::default() }),
                PlatformInput::MouseUp(MouseUpEvent { position, button: MouseButton::Left, click_count: 1, ..Default::default() }),
            ] { w.dispatch_event(e, cx); }
        })?;
        app.run_until_parked();
        Ok(())
    };
    let model_button = |app: &mut HeadlessAppContext| -> Result<Bounds<Pixels>> {
        rects(app, &[0x293240, 0x3b475a])?.into_iter()
            .find(|b| b.origin.x > px(322.) && b.size == size(px(110.), px(34.)))
            .context("video model selector")
    };
    let initial_image_scale = handle.update(&mut app, |s, _, cx| s.fields["upscale_scale"].read(cx).text())?;
    let selector = model_button(&mut app)?;
    click(&mut app, selector.center())?;
    handle.update(&mut app, |s, _, _| {
        assert!(s.page == Page::VideoUpscalers);
        assert!(s.cfg.video_upscale.is_empty(), "default is VSR");
        assert!(!s.busy);
    })?;
    // VSR has a single-line row. Only ESRGAN, SRVGG and MoSR get two-line model cards.
    let mut cards: Vec<_> = rects(&mut app, &[0x232b36, 0x354455])?.into_iter()
        .filter(|b| b.origin.x < px(322.) && b.size.width > px(200.) && b.size.height > px(40.))
        .collect();
    cards.sort_by_key(|b| b.origin.y);
    cards.dedup();
    assert_eq!(cards.len(), 3, "image-only diffusion checkpoint must be hidden: {cards:?}");
    click(&mut app, cards[2].center())?;
    handle.update(&mut app, |s, _, cx| {
        assert!(s.page == Page::Controls);
        assert_eq!(s.cfg.video_upscale, "04-SRVGG");
        assert_eq!(s.settings.upscale, "image-only");
        assert_eq!(s.video_upscale_scale.read(cx).text(), "0");
        assert_eq!(s.fields["upscale_scale"].read(cx).text(), initial_image_scale);
        assert!(!s.busy);
        assert!(rx.try_recv().is_err(), "choosing a model must not start a filter");
        // Invalid text or values are not silently converted to the native scale.
        for bad in ["", "NaN", "9", "-1"] {
            s.video_upscale_scale.update(cx, |f, cx| f.set_text(bad, cx));
            assert!(s.filter_video(true, cx).is_err());
            assert!(!s.busy);
            assert!(rx.try_recv().is_err());
        }
        s.video_upscale_scale.update(cx, |f, cx| f.set_text("1.5", cx));
        cx.notify();
    })?;
    let selector = model_button(&mut app)?;
    let mut buttons = rects(&mut app, &[0x293240, 0x3b475a])?;
    buttons.retain(|b| b.origin.x >= px(340.) && b.origin.y > px(47.) && b.origin.y < px(200.));
    buttons.dedup();
    let run = buttons.iter().copied()
        .filter(|b| b.size.height == px(34.) && (b.origin.y > selector.origin.y + px(8.)
            || (b.origin.x > selector.origin.x && (b.origin.y - selector.origin.y).abs() < px(8.))))
        .max_by_key(|b| (b.origin.y, b.origin.x)).with_context(|| format!("run button; selector={selector:?} buttons={buttons:?}"))?;
    assert!(run.origin.x + run.size.width <= px(980.), "scale and run must fit minimum window");
    click(&mut app, run.center())?;
    let Command::VideoFilter { filter: film::VideoFilter::Esrgan { path, scale }, input: seen, .. }
        = rx.try_recv()? else { anyhow::bail!("wrong filter command") };
    assert_eq!(path, tmp.path().join("04-SRVGG"));
    assert_eq!(seen, input);
    assert_eq!(scale, 1.5);
    handle.update(&mut app, |s, _, cx| {
        assert!(s.busy);
        assert_eq!(s.cfg.video_upscale_scale, Some(1.5));
        assert_eq!(s.fields["upscale_scale"].read(cx).text(), initial_image_scale);
    })?;
    Ok(())
}
