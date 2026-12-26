use super::*;

#[core::prelude::v1::test]
fn nested_resets_keep_only_the_current_group_visible() {
    let mut b = BrushState::paint(image::RgbaImage::from_pixel(16, 16, image::Rgba([210; 4])));
    let base = b.composite().to_rgba8();
    assert!(!b.reset());
    b.begin((2., 3.), 2., 1.);
    let first = b.composite().to_rgba8();
    assert!(b.reset(), "an in-flight stroke can also be cleared");
    assert!(!b.drawing() && !b.reset());
    b.begin((9., 8.), 2., 0.7);
    b.end();
    b.begin((6., 12.), 2., 0.5);
    b.end();
    let second_group = b.composite().to_rgba8();
    assert!(b.reset());
    assert_eq!(b.composite().to_rgba8(), base);
    assert!(b.undo());
    assert_eq!(b.composite().to_rgba8(), second_group);
    assert!(b.undo() && b.undo());
    assert_eq!(b.composite().to_rgba8(), base);
    assert_eq!(b.stroke_count(), 0);
    assert!(b.undo());
    assert_eq!(b.composite().to_rgba8(), first);
    assert!(b.undo());
    assert_eq!(b.composite().to_rgba8(), base);
    assert!(!b.undo() && !b.reset());
}

#[core::prelude::v1::test]
fn brush_toolbar_reset_undo_save_work_on_both_tabs() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let source = tmp.path().join("source.png");
    let result = tmp.path().join("result.png");
    let mut src = image::RgbaImage::from_pixel(120, 80, image::Rgba([200, 120, 60, 255]));
    src[(0, 0)] = image::Rgba([23, 18, 15, 0]);
    src.save(&source)?;
    let dst = image::RgbImage::from_pixel(120, 80, image::Rgb([20, 40, 170]));
    dst.save(&result)?;
    let originals = (std::fs::read(&source)?, std::fs::read(&result)?);
    // Minimum supported width: the new button must not clip the two icons.
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(980.), px(850.)), |_, cx| {
        cx.new(|cx| {
            let s = Studio::with_config(
                Ok(Config {
                    root: tmp.path().into(),
                    ..Default::default()
                }),
                cx,
            );
            s.events.close();
            s
        })
    })?;
    app.run_until_parked();
    let region = Some([0.1, 0.1, 0.35, 0.25]);
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        s.cfg.output = tmp.path().join("saved");
        s.settings.format = "png".into();
        s.set_image(source.clone(), false, cx)?;
        s.result_input = Some(source.clone());
        s.result = Some(result.clone());
        s.region = region;
        s.toggle_brush()?;
        cx.notify();
        Ok(())
    })??;
    app.run_until_parked();
    let draw = |s: &mut Studio| {
        let b = s.bounds.get();
        for x in [0.25, 0.65] {
            let p = point(
                b.origin.x + b.size.width * x,
                b.origin.y + b.size.height * 0.7,
            );
            s.brush_begin(p);
            s.brush_end();
        }
        assert_eq!(s.active_brush().unwrap().stroke_count(), 2);
    };
    // Discover the actual painted buttons after the opacity slider and dispatch
    // mouse events to them, rather than invoking the command methods directly.
    let buttons = |app: &mut HeadlessAppContext| -> Result<_> {
        app.run_until_parked();
        let (track, area) =
            handle.update(app, |s, _, _| (s.brush_opacity_track.get(), s.area.get()))?;
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            let mut actions: Vec<_> = w
                .painted_quads()
                .iter()
                .filter(|q| {
                    (q.background == solid_background(rgb(0x293240))
                        || q.background == solid_background(rgb(0x3b475a)))
                        && (q.bounds.center().y.0 / scale - f32::from(track.center().y)).abs() < 1.
                        && q.bounds.origin.x.0 / scale >= f32::from(track.right())
                        && q.bounds.size.height.0 == 34. * scale
                })
                .map(|q| q.bounds)
                .collect();
            actions.sort_by(|a, b| a.origin.x.0.total_cmp(&b.origin.x.0));
            actions.dedup();
            assert_eq!(
                actions.len(),
                3,
                "Reset, Undo, Save on one row: {actions:?}; track={track:?}, preview={area:?}"
            );
            assert_eq!(actions[1].size.width.0, 34. * scale, "square Undo icon");
            assert_eq!(actions[2].size.width.0, 34. * scale, "square Save icon");
            assert!(actions[2].right().0 / scale < f32::from(w.viewport_size().width));
            assert!(area.0 > 0.);
            actions
                .into_iter()
                .map(|b| point(px(b.center().x.0 / scale), px(b.center().y.0 / scale)))
                .collect::<Vec<_>>()
        })
    };
    let click = |app: &mut HeadlessAppContext, position| -> Result<()> {
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            for e in [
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
                w.dispatch_event(e, cx);
            }
        })?;
        app.run_until_parked();
        Ok(())
    };
    let snapshot = handle.update(&mut app, |s, _, cx| -> Result<_> {
        draw(s);
        cx.notify();
        Ok(s.effective_input()?.unwrap())
    })??;
    let painted = image::open(&snapshot)?.to_rgba8();
    assert_ne!(painted, src);
    let b = buttons(&mut app)?;
    click(&mut app, b[0])?;
    click(&mut app, b[0])?; // disabled: must not insert an empty undo entry
    handle.update(&mut app, |s, _, _| -> Result<()> {
        let brush = s.active_brush().unwrap();
        assert!(!brush.can_reset() && brush.can_undo());
        assert_eq!(brush.composite().to_rgba8(), src);
        assert_eq!(s.effective_input()?.as_ref(), Some(&source));
        assert_eq!(s.region, region);
        assert_eq!(s.brush_opacity(), 1.);
        Ok(())
    })??;
    click(&mut app, b[1])?;
    click(&mut app, b[2])?;
    let saved_source = handle.update(&mut app, |s, _, cx| -> Result<_> {
        assert_eq!(s.active_brush().unwrap().composite().to_rgba8(), painted);
        let saved = s.history[0].0.clone();
        assert!(saved.starts_with(&s.cfg.output));
        assert_eq!(image::open(&saved)?.to_rgba8(), painted);
        s.switch_view(false);
        s.toggle_brush()?;
        draw(s);
        assert_eq!(s.brush_opacity(), 0.3);
        cx.notify();
        Ok(saved)
    })??;
    let restored = handle.update(&mut app, |s, _, _| {
        s.active_brush().unwrap().composite().to_rgb8()
    })?;
    assert_ne!(restored, dst);
    let b = buttons(&mut app)?;
    click(&mut app, b[0])?;
    handle.update(&mut app, |s, _, _| -> Result<()> {
        let brush = s.active_brush().unwrap();
        assert!(!brush.can_reset() && brush.can_undo());
        assert_eq!(
            brush.composite().to_rgb8(),
            dst,
            "Reset means result, not original input"
        );
        assert!(
            brush
                .mask_preview
                .as_ref()
                .unwrap()
                .as_bytes(0)
                .unwrap()
                .iter()
                .all(|&x| x == 255)
        );
        assert_eq!(
            s.source_paint.as_ref().unwrap().composite().to_rgba8(),
            painted
        );
        assert_eq!(s.result.as_ref(), Some(&result));
        assert_eq!(s.region, region);
        assert_eq!(s.brush_opacity(), 0.3);
        Ok(())
    })??;
    click(&mut app, b[1])?;
    click(&mut app, b[2])?;
    handle.update(&mut app, |s, _, _| -> Result<()> {
        let saved = s.result.as_ref().unwrap();
        assert!(saved.starts_with(&s.cfg.output) && saved != &saved_source);
        assert_eq!(image::open(saved)?.to_rgb8(), restored);
        assert_eq!(
            s.active_brush().unwrap().stroke_count(),
            0,
            "Save result starts a new base"
        );
        Ok(())
    })??;
    assert_eq!(
        image::open(&snapshot)?.to_rgba8(),
        painted,
        "already queued snapshots survive"
    );
    assert_eq!(
        originals,
        (std::fs::read(&source)?, std::fs::read(&result)?)
    );
    Ok(())
}
