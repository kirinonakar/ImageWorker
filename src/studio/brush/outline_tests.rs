use super::*;
#[path = "../../../tests/fixtures/orientation.rs"]
mod orientation;

#[core::prelude::v1::test]
fn outline_width_scales_with_the_image_not_the_box() {
    for (w, h, expected) in [
        (256, 1000, 3),
        (1280, 720, 4),
        (2100, 1024, 5),
        (1100, 2000, 6),
        (2160, 3840, 11),
    ] {
        assert_eq!(outline::thickness(w, h), expected);
        for end in [(31., 31.), (90., 130.)] {
            let edges = outline::strips((1., 1.), end, w, h).unwrap();
            assert_eq!(edges[0][3], expected);
            assert_eq!(edges[2][2], expected);
        }
    }
}

#[core::prelude::v1::test]
fn red_edges_are_hollow_ordered_and_undoable() {
    let base = image::RgbaImage::from_pixel(40, 32, image::Rgba([23, 42, 71, 0]));
    let mut b = BrushState::paint(base.clone());
    b.tool = BrushTool::RedBox;
    b.begin((9., 8.), 6., 1.);
    b.end();
    assert_eq!(b.stroke_count(), 0, "clicks do not add ink");
    b.begin((21., 18.), 100., 1.);
    b.extend((17., 14.));
    b.end();
    assert_eq!(
        b.stroke_count(),
        0,
        "too small for 3 px borders and a hollow center"
    );
    assert_eq!(b.composite().to_rgba8(), base);
    b.begin((21., 18.), 100., 1.);
    b.extend((15., 12.));
    b.end();
    let tiny = b.composite().to_rgba8();
    assert_eq!(
        tiny[(18, 15)],
        base[(18, 15)],
        "a 7 px box leaves its central pixel untouched"
    );
    assert_eq!(tiny[(17, 15)].0, [255, 0, 0, 255]);
    b.undo();
    b.begin((30., 25.), 2., 0.5);
    b.extend((2., 4.));
    b.extend((8., 9.));
    b.end();
    let boxed = b.composite().to_rgba8();
    for (x, y, p) in boxed.enumerate_pixels() {
        let edge = (8..=30).contains(&x)
            && (9..=25).contains(&y)
            && (!(11..=27).contains(&x) || !(12..=22).contains(&y));
        assert_eq!(
            *p,
            if edge {
                image::Rgba([255, 0, 0, 128])
            } else {
                base[(x, y)]
            }
        );
    }
    b.tool = BrushTool::Freehand;
    b.begin((18.5, 9.5), 2., 1.);
    b.end();
    assert_eq!(
        b.composite().to_rgba8()[(18, 9)].0,
        [0, 0, 0, 255],
        "black over red"
    );
    b.tool = BrushTool::RedBox;
    b.begin((-5., 9.), 1., 0.5);
    b.extend((39., 30.));
    b.end();
    let layered = b.composite().to_rgba8();
    assert_eq!(layered[(18, 9)].0, [128, 0, 0, 255], "red over black");
    assert_eq!(layered[(0, 9)].0, [255, 0, 0, 128], "clipped edge");
    assert!(b.reset());
    assert_eq!(b.composite().to_rgba8(), base);
    assert!(b.undo());
    assert_eq!(b.composite().to_rgba8(), layered);
    assert!(b.undo() && b.undo());
    assert_eq!(b.composite().to_rgba8(), boxed);
    assert!(b.undo());
    assert_eq!(b.composite().to_rgba8(), base);
}

#[core::prelude::v1::test]
fn drag_red_box_on_zoomed_oriented_source() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let source = tmp.path().join("rotated.jpg");
    orientation::write(&source, &orientation::quadrants(), 6)?;
    let original_bytes = std::fs::read(&source)?;
    let base = media::load_image(&source)?.into_rgba8();
    assert_eq!(base.dimensions(), (96, 160));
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
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        s.cfg.output = tmp.path().join("out");
        s.cat.models = vec![Model {
            id: "fixture".into(),
            family: Family::QwenImage21,
            files: Default::default(),
            missing: vec![],
            preset_lora: None,
        }];
        s.prompt.update(cx, |p, cx| p.set_text("edited image", cx));
        s.settings.format = "png".into();
        s.set_image(source.clone(), false, cx)?;
        s.toggle_brush()?;
        assert!(!s.box_active() && s.brush_opacity() == 1.);
        s.zoom = 1.4;
        cx.notify();
        Ok(())
    })??;
    app.run_until_parked();
    let selector = app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let scale = w.scale_factor();
        let b = w
            .painted_quads()
            .iter()
            .find(|q| {
                q.border_color == Hsla::from(rgb(0xff4747))
                    && (q.bounds.size.height.0 / scale - 13.).abs() < 0.1
            })
            .expect("rendered outline tool")
            .bounds;
        point(px(b.center().x.0 / scale), px(b.center().y.0 / scale))
    })?;
    let mov = |position, pressed_button| {
        PlatformInput::MouseMove(MouseMoveEvent {
            position,
            pressed_button,
            ..Default::default()
        })
    };
    let down = |position| {
        PlatformInput::MouseDown(MouseDownEvent {
            position,
            button: MouseButton::Left,
            click_count: 1,
            ..Default::default()
        })
    };
    let up = |position| {
        PlatformInput::MouseUp(MouseUpEvent {
            position,
            button: MouseButton::Left,
            click_count: 1,
            ..Default::default()
        })
    };
    let dispatch = |app: &mut HeadlessAppContext, events: Vec<PlatformInput>| -> Result<()> {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            for e in events {
                w.dispatch_event(e, cx);
            }
        })?;
        app.run_until_parked();
        Ok(())
    };
    dispatch(
        &mut app,
        vec![mov(selector, None), down(selector), up(selector)],
    )?;
    let (anchor, prev, last) = handle.update(&mut app, |s, _, _| {
        assert!(s.box_active());
        let b = s.bounds.get();
        let p = |x: f32, y: f32| {
            point(
                b.origin.x + b.size.width * x / 96.,
                b.origin.y + b.size.height * y / 160.,
            )
        };
        (p(74.5, 117.5), p(36.5, 91.5), p(19.5, 81.5))
    })?;
    dispatch(
        &mut app,
        vec![
            mov(anchor, None),
            down(anchor),
            mov(prev, Some(MouseButton::Left)),
        ],
    )?;
    app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        assert_eq!(
            w.painted_quads()
                .iter()
                .filter(|q| q.background == solid_background(rgb(0xff0000)))
                .count(),
            4,
            "live preview renders just the four red edges"
        );
    })?;
    // Release at a new point without an intervening move; commit that final corner.
    dispatch(&mut app, vec![up(last)])?;
    let snapshot = handle.update(&mut app, |s, _, cx| -> Result<_> {
        assert_eq!(s.active_brush().unwrap().stroke_count(), 1);
        assert_eq!(s.region, None, "no crop selection during a brush drag");
        let job = s.jobs(cx)?.remove(0);
        let path = job.input.unwrap();
        let written = media::load_image(&path)?.to_rgba8();
        let red = image::Rgba([255, 0, 0, 255]);
        assert_eq!(written.dimensions(), base.dimensions());
        for (x, y, p) in written.enumerate_pixels() {
            let border = (19..=74).contains(&x)
                && (81..=117).contains(&y)
                && (!(22..=71).contains(&x) || !(84..=114).contains(&y));
            assert_eq!(*p, if border { red } else { base[(x, y)] }, "({x},{y})");
        }
        s.save_brush()?;
        assert_eq!(image::open(&s.history[0].0)?.to_rgba8(), written);
        s.brush_reset();
        assert_eq!(s.effective_input()?.as_ref(), Some(&source));
        s.brush_undo();
        assert_eq!(s.active_brush().unwrap().composite().to_rgba8(), written);
        s.brush_undo();
        assert_eq!(s.active_brush().unwrap().composite().to_rgba8(), base);
        s.result_input = Some(source.clone());
        s.result = Some(path.clone());
        s.switch_view(false);
        s.toggle_brush()?;
        assert!(!s.box_active() && s.brush_opacity() == 0.3);
        cx.notify();
        Ok(path)
    })??;
    app.run_until_parked();
    app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        assert!(
            w.painted_quads()
                .iter()
                .all(|q| q.border_color != Hsla::from(rgb(0xff4747))),
            "result toolbar has no outline tool"
        );
    })?;
    assert_ne!(
        image::open(snapshot)?.to_rgba8(),
        base,
        "queued snapshots still contain edges"
    );
    assert_eq!(std::fs::read(source)?, original_bytes);
    Ok(())
}
