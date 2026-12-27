use super::dimensions::video_size_from;
use super::*;
#[path = "../../tests/fixtures/orientation.rs"]
mod orientation;

fn video_model(family: Family, spatial: bool) -> Model {
    let mut model = Model {
        id: "video-fixture".into(),
        family,
        files: Default::default(),
        missing: vec![],
        preset_lora: None,
    };
    if spatial {
        model
            .files
            .insert("ltx_spatial".into(), "spatial.safetensors".into());
    }
    model
}

#[core::prelude::v1::test]
fn video_aspect_fit_balances_area_and_ratio_and_respects_native_limits() {
    for (family, spatial, align, frames, native_frames) in [
        (Family::Wan22, false, 16, 81, 81),
        (Family::MiniMaxH3, false, 32, 124, 124),
        (Family::Ltx25, false, 32, 121, 121),
        (Family::Ltx25, true, 2, 121, 121),
    ] {
        let model = video_model(family, spatial);
        for &(iw, ih) in &[(1920, 1080), (2160, 3840), (320, 2048), (3200, 3200)] {
            let (w, h) = video_size_from(&model, 0.98, (iw, ih), frames);
            assert_eq!((w % align, h % align), (0, 0));
            assert!(w.abs_diff(h) > 0 || iw == ih);
            assert_eq!(w > h, iw > ih);
            let area_err = ((w * h) as f32 / (1024. * 1024. * 0.98) - 1.).abs();
            let ratio_err = (w as f32 * ih as f32 / (h as f32 * iw as f32) - 1.).abs();
            assert!(
                area_err < 0.05 && ratio_err < 0.05,
                "{family:?}: {w}×{h}: {area_err}/{ratio_err}"
            );
            let (sw, sh) = video_size_from(&model, 0.98, (ih, iw), frames);
            assert_eq!((w, h), (sh, sw));
        }
        let (w, h) = video_size_from(&model, 0.98, (6400, 100), frames);
        assert_eq!(w, 4096);
        assert!(((w * h) as f32 / (1024. * 1024. * 0.98) - 1.).abs() < 0.05);
        assert_eq!(video_size_from(&model, 1000., (4, 4), 9), (4096, 4096));
        let (w, h) = video_size_from(&model, 16., (1919, 1080), 481);
        let (cw, ch) = if spatial {
            (
                w.next_multiple_of(64).max(128),
                h.next_multiple_of(64).max(128),
            )
        } else {
            (w, h)
        };
        let aligned_frames = if family == Family::MiniMaxH3 {
            481u64.saturating_sub(5).next_multiple_of(17) + 5
        } else {
            481
        };
        assert!(u64::from(cw) * u64::from(ch) * aligned_frames <= VIDEO_PIXEL_BUDGET);
        let mut s = model.defaults();
        (s.width, s.height, s.frames) = (w, h, native_frames);
        s.validate(&model).unwrap();
    }
}

// Inspect the actual painted checkbox (beside the MP field, above the aspect selector),
// including its active color, instead of just asserting the width comparison in isolation.
fn orientation_row(
    app: &mut HeadlessAppContext,
    handle: WindowHandle<Studio>,
) -> Result<(Point<Pixels>, bool, Point<Pixels>)> {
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
        let anchor = ratio.center();
        (
            point(px(center.x.0 / scale), px(center.y.0 / scale)),
            on,
            point(px(anchor.x.0 / scale), px(anchor.y.0 / scale)),
        )
    })
}
fn checkbox(
    app: &mut HeadlessAppContext,
    handle: WindowHandle<Studio>,
) -> Result<(Point<Pixels>, bool)> {
    orientation_row(app, handle).map(|(pos, checked, _)| (pos, checked))
}

fn choose_preset(
    app: &mut HeadlessAppContext,
    handle: WindowHandle<Studio>,
    index: usize,
) -> Result<()> {
    let (_, _, anchor) = orientation_row(app, handle)?;
    click(app, handle, anchor)?;
    assert_eq!(handle.update(app, |s, _, _| s.open_choice)?, Some("ratio"));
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
        assert_eq!(
            rows.len(),
            7,
            "one square plus six presets of the chosen orientation"
        );
        let center = rows[index].center();
        point(px(center.x.0 / scale), px(center.y.0 / scale))
    })?;
    click(app, handle, option)?;
    assert_eq!(handle.update(app, |s, _, _| s.open_choice)?, None);
    Ok(())
}
pub(super) fn click(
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

fn match_button(
    app: &mut HeadlessAppContext,
    handle: WindowHandle<Studio>,
) -> Result<Point<Pixels>> {
    app.run_until_parked();
    app.update_window(handle.into(), |_, window, cx| {
        window.draw(cx).clear(cx);
        let scale = window.scale_factor();
        let quads = window.painted_quads();
        let ratio = quads
            .iter()
            .find(|q| {
                q.background == solid_background(rgb(0x2b3544))
                    && q.bounds.size.width.0 > 200. * scale
                    && q.bounds.size.height.0 > 36. * scale
            })
            .expect("ratio selector")
            .bounds;
        let button = quads
            .iter()
            .filter(|q| {
                let b = q.bounds;
                [0x293240, 0x3b475a]
                    .iter()
                    .any(|&c| q.background == solid_background(rgb(c)))
                    && (b.size.width.0 - ratio.size.width.0).abs() < 2. * scale
                    && (b.origin.x.0 - ratio.origin.x.0).abs() < 2. * scale
                    && (b.size.height.0 - 34. * scale).abs() < 1.1 * scale
                    && b.origin.y.0 > ratio.origin.y.0 + ratio.size.height.0
            })
            .min_by(|a, b| a.bounds.origin.y.0.total_cmp(&b.bounds.origin.y.0))
            .expect("visible match button");
        let c = button.bounds.center();
        point(px(c.x.0 / scale), px(c.y.0 / scale))
    })
}

#[core::prelude::v1::test]
fn video_match_button_keeps_mp_uses_primary_oriented_aspect_and_freezes_queue() -> Result<()> {
    if std::env::var_os("IW_TEST_MATCH_ASPECT_CHILD").is_none() {
        let dir = tempfile::tempdir()?;
        let status = std::process::Command::new(std::env::current_exe()?)
            .arg("dimension_tests::video_match_button_keeps_mp_uses_primary_oriented_aspect_and_freezes_queue")
            .env("IW_TEST_MATCH_ASPECT_CHILD","1")
            .env("IMAGEWORKER_HOME",dir.path()).status()?;
        assert!(status.success());
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let primary = dir.path().join("rotated.jpg");
    orientation::write(&primary, &orientation::quadrants(), 6)?;
    assert_eq!(media::dimensions(&primary)?, (96, 160));
    let last = dir.path().join("landscape.png");
    image::RgbImage::new(1920, 1080).save(&last)?;
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| {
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
            let mut m = video_model(Family::Ltx25, true);
            m.id = "ltx-fixture".into();
            s.cat.models = vec![m.clone()];
            s.load_fields(m.defaults(), cx);
            s.prompt
                .update(cx, |f, cx| f.set_text("silent moving shapes", cx));
            s
        })
    })?;
    let (_, before_landscape) = checkbox(&mut app, handle)?;
    assert!(before_landscape);
    handle.update(&mut app, |s, _, cx| {
        let size = s.pixel_size(cx);
        s.match_input_size(cx); // no input: no-op
        assert_eq!(s.pixel_size(cx), size);
        s.input = Some(primary.clone());
        s.refs = vec![last.clone()];
        s.mp.update(cx, |f, cx| f.set_text("1.25", cx));
        cx.notify();
    })?;
    app.run_until_parked();
    let before = handle.update(&mut app, |s, _, cx| -> Result<_> {
        apply_language(Some("en"));
        assert_eq!(s.match_input_label(), "Match Input Aspect Ratio");
        apply_language(Some("ko"));
        assert_eq!(s.match_input_label(), "입력 비율에 맞추기");
        apply_language(Some("en"));
        s.busy = true;
        s.enqueue(cx)?;
        Ok(s.pixel_size(cx))
    })??;
    assert!(before.0 > before.1);
    let pos = match_button(&mut app, handle)?;
    click(&mut app, handle, pos)?;
    let expected = video_size_from(&video_model(Family::Ltx25, true), 1.25, (96, 160), 121);
    let after = handle.update(&mut app, |s, _, cx| -> Result<_> {
        assert_eq!(s.mp.read(cx).text(), "1.25");
        assert_eq!(s.aspect, (3., 5.));
        assert_eq!(s.input.as_deref(), Some(primary.as_path()));
        assert_eq!(s.refs.as_slice(), &[last.clone()]);
        let Queued::Render { job, .. } = s.queue.front().unwrap() else {
            panic!("queued render")
        };
        assert_eq!((job.settings.width, job.settings.height), before);
        let new = s.jobs(cx)?;
        assert_eq!((new[0].settings.width, new[0].settings.height), expected);
        Ok(s.pixel_size(cx))
    })??;
    assert_eq!(after, expected);
    assert!(!checkbox(&mut app, handle)?.1);
    let pos = match_button(&mut app, handle)?;
    click(&mut app, handle, pos)?;
    assert_eq!(handle.update(&mut app, |s, _, cx| s.pixel_size(cx))?, after);
    handle.update(&mut app, |s, _, cx| {
        let image_model = video_model(Family::Sdxl, false);
        s.cat.models.push(image_model.clone());
        s.current = 1;
        s.load_fields(image_model.defaults(), cx);
        s.refs.clear();
        assert_eq!(s.match_input_label(), "Match input size");
        cx.notify();
    })?;
    let pos = match_button(&mut app, handle)?;
    click(&mut app, handle, pos)?;
    assert_eq!(
        handle.update(&mut app, |s, _, cx| s.pixel_size(cx))?,
        (96, 160)
    );
    // Pika FL2VA historically overrode the budget with a fixed 0.98 MP
    // when loading a model with an input. Opening/replacing inputs must
    // retain the budget as well as the explicit match button.
    handle.update(&mut app, |s, _, cx| {
        let mut pika = video_model(Family::MiniMaxH3, false);
        pika.id = "pika_h3_flex_fl2va".into();
        s.cat.models.push(pika.clone());
        s.current = 2;
        let mut preset = pika.defaults();
        (preset.width, preset.height, preset.frames) = (1536, 864, 124);
        s.load(preset, cx);
        assert_eq!(s.mp.read(cx).text(), "1.27");
        assert_eq!(
            s.pixel_size(cx),
            video_size_from(&pika, 1.27, (96, 160), 124)
        );
        s.input(Some(last.clone()), cx);
        assert_eq!(s.mp.read(cx).text(), "1.27");
        assert_eq!(
            s.pixel_size(cx),
            video_size_from(&pika, 1.27, (1920, 1080), 124)
        );
        assert_eq!(s.match_input_label(), "Match Input Aspect Ratio");
        cx.notify();
    })?;
    assert!(before != after);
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
    // Wide -> 1:1 stays checked. The checkbox alone never opens the menu or
    // changes MP/aspect/pixels, and the next menu click offers the chosen list.
    let square_state = |app: &mut HeadlessAppContext, checked: bool| -> Result<Point<Pixels>> {
        let (pos, on) = checkbox(app, handle)?;
        assert_eq!(on, checked);
        handle.update(app, |s, _, cx| {
            let expected = size_from(1., 1., 1.);
            let settings = s.read(cx).unwrap();
            assert_eq!((settings.width, settings.height), expected);
            assert_eq!(s.mp.read(cx).text(), "1");
            assert_eq!(s.aspect.0 / s.aspect.1, 1.);
            assert_eq!(s.open_choice, None);
        })?;
        Ok(pos)
    };
    choose_preset(&mut app, handle, 0)?; // 1:1 from 21:9
    pos = square_state(&mut app, true)?;
    click(&mut app, handle, pos)?;
    square_state(&mut app, false)?;
    choose_preset(&mut app, handle, 1)?; // portrait list
    check(&mut app, size_from(1., 4., 5.))?;
    choose_preset(&mut app, handle, 0)?; // 1:1 from 4:5
    pos = square_state(&mut app, false)?;
    click(&mut app, handle, pos)?;
    square_state(&mut app, true)?;

    // A saved square retains its list on reload; incompatible old flags on
    // rectangles are ignored (checked at startup above).
    app.advance_clock(Duration::from_millis(410));
    app.run_until_parked();
    assert!(Config::read()?.size.unwrap().landscape);
    handle.update(&mut app, |s, _, cx| {
        s.landscape = false;
        s.apply_saved_size(cx);
        cx.notify();
    })?;
    square_state(&mut app, true)?;
    choose_preset(&mut app, handle, 1)?; // landscape list
    check(&mut app, size_from(1., 5., 4.))?;

    // Even when a near-square custom ratio rounds to equal pixel dimensions,
    // toggling only changes the list preference, not the custom ratio.
    edit(&mut app, true, "1.04:1")?;
    edit(&mut app, false, "0.05")?;
    let square = size_from(0.05, 1.04, 1.);
    assert_eq!(square.0, square.1);
    let (pos, on) = checkbox(&mut app, handle)?;
    assert!(on);
    click(&mut app, handle, pos)?;
    assert!(!checkbox(&mut app, handle)?.1);
    handle.update(&mut app, |s, _, cx| {
        assert_eq!(s.pixel_size(cx), square);
        assert_eq!(s.aspect, (1.04, 1.));
        assert_eq!(s.open_choice, None);
    })?;
    // Input matching uses the actual source pixels; opening this image alone is not a size change.
    let path = home().join("portrait.png");
    image::RgbImage::new(320, 512).save(&path)?;
    handle.update(&mut app, |s, _, cx| {
        s.input = Some(path);
        s.match_input_size(cx);
        cx.notify()
    })?;
    check(&mut app, (320, 512))?;
    app.run_until_parked();
    app.advance_clock(Duration::from_millis(410));
    app.run_until_parked();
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
    let pos = check(&mut app, (848, 464))?;
    click(&mut app, handle, pos)?;
    check(&mut app, (464, 848))?;
    Ok(())
}
