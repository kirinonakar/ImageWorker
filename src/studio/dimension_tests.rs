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
fn resize_preserves_unsnapped_aspect() {
    assert_eq!(size_from(1., 16., 9.), (1365, 768));
    assert_eq!(size_from(1., 9., 16.), (768, 1365));
    assert_eq!(size_from(16., 4., 1.), (4096, 1024));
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
            assert_eq!((w % 2, h % 2), (0, 0));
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
        assert_eq!(h, 64);
        assert_eq!(video_size_from(&model, 1000., (4, 4), 9), (4096, 4096));
        let (w, h) = video_size_from(&model, 16., (1919, 1080), 481);
        let (cw, ch) = if spatial {
            (
                w.next_multiple_of(64).max(128),
                h.next_multiple_of(64).max(128),
            )
        } else {
            (w.next_multiple_of(align), h.next_multiple_of(align))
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
    assert!(after.0 < after.1);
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
