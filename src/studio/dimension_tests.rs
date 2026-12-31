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
fn size_input_switches_at_one_hundred() {
    use SizeInput::*;
    for (name, w, h) in [
        ("sd", 720, 480),
        ("HD", 1280, 720),
        (" FhD ", 1920, 1080),
        ("qhd", 2560, 1440),
        ("UHD", 3840, 2160),
        ("4k", 3840, 2160),
        ("UHD/4K", 3840, 2160),
    ] {
        assert_eq!(parse_size_input(name), Some(Resolution(w, h)));
    }
    assert_eq!(parse_size_input("2.35"), Some(Ratio(2.35, 1.)));
    assert_eq!(parse_size_input("99:99"), Some(Ratio(99., 99.)));
    assert_eq!(parse_size_input("100:90"), Some(Resolution(100, 90)));
    assert_eq!(parse_size_input("80 × 100"), Some(Resolution(80, 100)));
    assert_eq!(parse_size_input("512"), Some(Resolution(512, 512)));
    for text in ["1920 1080", "1920   1080", "1920,1080", "1920 , 1080"] {
        assert_eq!(parse_size_input(text), Some(Resolution(1920, 1080)));
    }
    for text in ["16 9", "16, 9"] {
        assert_eq!(parse_size_input(text), Some(Ratio(16., 9.)));
    }
    for text in ["1920x", "1920,", "16 9 1", "16,,9"] {
        assert_eq!(parse_size_input(text), None);
    }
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
    handle.update(&mut app, |s, _, cx| {
        s.ratio.update(cx, |f, cx| f.set_text("4K", cx));
    })?;
    app.run_until_parked();
    handle.update(&mut app, |s, _, cx| {
        let model = &s.cat.models[s.current];
        let expected = video_size_from(model, 3840. * 2160. / 1048576., (3840, 2160), 124);
        assert_eq!(s.pixel_size(cx), expected);
        assert_eq!(s.mp.read(cx).text(), mp_text(expected.0, expected.1));
        s.ratio.update(cx, |f, cx| f.set_text("1279 × 719", cx));
    })?;
    app.run_until_parked();
    handle.update(&mut app, |s, _, cx| {
        assert_eq!(s.pixel_size(cx), (1280, 720));
        assert_eq!(s.aspect, (16., 9.));
        assert_eq!(s.mp.read(cx).text(), "0.88");
        assert_eq!(s.ratio.read(cx).text(), "1279 × 719");
        s.sync_resolution_text(cx);
        assert_eq!(s.ratio.read(cx).text(), "1280x720");
        s.current = 1;
        s.load_fields(s.cat.models[1].defaults(), cx);
        s.ratio.update(cx, |f, cx| f.set_text("31X5000", cx));
    })?;
    app.run_until_parked();
    handle.update(&mut app, |s, _, cx| {
        assert_eq!(s.pixel_size(cx), (64, 4096));
        assert!(!s.landscape);
        s.ratio.update(cx, |f, cx| f.set_text("1365x767", cx));
    })?;
    app.run_until_parked();
    handle.update(&mut app, |s, _, cx| {
        s.apply_saved_size(cx);
        let settings = s.read(cx).unwrap();
        assert_eq!((settings.width, settings.height), (1365, 767));
        assert_eq!(s.mp.read(cx).text(), "1");
        assert!(s.landscape);
        s.select_ratio(1, 1, cx);
        assert_eq!(s.ratio.read(cx).text(), "1024x1024");
        s.mp.update(cx, |f, cx| f.set_text("4", cx));
    })?;
    app.run_until_parked();
    handle.update(&mut app, |s, _, cx| {
        assert_eq!(s.ratio.read(cx).text(), "2048x2048");
        s.select_ratio(16, 9, cx);
        assert_eq!(s.ratio.read(cx).text(), "2731x1536");
        s.toggle_orientation(cx);
        assert_eq!(s.ratio.read(cx).text(), "1536x2731");
        s.ratio.update(cx, |f, cx| f.set_text("3:4", cx));
    })?;
    app.run_until_parked();
    assert_eq!(handle.update(&mut app, |s, _, _| s.aspect)?, (3., 4.));
    assert!(before != after);
    Ok(())
}

#[core::prelude::v1::test]
fn output_formats_collapse_and_filter_selection() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (tx, rx) = mpsc::channel();
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1360.), px(1000.)), |_, cx| cx.new(|cx| {
        let mut s = Studio::with_config(Ok(Config {
            root: dir.path().into(),
            output: dir.path().into(),
            ..Default::default()
        }), cx);
        s.events.close();
        s.cfg_ready = false;
        s.commands = tx;
        s.cat.models = vec![video_model(Family::Sdxl, false), video_model(Family::Wan22, false)];
        s.load_fields(s.cat.models[0].defaults(), cx);
        s
    }))?;
    app.run_until_parked();
    let (toggle, image, video) = app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let scale = w.scale_factor();
        let quads = w.painted_quads();
        let headers = quads.iter().filter(|q| q.background == solid_background(rgb(0x253040))
            && q.bounds.size.width.0 > 200. * scale && (q.bounds.size.height.0 - 24. * scale).abs() < 1.);
        let top = headers.clone().min_by(|a,b| a.bounds.origin.y.0.total_cmp(&b.bounds.origin.y.0)).unwrap().bounds;
        let bottom = headers.max_by(|a,b| a.bounds.origin.y.0.total_cmp(&b.bounds.origin.y.0)).unwrap().bounds;
        let point_for = |p: Point<ScaledPixels>| point(px(p.x.0 / scale), px(p.y.0 / scale));
        let mut choices = quads.iter().filter(|q| q.background == solid_background(rgb(0x293240))
            && q.bounds.origin.x.0 > top.origin.x.0
            && q.bounds.origin.x.0 < top.origin.x.0 + top.size.width.0
            && q.bounds.origin.y.0 > top.origin.y.0 && q.bounds.origin.y.0 < bottom.origin.y.0)
            .map(|q| point_for(q.bounds.center())).collect::<Vec<_>>();
        choices.sort_by(|a, b| a.y.partial_cmp(&b.y).unwrap().then(a.x.partial_cmp(&b.x).unwrap()));
        choices.dedup();
        assert_eq!(choices.len(), 5, "headers {top:?} {bottom:?}, choices {choices:?}");
        (point_for(top.center()), choices[0], choices[4])
    })?;
    for p in [image, video, toggle] {
        click(&mut app, handle, p)?;
    }
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        assert!(s.cfg.formats_collapsed && !s.cfg.sampling_collapsed);
        assert_eq!(s.settings.format, "jpeg");
        assert_eq!(s.video_output_format(), "gif");
        let restored: Config = serde_json::from_value(json!(&s.cfg))?;
        assert!(restored.formats_collapsed);
        assert_eq!(restored.image_format, "jpeg");
        assert_eq!(restored.video_format, "gif");
        s.source = true;
        s.source_video = Some(dir.path().join("test.mp4"));
        for upscale in [true, false] {
            s.filter_video(upscale, cx)?;
            let Command::VideoFilter { output, .. } = rx.try_recv()? else { panic!("video filter") };
            assert_eq!(output.extension().unwrap(), "gif");
            s.busy = false;
        }
        Ok(())
    })??;
    click(&mut app, handle, toggle)?;
    handle.update(&mut app, |s, _, cx| {
        assert!(!s.cfg.formats_collapsed);
        s.select(1, cx);
        assert_eq!(s.settings.format, "gif");
        assert_eq!(s.image_output_format(), "jpeg");
    })?;
    Ok(())
}

#[core::prelude::v1::test]
fn replace_mixed_panels_and_deselect_by_click() -> Result<()> {
    use std::os::windows::process::CommandExt;
    let dir = tempfile::tempdir()?;
    let picture = dir.path().join("still.png");
    let clip = dir.path().join("one.mp4");
    let audio = dir.path().join("sound.wav");
    let second = dir.path().join("two.mp4");
    image::RgbImage::new(96, 64).save(&picture)?;
    assert!(std::process::Command::new("ffmpeg").creation_flags(0x08000000)
        .args(["-v", "error", "-f", "lavfi", "-i", "color=s=96x64:d=1",
               "-f", "lavfi", "-i", "anullsrc=d=1", "-map", "0:v"])
        .arg(&clip).args(["-map", "1:a"]).arg(&audio).status()?.success());
    std::fs::copy(&clip, &second)?;
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    handle.update(&mut app, |s, _, cx| {
        s.cfg_ready = false;
        s.cat.models.clear();
        s.open_files(&[picture.clone(), clip.clone()], false, cx);
        s.history_scroll.set_offset(point(px(-120.), px(0.)));
        s.open_files(&[second.clone(), audio.clone()], false, cx);
        assert_eq!(s.history_scroll.offset().x, px(0.));
        assert_eq!(s.history.iter().map(|(p, _)| p).collect::<Vec<_>>(),
            [&second, &audio, &picture, &clip]);
        assert_eq!(s.selected_media(), [second.clone(), audio.clone()]);
        assert_eq!(s.merge_inputs, [second.clone()]);
        s.open_files(&[picture.clone(), clip.clone(), picture.clone()], true, cx);
        assert_eq!(s.selected_media(), [second.clone(), audio.clone(), picture.clone(), clip.clone()]);
        assert_eq!(s.merge_inputs, [second.clone(), clip.clone()]);
        assert_eq!(s.history.iter().map(|(p, _)| p).collect::<Vec<_>>(),
            [&picture, &clip, &second, &audio]);
        s.open_files(&[picture.clone(), clip.clone(), audio.clone(), second.clone(), audio.clone()], false, cx);
        assert_eq!(s.selected_media(), [picture.clone(), clip.clone(), audio.clone(), second.clone()]);
        assert_eq!(s.history.iter().map(|(p, _)| p).collect::<Vec<_>>(),
            [&picture, &clip, &audio, &second]);
        assert_eq!(s.merge_inputs, [clip.clone(), second.clone()]);
    })?;
    app.run_until_parked();
    for (count, index) in [(4, 2), (3, 0), (2, 1), (1, 0)] {
        let buttons = app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            let mut points: Vec<_> = w.painted_quads().into_iter()
                .filter(|q| [0x253040, 0x3b475a].iter().any(|&c| q.background == solid_background(rgb(c)))
                    && (q.bounds.size.width.0 - 24. * scale).abs() < 1.
                    && (q.bounds.size.height.0 - 24. * scale).abs() < 1.)
                .map(|q| point(px(q.bounds.center().x.0 / scale), px(q.bounds.center().y.0 / scale)))
                .collect();
            points.sort_by(|a,b| a.y.partial_cmp(&b.y).unwrap().then(a.x.partial_cmp(&b.x).unwrap()));
            points.dedup();
            points
        })?;
        assert_eq!(buttons.len(), count, "{buttons:?}");
        click(&mut app, handle, buttons[index])?;
        handle.update(&mut app, |s, _, _| {
            assert_eq!(s.selected_media().len(), count - 1);
            assert_eq!(s.history.len(), 4);
            if count == 4 { assert_eq!(s.selected_media(), [picture.clone(), clip.clone(), second.clone()]); }
            if count == 3 { assert_eq!(s.source_video.as_ref(), Some(&clip)); }
            if count == 2 { assert_eq!(s.merge_inputs, [clip.clone()]); }
        })?;
    }
    Ok(())
}

#[core::prelude::v1::test]
fn dragging_video_preserves_sidebar_and_preview() -> Result<()> {
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    let one = PathBuf::from("a.mp4");
    let two = PathBuf::from("b.mp4");
    let info = media::VideoInfo { width: 640, height: 480, fps: 24., duration: 3. };
    handle.update(&mut app, |s, _, cx| {
        s.scan_seq += 1;
        s.events.close();
        let mut model = video_model(Family::MiniMaxH3, false);
        model.id = "pika_h3_flex_ref2va".into();
        s.cat.models = vec![model];
        s.current = 0;
        s.source = true;
        s.source_video = Some(one.clone());
        s.refs = vec![two.clone()];
        s.merge_inputs = vec![one.clone(), two.clone()];
        s.result = Some("result.mp4".into());
        s.video_info = Some(info);
        for path in [&one, &two] {
            s.history.push((path.clone(), HistoryKind::Video));
            s.gallery.entry(path.clone()).or_default().info = Some(media::VideoInfo {
                width: if path == &two { 800 } else { 640 }, ..info
            });
        }
        cx.notify();
    })?;
    app.run_until_parked();
    let sidebar_bounds = |app: &mut HeadlessAppContext| {
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            let mut bounds = w.painted_quads().into_iter()
                .filter(|q| q.bounds.right().0 <= sidebar::SIDEBAR_WIDTH * scale
                    && q.bounds.size.width.0 >= 60. * scale)
                .map(|q| (q.bounds.left(), q.bounds.top(), q.bounds.right(), q.bounds.bottom()))
                .collect::<Vec<_>>();
            bounds.sort();
            bounds.dedup();
            bounds
        })
    };
    handle.update(&mut app, |s, _, _| assert!(s.mixed_references() && s.showing_references()))?;
    let before = sidebar_bounds(&mut app)?;
    assert!(before.len() > 5);
    let mut thumbs = app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let scale = w.scale_factor();
        w.painted_quads().into_iter().filter(|q| q.bounds.size.width.0 == 46. * scale
            && q.bounds.size.height.0 == 46. * scale)
            .map(|q| point(px(q.bounds.center().x.0 / scale), px(q.bounds.center().y.0 / scale)))
            .collect::<Vec<_>>()
    })?;
    thumbs.sort_by_key(|p| p.x);
    thumbs.dedup();
    assert_eq!(thumbs.len(), 2);
    let (start, end) = (thumbs[1], thumbs[0]);
    for event in [
        PlatformInput::MouseMove(MouseMoveEvent { position: start, ..Default::default() }),
        PlatformInput::MouseDown(MouseDownEvent { position: start, button: MouseButton::Left, click_count: 1, ..Default::default() }),
        PlatformInput::MouseMove(MouseMoveEvent { position: start - point(px(10.), px(0.)), pressed_button: Some(MouseButton::Left), ..Default::default() }),
        PlatformInput::MouseMove(MouseMoveEvent { position: end, pressed_button: Some(MouseButton::Left), ..Default::default() }),
        PlatformInput::MouseUp(MouseUpEvent { position: end, button: MouseButton::Left, click_count: 1, ..Default::default() }),
    ] {
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            w.dispatch_event(event, cx);
        })?;
        assert_eq!(sidebar_bounds(&mut app)?, before);
    }
    app.run_until_parked();
    assert_eq!(sidebar_bounds(&mut app)?, before);
    handle.update(&mut app, |s, _, _| {
        assert_eq!(s.history[0].0, two, "drag {start:?} to {end:?}");
        assert_eq!(s.source_video.as_ref(), Some(&two));
        assert_eq!(s.refs, [one.clone()]);
        assert_eq!(s.merge_inputs, [two, one]);
        assert_eq!(s.result, Some("result.mp4".into()));
        assert_eq!(s.video_info.unwrap().width, 800);
    })?;
    Ok(())
}

#[core::prelude::v1::test]
fn thumbnail_strip_keeps_thirty_recent_files() -> Result<()> {
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    handle.update(&mut app, |s, _, _| {
        for i in 0..31 {
            s.remember(format!("{i}.png").into(), false);
        }
        assert_eq!(s.history.len(), 30);
        assert_eq!(s.history[0].0, PathBuf::from("30.png"));
        assert_eq!(s.history[29].0, PathBuf::from("1.png"));
    })?;
    Ok(())
}
