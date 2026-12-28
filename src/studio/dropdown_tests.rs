use super::*;
use crate::studio::dimensions::RATIOS;

#[core::prelude::v1::test]
fn dropdown_clicks_only_reach_the_visible_control() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| {
        cx.new(|cx| {
            let mut s = Studio::with_config(
                Ok(Config {
                    root: tmp.path().into(),
                    ..Default::default()
                }),
                cx,
            );
            s.cfg_ready = false; // Keep test clicks out of the user's settings.
            s.events.close();
            s
        })
    })?;
    let rects = |app: &mut HeadlessAppContext, colors: &[u32]| -> Result<Vec<Bounds<Pixels>>> {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            w.painted_quads()
                .iter()
                .filter(|q| {
                    colors
                        .iter()
                        .any(|&color| q.background == solid_background(rgb(color)))
                })
                .map(|q| {
                    let b = q.bounds;
                    Bounds::new(
                        point(px(b.origin.x.0 / scale), px(b.origin.y.0 / scale)),
                        size(px(b.size.width.0 / scale), px(b.size.height.0 / scale)),
                    )
                })
                .collect()
        })
    };
    let send = |app: &mut HeadlessAppContext, event| -> Result<()> {
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            w.dispatch_event(event, cx);
        })?;
        app.run_until_parked();
        Ok(())
    };
    let click = |app: &mut HeadlessAppContext, position| -> Result<()> {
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
            send(app, event)?;
        }
        Ok(())
    };
    let anchors = rects(&mut app, &[0x2b3544])?;
    let mut fields: Vec<_> = anchors
        .iter()
        .filter(|b| b.size.height == px(34.) && b.size.width < px(160.))
        .copied()
        .collect();
    fields.sort_by_key(|b| b.origin.x);
    fields.dedup();
    assert_eq!(
        fields.len(),
        2,
        "two sampler/scheduler buttons: {anchors:?}"
    );
    let toggle = rects(&mut app, &[0x253040])?
        .into_iter()
        .next()
        .expect("sampling section toggle");
    for collapsed in [true, false] {
        click(&mut app, toggle.center())?;
        assert_eq!(handle.update(&mut app, |s, _, _| s.cfg.sampling_collapsed)?, collapsed);
        let visible = rects(&mut app, &[0x2b3544])?;
        for field in &fields {
            assert_eq!(visible.contains(field), !collapsed);
        }
    }
    let ratio = anchors
        .iter()
        .filter(|b| b.size.width > px(200.) && b.origin.y < fields[0].origin.y)
        .max_by_key(|b| b.origin.y)
        .expect("aspect-ratio selector")
        .center();
    let open = |app: &mut HeadlessAppContext| handle.update(app, |s, _, _| s.open_choice);
    // The ratio menu now overlaps the sampling header above the dropdowns.
    {
        let wide = handle.update(&mut app, |s, _, _| s.landscape)?;
        click(&mut app, ratio)?;
        assert_eq!(open(&mut app)?, Some("ratio"));
        let mut options = rects(&mut app, &[0x232b36, 0x1d3a57])?;
        options.retain(|b| b.size.width > px(200.));
        options.sort_by_key(|b| b.origin.y);
        options.dedup();
        let (index, p) = options
            .iter()
            .enumerate()
            .find_map(|(index, b)| {
                let lo = toggle.origin.y.max(b.origin.y);
                let hi = (toggle.origin.y + toggle.size.height).min(b.origin.y + b.size.height);
                (hi - lo > px(4.)).then(|| (index, point(toggle.center().x, (lo + hi) / 2.)))
            })
            .expect("a visible ratio option over the underlying button");
        assert!(toggle.contains(&p));
        click(&mut app, p)?;
        assert_eq!(open(&mut app)?, None);
        handle.update(&mut app, |s, _, _| {
            assert!(!s.cfg.sampling_collapsed, "the menu must intercept the click");
            let (_, w, h) = RATIOS
                .into_iter()
                .filter(|&(_, w, h)| if wide { w >= h } else { w <= h })
                .nth(index)
                .unwrap();
            assert_eq!(
                s.aspect,
                (w as f32, h as f32),
                "the visible ratio option was actually selected"
            );
        })?;
    }
    // The real buttons still work, including directly switching menus and
    // toggling the open trigger (outside dismissal must not reopen it).
    click(&mut app, fields[0].center())?;
    assert_eq!(open(&mut app)?, Some("sampler"));
    click(&mut app, fields[1].center())?;
    assert_eq!(open(&mut app)?, Some("scheduler"));
    click(&mut app, fields[1].center())?;
    assert_eq!(open(&mut app)?, None);
    for (field, key, expected) in [
        (&fields[0], "sampler", "euler"),
        (&fields[1], "scheduler", "normal"),
    ] {
        click(&mut app, field.center())?;
        let mut options = rects(&mut app, &[0x232b36, 0x1d3a57])?;
        options.retain(|b| b.size.height == px(28.) && b.center().x == field.center().x);
        options.sort_by_key(|b| b.origin.y);
        options.dedup();
        let second = options[1].center();
        click(&mut app, second)?;
        assert_eq!(open(&mut app)?, None);
        assert_eq!(
            handle.update(&mut app, |s, _, cx| s.fields[key].read(cx).text())?,
            expected
        );
        if key == "sampler" {
            click(&mut app, field.center())?;
            send(
                &mut app,
                PlatformInput::MouseMove(MouseMoveEvent {
                    position: second,
                    ..Default::default()
                }),
            )?;
            send(
                &mut app,
                PlatformInput::Scroll(ScrollEvent {
                    position: second,
                    delta: ScrollDelta::Pixels(point(px(0.), px(-96.))),
                    ..Default::default()
                }),
            )?;
            assert_eq!(open(&mut app)?, Some(key));
            assert!(
                rects(&mut app, &[0x2b3544])?.contains(field),
                "the sidebar must not scroll with its popup"
            );
            click(&mut app, second)?;
            assert_eq!(open(&mut app)?, None);
            assert_ne!(
                handle.update(&mut app, |s, _, cx| s.fields[key].read(cx).text())?,
                expected,
                "scrolling the popup reaches later options"
            );
        }
    }
    click(&mut app, fields[0].center())?;
    click(&mut app, point(px(2.), px(2.)))?;
    assert_eq!(open(&mut app)?, None, "outside clicks dismiss a popup");
    let position = fields[1].center();
    for event in [
        PlatformInput::MouseMove(MouseMoveEvent {
            position,
            ..Default::default()
        }),
        PlatformInput::Scroll(ScrollEvent {
            position,
            delta: ScrollDelta::Lines(point(0., -1.)),
            ..Default::default()
        }),
    ] {
        send(&mut app, event)?;
        assert_eq!(
            open(&mut app)?,
            None,
            "hovering or scrolling a closed trigger does not open it"
        );
    }
    Ok(())
}
