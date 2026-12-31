use super::dimension_tests::click;
use super::*;

#[core::prelude::v1::test]
fn prompt_buttons_and_saved_lists() -> Result<()> {
    if std::env::var_os("IW_PROMPT_TEST_CHILD").is_none() {
        let dir = tempfile::tempdir()?;
        let status = std::process::Command::new(std::env::current_exe()?)
            .arg("prompt_tests::prompt_buttons_and_saved_lists")
            .env("IMAGEWORKER_HOME", dir.path())
            .env("IW_PROMPT_TEST_CHILD", "1")
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    let text = "하늘\nblue sky";
    handle.update(&mut app, |s, _, cx| {
        s.set_prompt(text.into(), cx);
        s.negative.update(cx, |e, cx| e.set_text("blur", cx));
        s.remember_prompt(text, cx);
    })?;
    let dir = tempfile::tempdir()?;
    let position = point(px(600.), px(300.));
    for (name, raw, expected) in [
        ("prompt.MD", "\u{feff}# 하늘\r\n**sky**", "# 하늘\n**sky**"),
        ("empty.txt", "  ", "# 하늘\n**sky**"),
        ("wrapped.txt", "```text\n  하늘\nblue sky  \n```", "  하늘\nblue sky  "),
        ("empty.md", "```text\n```", "  하늘\nblue sky  "),
        ("prompt.txt", text, text),
    ] {
        let path = dir.path().join(name);
        std::fs::write(&path, raw)?;
        for event in [
            FileDropEvent::Entered {
                position,
                paths: ExternalPaths([path].into_iter().collect()),
            },
            FileDropEvent::Submit { position },
        ] {
            app.update_window(handle.into(), |_, w, cx| {
                w.draw(cx).clear(cx);
                w.dispatch_event(PlatformInput::FileDrop(event), cx);
            })?;
        }
        handle.update(&mut app, |s, _, cx| {
            assert_eq!(s.prompt.read(cx).text(), expected);
            assert_eq!(s.negative.read(cx).text(), "blur");
        })?;
    }
    let buttons = |app: &mut HeadlessAppContext, width: f32, height: f32| {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            let mut points: Vec<_> = w
                .painted_quads()
                .iter()
                .filter_map(|q| {
                    let b = q.bounds;
                    let p = b.center();
                    ((b.size.width.0 / scale - width).abs() < 1.
                        && (b.size.height.0 / scale - height).abs() < 1.
                        && p.y.0 / scale > 400.)
                        .then(|| point(px(p.x.0 / scale), px(p.y.0 / scale)))
                })
                .collect();
            points.sort_by_key(|p| (p.y, p.x));
            points.dedup();
            points
        })
    };
    let tools = buttons(&mut app, 26., 24.)?;
    let lists = buttons(&mut app, 34., 30.)?;
    assert_eq!((tools.len(), lists.len()), (4, 2));
    click(&mut app, handle, tools[3])?;
    let expanded = buttons(&mut app, 26., 24.)?;
    assert_eq!(expanded.len(), 4);
    assert_eq!(tools[3].y - expanded[3].y, px(154.));
    click(&mut app, handle, expanded[3])?;
    assert_eq!(buttons(&mut app, 26., 24.)?, tools);
    handle.update(&mut app, |s, _, cx| {
        assert_eq!(s.prompt.read(cx).text(), text);
        assert_eq!(s.negative.read(cx).text(), "blur");
    })?;
    // The second toolbar icon opens recent files.
    let recent = app.update_window(handle.into(), |_, w, _| {
        let scale = w.scale_factor();
        let mut icons: Vec<_> = w.painted_quads().iter().filter_map(|q| {
            let b = q.bounds;
            let p = b.center();
            (b.size.width.0 == 34. * scale && b.size.height.0 == 34. * scale
                && p.x.0 > 322. * scale && (60.0..120.0).contains(&(p.y.0 / scale)))
                .then(|| point(px(p.x.0 / scale), px(p.y.0 / scale)))
        }).collect();
        icons.sort_by_key(|p| p.x);
        icons.dedup();
        icons[1]
    })?;
    for button in [lists[0], lists[1], recent] {
        handle.update(&mut app, |s, w, cx| s.open_picker(Page::Models, w, cx))?;
        app.run_until_parked();
        click(&mut app, handle, button)?;
        assert!(handle.update(&mut app, |s, _, _| s.prompt_list.is_some() || s.recent_open)?);
        click(&mut app, handle, point(px(100.), px(400.)))?;
        handle.update(&mut app, |s, _, _| {
            assert!(s.prompt_list.is_none() && !s.recent_open);
            assert!(s.page == Page::Models);
        })?;
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            w.dispatch_keystroke(Keystroke::parse("escape").unwrap(), cx);
        })?;
        assert!(handle.update(&mut app, |s, _, _| s.page == Page::Controls)?,
            "Esc after dismissing the overlay opened at {button:?}");
    }
    click(&mut app, handle, tools[0])?;
    handle.update(&mut app, |_, _, cx| {
        assert_eq!(
            cx.read_from_clipboard().and_then(|c| c.text()).as_deref(),
            Some(text)
        );
    })?;
    click(&mut app, handle, tools[2])?;
    handle.update(&mut app, |s, _, cx| {
        assert!(s.prompt.read(cx).text().is_empty());
        assert_eq!(s.negative.read(cx).text(), "blur");
    })?;
    click(&mut app, handle, tools[1])?;
    handle.update(&mut app, |s, _, cx| {
        assert_eq!(s.prompt.read(cx).text(), text);
        assert_eq!(s.negative.read(cx).text(), "blur");
        s.set_prompt("draft".into(), cx);
    })?;
    let escape = |app: &mut HeadlessAppContext| -> Result<()> {
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            w.dispatch_keystroke(Keystroke::parse("escape").unwrap(), cx);
        })?;
        app.run_until_parked();
        assert!(handle.update(app, |s, _, _| s.prompt_list.is_none())?);
        Ok(())
    };
    click(&mut app, handle, lists[0])?;
    assert!(handle.update(&mut app, |s, _, _| s.prompt_list
        == Some(prompts::List::History))?);
    let actions = |app: &mut HeadlessAppContext, range: std::ops::Range<f32>| {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            let mut points: Vec<_> = w
                .painted_quads()
                .iter()
                .filter_map(|q| {
                    let p = q.bounds.center();
                    let y = p.y.0 / scale;
                    (range.contains(&y)
                        && p.x.0 / scale > 600.
                        && (q.bounds.size.height.0 / scale - 34.).abs() < 1.)
                        .then(|| point(px(p.x.0 / scale), px(y)))
                })
                .collect();
            points.sort_by_key(|p| p.x);
            points.dedup();
            points
        })
    };
    for (i, button) in lists.iter().enumerate() {
        if i == 1 {
            click(&mut app, handle, *button)?;
        }
        assert!(handle.update(&mut app, |s, _, _| s.prompt_list.is_some())?);
        escape(&mut app)?;
    }
    let copy_row = |app: &mut HeadlessAppContext, pos| -> Result<()> {
        handle.update(app, |_, _, cx| {
            cx.write_to_clipboard(ClipboardItem::new_string("old".into()))
        })?;
        click(app, handle, pos)?;
        handle.update(app, |s, _, cx| {
            assert_eq!(
                cx.read_from_clipboard().and_then(|c| c.text()).as_deref(),
                Some(text)
            );
            assert!(s.prompt_list.is_some());
        })?;
        Ok(())
    };
    click(&mut app, handle, lists[0])?;
    let controls = actions(&mut app, 260.0..350.0)?;
    assert_eq!(controls.len(), 3);
    copy_row(&mut app, controls[1])?;
    assert_eq!(
        handle.update(&mut app, |s, _, cx| s.prompt.read(cx).text())?,
        "draft"
    );
    click(&mut app, handle, controls[0])?;
    assert_eq!(Config::read()?.favorite_prompts, [text]);
    assert_eq!(actions(&mut app, 260.0..350.0)?, controls);
    click(&mut app, handle, controls[0])?;
    let cfg = Config::read()?;
    assert!(cfg.favorite_prompts.is_empty());
    assert_eq!(cfg.prompt_history, [text]);
    click(&mut app, handle, controls[0])?;
    assert_eq!(Config::read()?.favorite_prompts, [text]);
    let apply_card = |app: &mut HeadlessAppContext, y| -> Result<()> {
        click(app, handle, point(px(300.), y))?;
        handle.update(app, |s, _, cx| {
            assert!(s.prompt_list.is_none());
            assert_eq!(s.prompt.read(cx).text(), text);
            assert_eq!(s.negative.read(cx).text(), "blur");
        })
    };
    apply_card(&mut app, controls[0].y)?;
    handle.update(&mut app, |s, _, cx| s.set_prompt("draft".into(), cx))?;
    click(&mut app, handle, lists[1])?;
    assert!(handle.update(&mut app, |s, _, _| s.prompt_list
        == Some(prompts::List::Favorites))?);
    let controls = actions(&mut app, 260.0..350.0)?;
    assert_eq!(controls.len(), 2);
    copy_row(&mut app, controls[0])?;
    apply_card(&mut app, controls[0].y)?;
    click(&mut app, handle, lists[1])?;
    click(&mut app, handle, controls[1])?;
    assert!(handle.update(&mut app, |s, _, _| s.prompt_list.is_some())?);
    let cfg = Config::read()?;
    assert!(cfg.favorite_prompts.is_empty());
    assert_eq!(cfg.prompt_history, [text]);

    escape(&mut app)?;
    click(&mut app, handle, lists[0])?;
    let controls = actions(&mut app, 260.0..350.0)?;
    click(&mut app, handle, controls[0])?;
    handle.update(&mut app, |s, _, cx| s.remember_prompt("second", cx))?;
    let header = actions(&mut app, 200.0..260.0)?;
    assert_eq!(header.len(), 2);
    click(&mut app, handle, header[0])?;
    let cfg = Config::read()?;
    assert!(cfg.prompt_history.is_empty());
    assert_eq!(cfg.favorite_prompts, [text]);
    assert_eq!(handle.update(&mut app, |s, _, cx| s.prompt.read(cx).text())?, text);
    assert_eq!(actions(&mut app, 200.0..260.0)?.len(), 1);
    Ok(())
}
