use super::*;

#[core::prelude::v1::test]
fn list_scrollbars() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1100.), px(760.)), |_, cx| {
        cx.new(|cx| {
            let mut s = Studio::with_config(
                Ok(Config {
                    root: tmp.path().into(),
                    output: tmp.path().into(),
                    ..Default::default()
                }),
                cx,
            );
            s.events.close();
            s.cfg_ready = false;
            s.recent_open = true;
            s
        })
    })?;
    let draw = |app: &mut HeadlessAppContext| -> Result<()> {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| w.draw(cx).clear(cx))
    };
    draw(&mut app)?;
    app.update_window(handle.into(), |_, w, _| {
        assert!(
            !w.painted_quads()
                .iter()
                .any(|q| q.background == solid_background(rgb(0x64768e)))
        );
    })?;
    assert!(handle.update(&mut app, |s, _, _| {
        crate::scrollbar::scrollbar_thumb(&s.overlay_scroll.handle).is_none()
    })?);
    handle.update(&mut app, |s, _, cx| {
        for i in 0..24 {
            let id = format!("item-{i}");
            s.cfg.recent_files.push(id.clone().into());
            s.cfg.favorite_prompts.push(id.clone());
            s.cfg.prompt_history.push(id.clone());
            s.cat.loras.insert(id.clone(), id.clone().into());
            s.cat.upscalers.insert(
                id.clone(),
                Upscaler {
                    path: id.clone().into(),
                    arch: "esrgan".into(),
                    vae: None,
                },
            );
            let model = Model {
                id: id.clone(),
                family: Family::Sdxl,
                files: Default::default(),
                missing: vec![],
                preset_lora: None,
            };
            s.cfg.workflows.insert(
                id.clone(),
                Workflow {
                    model: id.clone(),
                    settings: model.defaults(),
                    prompt: id.clone(),
                    negative: String::new(),
                    count: 1,
                    enhance: false,
                    landscape: false,
                },
            );
            s.cat.models.push(model);
            s.cat.combinations.insert(id, vec![]);
        }
        s.cat
            .combinations
            .get_mut("item-0")
            .unwrap()
            .extend((0..15).map(|i| ModelFile {
                key: format!("file-{i}"),
                value: String::new(),
                expected: String::new(),
                missing: false,
                custom: false,
            }));
        cx.notify();
    })?;
    let drag = |app: &mut HeadlessAppContext, scroll: ListScroll| -> Result<()> {
        draw(app)?;
        let thumb =
            crate::scrollbar::scrollbar_thumb(&scroll.handle).context("missing scrollbar")?;
        let from = thumb.center();
        app.update_window(handle.into(), |_, w, _| {
            let scale = w.scale_factor();
            assert!(
                w.painted_quads().iter().any(|q| {
                    let center = q.bounds.center();
                    q.background == solid_background(rgb(0x64768e))
                        && (center.x.0 / scale - f32::from(from.x)).abs() <= 1.
                        && (center.y.0 / scale - f32::from(from.y)).abs() <= 1.
                }),
                "scrollbar not painted at {from:?}"
            );
        })?;
        let to = point(from.x - px(16.), scroll.handle.bounds().bottom() - px(1.));
        for event in [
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
        ] {
            app.update_window(handle.into(), |_, w, cx| {
                w.dispatch_event(event, cx);
            })?;
            draw(app)?;
        }
        assert_eq!(-scroll.handle.offset().y, scroll.handle.max_offset().y);
        app.update_window(handle.into(), |_, w, cx| {
            w.dispatch_event(
                PlatformInput::MouseUp(MouseUpEvent {
                    position: to,
                    button: MouseButton::Left,
                    click_count: 1,
                    ..Default::default()
                }),
                cx,
            );
        })?;
        draw(app)?;
        assert!(scroll.grab.get().is_none());
        Ok(())
    };
    for list in [
        None,
        Some(prompts::List::History),
        Some(prompts::List::Favorites),
    ] {
        let scroll = handle.update(&mut app, |s, _, cx| {
            s.recent_open = list.is_none();
            s.prompt_list = list;
            s.overlay_scroll = ListScroll::default();
            cx.notify();
            s.overlay_scroll.clone()
        })?;
        drag(&mut app, scroll)?;
        assert!(handle.update(&mut app, |s, _, _| s.prompt_list == list
            && s.recent_open == list.is_none())?);
    }
    for page in [
        Page::Models,
        Page::Workflows,
        Page::Loras,
        Page::Upscalers,
        Page::VideoUpscalers,
    ] {
        let scroll = handle.update(&mut app, |s, w, cx| {
            s.prompt_list = None;
            s.open_picker(page, w, cx);
            s.picker_scroll.clone()
        })?;
        drag(&mut app, scroll)?;
        assert!(handle.update(&mut app, |s, _, _| s.page == page)?);
    }
    let (left, right) = handle.update(&mut app, |s, _, cx| {
        s.close_picker(cx);
        s.open_model_editor(cx);
        let editor = s.model_editor.as_ref().unwrap();
        (editor.list_scroll.clone(), editor.form_scroll.clone())
    })?;
    drag(&mut app, left.clone())?;
    assert_eq!(right.handle.offset().y, px(0.));
    drag(&mut app, right)?;
    assert_eq!(-left.handle.offset().y, left.handle.max_offset().y);
    Ok(())
}
