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

#[core::prelude::v1::test]
fn prompt_enhance_selection_stays_in_editor_until_save() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let id = "text_encoders/gemma4_12b_int8_convrot.safetensors";
    std::fs::create_dir(tmp.path().join("text_encoders"))?;
    std::fs::write(tmp.path().join("text_encoders/qwen3.5_9b_int8_convrot.safetensors"), [])?;
    std::fs::write(tmp.path().join(id), [])?;
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| {
        cx.new(|cx| {
            let cfg = Config { root: tmp.path().into(), ..Default::default() };
            let mut s = Studio::with_config(Ok(cfg), cx);
            s.events.close();
            s.cfg_ready = false;
            s.cat = s.cfg.catalog().unwrap();
            s.open_model_editor(cx);
            s.model_editor.as_mut().unwrap().show_enhance = true;
            s
        })
    })?;
    app.run_until_parked();
    app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let scale = w.scale_factor();
        // MOSS is selected by default. Only Gemma should be inactive in the form.
        let center = w.painted_quads().iter()
            .filter(|q| q.background == solid_background(rgb(0x293240))
                && (q.bounds.size.height.0 / scale - 34.).abs() < 1.)
            .max_by(|a, b| a.bounds.size.width.0.total_cmp(&b.bounds.size.width.0))
            .expect("installed encoder").bounds.center();
        let options = w.painted_quads().iter().filter(|q| {
            (q.background == solid_background(rgb(0x293240))
                || q.background == solid_background(rgb(ACCENT)))
                && (q.bounds.center().x.0 - center.x.0).abs() < 1.
                && (q.bounds.size.height.0 / scale - 34.).abs() < 1.
        }).map(|q| q.bounds.origin.y.0.round() as i32)
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(options.len(), 2, "one button per encoder, no duplicate Auto row");
        let position = point(px(center.x.0 / scale), px(center.y.0 / scale));
        for e in [
            PlatformInput::MouseMove(MouseMoveEvent { position, ..Default::default() }),
            PlatformInput::MouseDown(MouseDownEvent {
                position, button: MouseButton::Left, click_count: 1, ..Default::default()
            }),
            PlatformInput::MouseUp(MouseUpEvent {
                position, button: MouseButton::Left, click_count: 1, ..Default::default()
            }),
        ] {
            w.dispatch_event(e, cx);
        }
    })?;
    app.run_until_parked();
    handle.update(&mut app, |s, _, _| {
        assert_eq!(s.model_editor.as_ref().unwrap().enhance_model, id);
        assert!(s.cfg.enhance_model.is_empty());
    })?;
    // Toggle the system prompt, then click the inactive mode directly below it.
    for expand in [true, false] {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            let toggle = w.painted_quads().iter()
                .filter(|q| (q.bounds.size.height.0 / scale - 30.).abs() < 1.)
                .max_by(|a, b| a.bounds.size.width.0.total_cmp(&b.bounds.size.width.0))
                .expect("system prompt toggle").bounds;
            let center = if expand {
                toggle.center()
            } else {
                w.painted_quads().iter().filter(|q| {
                    q.background == solid_background(rgb(0x293240))
                        && (q.bounds.size.height.0 / scale - 34.).abs() < 1.
                        && q.bounds.origin.x >= toggle.origin.x
                        && q.bounds.origin.y > toggle.origin.y
                }).min_by(|a, b| a.bounds.origin.y.0.total_cmp(&b.bounds.origin.y.0))
                    .expect("replace mode").bounds.center()
            };
            let position = point(px(center.x.0 / scale), px(center.y.0 / scale));
            for event in [
                PlatformInput::MouseMove(MouseMoveEvent { position, ..Default::default() }),
                PlatformInput::MouseDown(MouseDownEvent {
                    position, button: MouseButton::Left, click_count: 1, ..Default::default()
                }),
                PlatformInput::MouseUp(MouseUpEvent {
                    position, button: MouseButton::Left, click_count: 1, ..Default::default()
                }),
            ] {
                w.dispatch_event(event, cx);
            }
        })?;
        handle.update(&mut app, |s, _, cx| {
            let editor = s.model_editor.as_ref().unwrap();
            assert!(editor.show_system_prompt);
            assert_eq!(editor.enhance_replace_system, !expand);
            if expand {
                editor.enhance_system_prompt.update(cx, |e, cx| e.set_text("line 1\nline 2", cx));
            }
            assert_eq!(editor.enhance_system_prompt.read(cx).text(), "line 1\nline 2");
            assert!(s.cfg.enhance_system_prompt.is_empty());
            assert!(!s.cfg.enhance_replace_system);
        })?;
    }
    let extra = "custom.gguf";
    let replacement = "replacement.safetensors";
    for file in [extra, replacement] {
        std::fs::write(tmp.path().join(file), [])?;
    }
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        s.change_enhance_list(None, Some(extra.into()), cx)?;
        assert!(s.change_enhance_list(None, Some(extra.into()), cx).is_err());
        s.change_enhance_list(Some(extra), Some(replacement.into()), cx)?;
        let editor = s.model_editor.as_ref().unwrap();
        let (cfg, cat) = editor.preview.as_ref().unwrap();
        assert_eq!(cat.enhance_models.len(), 3);
        assert_eq!(editor.enhance_model, replacement);
        let mut saved: Config = serde_json::from_value(serde_json::to_value(cfg)?)?;
        saved.enhance_model.clone_from(&editor.enhance_model);
        let restored = saved.catalog()?;
        assert!(restored.enhance_choice(&saved.enhance_model).is_some());
        assert!(restored.enhance_choice(extra).is_none());
        assert!(s.cfg.enhance_files.is_empty());
        s.change_enhance_list(Some(replacement), None, cx)?;
        assert!(tmp.path().join(replacement).is_file());
        s.change_enhance_list(None, None, cx)?;
        let editor = s.model_editor.as_ref().unwrap();
        assert_eq!(editor.catalog(&s.cat).enhance_models.len(), 2);
        assert!(editor.enhance_model.is_empty());
        Ok(())
    })??;
    Ok(())
}

#[core::prelude::v1::test]
fn model_list_preview_and_category_reset() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let original = "checkpoints/baseXL.safetensors";
    let extra = "custom.safetensors";
    std::fs::create_dir(tmp.path().join("checkpoints"))?;
    for file in [original, extra] {
        std::fs::write(tmp.path().join(file), [])?;
    }
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1100.), px(760.)), |_, cx| {
        cx.new(|cx| {
            let mut s = Studio::with_config(
                Ok(Config {
                    root: tmp.path().into(),
                    ..Default::default()
                }),
                cx,
            );
            s.events.close();
            s.cfg_ready = false;
            s.cat = s.cfg.catalog().unwrap();
            s.open_model_editor(cx);
            s
        })
    })?;
    handle.update(&mut app, |s, _, cx| {
        s.change_model_list(Family::Sdxl, ListChange::Hide(original.into()), cx);
        s.change_model_list(Family::Anima, ListChange::Add(extra.into()), cx);
        let (cfg, cat) = s.model_editor.as_ref().unwrap().preview.as_ref().unwrap();
        assert!(!cat.combinations.contains_key(original));
        assert!(s.cat.combinations.contains_key(original));
        assert_eq!(cat.combination_families[extra], Family::Anima);
        assert_eq!(cat.combinations[extra][0].key, "diffusion_model_path");
        assert!(!cat.combinations[extra][0].missing);
        let saved: Config = serde_json::from_value(serde_json::to_value(cfg).unwrap()).unwrap();
        let restored = saved.catalog().unwrap();
        assert!(!restored.models.iter().any(|m| m.id == original));
        assert!(restored.models.iter().any(|m| m.id == extra));
        s.change_model_list(Family::Sdxl, ListChange::Reset, cx);
        let cat = s.model_editor.as_ref().unwrap().catalog(&s.cat);
        assert_eq!(cat.combination_families[original], Family::Sdxl);
        assert_eq!(cat.combination_families[extra], Family::Anima);
        s.change_model_list(Family::Anima, ListChange::Reset, cx);
        assert!(
            !s.model_editor
                .as_ref()
                .unwrap()
                .catalog(&s.cat)
                .combinations
                .contains_key(extra)
        );
        assert!(tmp.path().join(original).exists() && tmp.path().join(extra).exists());
    })?;
    Ok(())
}
