use super::*;

// Only the worker is replaced: button routing, validation, snapshots,
// completion handling and FIFO dispatch all use the real Studio.
struct Gui {
    app: HeadlessAppContext,
    win: WindowHandle<Studio>,
    rx: mpsc::Receiver<Command>,
    dir: tempfile::TempDir,
}

impl Gui {
    fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        for f in [
            "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
            "tokenizers/tokenizer_qwen3.5.json",
        ] {
            let p = dir.path().join(f);
            std::fs::create_dir_all(p.parent().unwrap())?;
            std::fs::write(p, [])?;
        }
        let (tx, rx) = mpsc::channel();
        let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
        let win = app.open_window(size(px(1240.), px(850.)), |_, cx| {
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
                s.cfg_ready = false; // Never persist synthetic prompts to the app folder.
                s.commands = tx;
                s.cat = Catalog::scan(dir.path()).unwrap();
                let m = Model {
                    id: "fixture".into(),
                    family: Family::QwenImage21,
                    files: Default::default(),
                    missing: vec![],
                    preset_lora: None,
                };
                s.load_fields(m.defaults(), cx);
                s.cat.models = vec![m];
                s.settings.format = "png".into();
                s.prompt.update(cx, |f, cx| f.set_text("short prompt", cx));
                s
            })
        })?;
        Ok(Self { app, win, rx, dir })
    }

    fn click(&mut self, which: &str) -> Result<()> {
        self.app.run_until_parked();
        self.app.update_window(self.win.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            let boxes: Vec<_> = w
                .painted_quads()
                .iter()
                .filter(|q| {
                    [
                        ACCENT,
                        0x86c1ff,
                        0x293240,
                        0x3b475a,
                        widgets::STOP_RED,
                        widgets::STOP_HOVER,
                    ]
                    .iter()
                    .any(|&c| q.background == solid_background(rgb(c)))
                })
                .map(|q| {
                    let b = q.bounds;
                    (
                        b.origin.x.0 / scale,
                        b.origin.y.0 / scale,
                        b.size.width.0 / scale,
                        b.size.height.0 / scale,
                    )
                })
                .collect();
            let b = match which {
                "enhance-now" | "enhance-retry" | "enhance-undo" => {
                    let toggle = boxes
                        .iter()
                        .filter(|b| (b.2 - 96.).abs() < 1. && (b.3 - 24.).abs() < 1.)
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .expect("Enhance checkbox");
                    let mut controls: Vec<_> = boxes
                        .iter()
                        .filter(|b| {
                            b.0 > toggle.0 + toggle.2
                                && (b.1 - toggle.1).abs() < 1.
                                && (b.3 - 24.).abs() < 1.
                        })
                        .collect();
                    controls.sort_by(|a, b| a.0.total_cmp(&b.0));
                    // A rounded button can contribute multiple painted quads.
                    controls.dedup_by_key(|b| b.0.to_bits());
                    if which == "enhance-retry" {
                        assert_eq!(controls[1].2, 26.);
                    }
                    controls.get(match which {
                        "enhance-now" => 0,
                        "enhance-retry" => 1,
                        _ => 2,
                    }).copied()
                }
                "generate" => boxes
                    .iter()
                    .find(|b| (b.2 - 124.).abs() < 1. && (b.3 - 88.).abs() < 1.),
                "queue" => boxes
                    .iter()
                    .find(|b| (b.2 - 124.).abs() < 1. && (b.3 - 41.).abs() < 1.),
                "stop-all" | "stop" => boxes
                    .iter()
                    .filter(|b| (b.2 - 59.).abs() < 1. && (b.3 - 41.).abs() < 1.)
                    .min_by(|a, b| {
                        if which == "stop" {
                            a.0.total_cmp(&b.0)
                        } else {
                            b.0.total_cmp(&a.0)
                        }
                    }),
                _ => unreachable!(),
            }
            .unwrap_or_else(|| panic!("missing {which}"));
            let position = point(px(b.0 + b.2 / 2.), px(b.1 + b.3 / 2.));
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
        self.app.run_until_parked();
        Ok(())
    }

    fn enhance_id(&self) -> Result<u64> {
        let Command::Enhance(id, text) = self.rx.try_recv()? else {
            anyhow::bail!("expected Enhance")
        };
        assert_eq!(text.prompt, "short prompt");
        assert!(text.max_tokens >= 2048);
        Ok(id)
    }
    fn event(&mut self, e: Event) -> Result<()> {
        self.win.update(&mut self.app, |s, _, cx| s.event(e, cx))
    }
    fn render(&mut self) -> Result<Job> {
        let Command::Render(mut jobs) = self.rx.try_recv()? else {
            anyhow::bail!("expected Render, not another Enhance")
        };
        assert_eq!(jobs.len(), 1);
        let j = jobs.remove(0);
        image::RgbImage::new(32, 32).save(&j.output)?;
        self.event(Event::Done(
            Ok((json!({"path": j.output, "seed": j.settings.seed}), false)),
            j.input.clone(),
            true,
        ))?;
        Ok(j)
    }
}

#[core::prelude::v1::test]
fn retry_reuses_original_and_keeps_preview_until_success() -> Result<()> {
    let mut g = Gui::new()?;
    g.click("enhance-now")?;
    let id = g.enhance_id()?;
    g.event(Event::Enhanced(id, Ok("first version".into())))?;
    g.click("enhance-retry")?;
    let id = g.enhance_id()?;
    g.event(Event::Enhanced(id, Err(anyhow::anyhow!("failed"))))?;
    g.click("enhance-retry")?;
    let id = g.enhance_id()?;
    g.win.update(&mut g.app, |s, _, cx| {
        assert_eq!(s.prompt.read(cx).text(), "first version");
    })?;
    g.click("queue")?;
    g.event(Event::Enhanced(id, Ok("second version".into())))?;
    assert_eq!(g.render()?.prompt, "second version");
    g.click("enhance-retry")?;
    let id = g.enhance_id()?;
    g.event(Event::Enhanced(id, Ok("third version".into())))?;
    g.win.update(&mut g.app, |s, _, cx| {
        assert_eq!(s.prompt.read(cx).text(), "third version");
    })?;
    g.click("enhance-undo")?;
    g.win.update(&mut g.app, |s, _, cx| {
        assert_eq!(s.prompt.read(cx).text(), "short prompt");
    })?;
    assert!(g.rx.try_recv().is_err());
    Ok(())
}

#[core::prelude::v1::test]
fn manual_enhance_then_queue_uses_expanded_prompt_and_frozen_batches() -> Result<()> {
    let mut g = Gui::new()?;
    let source = g.dir.path().join("source.png");
    let reference = g.dir.path().join("ref.png");
    for p in [&source, &reference] {
        image::RgbImage::new(128, 128).save(p)?;
    }
    g.click("enhance-now")?;
    let id = g.enhance_id()?;
    // Snapshot the settings/inputs at Queue, not at Enhance nor at completion.
    g.win.update(&mut g.app, |s, _, cx| {
        s.input(Some(source.clone()), cx);
        s.refs = vec![reference.clone()];
        s.region = Some([0.25, 0.25, 0.5, 0.5]);
        s.fields["seed"].update(cx, |f, cx| f.set_text("700", cx));
        s.count = 2;
        s.enhance = false;
        cx.notify();
    })?;
    g.click("queue")?;
    g.win.update(&mut g.app, |s, _, cx| {
        s.input(None, cx);
        s.count = 1;
        s.fields["seed"].update(cx, |f, cx| f.set_text("800", cx));
        s.negative
            .update(cx, |f, cx| f.set_text("later negative", cx));
        cx.notify();
    })?;
    g.click("queue")?;
    assert!(g.rx.try_recv().is_err());
    g.event(Event::Enhanced(id.wrapping_add(1), Ok("unrelated".into())))?;
    assert!(
        g.rx.try_recv().is_err(),
        "ignore callbacks not belonging to this rewrite"
    );
    g.event(Event::Enhanced(id, Ok("  expanded prompt  ".into())))?;
    for seed in [700, 701, 800] {
        let j = g.render()?;
        assert_eq!(j.prompt, "expanded prompt");
        assert_eq!(j.settings.seed, seed);
        if seed < 800 {
            assert_eq!(j.input.as_ref(), Some(&source));
            assert_eq!(j.refs, [reference.clone()]);
            let (w, h) = (j.settings.width, j.settings.height);
            assert_eq!(j.region, Some([w / 4, h / 4, w / 2, h / 2]));
        } else {
            assert!(j.input.is_none() && j.refs.is_empty() && j.region.is_none());
            assert_eq!(j.negative, "later negative");
        }
    }
    g.win.update(&mut g.app, |s, _, cx| {
        assert_eq!(s.prompt.read(cx).text(), "expanded prompt");
        assert_eq!(s.prompt_undo.as_ref().map(|(original, _)| original.as_str()), Some("short prompt"));
        assert!(!s.busy && s.queue.is_empty());
    })?;
    assert!(g.rx.try_recv().is_err());
    Ok(())
}

#[core::prelude::v1::test]
fn cancelled_failed_or_empty_rewrite_never_generates_the_raw_prompt() -> Result<()> {
    let mut g = Gui::new()?;
    for how in ["stop", "stop-all", "error", "empty"] {
        g.click("enhance-now")?;
        let id = g.enhance_id()?;
        g.click("queue")?;
        let result = match how {
            "stop" | "stop-all" => {
                g.click(how)?;
                Ok("late caption".into())
            }
            "error" => Err(anyhow::anyhow!("fixture failure")),
            _ => Ok("   ".into()),
        };
        g.event(Event::Enhanced(id, result))?;
        assert!(g.rx.try_recv().is_err());
        g.win.update(&mut g.app, |s, _, cx| s.enqueue(cx))??;
        assert!(
            g.rx.try_recv().is_err(),
            "late Queue click must not undo cancellation/failure"
        );
        g.win.update(&mut g.app, |s, _, cx| {
            assert!(!s.busy && s.queue.is_empty() && s.enhancing.is_none());
            assert_eq!(s.prompt.read(cx).text(), "short prompt");
        })?;
    }
    // Manual Enhance with no reservation is still just a preview.
    g.click("enhance-now")?;
    let id = g.enhance_id()?;
    g.event(Event::Enhanced(id, Ok("preview only".into())))?;
    assert!(g.rx.try_recv().is_err());
    // In the narrow completion-to-repaint window an old Queue handler can
    // still get mouse-up. It must start with the finished text, not strand a job.
    g.win.update(&mut g.app, |s, _, cx| s.enqueue(cx))??;
    assert_eq!(g.render()?.prompt, "preview only");
    Ok(())
}

#[core::prelude::v1::test]
fn auto_enhance_once_per_click_from_original_across_batches() -> Result<()> {
    let mut g = Gui::new()?;
    g.win.update(&mut g.app, |s, _, cx| {
        s.enhance = true;
        s.count = 2;
        s.fields["seed"].update(cx, |f, cx| f.set_text("700", cx));
        cx.notify();
    })?;
    g.click("generate")?;
    let first = g.enhance_id()?;
    g.click("queue")?;
    g.event(Event::Enhanced(first, Ok("version one".into())))?;
    g.click("queue")?;
    for version in ["version one", "version two", "version three"] {
        if version != "version one" {
            let id = g.enhance_id()?;
            g.event(Event::Enhanced(id, Ok(version.into())))?;
        }
        for seed in [700, 701] {
            let job = g.render()?;
            assert_eq!(job.prompt, version);
            assert_eq!(job.settings.seed, seed);
        }
    }
    g.click("generate")?;
    let id = g.enhance_id()?;
    g.win.update(&mut g.app, |s, _, cx| {
        assert_eq!(s.prompt.read(cx).text(), "version three");
        s.prompt.update(cx, |f, cx| f.set_text("edited draft", cx));
        cx.notify();
    })?;
    g.click("queue")?;
    g.event(Event::Enhanced(id, Err(anyhow::anyhow!("failed batch"))))?;
    let Command::Enhance(id, text) = g.rx.try_recv()? else {
        anyhow::bail!("expected next independent batch")
    };
    assert_eq!(text.prompt, "edited draft");
    g.event(Event::Enhanced(id, Ok("new version".into())))?;
    for _ in 0..2 {
        assert_eq!(g.render()?.prompt, "new version");
    }
    g.click("enhance-undo")?;
    g.win.update(&mut g.app, |s, _, cx| {
        assert_eq!(s.prompt.read(cx).text(), "edited draft");
    })?;
    assert!(g.rx.try_recv().is_err());
    Ok(())
}

#[core::prelude::v1::test]
fn image_upscale_waits_for_text_to_image_and_uses_actual_result() -> Result<()> {
    let mut g = Gui::new()?;
    let model = g.dir.path().join("fixture.pth");
    std::fs::write(&model, [])?;
    g.win.update(&mut g.app, |s, _, cx| -> Result<()> {
        assert!(s.input.is_none() && s.result.is_none());
        s.run(cx)?;
        s.cat.upscalers.insert("fixture".into(), Upscaler {
            path: model.clone(), arch: "esrgan".into(), vae: None,
        });
        s.settings.upscale = "fixture".into();
        s.fields["upscale_scale"].update(cx, |f, cx| f.set_text("9", cx));
        assert!(s.upscale(cx).is_err() && s.queue.is_empty());
        s.fields["upscale_scale"].update(cx, |f, cx| f.set_text("2", cx));
        s.upscale(cx)?;
        s.settings.upscale.clear();
        Ok(())
    })??;
    assert!(matches!(g.rx.try_recv()?, Command::Render(_)));
    assert!(g.rx.try_recv().is_err());
    let actual = g.dir.path().join("actual.png");
    image::RgbImage::new(32, 32).save(&actual)?;
    g.event(Event::Done(Ok((json!({"path": actual}), false)), None, true))?;
    let Command::Upscale(job, true) = g.rx.try_recv()? else { panic!("expected upscale") };
    assert_eq!(job.input, actual);
    assert_eq!(job.upscale.path, model);
    Ok(())
}

#[core::prelude::v1::test]
fn video_filters_chain_from_render_and_running_upscale() -> Result<()> {
    for queue_both in [true, false] {
        let mut g = Gui::new()?;
        g.win.update(&mut g.app, |s, _, cx| -> Result<()> {
            let mut jobs = s.jobs(cx)?;
            jobs[0].model.family = Family::Wan22;
            s.dispatch(jobs)?;
            assert!(s.active_video().is_none());
            s.filter_video(true, cx)?;
            if queue_both {
                s.filter_video(false, cx)?;
            }
            Ok(())
        })??;
        assert!(matches!(g.rx.try_recv()?, Command::Render(_)));
        assert!(g.rx.try_recv().is_err());
        let rendered = g.dir.path().join("rendered.mp4");
        g.event(Event::Done(Ok((json!({"path": rendered}), true)), None, true))?;
        let Command::VideoFilter { filter: film::VideoFilter::Upscale, input, .. } =
            g.rx.try_recv()? else { panic!("expected video upscale") };
        assert_eq!(input, rendered);
        if !queue_both {
            g.win.update(&mut g.app, |s, _, cx| s.filter_video(false, cx))??;
        }
        assert!(g.rx.try_recv().is_err());
        let upscaled = g.dir.path().join("actual-upscaled.mp4");
        g.event(Event::VideoExported(Ok(upscaled.clone())))?;
        let Command::VideoFilter { filter: film::VideoFilter::Interpolate, input, .. } =
            g.rx.try_recv()? else { panic!("expected interpolation") };
        assert_eq!(input, upscaled);
    }
    Ok(())
}

#[core::prelude::v1::test]
fn failed_or_cancelled_video_skips_filters_but_keeps_next_render() -> Result<()> {
    for cancel in [false, true] {
        let mut g = Gui::new()?;
        g.win.update(&mut g.app, |s, _, cx| -> Result<()> {
            s.source = true;
            s.source_video = Some(g.dir.path().join("old.mp4"));
            s.filter_video(true, cx)?;
            s.filter_video(false, cx)?;
            s.filter_video(true, cx)?;
            s.enqueue(cx)?;
            s.cancel.store(cancel, Ordering::Relaxed);
            Ok(())
        })??;
        assert!(matches!(g.rx.try_recv()?, Command::VideoFilter { .. }));
        g.event(Event::VideoExported(if cancel {
            Ok(g.dir.path().join("late.mp4"))
        } else {
            Err(anyhow::anyhow!("failed"))
        }))?;
        assert!(matches!(g.rx.try_recv()?, Command::Render(_)));
        assert!(g.rx.try_recv().is_err());
    }
    Ok(())
}
