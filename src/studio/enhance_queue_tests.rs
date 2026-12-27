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
                "enhance-now" => {
                    let toggle = boxes
                        .iter()
                        .filter(|b| (b.2 - 96.).abs() < 1. && (b.3 - 24.).abs() < 1.)
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .expect("Enhance checkbox");
                    boxes
                        .iter()
                        .filter(|b| {
                            b.0 > toggle.0 + toggle.2
                                && (b.1 - toggle.1).abs() < 1.
                                && (b.3 - 24.).abs() < 1.
                        })
                        .min_by(|a, b| a.0.total_cmp(&b.0))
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
        s.enhance = true;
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
        assert_eq!(s.prompt_undo.as_deref(), Some("short prompt"));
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
fn automatic_enhance_and_other_drafts_keep_their_places_and_text() -> Result<()> {
    let mut g = Gui::new()?;
    g.win.update(&mut g.app, |s, _, cx| {
        s.enhance = true;
        s.fields["seed"].update(cx, |f, cx| f.set_text("1", cx));
        cx.notify()
    })?;
    g.click("generate")?;
    let id = g.enhance_id()?;
    for (seed, draft) in [("2", "other prompt"), ("3", "short prompt")] {
        g.win.update(&mut g.app, |s, _, cx| {
            s.prompt.update(cx, |f, cx| f.set_text(draft, cx));
            s.fields["seed"].update(cx, |f, cx| f.set_text(seed, cx));
            cx.notify();
        })?;
        g.click("queue")?;
    }
    g.win.update(&mut g.app, |s, _, cx| {
        s.prompt.update(cx, |f, cx| f.set_text("new draft", cx))
    })?;
    g.event(Event::Enhanced(id, Ok("expanded".into())))?;
    for (seed, prompt) in [(1, "expanded"), (2, "other prompt"), (3, "expanded")] {
        let j = g.render()?;
        assert_eq!((j.settings.seed, j.prompt.as_str()), (seed, prompt));
    }
    g.win.update(&mut g.app, |s, _, cx| {
        assert_eq!(s.prompt.read(cx).text(), "new draft")
    })?;
    assert!(g.rx.try_recv().is_err());
    Ok(())
}
