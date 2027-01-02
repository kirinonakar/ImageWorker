use super::*;

pub(super) enum FormMode {
    Save,
    Overwrite(String, Box<Workflow>),
    Rename(String),
}

impl Studio {
    fn snapshot_workflow(&self, cx: &App) -> Result<Workflow> {
        let model = self
            .cat
            .models
            .get(self.current)
            .context(t("모델 없음", "No model"))?;
        let settings = self.read(cx)?;
        settings.validate(model)?;
        Ok(Workflow {
            model: model.id.clone(),
            landscape: self.landscape,
            settings,
            prompt: self.prompt.read(cx).text(),
            negative: self.negative.read(cx).text(),
            count: self.count,
            enhance: self.enhance,
        })
    }

    fn save_workflow(&mut self, cx: &App) -> Result<()> {
        let mut cfg = self.cfg.clone();
        let name;
        if let FormMode::Overwrite(target, workflow) = &self.workflow_form_mode {
            name = target.clone();
            cfg.workflows.insert(name.clone(), *workflow.clone());
        } else {
            name = self.workflow_name.read(cx).text().trim().to_owned();
            ensure!(
                !name.is_empty() && !name.contains(char::is_control),
                t(
                    "워크플로우 이름을 한 줄로 입력하세요",
                    "Enter a single-line workflow name"
                )
            );
            let workflow = if let FormMode::Rename(old) = &self.workflow_form_mode {
                let saved = cfg
                    .workflows
                    .remove(old)
                    .context(t("워크플로우 없음", "Workflow not found"))?;
                ensure!(
                    !cfg.workflows.contains_key(&name),
                    t("이미 사용 중인 이름입니다", "Workflow name already in use")
                );
                saved
            } else {
                let snapshot = self.snapshot_workflow(cx)?;
                if cfg.workflows.contains_key(&name) {
                    self.workflow_form_mode = FormMode::Overwrite(name, Box::new(snapshot));
                    return Ok(());
                }
                snapshot
            };
            cfg.workflows.insert(name.clone(), workflow);
        }
        self.pending_save.save(&cfg)?;
        self.cfg = cfg;
        if matches!(self.workflow_form_mode, FormMode::Rename(_)) {
            self.page = Page::Workflows;
            self.status = tr!(
                "워크플로우 이름 변경 완료 · {}",
                "Workflow renamed · {}",
                name
            );
        } else {
            self.page = Page::Controls;
            self.status = tr!("워크플로우 저장 완료 · {}", "Workflow saved · {}", name);
        }
        self.workflow_form_mode = FormMode::Save;
        self.error = false;
        Ok(())
    }

    fn load_workflow(&mut self, name: &str, cx: &mut Context<Self>) -> Result<()> {
        ensure!(
            self.enhancing.is_none(),
            t("프롬프트 확장 중입니다", "Enhancing prompt")
        );
        let w = self
            .cfg
            .workflows
            .get(name)
            .context(t("워크플로우 없음", "Workflow not found"))?
            .clone();
        let i = self
            .cat
            .models
            .iter()
            .position(|m| m.id == w.model)
            .context(tr!(
                "모델을 찾을 수 없습니다 · {}",
                "Model not found · {}",
                w.model
            ))?;
        w.settings.validate(&self.cat.models[i])?;
        ensure!(
            matches!(w.count, 1 | 2 | 4 | 8),
            t("연속 생성 횟수 오류", "Invalid batch count")
        );
        if let Some(l) = w
            .settings
            .loras
            .iter()
            .find(|l| !self.cat.loras.contains_key(&l.name))
        {
            anyhow::bail!("{}", tr!("LoRA 누락 · {}", "Missing LoRA · {}", l.name));
        }
        if self.cfg.last != w.model {
            let mut cfg = self.cfg.clone();
            cfg.last = w.model;
            self.pending_save.save(&cfg)?;
            self.cfg = cfg;
        }
        self.activate_model(i);
        // Restore exact dimensions and upscaler, skipping automatic input and preset overrides.
        self.landscape = w.landscape; // load_fields corrects stale flags on non-square outputs
        self.load_fields(w.settings, cx);
        self.prefetch_selected();
        self.prompt.update(cx, |f, cx| f.set_text(w.prompt, cx));
        self.negative.update(cx, |f, cx| f.set_text(w.negative, cx));
        self.prompt_undo = None;
        self.count = w.count;
        self.enhance = w.enhance;
        self.deleting_workflow = None;
        if !self.error {
            self.status = tr!("워크플로우 불러옴 · {}", "Workflow loaded · {}", name);
        }
        Ok(())
    }

    fn delete_workflow(&mut self, name: &str) -> Result<()> {
        let mut cfg = self.cfg.clone();
        cfg.workflows.remove(name);
        self.pending_save.save(&cfg)?;
        self.cfg = cfg;
        self.deleting_workflow = None;
        self.error = false;
        self.status = tr!("워크플로우 삭제 완료 · {}", "Workflow deleted · {}", name);
        Ok(())
    }

    pub(super) fn workflow_form(&self, cx: &mut Context<Self>) -> Div {
        let (title, action) = match self.workflow_form_mode {
            FormMode::Save => (
                t("워크플로우로 저장", "Save as workflow"),
                t("저장", "Save"),
            ),
            FormMode::Rename(_) => (t("워크플로우 이름 변경", "Rename workflow"), "OK"),
            FormMode::Overwrite(..) => (
                t(
                    "같은 이름의 워크플로우를 덮어쓸까요?",
                    "Overwrite the existing workflow?",
                ),
                "OK",
            ),
        };
        let form = column().child(title);
        let form = if let FormMode::Overwrite(name, _) = &self.workflow_form_mode {
            form.child(
                label(name.clone())
                    .truncate()
                    .id("overwrite-name")
                    .tooltip(tip(name.clone())),
            )
        } else {
            form.child(label(t("워크플로우 이름", "Workflow name")))
                .child(self.workflow_name.clone())
        };
        form.child(
            row()
                .child(
                    button("workflow-save", action, true)
                        .flex_1()
                        .on_click(cx.listener(|s, _, _, cx| {
                            if let Err(e) = s.save_workflow(cx) {
                                s.fail(e);
                            }
                            cx.notify()
                        })),
                )
                .child(
                    button("workflow-cancel", t("취소", "Cancel"), false)
                        .flex_1()
                        .on_click(cx.listener(|s, _, _, cx| {
                            s.page = match s.workflow_form_mode {
                                FormMode::Save => Page::Controls,
                                FormMode::Rename(_) => Page::Workflows,
                                FormMode::Overwrite(..) => Page::SaveWorkflow,
                            };
                            s.workflow_form_mode = FormMode::Save;
                            cx.notify()
                        })),
                ),
        )
    }

    pub(super) fn catalog_tabs(&self, cx: &mut Context<Self>) -> Div {
        row().children(
            [
                ("models-tab", t("모델", "Models"), Page::Models),
                (
                    "workflows-tab",
                    t("워크플로우", "Workflows"),
                    Page::Workflows,
                ),
            ]
            .into_iter()
            .map(|(id, title, page)| {
                button(id, title, self.page == page)
                    .flex_1()
                    .on_click(cx.listener(move |s, _, _, cx| {
                        s.page = page;
                        s.picker_scroll = ListScroll::default();
                        s.deleting_workflow = None;
                        s.search.update(cx, |f, cx| f.clear(cx));
                        cx.notify()
                    }))
            }),
        )
    }

    pub(super) fn workflow_list(&self, terms: &[&str], cx: &mut Context<Self>) -> Stateful<Div> {
        let mut list = column()
            .id("workflow-list")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll();
        let mut empty = true;
        for (i, (name, w)) in self.cfg.workflows.iter().enumerate() {
            if !sidebar::matches_search([name, &w.model], terms) {
                continue;
            }
            empty = false;
            let load = name.clone();
            let rename = name.clone();
            let delete = name.clone();
            let confirming = self.deleting_workflow.as_ref() == Some(name);
            let mut card = column()
                .id(("workflow-card", i))
                .flex_none()
                .rounded(px(8.))
                .bg(rgb(0x232b36))
                .p(px(9.))
                .when(!confirming, |card| {
                    card.cursor_pointer()
                        .hover(|style| style.bg(rgb(0x354455)))
                        .on_click(cx.listener(move |s, _, _, cx| {
                            if let Err(e) = s.load_workflow(&load, cx) {
                                s.fail(e);
                            }
                            cx.notify()
                        }))
                })
                .child(
                    row()
                        .child(
                            div()
                                .id(("workflow-title", i))
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .tooltip(tip(name.clone()))
                                .child(name.clone()),
                        )
                        .child(
                            icon_button(
                                format!("workflow-rename-{i}"),
                                widgets::EDIT_ICON,
                                t("워크플로우 이름 변경", "Rename workflow"),
                            )
                            .on_click(cx.listener(
                                move |s, _, window, cx| {
                                    cx.stop_propagation();
                                    s.deleting_workflow = None;
                                    s.workflow_form_mode = FormMode::Rename(rename.clone());
                                    s.workflow_name
                                        .update(cx, |f, cx| f.set_text(rename.clone(), cx));
                                    s.workflow_name.read(cx).focus.clone().focus(window, cx);
                                    s.page = Page::SaveWorkflow;
                                    cx.notify()
                                },
                            )),
                        )
                        .child(
                            icon_button(
                                format!("workflow-delete-{i}"),
                                widgets::TRASH_ICON,
                                t("워크플로우 삭제", "Delete workflow"),
                            )
                            .text_color(rgb(0xff908b))
                            .on_click(cx.listener(
                                move |s, _, _, cx| {
                                    cx.stop_propagation();
                                    s.deleting_workflow = Some(delete.clone());
                                    cx.notify()
                                },
                            )),
                        ),
                )
                .child(label(w.model.clone()).truncate())
                .child(label(format!("LoRA {}", w.settings.loras.len())));
            if confirming {
                let target = name.clone();
                card = card
                    .child(label(t(
                        "이 워크플로우를 삭제할까요?",
                        "Delete this workflow?",
                    )))
                    .child(
                        row()
                            .child(
                                button(("workflow-confirm-delete", i), "OK", true)
                                    .flex_1()
                                    .on_click(cx.listener(move |s, _, _, cx| {
                                        if let Err(e) = s.delete_workflow(&target) {
                                            s.fail(e);
                                        }
                                        cx.notify()
                                    })),
                            )
                            .child(
                                button(("workflow-cancel-delete", i), t("취소", "Cancel"), false)
                                    .flex_1()
                                    .on_click(cx.listener(|s, _, _, cx| {
                                        s.deleting_workflow = None;
                                        cx.notify()
                                    })),
                            ),
                    );
            }
            list = list.child(card);
        }
        if empty {
            list = list.child(label(if self.cfg.workflows.is_empty() {
                t("저장된 워크플로우가 없습니다", "No saved workflows")
            } else {
                t("검색 결과가 없습니다", "No matches")
            }));
        }
        list
    }
}

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn workflow_round_trip() -> Result<()> {
    // Isolate settings.json without changing the environment of concurrent tests.
    if std::env::var_os("IW_WORKFLOW_TEST_CHILD").is_none() {
        let dir = tempfile::tempdir()?;
        let status = std::process::Command::new(std::env::current_exe()?)
            .arg("workflows::workflow_round_trip")
            .env("IMAGEWORKER_HOME", dir.path())
            .env("IW_WORKFLOW_TEST_CHILD", "1")
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| {
        cx.new(|cx| {
            let s = Studio::new(cx);
            s.events.close();
            s
        })
    })?;
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        let model = Model {
            id: "demo".into(),
            family: Family::Sdxl,
            missing: vec![],
            files: Default::default(),
            preset_lora: None,
        };
        let mut settings = model.defaults();
        settings.width = 1152;
        settings.height = 896;
        settings.loras.push(Lora {
            name: "detail".into(),
            weight: 1.,
            high: false,
        });
        s.cat.models.push(model);
        s.load_fields(settings, cx);
        s.fields["l0"].update(cx, |f, cx| f.set_text("0.65", cx));
        s.fields["steps"].update(cx, |f, cx| f.set_text("17", cx));
        s.prompt.update(cx, |f, cx| f.set_text("하늘\nblue", cx));
        s.negative.update(cx, |f, cx| f.set_text("blur", cx));
        s.count = 4;
        s.enhance = true;
        assert!(s.save_workflow(cx).is_err());
        s.workflow_name
            .update(cx, |f, cx| f.set_text("  풍경  ", cx));
        s.save_workflow(cx)?;
        assert!(s.cfg.workflows["풍경"].landscape, "save the actual wide setting");
        s.prompt.update(cx, |f, cx| f.clear(cx));
        s.save_workflow(cx)?;
        assert!(matches!(s.workflow_form_mode, FormMode::Overwrite(..)));
        assert_eq!(Config::read()?.workflows["풍경"].prompt, "하늘\nblue");
        s.save_workflow(cx)?;
        assert_eq!(Config::read()?.workflows["풍경"].prompt, "");
        s.prompt.update(cx, |f, cx| f.set_text("하늘\nblue", cx));
        s.save_workflow(cx)?;
        s.save_workflow(cx)?;
        s.prompt.update(cx, |f, cx| f.clear(cx));
        s.cfg = Config::read()?;
        // Old versions could persist an independently toggled, stale flag.
        s.cfg.workflows.get_mut("풍경").unwrap().landscape = false;
        s.load(s.cat.models[0].defaults(), cx);
        s.count = 1;
        s.enhance = false;
        s.negative.update(cx, |f, cx| f.clear(cx));
        assert!(s.load_workflow("풍경", cx).is_err());
        assert_eq!(s.prompt.read(cx).text(), "");
        s.cat
            .loras
            .insert("detail".into(), "detail.safetensors".into());
        s.load_workflow("풍경", cx)?;
        let restored = s.snapshot_workflow(cx)?;
        assert!(restored.landscape);
        assert_eq!(s.pixel_size(cx), (1152, 896));
        assert_eq!(restored.settings, s.cfg.workflows["풍경"].settings);
        assert_eq!(restored.settings.steps, 17);
        assert_eq!(restored.settings.loras[0].weight, 0.65);
        assert_eq!(restored.count, 4);
        assert!(restored.enhance);
        assert_eq!(restored.prompt, "하늘\nblue");
        assert_eq!(restored.negative, "blur");
        assert!(s.cfg.presets.is_empty());

        // A square workflow has no intrinsic long axis: restore its saved list.
        let mut square = restored;
        square.settings.width = 1024;
        square.settings.height = 1024;
        for wide in [false, true] {
            square.landscape = wide;
            s.cfg.workflows.insert("square".into(), square.clone());
            s.landscape = !wide;
            s.load_workflow("square", cx)?;
            assert_eq!(s.pixel_size(cx), (1024, 1024));
            assert_eq!(s.snapshot_workflow(cx)?.landscape, wide);
        }
        s.cfg.workflows.remove("square");
        Ok(())
    })??;
    for page in [Page::SaveWorkflow, Page::Workflows] {
        handle.update(&mut app, |s, _, cx| {
            s.page = page;
            cx.notify();
        })?;
        app.run_until_parked();
        app.update_window(handle.into(), |_, window, cx| window.draw(cx).clear(cx))?;
    }
    let click_card = |app: &mut HeadlessAppContext, target: &str| -> Result<()> {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            let card = w.painted_quads().into_iter().find(|q| {
                [0x232b36, 0x354455].iter().any(|&c| q.background == solid_background(rgb(c)))
                    && q.bounds.left().0 < 322. * scale && q.bounds.size.width.0 > 200. * scale
            }).expect("workflow card").bounds;
            let position = if target == "ok" {
                point(px(card.left().0 / scale + 65.), px(card.bottom().0 / scale - 25.))
            } else if target == "pen" {
                point(px(card.right().0 / scale - 68.), px(card.top().0 / scale + 26.))
            } else if target == "trash" {
                point(px(card.right().0 / scale - 26.), px(card.top().0 / scale + 26.))
            } else {
                point(px(card.center().x.0 / scale), px(card.center().y.0 / scale))
            };
            for event in [
                PlatformInput::MouseMove(MouseMoveEvent { position, ..Default::default() }),
                PlatformInput::MouseDown(MouseDownEvent { position, button: MouseButton::Left, click_count: 1, ..Default::default() }),
                PlatformInput::MouseUp(MouseUpEvent { position, button: MouseButton::Left, click_count: 1, ..Default::default() }),
            ] {
                w.dispatch_event(event, cx);
            }
        })
    };
    click_card(&mut app, "load")?;
    handle.update(&mut app, |s, _, cx| {
        assert!(s.page == Page::Controls);
        assert_eq!(s.pixel_size(cx), (1152, 896));
        s.page = Page::Workflows;
        s.prompt.update(cx, |f, cx| f.clear(cx));
        cx.notify();
    })?;
    click_card(&mut app, "pen")?;
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        assert!(s.page == Page::SaveWorkflow);
        assert_eq!(s.workflow_name.read(cx).text(), "풍경");
        s.workflow_name.update(cx, |f, cx| f.set_text("바다", cx));
        s.save_workflow(cx)?;
        let saved = Config::read()?;
        assert!(!saved.workflows.contains_key("풍경"));
        assert_eq!(saved.workflows["바다"].prompt, "하늘\nblue");
        cx.notify();
        Ok(())
    })??;
    click_card(&mut app, "trash")?;
    click_card(&mut app, "trash")?;
    handle.update(&mut app, |s, _, cx| {
        assert_eq!(s.deleting_workflow.as_deref(), Some("바다"));
        assert!(s.page == Page::Workflows);
        assert_eq!(s.prompt.read(cx).text(), "");
    })?;
    click_card(&mut app, "ok")?;
    handle.update(&mut app, |s, _, _| -> Result<()> {
        assert!(s.cfg.workflows.is_empty());
        assert!(Config::read()?.workflows.is_empty());
        Ok(())
    })??;
    Ok(())
}
