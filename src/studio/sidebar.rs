use super::*;

pub(super) fn matches_search<const N: usize>(fields: [&str; N], terms: &[&str]) -> bool {
    if terms.is_empty() {
        return true;
    }
    let fields = fields.map(str::to_lowercase);
    terms
        .iter()
        .all(|term| fields.iter().any(|field| field.contains(term)))
}

pub(super) fn matches_model(m: &Model, terms: &[&str]) -> bool {
    terms.is_empty() || matches_search(
        [
            &model_family(m),
            &m.id,
            model_tag(m).unwrap_or_default(),
            &format!("{:?}", m.family),
        ],
        terms,
    )
}

fn upscaler_item(id: impl Into<ElementId>, selected: bool) -> Stateful<Div> {
    column()
        .id(id)
        .flex_none()
        .cursor_pointer()
        .rounded(px(8.))
        .p(px(9.))
        .gap(px(2.))
        .bg(rgb(if selected { 0x1d3a57 } else { 0x232b36 }))
        .hover(|d| d.bg(rgb(0x354455)))
}

fn model_tag(m: &Model) -> Option<&'static str> {
    if m.video() {
        Some("video")
    } else if m.edit_badge() {
        Some("edit")
    } else {
        None
    }
}

fn model_badge(m: &Model) -> Option<Div> {
    let name = model_tag(m)?;
    let (bg, fg) = if m.video() {
        (0x3f345f, 0xdac2ff)
    } else {
        (0x174440, 0x91e8d6)
    };
    Some(
        label(name)
            .flex_none()
            .rounded(px(4.))
            .px(px(6.))
            .py(px(1.))
            .text_size(px(11.))
            .bg(rgb(bg))
            .text_color(rgb(fg)),
    )
}

fn model_family(m: &Model) -> String {
    if m.family == Family::Ltx25 {
        "LTX 2.5".into()
    } else {
        format!("{:?}", m.family)
    }
}

impl Studio {
    /// A deferred popup is painted in front, but does not block mouse hit tests
    /// by default. Occlude its whole surface, including gaps between options.
    pub(super) fn choice_popup(
        key: &'static str,
        id: impl Into<ElementId>,
        max_height: f32,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        column()
            .id(id)
            .absolute()
            .left(px(0.))
            .right(px(0.))
            .gap(px(4.))
            .p(px(4.))
            .max_h(px(max_height))
            .overflow_y_scroll()
            .rounded(px(8.))
            .border_1()
            .border_color(rgb(BORDER))
            .bg(rgb(0x1b212b))
            .occlude()
            .on_scroll(cx.listener(|_, _, _, cx| cx.stop_propagation()))
            .on_mouse_up_out(MouseButton::Left, cx.listener(move |s, _, _, cx| {
                if s.open_choice == Some(key) {
                    s.open_choice = None;
                    cx.notify();
                }
            }))
    }

    pub(super) fn pair(&self, a: (&str, &str), b: (&str, &str)) -> Div {
        let item = |(k, label_text): (&str, &str)| {
            column()
                .gap(px(3.))
                .flex_1()
                .min_w_0()
                .child(label(label_text.to_string()))
                .child(self.fields[k].clone())
        };
        row().child(item(a)).child(item(b))
    }
    /// 샘플러·스케줄러처럼 정해진 값만 쓰는 항목을 드롭다운으로 표시한다.
    /// 값은 기존 입력 필드에 넣어 두어 `read`가 그대로 읽는다.
    fn choice_cell(
        &self,
        key: &'static str,
        title: &str,
        options: &'static [&'static str],
        cx: &mut Context<Self>,
    ) -> Div {
        let current = self
            .fields
            .get(key)
            .map(|f| f.read(cx).text().trim().to_string())
            .unwrap_or_default();
        let open = self.open_choice == Some(key);
        let cell = column()
            .gap(px(3.))
            .flex_1()
            .min_w_0()
            .child(label(title.to_string()));
        let mut anchor = div().relative().child(
            row()
                .id(format!("{key}-choice"))
                .cursor_pointer()
                .justify_between()
                .rounded(px(8.))
                .px(px(9.))
                .h(px(34.))
                .bg(rgb(0x2b3544))
                .hover(|d| d.bg(rgb(0x364457)))
                .child(
                    div()
                        .min_w(px(0.))
                        .truncate()
                        .text_size(px(13.))
                        .child(current.clone()),
                )
                .child(
                    div()
                        .flex_none()
                        .font_family(ICON_FONT)
                        .text_size(px(11.))
                        .child(if open { "▴" } else { "▾" }),
                )
                .on_click(cx.listener(move |s, _, _, cx| {
                    // An outside release may already have dismissed this list;
                    // toggle what the user actually clicked on the rendered frame.
                    s.open_choice = (!open).then_some(key);
                    cx.notify()
                })),
        );
        if open {
            // 목록이 길어 사이드바가 무한정 길어지지 않도록 높이를 제한하고 안에서 스크롤한다.
            // 아래 내용을 밀지 않도록 트리거 바로 아래에 겹쳐서 펼친다.
            // 휠을 먹은 뒤 전파를 막아 바깥 사이드바가 같이 움직이지 않게 한다.
            let mut list = Self::choice_popup(key, format!("{key}-options"), 224., cx)
                .top(px(34.));
            for (i, option) in options.iter().enumerate() {
                let option = *option;
                let selected = current == option;
                list = list.child(
                    row()
                        .id((key, i))
                        .flex_none()
                        .cursor_pointer()
                        .rounded(px(7.))
                        .px(px(8.))
                        .h(px(28.))
                        .text_size(px(12.))
                        .bg(rgb(if selected { 0x1d3a57 } else { 0x232b36 }))
                        .hover(|d| d.bg(rgb(0x354455)))
                        .child(div().min_w(px(0.)).truncate().child(option))
                        .on_click(cx.listener(move |s, _, _, cx| {
                            if let Some(f) = s.fields.get(key) {
                                f.update(cx, |f, cx| f.set_text(option, cx));
                            }
                            s.open_choice = None;
                            cx.notify()
                        })),
                );
            }
            // 뒤따르는 사이드바 항목들에 가리지 않도록 최상단에 그린다.
            anchor = anchor.child(deferred(list));
        }
        cell.child(anchor)
    }
    /// 길이·프레임·FPS처럼 한 줄에 나란히 놓는 입력 칸.
    fn video_cell(&self, title: &str, input: Field) -> Div {
        column()
            .gap(px(3.))
            .flex_1()
            .min_w_0()
            .child(label(title.to_string()))
            .child(input)
    }

    fn apply_upscaler_choice(&mut self, id: String, video: bool, cx: &mut Context<Self>) {
        if video {
            if self.cfg.video_upscale != id {
                self.cfg.video_upscale = id;
                self.schedule_save(cx);
            }
        } else {
            self.remember_upscale(id);
        }
        self.page = Page::Controls;
        cx.notify()
    }

    pub(super) fn open_picker(&mut self, page: Page, window: &mut Window, cx: &mut Context<Self>) {
        self.page = page;
        self.picker_scroll = ListScroll::default();
        self.search.update(cx, |field, cx| field.clear(cx));
        self.search.read(cx).focus.clone().focus(window, cx);
        cx.notify();
    }

    pub(super) fn close_picker(&mut self, cx: &mut Context<Self>) {
        self.deleting_workflow = None;
        self.page = Page::Controls;
        cx.notify();
    }

    pub(super) fn sidebar(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let model = self.cat.models.get(self.current);
        let video = model.is_some_and(Model::video);
        let mut col = column()
            .id(match self.page {
                Page::Controls => "properties",
                Page::Models => "catalog",
                Page::Workflows => "workflows",
                Page::SaveWorkflow => "save-workflow",
                Page::Loras => "loras",
                Page::Upscalers => "upscalers",
                Page::VideoUpscalers => "video-upscalers",
                Page::Background => "background-models",
            })
            .w(px(322.))
            .flex_none()
            .h_full()
            .p(px(16.))
            .gap(px(13.))
            .bg(rgb(PANEL));
        if self.page == Page::SaveWorkflow {
            return col.child(self.workflow_form(cx));
        }
        if self.page != Page::Controls {
            let workflows = self.page == Page::Workflows;
            let models = self.page == Page::Models;
            let video_upscalers = self.page == Page::VideoUpscalers;
            let upscalers = self.page == Page::Upscalers || video_upscalers;
            col = col.child(
                row()
                    .justify_between()
                    .child(if self.page == Page::Background {
                        t("배경 제거 모델 선택", "Select background remover")
                    } else if models || workflows {
                        t("모델 선택", "Select model")
                    } else if video_upscalers {
                        t("동영상 업스케일 모델 선택", "Select video upscaler")
                    } else if upscalers {
                        t("업스케일 모델 선택", "Select upscaler")
                    } else {
                        t("LoRA 추가", "Add LoRA")
                    })
                    .child(
                        icon_button("back", "\u{E72B}", t("돌아가기", "Back")).on_click(cx.listener(
                            |s, _, _, cx| s.close_picker(cx),
                        )),
                    ),
            );
            if self.page == Page::Background {
                use background::ModelKind;
                col = col.child(label(t("모델을 누르면 투명 PNG로 저장합니다.", "Select a model to save a transparent PNG.")));
                for (kind, name) in [(ModelKind::Rmbg, "RMBG 2.0"), (ModelKind::BiRefNet, "BiRefNet")] {
                    let path = self.cfg.root.join("RMBG").join(kind.file());
                    let item = button(kind.file(), name, false).tooltip(tip(path.display().to_string()));
                    col = if path.is_file() {
                        col.child(item.on_click(cx.listener(move |s, _, _, cx| {
                            s.close_picker(cx);
                            if let Err(e) = s.remove_background(kind) {
                                s.fail(e);
                            }
                            cx.notify();
                        })))
                    } else {
                        col.child(item.opacity(0.5).cursor_default())
                            .child(label(t("모델 파일 없음", "Missing model file")))
                    };
                }
                return col;
            }
            if models || workflows {
                col = col.child(self.catalog_tabs(cx));
            }
            let query = self.search.read(cx).text().to_lowercase();
            let terms: Vec<_> = query.split_whitespace().collect();
            col = col
                .child(label(t("이름 검색", "Search by name")))
                .child(self.search.clone());
            if workflows {
                return col.child(self.picker_scroll.wrap(self.workflow_list(&terms, cx)));
            }
            // Keep the search box pinned; only the list scrolls.
            let mut list = column()
                .id(if models {
                    "model-list"
                } else if upscalers {
                    "upscaler-list"
                } else {
                    "lora-list"
                })
                .gap(px(6.))
                .flex_1()
                .min_h_0()
                .overflow_y_scroll();
            if models {
                let mut models: Vec<_> = self.cat.models.iter().enumerate().collect();
                models.sort_by_key(|(_, m)| !self.cfg.favorites.contains(&m.id));
                for (i, m) in models {
                    if !matches_model(m, &terms) {
                        continue;
                    }
                    let ready = self.cfg.missing_count(&self.cat, &m.id) == 0;
                    list = list.child(
                        column()
                            .id(("model", i))
                            .flex_none()
                            .cursor_pointer()
                            .rounded(px(8.))
                            .p(px(9.))
                            .bg(rgb(if i == self.current {
                                0x1d3a57
                            } else {
                                0x232b36
                            }))
                            .hover(|d| d.bg(rgb(0x354455)))
                            .child(
                                row()
                                    .child(div().id(("favorite", i)).px(px(4.)).cursor_pointer()
                                        .tooltip(tip(t("즐겨찾기 전환", "Toggle favorite")))
                                        .text_color(rgb(if self.cfg.favorites.contains(&m.id) { 0xffc857 } else { 0xa1adba }))
                                        .child(if self.cfg.favorites.contains(&m.id) { "★" } else { "☆" })
                                        .on_click(cx.listener(move |s, _, _, cx| {
                                            cx.stop_propagation();
                                            if s.cfg_ready {
                                                let mut cfg = s.cfg.clone();
                                                let id = &s.cat.models[i].id;
                                                if !cfg.favorites.remove(id) {
                                                    cfg.favorites.insert(id.clone());
                                                }
                                                match s.pending_save.save(&cfg) {
                                                    Ok(()) => s.cfg = cfg,
                                                    Err(e) => s.fail(e),
                                                }
                                            }
                                            cx.notify();
                                        })))
                                    .child(label(model_family(m)).text_color(rgb(ACCENT)))
                                    .children(model_badge(m))
                                    .when(!ready, |r| r.child(label(t("· 누락", "· missing")))),
                            )
                            .child(row().when(!ready, |r| r.child(model_files::availability(false)))
                                .child(div().flex_1().min_w_0().text_size(px(12.)).child(m.id.clone())))
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.select(i, cx);
                                cx.notify()
                            })),
                    )
                }
            } else if upscalers {
                let current = if video_upscalers { &self.cfg.video_upscale } else { &self.settings.upscale };
                if terms.is_empty() || (video_upscalers && matches_search(["Kandinsky VSR 2×", film::VSR_MODEL], &terms)) {
                    list = list.child(
                        upscaler_item(
                            if video_upscalers { "video-upscaler-vsr" } else { "upscaler-none" },
                            current.is_empty(),
                        )
                            .when(video_upscalers, |item| {
                                item.child(
                                    row()
                                        .child(label("kandinsky").text_color(rgb(ACCENT)))
                                        .when(!self.vsr_ready(), |r| r.child(label(t("· 누락", "· missing")))),
                                )
                            })
                            .child(div().text_size(px(12.)).child(if video_upscalers {
                                "Kandinsky VSR 2×"
                            } else {
                                t("사용 안 함", "None")
                            }))
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.apply_upscaler_choice(String::new(), video_upscalers, cx);
                            })),
                    );
                }
                for (i, (id, u)) in self.cat.upscalers.iter().enumerate() {
                    if (video_upscalers && !u.video())
                        || !matches_search([id.as_str(), u.arch.as_str()], &terms)
                    {
                        continue;
                    }
                    let name = id.clone();
                    let selected = current == &name;
                    list = list.child(
                        upscaler_item(("upscaler", i), selected)
                            .child(label(u.arch.clone()).text_color(rgb(ACCENT)))
                            .child(div().text_size(px(12.)).child(name.clone()))
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.apply_upscaler_choice(name.clone(), video_upscalers, cx);
                            })),
                    )
                }
            } else {
                for (i, name) in self.cat.loras.keys().enumerate() {
                    if !matches_search([name], &terms) {
                        continue;
                    }
                    let name = name.clone();
                    list = list.child(
                        div()
                            .id(("adapter", i))
                            .flex_none()
                            .cursor_pointer()
                            .p(px(9.))
                            .rounded(px(6.))
                            .text_size(px(12.))
                            .bg(rgb(0x232b36))
                            .hover(|d| d.bg(rgb(0x354455)))
                            .child(name.clone())
                            .on_click(cx.listener(move |s, _, _, cx| {
                                let i = s.settings.loras.len();
                                s.fields.insert(format!("l{i}"), field("1", cx));
                                s.settings.loras.push(Lora {
                                    name: name.clone(),
                                    weight: 1.,
                                    high: false,
                                });
                                s.page = Page::Controls;
                                cx.notify()
                            })),
                    )
                }
            }
            return col.child(self.picker_scroll.wrap(list));
        }
        let mut col = col.overflow_y_scroll();
        let desc = model
            .map(model_family)
            .unwrap_or_else(|| t("폴더 선택", "Select folder").into());
        col = col
            .child(
                row()
                    .justify_between()
                    .child(label(t("모델", "Model")))
                    .child(label(desc).text_color(rgb(ACCENT))),
            )
            .child(
                row()
                    .id("models")
                    .cursor_pointer()
                    .rounded(px(8.))
                    .p(px(10.))
                    .bg(rgb(0x2b3544))
                    .hover(|d| d.bg(rgb(0x364457)))
                    .when_some(model, |d, m| {
                        d.tooltip(tip(m.id.clone()))
                            .children(model_badge(m))
                            .when(self.cfg.missing_count(&self.cat, &m.id) > 0, |d| {
                                d.child(model_files::availability(false))
                            })
                    })
                    .child(
                        div().flex_1().truncate().child(
                            model
                                .map(|m| m.id.rsplit('/').next().unwrap().to_string())
                                .unwrap_or_else(|| t("모델 없음", "No model").into()),
                        ),
                    )
                    .child(
                        div()
                            .flex_none()
                            .font_family(ICON_FONT)
                            .text_size(px(11.))
                            .child("▾"),
                    )
                    .on_click(cx.listener(|s, _, window, cx| {
                        s.open_picker(Page::Models, window, cx)
                    })),
            )
            .child(self.size_controls(cx))
            .when(self.input.is_some(), |d| {
                d.child(
                    button("match", self.match_input_label(), false)
                        .role(Role::Button)
                        .accessibility_id("match")
                        .aria_label(self.match_input_label())
                        .on_click(cx.listener(|s, _, _, cx| {
                            s.match_input_size(cx);
                            cx.notify()
                        })),
                )
            })
            .when(model.is_some_and(Model::hires_fix_supported), |c| {
                c.child(row().justify_between().child(label("Hires fix")).child(
                    button("hires-fix", "1.5×", self.settings.hires_fix).on_click(cx.listener(
                        |s, _, _, cx| {
                            s.settings.hires_fix ^= true;
                            cx.notify()
                        },
                    )),
                ))
            })
            .child(self.pair(
                ("seed", t("시드  ·  -1 무작위", "Seed  ·  -1 random")),
                ("strength", t("변경 강도", "Strength")),
            ))
            .when(video, |c| {
                c.child(
                    row()
                        .child(
                            self.video_cell(t("길이 (초)", "Duration (s)"), self.duration.clone()),
                        )
                        .child(
                            self.video_cell(t("프레임", "Frames"), self.fields["frames"].clone()),
                        )
                        .child(self.video_cell("FPS", self.fields["fps"].clone())),
                )
            })
            .child(
                row()
                    .justify_between()
                    .child(label(t("출력 형식", "Output format")))
                    .child(
                        row().gap(px(4.)).children(
                            (if video {
                                ["mp4", "webp", "avif"]
                            } else {
                                ["png", "jpeg", "webp"]
                            })
                            .into_iter()
                            .map(|f| {
                                button(f, f.to_uppercase(), self.settings.format == f).on_click(
                                    cx.listener(move |s, _, _, cx| {
                                        s.settings.format = f.into();
                                        cx.notify()
                                    }),
                                )
                            }),
                        ),
                    ),
            )
            .child(
                row()
                    .id("sampling-toggle")
                    .flex_none()
                    .cursor_pointer()
                    .justify_between()
                    .h(px(24.))
                    .px(px(8.))
                    .rounded(px(6.))
                    .bg(rgb(0x253040))
                    .hover(|d| d.bg(rgb(0x354455)))
                    .child(label(t("샘플링 및 VRAM 설정", "Sampling & VRAM settings")))
                    .child(
                        div()
                            .font_family(ICON_FONT)
                            .text_size(px(11.))
                            .child(if self.cfg.sampling_collapsed { "▸" } else { "▾" }),
                    )
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.cfg.sampling_collapsed ^= true;
                        s.open_choice = None;
                        s.schedule_save(cx);
                        cx.notify();
                    })),
            )
            .when(!self.cfg.sampling_collapsed, |c| {
                c.child(self.pair(("steps", t("스텝", "Steps")), ("cfg", "CFG")))
                    .child(
                        row()
                            .items_start()
                            .child(self.choice_cell("sampler", t("샘플러", "Sampler"), &SAMPLERS, cx))
                            .child(self.choice_cell(
                                "scheduler",
                                t("스케줄러", "Scheduler"),
                                &SCHEDULERS,
                                cx,
                            )),
                    )
                    .child(label(t(
                        "VRAM (GiB)  ·  음수는 여유 공간, 0은 자동",
                        "VRAM (GiB)  ·  negative = free space, 0 = auto",
                    )))
                    .child(row().child(div().flex_1().child(self.fields["vram"].clone())))
            })
            .child(div().h(px(1.)).bg(rgb(BORDER)))
            .child(row().justify_between().child(label("LoRA")).child(
                icon_button("lora", "\u{E710}", t("LoRA 추가", "Add LoRA")).on_click(cx.listener(|s, _, window, cx| {
                    s.open_picker(Page::Loras, window, cx)
                })),
            ));
        for (i, l) in self.settings.loras.iter().enumerate() {
            col = col.child(
                column().child(label(l.name.clone()).truncate()).child(
                    row()
                        .child(div().flex_1().child(self.fields[&format!("l{i}")].clone()))
                        .when(model.is_some_and(|m| m.family == Family::Wan22), |r| {
                            r.child(button(("high", i), "High", l.high).on_click(cx.listener(
                                move |s, _, _, cx| {
                                    s.settings.loras[i].high ^= true;
                                    cx.notify()
                                },
                            )))
                        })
                        .child(icon_button(
                            format!("remove-lora-{i}"),
                            widgets::X_ICON,
                            t("LoRA 언로드", "Unload LoRA"),
                        ).on_click(
                            cx.listener(move |s, _, _, cx| {
                                s.settings.loras.remove(i);
                                for n in i..s.settings.loras.len() {
                                    let f = s.fields[&format!("l{}", n + 1)].clone();
                                    s.fields.insert(format!("l{n}"), f);
                                }
                                s.fields.remove(&format!("l{}", s.settings.loras.len()));
                                cx.notify()
                            }),
                        )),
                ),
            );
        }
        col.child(
            row()
                .child(
                    button("sage", if imageworker::engine::sage_fp4() {
                        "Sage 3 · FP4"
                    } else {
                        "Sage 2++ · FP8"
                    }, self.settings.sage)
                        .flex_1()
                        .px(px(4.))
                        .text_size(px(12.))
                        .whitespace_nowrap()
                        .on_click(cx.listener(|s, _, _, cx| {
                            s.settings.sage ^= true;
                            cx.notify()
                        })),
                )
                .child(
                    button(
                        "batched",
                        t("CFG 병렬", "Batched CFG"),
                        self.settings.batched_cfg,
                    )
                    .flex_1()
                    .px(px(4.))
                    .text_size(px(12.))
                    .whitespace_nowrap()
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.settings.batched_cfg ^= true;
                        cx.notify()
                    })),
                )
                .child(
                    button("tile", t("VAE 타일링", "VAE tiling"), self.settings.tile)
                        .flex_1()
                        .px(px(4.))
                        .text_size(px(12.))
                        .whitespace_nowrap()
                        .on_click(cx.listener(|s, _, _, cx| {
                            s.settings.tile ^= true;
                            cx.notify()
                        })),
                ),
        )
        .child(
            row()
                .child(
                    button("save", t("모델 설정 저장", "Save model settings"), false).on_click(
                        cx.listener(|s, _, _, cx| {
                            match s.read(cx).and_then(|mut settings| {
                                let model = s
                                    .cat
                                    .models
                                    .get(s.current)
                                    .context(t("모델 없음", "No model"))?;
                                settings.validate(model)?;
                                // 업스케일 선택은 cfg.upscale에만 보관한다.
                                settings.upscale.clear();
                                let mut updated = s.cfg.clone();
                                updated.presets.insert(model.id.clone(), settings);
                                s.pending_save.save(&updated)?;
                                s.cfg = updated;
                                Ok(())
                            }) {
                                Ok(()) => {
                                    s.error = false;
                                    s.status = t("설정을 저장했습니다", "Settings saved").into()
                                }
                                Err(e) => s.fail(e),
                            }
                            cx.notify()
                        }),
                    ),
                )
                .child(
                    button("reset", t("기본값 복원", "Reset to defaults"), false).on_click(
                        cx.listener(|s, _, _, cx| {
                            if let Some(m) = s.cat.models.get(s.current) {
                                let mut updated = s.cfg.clone();
                                updated.presets.remove(&m.id);
                                match s.pending_save.save(&updated) {
                                    Ok(()) => {
                                        s.cfg = updated;
                                        s.load(m.defaults(), cx);
                                        s.error = false;
                                        s.status =
                                            t("기본값을 복원했습니다", "Restored defaults").into();
                                    }
                                    Err(e) => s.fail(e),
                                }
                            }
                            cx.notify()
                        }),
                    ),
                ),
        )
        .child(
            button("workflow-new", t("워크플로우로 저장", "Save as workflow"), false)
                .on_click(cx.listener(|s, _, window, cx| {
                    s.workflow_name.read(cx).focus.clone().focus(window, cx);
                    s.workflow_name.update(cx, |f, cx| f.clear(cx));
                    s.page = Page::SaveWorkflow;
                    cx.notify()
                })),
        )
        .child(label(self.cfg.root.to_string_lossy().to_string()).text_size(px(11.)))
    }
}

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn endpoint_inputs_and_model_tags() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let first = dir.path().join("first.png");
    let last = dir.path().join("last.png");
    for path in [&first, &last] {
        image::RgbImage::new(64, 64).save(path)?;
    }
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| {
        cx.new(|cx| {
            let cfg = Config {
                root: dir.path().into(),
                output: dir.path().into(),
                ..Default::default()
            };
            let s = Studio::with_config(Ok(cfg), cx);
            s.events.close();
            s
        })
    })?;
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        let mut model = Model {
            id: "demo".into(),
            family: Family::Sdxl,
            files: Default::default(),
            missing: vec![],
            preset_lora: None,
        };
        assert_eq!(model_tag(&model), None);
        model.family = Family::QwenImage21;
        assert_eq!(model_tag(&model), Some("edit"));
        model.family = Family::Ltx25;
        assert_eq!(model_tag(&model), Some("video"));
        assert!(matches_model(&model, &["ltx", "2.5", "video", "dem"]));
        assert!(!matches_model(&model, &["ltx25", "edit"]));
        s.cat.models = vec![model.clone()];
        s.load(model.defaults(), cx);
        s.prompt.update(cx, |f, cx| f.set_text("waves", cx));
        assert_eq!(s.frames_from_duration("5", cx), Some(121));
        assert!(s.jobs(cx)?[0].input.is_none());
        s.set_image(first.clone(), false, cx)?;
        assert!(s.jobs(cx)?[0].refs.is_empty());
        s.set_references(vec![first.clone(), last.clone()], cx)?;
        let job = s.jobs(cx)?.remove(0);
        assert_eq!(job.input, Some(first.clone()));
        assert_eq!(job.refs, [last.clone()]);
        assert!(s.preview_note().contains("first.png → last.png"));

        let third = dir.path().join("third.png");
        image::RgbImage::new(128, 64).save(&third)?;
        for id in ["pika_h3_flex_fl2va", "diffusion_models/minimax_h3_fl2va.safetensors"] {
            model.id = id.into();
            model.family = Family::MiniMaxH3;
            s.cat.models = vec![model.clone()];
            s.activate_model(0);
            s.load(model.defaults(), cx);
            s.input(None, cx);
            assert!(s.reference());
            assert_eq!(s.frames_from_duration("5", cx), Some(120)); // not LTX's 8n+1
            assert!(s.jobs(cx)?[0].input.is_none());
            s.set_references(vec![first.clone(), last.clone()], cx)?;
            let job = s.jobs(cx)?.remove(0);
            assert_eq!(job.input, Some(first.clone()));
            assert_eq!(job.refs, [last.clone()]);
            assert!(s.showing_references() && s.preview_note().contains("first.png → last.png"));
            assert!(s.set_references(vec![last.clone(), third.clone(), first.clone()], cx).is_err());
            s.toggle_reference(third.clone(), cx); // Ctrl-click replaces just the last frame
            assert_eq!(s.jobs(cx)?[0].refs, [third.clone()]);
            assert_eq!(s.input.as_ref(), Some(&first));
            s.toggle_reference(first.clone(), cx);
            assert_eq!(s.input.as_ref(), Some(&third));
            assert!(s.jobs(cx)?[0].refs.is_empty());
            s.toggle_reference(third.clone(), cx);
            assert!(s.jobs(cx)?[0].input.is_none());
        }
        model.id = "pika_h3_flex_ref2va".into();
        s.cat.models.push(model);
        s.activate_model(1);
        s.set_references(vec![first.clone(), last.clone(), third.clone()], cx)?;
        assert_eq!(s.jobs(cx)?[0].refs, [last.clone(), third]);
        s.activate_model(0); // no stale third reference when switching to FL2VA
        assert_eq!(s.jobs(cx)?[0].refs, [last.clone()]);

        // Exercise the actual thumbnail click handler, not just the selection helpers.
        s.input(None, cx);
        s.history.clear();
        s.remember(last.clone(), false);
        s.remember(first.clone(), false);
        cx.notify();
        Ok(())
    })??;
    for (index, control) in [(0, false), (1, true)] {
        app.run_until_parked();
        app.update_window(handle.into(), |_, w, cx| {
            w.draw(cx).clear(cx);
            let scale = w.scale_factor();
            let mut tiles: Vec<_> = w.painted_quads().iter().filter_map(|q| {
                let b = q.bounds;
                (b.size.width.0 == 46. * scale && b.size.height.0 == 46. * scale)
                    .then(|| b.center())
            }).collect();
            tiles.sort_by(|a,b| a.x.0.total_cmp(&b.x.0));
            tiles.dedup();
            assert_eq!(tiles.len(), 2, "first and last source thumbnails");
            let position = point(px(tiles[index].x.0 / scale), px(tiles[index].y.0 / scale));
            let modifiers = Modifiers { control, ..Default::default() };
            for event in [
                PlatformInput::MouseMove(MouseMoveEvent { position, modifiers, ..Default::default() }),
                PlatformInput::MouseDown(MouseDownEvent { position, modifiers, button: MouseButton::Left, click_count: 1, ..Default::default() }),
                PlatformInput::MouseUp(MouseUpEvent { position, modifiers, button: MouseButton::Left, click_count: 1, ..Default::default() }),
            ] {
                w.dispatch_event(event, cx);
            }
        })?;
    }
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        let job = s.jobs(cx)?.remove(0);
        assert!(s.showing_references());
        assert_eq!(job.input.as_ref(), Some(&first));
        assert_eq!(job.refs, [last]);
        Ok(())
    })??;
    Ok(())
}
