use super::*;

pub(super) const RATIOS: [(&str, u32, u32); 13] = [
    ("1:1", 1, 1),
    ("5:4", 5, 4),
    ("4:3", 4, 3),
    ("3:2", 3, 2),
    ("16:10", 16, 10),
    ("16:9", 16, 9),
    ("21:9", 21, 9),
    ("4:5", 4, 5),
    ("3:4", 3, 4),
    ("2:3", 2, 3),
    ("10:16", 10, 16),
    ("9:16", 9, 16),
    ("9:21", 9, 21),
];
const MEGAPIXEL: f32 = 1024. * 1024.;
fn snap32(v: f32) -> u32 {
    (((v / 32.).round() as u32).max(2) * 32).clamp(64, 4096)
}
pub(super) fn size_from(mp: f32, rw: f32, rh: f32) -> (u32, u32) {
    let area = mp.clamp(0.05, 16.) * MEGAPIXEL;
    let w = snap32((area * rw / rh).sqrt());
    (w, snap32(w as f32 * rh / rw))
}
pub(super) fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}
pub(super) fn fmt_num(v: f32) -> String {
    if (v - v.round()).abs() < 0.005 {
        format!("{:.0}", v.round())
    } else {
        let s = format!("{v:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}
pub(super) fn mp_text(w: u32, h: u32) -> String {
    fmt_num(w as f32 * h as f32 / MEGAPIXEL)
}
/// "2", "2mp", "2 MP" 같은 리사이즈 크기 입력을 메가픽셀로 읽는다.
pub(super) fn parse_mp(text: &str) -> Option<f32> {
    let text = text.trim().to_lowercase();
    let text = text.strip_suffix("mp").unwrap_or(&text).trim();
    let mp: f32 = text.parse().ok()?;
    (mp.is_finite() && mp > 0.).then_some(mp)
}
pub(super) fn size_status(prefix: &str, path: &std::path::Path) -> String {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    match media::dimensions(path) {
        Ok((w, h)) => format!("{prefix}{name}   ·   {w} × {h} ({}MP)", mp_text(w, h)),
        Err(e) => format!("{prefix}{name}   ·   {e}"),
    }
}
pub(super) fn parse_ratio(text: &str) -> Option<(f32, f32)> {
    let t = text
        .trim()
        .to_lowercase()
        .replace(['x', '×', ':', '/'], ":");
    let mut parts = t.split(':').map(str::trim).filter(|s| !s.is_empty());
    let a: f32 = parts.next()?.parse().ok()?;
    let b: f32 = match parts.next() {
        Some(s) => s.parse().ok()?,
        None => 1.,
    };
    (parts.next().is_none() && a > 0. && b > 0. && a <= 64. && b <= 64.).then_some((a, b))
}
fn ratio_name(rw: f32, rh: f32) -> String {
    match RATIOS
        .iter()
        .find(|(_, w, h)| (*w as f32 / *h as f32 - rw / rh).abs() < 0.005)
    {
        Some((name, ..)) => (*name).to_string(),
        None => format!("{}:{}", fmt_num(rw), fmt_num(rh)),
    }
}
fn shape_box(rw: f32, rh: f32, side: f32) -> Div {
    let (bw, bh) = if rw >= rh {
        (side, side * rh / rw)
    } else {
        (side * rw / rh, side)
    };
    row()
        .justify_center()
        .items_center()
        .flex_none()
        .w(px(side + 6.))
        .h(px(side + 6.))
        .child(
            div()
                .w(px(bw.max(4.)))
                .h(px(bh.max(4.)))
                .rounded(px(3.))
                .border_1()
                .border_color(rgb(ACCENT))
                .bg(rgb(0x1d3a57)),
        )
}

impl Studio {
    pub(super) fn apply_input_size(&mut self, cx: &mut Context<Self>) {
        let Some(m) = self.cat.models.get(self.current) else {
            return;
        };
        if self.cfg.presets.contains_key(&m.id) {
            return;
        }
        let Some(path) = self.input.clone() else {
            return;
        };
        let size = m.input_size(&path);
        let aspect = m.auto_aspect();
        if let Some((w, h)) = size {
            self.set_size(w, h, cx);
        } else if aspect {
            self.match_input_aspect(&path, cx);
        }
    }
    /// 이미지 비율에 맞춰 크기를 바꾸되 현재 해상도(총 픽셀)는 유지한다.
    pub(super) fn match_input_aspect(&mut self, path: &std::path::Path, cx: &mut Context<Self>) {
        if !self
            .cat
            .models
            .get(self.current)
            .is_some_and(Model::auto_aspect)
        {
            return;
        }
        let Ok((iw, ih)) = media::dimensions(path) else {
            return;
        };
        let Ok(s) = self.read(cx) else {
            return;
        };
        let mp = s.width as f32 * s.height as f32 / MEGAPIXEL;
        let (w, h) = size_from(mp, iw as f32, ih as f32);
        if (w, h) != (s.width, s.height) {
            self.set_size(w, h, cx);
        }
    }
    /// 입력 이미지에 맞춰 출력 크기를 조정한다. 모델 전용 크기가 있으면 그 값을 쓴다.
    pub(super) fn match_input_size(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.input.clone() else {
            return;
        };
        let Some(model) = self.cat.models.get(self.current) else {
            return;
        };
        let video = model.video();
        let (w, h) = match model.input_size(&path) {
            Some(size) => size,
            None => match media::dimensions(&path) {
                Ok((w, h)) => {
                    let mut scale = (4096. / (w.max(h) as f32)).min(1.);
                    // 동영상은 프레임 수까지 곱한 픽셀 예산(512M) 안으로 줄인다.
                    let frames = if video {
                        self.field_number("frames", cx).unwrap_or(1.).max(1.)
                    } else {
                        1.
                    };
                    let area = (512_000_000. / frames) / (w as f32 * h as f32);
                    if video {
                        scale = scale.min(area.sqrt());
                    }
                    let (mut mw, mut mh) = (snap32(w as f32 * scale), snap32(h as f32 * scale));
                    if video {
                        let frames = frames as u64;
                        while (mw as u64) * (mh as u64) * frames > 512_000_000 && mw > 64 && mh > 64
                        {
                            scale *= 0.95;
                            mw = snap32(w as f32 * scale);
                            mh = snap32(h as f32 * scale);
                        }
                    }
                    (mw, mh)
                }
                Err(e) => {
                    self.fail(e.into());
                    return;
                }
            },
        };
        self.set_size(w, h, cx);
    }

    fn set_dims(&mut self, w: u32, h: u32, cx: &mut Context<Self>) {
        for (k, v) in [("width", w), ("height", h)] {
            let updated = self
                .fields
                .get(k)
                .map(|f| f.update(cx, |f, cx| f.set_text(v.to_string(), cx)));
            if updated.is_none() {
                self.fields.insert(k.into(), field(v, cx));
            }
        }
    }
    pub(super) fn sync_size(&mut self, mp: f32, cx: &mut Context<Self>) {
        let (w, h) = size_from(mp, self.aspect.0, self.aspect.1);
        self.set_dims(w, h, cx);
        self.remember_size(mp);
    }
    fn set_size(&mut self, w: u32, h: u32, cx: &mut Context<Self>) {
        let g = gcd(w, h).max(1);
        let (rw, rh) = ((w / g) as f32, (h / g) as f32);
        let preset = RATIOS
            .iter()
            .find(|(_, pw, ph)| (*pw as f32 / *ph as f32 - rw / rh).abs() < 0.005);
        self.aspect = preset.map_or((rw, rh), |(_, pw, ph)| (*pw as f32, *ph as f32));
        let custom = if preset.is_some() {
            String::new()
        } else {
            format!("{}:{}", rw as u32, rh as u32)
        };
        self.ratio_synced = custom.clone();
        self.ratio.update(cx, |f, cx| f.set_text(custom, cx));
        let text = mp_text(w, h);
        self.mp_synced = text.clone();
        self.mp.update(cx, |f, cx| f.set_text(text, cx));
        self.set_dims(w, h, cx);
        let mp = self.mp_synced.parse().unwrap_or(1.);
        self.remember_size(mp);
    }
    fn remember_size(&mut self, mp: f32) {
        if self
            .cat
            .models
            .get(self.current)
            .is_none_or(|m| m.video() || m.preset_lora.is_some())
        {
            return;
        }
        let size = SizeChoice {
            mp,
            ratio: [self.aspect.0, self.aspect.1],
            landscape: self.landscape,
        };
        if self.cfg.size == Some(size) {
            return;
        }
        self.cfg.size = Some(size);
        if let Err(e) = self.cfg.save() {
            self.fail(e)
        }
    }
    pub(super) fn apply_saved_size(&mut self, cx: &mut Context<Self>) {
        let Some(saved) = self.cfg.size else {
            return;
        };
        let (mp, rw, rh) = (saved.mp, saved.ratio[0], saved.ratio[1]);
        if !(mp.is_finite() && mp > 0. && rw.is_finite() && rh.is_finite() && rw > 0. && rh > 0.) {
            return;
        }
        self.landscape = saved.landscape;
        let preset = RATIOS
            .iter()
            .find(|(_, w, h)| (*w as f32 / *h as f32 - rw / rh).abs() < 0.005);
        self.aspect = preset.map_or((rw, rh), |(_, w, h)| (*w as f32, *h as f32));
        let custom = if preset.is_some() {
            String::new()
        } else {
            format!("{}:{}", fmt_num(rw), fmt_num(rh))
        };
        self.ratio_synced = custom.clone();
        self.ratio.update(cx, |f, cx| f.set_text(custom, cx));
        let text = fmt_num(mp);
        self.mp_synced = text.clone();
        self.mp.update(cx, |f, cx| f.set_text(text, cx));
        let (w, h) = size_from(mp, self.aspect.0, self.aspect.1);
        self.set_dims(w, h, cx);
    }

    pub(super) fn size_controls(&self, cx: &mut Context<Self>) -> Div {
        let mp = self.mp.read(cx).text().trim().parse::<f32>().unwrap_or(1.);
        let dim = |k: &str| {
            self.fields
                .get(k)
                .and_then(|f| f.read(cx).text().trim().parse::<u32>().ok())
                .unwrap_or(1024)
        };
        let (w, h) = (dim("width"), dim("height"));
        let current = ratio_name(self.aspect.0, self.aspect.1);
        let mut block = column().gap(px(6.)).child(
            row()
                .items_end()
                .child(
                    column()
                        .gap(px(3.))
                        .flex_1()
                        .min_w_0()
                        .child(label(t("이미지 크기 (MP)", "Image size (MP)")))
                        .child(self.mp.clone()),
                )
                .child(
                    button(
                        "landscape",
                        if self.landscape {
                            t("☑ 가로", "☑ Landscape")
                        } else {
                            t("☐ 가로", "☐ Landscape")
                        },
                        self.landscape,
                    )
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.landscape ^= true;
                        // 현재 비율을 뒤집는다(4:3 → 3:4).
                        s.aspect = (s.aspect.1, s.aspect.0);
                        let preset = RATIOS.iter().any(|(_, w, h)| {
                            (*w as f32 / *h as f32 - s.aspect.0 / s.aspect.1).abs() < 0.005
                        });
                        let custom = if preset {
                            String::new()
                        } else {
                            format!("{}:{}", fmt_num(s.aspect.0), fmt_num(s.aspect.1))
                        };
                        s.ratio_synced = custom.clone();
                        s.ratio.update(cx, |f, cx| f.set_text(custom, cx));
                        let mp = s.mp.read(cx).text().trim().parse::<f32>().unwrap_or(1.);
                        s.sync_size(mp.max(0.05), cx);
                        cx.notify()
                    })),
                ),
        );
        let mut anchor = div().relative().child(
            row()
                .id("ratio")
                .cursor_pointer()
                .justify_between()
                .rounded(px(8.))
                .p(px(9.))
                .bg(rgb(0x2b3544))
                .hover(|d| d.bg(rgb(0x364457)))
                .child(
                    row()
                        .gap(px(9.))
                        .child(shape_box(self.aspect.0, self.aspect.1, 22.))
                        .child(
                            column()
                                .gap(px(1.))
                                .child(div().text_size(px(13.)).child(current))
                                .child(label(format!(
                                    "{w} × {h}  ·  {:.2} MP",
                                    w as f32 * h as f32 / MEGAPIXEL
                                ))),
                        ),
                )
                .child(
                    div()
                        .flex_none()
                        .font_family(ICON_FONT)
                        .text_size(px(11.))
                        .child(if self.ratio_open { "▴" } else { "▾" }),
                )
                .on_click(cx.listener(|s, _, _, cx| {
                    s.ratio_open ^= true;
                    cx.notify()
                })),
        );
        if self.ratio_open {
            // 아래 내용을 밀지 않도록 트리거 바로 아래에 겹쳐서 펼친다.
            // 휠을 먹은 뒤 전파를 막아 바깥 사이드바가 같이 움직이지 않게 한다.
            let mut list = column()
                .id("ratios")
                .absolute()
                .top(relative(1.))
                .left(px(0.))
                .right(px(0.))
                .gap(px(4.))
                .p(px(4.))
                // 가로 모드는 7개(312px)가 다 보이도록 여유를 둔다.
                .max_h(px(320.))
                .overflow_y_scroll()
                .rounded(px(8.))
                .border_1()
                .border_color(rgb(BORDER))
                .bg(rgb(0x1b212b))
                .on_scroll(cx.listener(|_, _, _, cx| cx.stop_propagation()));
            for (i, (name, rw, rh)) in RATIOS.into_iter().enumerate() {
                // Square ratios stay visible in both modes.
                if self.landscape && rw < rh || !self.landscape && rw > rh {
                    continue;
                }
                let (pw, ph) = size_from(mp, rw as f32, rh as f32);
                let selected =
                    (self.aspect.0 / self.aspect.1 - rw as f32 / rh as f32).abs() < 0.005;
                list = list.child(
                    row()
                        .id(("ratio-option", i))
                        .flex_none()
                        .cursor_pointer()
                        .rounded(px(7.))
                        .px(px(8.))
                        .py(px(6.))
                        .bg(rgb(if selected { 0x1d3a57 } else { 0x232b36 }))
                        .hover(|d| d.bg(rgb(0x354455)))
                        .child(shape_box(rw as f32, rh as f32, 22.))
                        .child(div().text_size(px(12.)).w(px(46.)).child(name))
                        .child(label(format!(
                            "{pw} × {ph}  ·  {:.2} MP",
                            pw as f32 * ph as f32 / MEGAPIXEL
                        )))
                        .on_click(cx.listener(move |s, _, _, cx| {
                            s.aspect = (rw as f32, rh as f32);
                            s.ratio_open = false;
                            s.ratio_synced.clear();
                            s.ratio.update(cx, |f, cx| f.set_text("", cx));
                            let mp = s.mp.read(cx).text().trim().parse::<f32>().unwrap_or(1.);
                            s.sync_size(mp.max(0.05), cx);
                            cx.notify()
                        })),
                );
            }
            // 뒤따르는 사이드바 항목들에 가리지 않도록 최상단에 그린다.
            anchor = anchor.child(deferred(list));
        }
        block = block.child(anchor);
        block.child(
            column()
                .gap(px(3.))
                .child(label(t(
                    "사용자 비율  ·  예: 16:9, 2.35",
                    "Custom ratio  ·  e.g. 16:9, 2.35",
                )))
                .child(self.ratio.clone()),
        )
    }
}
