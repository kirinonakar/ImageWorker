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
pub(super) fn size_from(mp: f32, rw: f32, rh: f32) -> (u32, u32) {
    dimensions_for_area(mp.max(0.05), rw, rh)
}

fn dimensions_for_area(mp: f32, rw: f32, rh: f32) -> (u32, u32) {
    let area = f64::from(mp.min(16.) * MEGAPIXEL);
    let ratio = f64::from(rw) / f64::from(rh);
    let long = (area * ratio.max(1. / ratio)).sqrt().min(4096.);
    let short = (long * ratio.min(1. / ratio)).round().max(1.) as u32;
    if rw >= rh { (long.round() as u32, short) } else { (short, long.round() as u32) }
}

pub(super) fn video_size_from(
    model: &Model,
    mp: f32,
    (iw, ih): (u32, u32),
    frames: u32,
) -> (u32, u32) {
    let spatial = model.files.contains_key("ltx_spatial");
    let align = model.capabilities().preferred_dimension_multiple;
    // Native video backends round the frame count up to their temporal grid.
    let (step, start): (u32, u32) = match model.family {
        Family::MiniMaxH3 => (17, 5),
        Family::Ltx25 => (8, 1),
        _ => (4, 1),
    };
    let frames = (frames.clamp(2, 481).max(start) - start).next_multiple_of(step) + start;
    let limit = VIDEO_PIXEL_BUDGET / u64::from(frames);
    let area =
        (f64::from(mp) * f64::from(MEGAPIXEL)).clamp(64. * 64., (limit as f64).min(4096. * 4096.));
    let ratio = (f64::from(iw.max(1)) / f64::from(ih.max(1))).clamp(1. / 64., 64.);
    // Reduce both axes together until the padded sampling canvas fits.
    let aspect = ratio.max(1. / ratio);
    let longest = (area * aspect).sqrt().min(4096.);
    let mut long = (longest / 2.).round() as u32 * 2;
    loop {
        let short = ((long as f64 / aspect / 2.).round() as u32 * 2).max(64);
        let pad = |n: u32| if spatial { n.next_multiple_of(64).max(128) } else { n.next_multiple_of(align) };
        if u64::from(pad(long)) * u64::from(pad(short)) <= limit || long <= 64 {
            return if iw >= ih { (long, short) } else { (short, long) };
        }
        long -= 2;
    }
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
    format_mp(w as f32 * h as f32 / MEGAPIXEL)
}
fn format_mp(mp: f32) -> String {
    if mp > 0. && mp < 0.05 {
        format!("{mp:.4}").trim_end_matches('0').to_owned()
    } else {
        fmt_num(mp)
    }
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
#[derive(Debug, PartialEq)]
pub(super) enum SizeInput {
    Ratio(f32, f32),
    Resolution(u32, u32),
}

pub(super) fn parse_size_input(text: &str) -> Option<SizeInput> {
    let separators = ['x', 'X', '×', ':', '/', ','];
    let text = text.trim();
    match text.to_ascii_lowercase().as_str() {
        "sd" => return Some(SizeInput::Resolution(720, 480)),
        "hd" => return Some(SizeInput::Resolution(1280, 720)),
        "fhd" => return Some(SizeInput::Resolution(1920, 1080)),
        "qhd" => return Some(SizeInput::Resolution(2560, 1440)),
        "uhd" | "4k" | "uhd/4k" => return Some(SizeInput::Resolution(3840, 2160)),
        _ => {}
    }
    let parts = if text.contains(separators) {
        text.split_once(separators)
    } else {
        text.split_once(char::is_whitespace)
    };
    let (width, height) = match parts {
        Some((w, h)) => (w.trim(), Some(h.trim())),
        None => (text, None),
    };
    let w = width.parse::<f64>().ok()?;
    let h = match height {
        Some(value) => value.parse::<f64>().ok()?,
        None if w >= 100. => w,
        None => 1.,
    };
    if !w.is_finite() || !h.is_finite() {
        return None;
    }
    if w >= 100. || h >= 100. {
        let side = |n: f64| n.round().clamp(64., 4096.) as u32;
        Some(SizeInput::Resolution(side(w), side(h)))
    } else {
        (w > 0. && h > 0.).then_some(SizeInput::Ratio(w as f32, h as f32))
    }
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
        if m.auto_aspect() {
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
        self.set_video_input_aspect(path, cx);
    }

    fn set_video_input_aspect(&mut self, path: &std::path::Path, cx: &mut Context<Self>) {
        if media::is_avif(path) && self.avif_size.is_none() {
            return;
        }
        let (iw, ih) = match self.preview_size(path) {
            Ok(size) => size,
            Err(e) => {
                self.fail(e);
                return;
            }
        };
        self.fit_video_aspect((iw, ih), cx);
    }

    fn fit_video_aspect(&mut self, (iw, ih): (u32, u32), cx: &mut Context<Self>) {
        let Some(model) = self.cat.models.get(self.current).filter(|m| m.video()) else {
            return;
        };
        let Some(mp) = parse_mp(&self.mp.read(cx).text()) else {
            return;
        };
        let frames = self
            .field_number("frames", cx)
            .unwrap_or(self.settings.frames as f32) as u32;
        let (w, h) = video_size_from(model, mp, (iw, ih), frames);
        let g = gcd(iw, ih).max(1);
        self.set_aspect((iw / g) as f32, (ih / g) as f32, cx);
        self.set_dims(w, h, cx);
        // Keep the selected MP value unchanged, including on repeated clicks.
        self.open_choice = None;
        cx.notify();
    }

    pub(super) fn match_input_label(&self) -> &'static str {
        if self.is_video() {
            t("입력 비율에 맞추기", "Match Input Aspect Ratio")
        } else {
            t("입력 크기에 맞추기", "Match input size")
        }
    }
    /// 입력 이미지에 맞춰 출력 크기를 조정한다. 모델 전용 크기가 있으면 그 값을 쓴다.
    pub(super) fn match_input_size(&mut self, cx: &mut Context<Self>) {
        if self.is_video() && self.source && self.source_video.is_some() {
            if let Some(info) = self.video_info {
                self.fit_video_aspect((info.width, info.height), cx);
            }
            return;
        }
        let Some(path) = self.input.clone() else {
            return;
        };
        let Some(model) = self.cat.models.get(self.current) else {
            return;
        };
        if model.video() {
            self.set_video_input_aspect(&path, cx);
            return;
        }
        let (w, h) = match self.preview_size(&path) {
            Ok((w, h)) => {
                let scale = (4096. / (w.max(h) as f32)).min(1.);
                ((w as f32 * scale).round().max(64.) as u32, (h as f32 * scale).round().max(64.) as u32)
            }
            Err(e) => {
                self.fail(e.into());
                return;
            }
        };
        self.set_size(w, h, cx);
    }

    /// Read the same pixel dimensions that will be submitted for generation.
    pub(super) fn pixel_size(&self, cx: &App) -> (u32, u32) {
        let dim = |k: &str, fallback| {
            self.fields
                .get(k)
                .and_then(|f| f.read(cx).text().trim().parse::<u32>().ok())
                .unwrap_or(fallback)
        };
        (
            dim("width", self.settings.width),
            dim("height", self.settings.height),
        )
    }

    pub(super) fn sync_orientation(&mut self, w: u32, h: u32) {
        if w != h {
            self.landscape = w > h;
        }
    }

    fn set_dims(&mut self, w: u32, h: u32, cx: &mut Context<Self>) {
        self.write_dims(w, h, cx);
        self.sync_resolution_text(cx);
    }

    fn write_dims(&mut self, w: u32, h: u32, cx: &mut Context<Self>) {
        self.sync_orientation(w, h);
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
    pub(super) fn sync_resolution_text(&mut self, cx: &mut Context<Self>) {
        if !self.resolution_mode {
            return;
        }
        let (w, h) = self.pixel_size(cx);
        let text = format!("{w}x{h}");
        if self.ratio.read(cx).text() != text {
            self.ratio_synced = text.clone();
            self.ratio.update(cx, |f, cx| f.set_text(text, cx));
        }
    }

    pub(super) fn preview_resolution(&mut self, mut w: u32, mut h: u32, cx: &mut Context<Self>) {
        if self.is_video() {
            w = w.next_multiple_of(2);
            h = h.next_multiple_of(2);
            let mp = (w * h) as f32 / MEGAPIXEL;
            (w, h) = self.generation_size(mp, w as f32, h as f32, cx);
        }
        // Keep the draft and cursor intact while the user edits either side.
        self.update_size(w, h, cx);
        cx.notify();
    }

    pub(super) fn refit_resolution(&mut self, cx: &mut Context<Self>) {
        if self.resolution_mode && self.is_video() {
            let (w, h) = self.pixel_size(cx);
            let mp = (w * h) as f32 / MEGAPIXEL;
            let size = self.generation_size(mp, w as f32, h as f32, cx);
            if size != (w, h) {
                self.set_size(size.0, size.1, cx);
            }
        }
    }

    fn generation_size(&self, mp: f32, rw: f32, rh: f32, cx: &App) -> (u32, u32) {
        if let Some(m) = self.cat.models.get(self.current).filter(|m| m.video()) {
            let frames = self.field_number("frames", cx).unwrap_or(self.settings.frames as f32);
            return video_size_from(m, mp, ((rw * 1024.) as u32, (rh * 1024.) as u32), frames as u32);
        }
        let (w, h) = dimensions_for_area(mp, rw, rh);
        (w.max(64), h.max(64))
    }

    pub(super) fn sync_size(&mut self, mp: f32, cx: &mut Context<Self>) {
        let (w, h) = self.generation_size(mp, self.aspect.0, self.aspect.1, cx);
        self.set_dims(w, h, cx);
        self.remember_size(mp, cx);
    }
    pub(super) fn set_aspect(&mut self, rw: f32, rh: f32, cx: &mut Context<Self>) {
        let preset = RATIOS
            .iter()
            .find(|(_, pw, ph)| (*pw as f32 / *ph as f32 - rw / rh).abs() < 0.005);
        // A close preset can label the control, but must not change a custom
        // ratio on restore or when transposing it (notably near 1:1).
        self.aspect = (rw, rh);
        if self.resolution_mode {
            return;
        }
        let custom = if preset.is_some() {
            String::new()
        } else {
            format!("{}:{}", fmt_num(rw), fmt_num(rh))
        };
        self.ratio_synced = custom.clone();
        self.ratio.update(cx, |f, cx| f.set_text(custom, cx));
    }
    fn set_size(&mut self, w: u32, h: u32, cx: &mut Context<Self>) {
        self.update_size(w, h, cx);
        self.sync_resolution_text(cx);
    }
    fn update_size(&mut self, w: u32, h: u32, cx: &mut Context<Self>) {
        let g = gcd(w, h).max(1);
        self.set_aspect((w / g) as f32, (h / g) as f32, cx);
        let text = mp_text(w, h);
        self.mp_synced = text.clone();
        self.mp.update(cx, |f, cx| f.set_text(text, cx));
        self.write_dims(w, h, cx);
        self.remember_size((w * h) as f32 / MEGAPIXEL, cx);
    }
    fn remember_size(&mut self, mp: f32, cx: &mut Context<Self>) {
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
        self.schedule_save(cx);
    }
    pub(super) fn apply_saved_size(&mut self, cx: &mut Context<Self>) {
        let Some(saved) = self.cfg.size else {
            return;
        };
        let (mp, rw, rh) = (saved.mp, saved.ratio[0], saved.ratio[1]);
        if !(mp.is_finite() && mp > 0. && rw.is_finite() && rh.is_finite() && rw > 0. && rh > 0.) {
            return;
        }
        self.set_aspect(rw, rh, cx);
        let text = format_mp(mp);
        self.mp_synced = text.clone();
        self.mp.update(cx, |f, cx| f.set_text(text, cx));
        let (w, h) = self.generation_size(mp, self.aspect.0, self.aspect.1, cx);
        self.landscape = saved.landscape; // only authoritative for square dimensions
        self.set_dims(w, h, cx);
    }

    pub(super) fn select_ratio(&mut self, rw: u32, rh: u32, cx: &mut Context<Self>) {
        self.set_aspect(rw as f32, rh as f32, cx);
        self.open_choice = None;
        let mp = parse_mp(&self.mp.read(cx).text()).unwrap_or(1.);
        self.sync_size(mp, cx);
        cx.notify();
    }

    pub(super) fn toggle_orientation(&mut self, cx: &mut Context<Self>) {
        let (w, h) = self.pixel_size(cx);
        if w == h {
            self.landscape = !self.landscape;
        } else {
            self.set_aspect(self.aspect.1, self.aspect.0, cx);
            self.set_dims(h, w, cx); // avoid re-rounding the two axes
        }
        self.open_choice = None;
        self.remember_size((w * h) as f32 / MEGAPIXEL, cx);
        cx.notify();
    }

    pub(super) fn size_controls(&self, cx: &mut Context<Self>) -> Div {
        let mp = self.mp.read(cx).text().trim().parse::<f32>().unwrap_or(1.);
        let (w, h) = self.pixel_size(cx);
        let landscape = self.landscape;
        let open = self.open_choice == Some("ratio");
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
                        if landscape {
                            t("☑ 가로", "☑ Landscape")
                        } else {
                            t("☐ 가로", "☐ Landscape")
                        },
                        landscape,
                    )
                    .role(Role::CheckBox)
                    .accessibility_id("landscape")
                    .aria_label(t("가로", "Landscape"))
                    .aria_toggled(landscape.into())
                    .on_click(cx.listener(|s, _, _, cx| s.toggle_orientation(cx))),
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
                                    "{w} × {h}  ·  {} MP", mp_text(w, h)
                                ))),
                        ),
                )
                .child(
                    div()
                        .flex_none()
                        .font_family(ICON_FONT)
                        .text_size(px(11.))
                        .child(if open { "▴" } else { "▾" }),
                )
                .on_click(cx.listener(move |s, _, _, cx| {
                    s.open_choice = (!open).then_some("ratio");
                    cx.notify()
                })),
        );
        if open {
            // 아래 내용을 밀지 않도록 트리거 바로 아래에 겹쳐서 펼친다.
            // 휠을 먹은 뒤 전파를 막아 바깥 사이드바가 같이 움직이지 않게 한다.
            // 가로 모드는 7개(312px)가 다 보이도록 여유를 둔다.
            let mut list = Self::choice_popup("ratio", "ratios", 320., cx).top(relative(1.));
            for (i, (name, rw, rh)) in RATIOS.into_iter().enumerate() {
                // The square preset is available in both lists.
                if (landscape && rw < rh) || (!landscape && rw > rh) {
                    continue;
                }
                let (pw, ph) = self.generation_size(mp, rw as f32, rh as f32, cx);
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
                            s.select_ratio(rw, rh, cx);
                        })),
                );
            }
            // 뒤따르는 사이드바 항목들에 가리지 않도록 최상단에 그린다.
            anchor = anchor.child(deferred(list));
        }
        block = block.child(anchor);
        let input = div()
            .child(self.ratio.clone())
            .on_mouse_down_out(cx.listener(|s, _, _, cx| s.sync_resolution_text(cx)))
            .capture_key_down(cx.listener(|s, event: &KeyDownEvent, _, cx| {
                if matches!(event.keystroke.key.as_str(), "enter" | "tab") {
                    cx.stop_propagation();
                    s.sync_resolution_text(cx);
                }
            }));
        block.child(
            column()
                .gap(px(3.))
                .child(label(t(
                    "사용자 비율 / 해상도  ·  16:9, 2.35, 1920x1080, hd",
                    "Ratio / resolution  ·  16:9, 2.35, 1920x1080, hd",
                )))
                .child(input),
        )
    }
}
