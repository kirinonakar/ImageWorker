use super::*;

/// 엔진(native/sd)이 받는 샘플러 이름. `auto`는 모델에 맞는 값을 엔진이 고른다.
pub(super) const SAMPLERS: [&str; 22] = [
    "auto",
    "euler",
    "euler_a",
    "heun",
    "dpm2",
    "dpm++2s_a",
    "dpm++2m",
    "dpm++2mv2",
    "ipndm",
    "ipndm_v",
    "lcm",
    "ddim_trailing",
    "tcd",
    "res_multistep",
    "res_2s",
    "er_sde",
    "euler_cfg_pp",
    "euler_a_cfg_pp",
    "euler_ge",
    "dpm++2m_sde",
    "dpm++2m_sde_bt",
    "lms",
];
/// 엔진이 받는 스케줄러 이름. `normal`은 `discrete`의 별칭이고 `auto`는 엔진 선택이다.
pub(super) const SCHEDULERS: [&str; 19] = [
    "auto",
    "normal",
    "discrete",
    "karras",
    "exponential",
    "ays",
    "gits",
    "sgm_uniform",
    "simple",
    "smoothstep",
    "kl_optimal",
    "lcm",
    "bong_tangent",
    "ltx2",
    "logit_normal",
    "flux2",
    "flux",
    "beta",
    "llada_image",
];
pub(super) fn display_name(id: &str) -> String {
    id.rsplit('/')
        .next()
        .unwrap_or(id)
        .trim_end_matches(".safetensors")
        .to_string()
}

impl Studio {
    pub(super) fn select(&mut self, i: usize, cx: &mut Context<Self>) {
        self.activate_model(i);
        let m = &self.cat.models[i];
        let changed = self.cfg.last != m.id;
        let keep_size = !m.video() && m.preset_lora.is_none();
        let hires_fix_ok = m.hires_fix_supported();
        self.cfg.last = m.id.clone();
        let mut settings = self.cfg.settings(m);
        // Explicit model presets and workflows retain their saved output format.
        if !self.cfg.presets.contains_key(&m.id) {
            if m.video() {
                if let Some(format) = media::video_format(&self.cfg.video_format) {
                    settings.format = format.into();
                }
            } else if matches!(self.cfg.image_format.as_str(), "png" | "jpeg" | "webp") {
                settings.format.clone_from(&self.cfg.image_format);
            }
        }
        self.load(settings, cx);
        self.prefetch_selected();
        if !hires_fix_ok {
            self.settings.hires_fix = false;
        }
        if keep_size {
            self.apply_saved_size(cx);
        }
        if changed {
            self.schedule_save(cx);
        }
    }
    pub(super) fn prefetch_selected(&self) {
        if !self.busy {
            let files = self
                .cat
                .models
                .get(self.current)
                .map(|model| prefetch::paths(model, &self.settings, &self.cat))
                .unwrap_or_default();
            let _ = self.commands.send(Command::Prefetch(files));
        }
    }

    pub(super) fn activate_model(&mut self, i: usize) {
        self.current = i;
        if self.mixed_references() && !self.preview_group.is_empty() {
            let primary = self.source_video.as_ref().or(self.input.as_ref());
            self.refs = std::mem::take(&mut self.preview_group).into_iter()
                .filter(|p| Some(p) != primary).collect();
        }
        if !self.mixed_references() {
            self.refs.retain(|p| !film::is_audio(p) && !film::is_video(p));
            if self.source_video.is_some() || self.input.as_deref().is_some_and(film::is_audio) {
                self.refs.clear();
            }
        }
        if self.cat.models[i].accepts_end_frame() {
            // A REF2VA selection may have more images than there are endpoints.
            self.refs.truncate(1);
        }
        if self.cat.models[i].video() {
            self.region = None;
            self.mask = None;
            self.brush = None;
        }
        self.page = Page::Controls;
        let m = &self.cat.models[i];
        self.status = if m.missing.is_empty() {
            m.id.clone()
        } else {
            tr!("누락 {:?}", "missing {:?}", m.missing)
        };
        self.error = !m.missing.is_empty();
    }
    /// 업스케일 모델 선택을 저장해 다음 실행에서도 이어지게 한다.
    pub(super) fn remember_upscale(&mut self, id: String) {
        self.settings.upscale = id.clone();
        if !self.cfg_ready || self.cfg.upscale == id {
            return;
        }
        let mut updated = self.cfg.clone();
        updated.upscale = id;
        match self.pending_save.save(&updated) {
            Ok(()) => self.cfg = updated,
            Err(e) => self.fail(e),
        }
    }
    pub(super) fn load(&mut self, s: Settings, cx: &mut Context<Self>) {
        self.load_fields(s, cx);
        if !self.cfg.upscale.is_empty() && self.cat.upscalers.contains_key(&self.cfg.upscale) {
            self.settings.upscale = self.cfg.upscale.clone();
        }
        self.apply_input_size(cx);
    }
    pub(super) fn load_fields(&mut self, s: Settings, cx: &mut Context<Self>) {
        self.sync_orientation(s.width, s.height);
        self.fields.clear();
        for (k, v) in json!(&s).as_object().unwrap() {
            if v.is_number() || k == "sampler" || k == "scheduler" {
                self.fields.insert(
                    k.clone(),
                    field(
                        v.as_str()
                            .map(String::from)
                            .unwrap_or_else(|| v.to_string()),
                        cx,
                    ),
                );
            }
        }
        for (i, l) in s.loras.iter().enumerate() {
            self.fields.insert(format!("l{i}"), field(l.weight, cx));
        }
        let g = gcd(s.width, s.height).max(1);
        self.set_aspect((s.width / g) as f32, (s.height / g) as f32, cx);
        let text = mp_text(s.width, s.height);
        self.mp_synced = text.clone();
        self.mp.update(cx, |f, cx| f.set_text(text, cx));
        self.open_choice = None;
        if let Some(model) = self.cat.models.get(self.current) {
            if model.video() {
                self.cfg.video_format.clone_from(&s.format);
            } else {
                self.cfg.image_format.clone_from(&s.format);
            }
        }
        self.settings = s;
        self.sync_resolution_text(cx);
        self.sync_video_fields(cx);
    }
    pub(super) fn read(&self, cx: &App) -> Result<Settings> {
        let mut v = json!(&self.settings);
        for (k, input) in &self.fields {
            let text = input.read(cx).text();
            let text = text.trim();
            if let Some(i) = k.strip_prefix('l') {
                v["loras"][i.parse::<usize>()?]["weight"] = json!(
                    text.parse::<f32>()
                        .context(t("LoRA 강도", "LoRA strength"))?
                );
            } else if v[k].is_number() {
                v[k] = serde_json::from_str(text).context(k.clone())?
            } else {
                v[k] = json!(text)
            }
        }
        Ok(serde_json::from_value(v)?)
    }
    pub(super) fn accepts_end_frame(&self) -> bool {
        self.cat
            .models
            .get(self.current)
            .is_some_and(Model::accepts_end_frame)
    }

    pub(super) fn ltx25(&self) -> bool {
        self.cat
            .models
            .get(self.current)
            .is_some_and(|m| m.family == Family::Ltx25)
    }

    /// 현재 모델이 동영상인지.
    pub(super) fn is_video(&self) -> bool {
        self.cat.models.get(self.current).is_some_and(Model::video)
    }
    /// 이미지와 동영상, 오디오를 함께 참조할 수 있는지.
    pub(super) fn mixed_references(&self) -> bool {
        self.cat.models.get(self.current).is_some_and(|m| m.capabilities().accepts_reference_audio)
    }
    pub(super) fn reference(&self) -> bool {
        self.cat
            .models
            .get(self.current)
            .is_some_and(Model::multiple_inputs)
    }
    /// 여러 레퍼런스가 선택되어 원본 화면에 모두 표시 중인지.
    pub(super) fn showing_references(&self) -> bool {
        self.source && !self.painting && (!self.preview_group.is_empty() || (self.reference() && !self.refs.is_empty()))
    }
    /// 히스토리에서 선택된 입력인지. 레퍼런스 모델은 추가 레퍼런스도 포함한다.
    pub(super) fn selected_input(&self, path: &std::path::Path) -> bool {
        self.input.as_deref() == Some(path)
            || (self.mixed_references() && self.source_video.as_deref() == Some(path))
            || (self.reference() && self.refs.iter().any(|p| p == path))
    }
    /// 숫자 필드 값을 읽는다.
    pub(super) fn field_number(&self, k: &str, cx: &App) -> Option<f32> {
        self.fields
            .get(k)?
            .read(cx)
            .text()
            .trim()
            .parse::<f32>()
            .ok()
    }
    /// 입력한 길이(초)를 현재 FPS 기준 프레임 수로 바꾼다.
    pub(super) fn frames_from_duration(&self, text: &str, cx: &App) -> Option<u32> {
        let seconds = text.trim().parse::<f32>().ok()?;
        let fps = self.field_number("fps", cx)?;
        if !(seconds.is_finite() && seconds > 0. && fps.is_finite() && fps > 0.) {
            return None;
        }
        if self.ltx25() {
            return Some((seconds * fps / 8.).round().clamp(1., 60.) as u32 * 8 + 1);
        }
        Some(((seconds * fps).round() as i64).clamp(2, 481) as u32)
    }
    /// 프레임 필드를 바꾼다. 이 변경으로 길이가 되돌아 덮이지 않게 표시를 남긴다.
    pub(super) fn set_frames(&mut self, frames: u32, cx: &mut Context<Self>) {
        let text = frames.to_string();
        self.frames_synced = text.clone();
        if let Some(f) = self.fields.get("frames")
            && f.read(cx).text().trim() != text.as_str()
        {
            f.update(cx, |f, cx| f.set_text(text, cx));
        }
        self.refit_resolution(cx);
    }
    /// 프레임·FPS 필드 값으로 길이(초) 필드를 갱신한다.
    fn sync_duration(&mut self, cx: &mut Context<Self>) {
        if !self.is_video() {
            return;
        }
        let (Some(frames), Some(fps)) = (
            self.field_number("frames", cx),
            self.field_number("fps", cx),
        ) else {
            return;
        };
        if !(frames.is_finite() && frames > 0. && fps.is_finite() && fps > 0.) {
            return;
        }
        let text = fmt_num((frames - f32::from(self.ltx25())) / fps);
        self.duration_synced = text.clone();
        if self.duration.read(cx).text().trim() != text.as_str() {
            self.duration.update(cx, |f, cx| f.set_text(text, cx));
        }
    }
    /// 길이 필드를 현재 프레임·FPS에 맞추고, 세 필드의 변경을 서로 연결한다.
    fn sync_video_fields(&mut self, cx: &mut Context<Self>) {
        self.frames_synced = self.settings.frames.to_string();
        self.fps_synced = self.settings.fps.to_string();
        let seconds = if self.settings.fps > 0 && self.settings.frames > 0 {
            fmt_num(
                (self.settings.frames - u32::from(self.ltx25())) as f32 / self.settings.fps as f32,
            )
        } else {
            String::new()
        };
        self.duration_synced = seconds.clone();
        if self.duration.read(cx).text().trim() != seconds.as_str() {
            self.duration.update(cx, |f, cx| f.set_text(seconds, cx));
        }
        for (key, frames_field) in [("frames", true), ("fps", false)] {
            let Some(f) = self.fields.get(key).cloned() else {
                continue;
            };
            cx.observe(&f, move |s, e, cx| {
                if !s.is_video() {
                    return;
                }
                let text = e.read(cx).text().trim().to_string();
                let synced = if frames_field {
                    &mut s.frames_synced
                } else {
                    &mut s.fps_synced
                };
                if text == *synced {
                    return;
                }
                *synced = text;
                if frames_field {
                    s.refit_resolution(cx);
                }
                s.sync_duration(cx);
                cx.notify()
            })
            .detach();
        }
    }
}
