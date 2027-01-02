use crate::{EnhanceMode, Lora, Settings, media};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Family {
    Sdxl,
    Sd15,
    Ideogram46,
    MossImage,
    QwenImage21,
    ZImageTurbo,
    Flux1,
    Flux3Klein,
    Krea2,
    MiniMaxH3,
    MiniMaxH3Image,
    Wan22,
    Ltx25,
    Anima,
}
use Family::*;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub family: Family,
    pub files: BTreeMap<String, PathBuf>,
    pub missing: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset_lora: Option<String>,
}
pub(crate) const PH3: &str = "p_h3_image";
const PIKA_SIZE: (u32, u32) = (1280, 720);
pub(crate) const PIKA_FL: &str = "pika_h3_flex_fl2va";
pub(crate) const PIKA_REF: &str = "pika_h3_flex_ref2va";

pub(crate) const WAN_T2V: &str = "wan2.2_t2v_turbo";
pub(crate) const WAN_I2V: &str = "wan2.2_i2v_turbo";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InputMode {
    Image, Inpaint, References, TextToVideo, ImageToVideo, FirstFrame, Endpoints, ReferenceVideo,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ModelCapabilities {
    pub input_mode: InputMode,
    /// Additional files after the primary input. None means no fixed model limit.
    pub max_references: Option<usize>,
    pub requires_edit: bool,
    pub supports_mask: bool,
    pub supports_region: bool,
    pub supports_hires: bool,
    pub supports_audio: bool,
    pub accepts_reference_audio: bool,
    pub dimension_multiple: u32,
    pub preferred_dimension_multiple: u32,
}

impl ModelCapabilities {
    pub fn inputs(self) -> &'static [&'static str] {
        use InputMode::*;
        if self.requires_edit {
            return &["image_mask", "image_region"];
        }
        match self.input_mode {
            Image => &["text", "image", "image_mask", "image_region"],
            Inpaint => &["image_mask", "image_region"],
            References => &["text", "references"],
            TextToVideo => &["text"],
            ImageToVideo => &["first_frame", "video_first_frame", "video_last_frame"],
            FirstFrame => &["text", "first_frame", "video_first_frame", "video_last_frame"],
            Endpoints => &["text", "first_frame", "first_last_frames", "video_endpoints", "video_last_frame"],
            ReferenceVideo => &["text", "references", "reference_video"],
        }
    }

    pub fn allows_references(self, count: usize) -> bool {
        self.max_references.is_none_or(|max| count <= max)
    }
}

impl Model {
    pub fn capabilities(&self) -> ModelCapabilities {
        use InputMode::*;
        let requires_edit = !self.video() && self.id.to_ascii_lowercase().contains("inpaint");
        let input_mode = match self.family {
            Wan22 if self.auto_aspect() => ImageToVideo,
            Wan22 => TextToVideo,
            Ltx25 => Endpoints,
            MiniMaxH3 if self.h3_variant("fl2va") => Endpoints,
            MiniMaxH3 if self.h3_variant("ref2va") => ReferenceVideo,
            MiniMaxH3 => FirstFrame,
            Ideogram46 | QwenImage21 | Flux3Klein | MiniMaxH3Image => References,
            _ if requires_edit => Inpaint,
            Sdxl | Sd15 | MossImage | ZImageTurbo | Flux1 | Krea2 | Anima => Image,
        };
        let dimension_multiple = if self.video() { 2 } else { 1 };
        ModelCapabilities {
            input_mode,
            max_references: match input_mode {
                ReferenceVideo => Some(11),
                Endpoints => Some(1),
                References => None,
                _ => Some(0),
            },
            requires_edit,
            supports_mask: !self.video(),
            supports_region: !self.video(),
            supports_hires: matches!(self.family, Sdxl | Sd15),
            supports_audio: matches!(self.family, MiniMaxH3 | Ltx25),
            accepts_reference_audio: input_mode == ReferenceVideo,
            dimension_multiple,
            preferred_dimension_multiple: match self.family {
                // Native SD rounds to the nearest VAE scale (8) × UNet down factor (8).
                Sdxl | Sd15 => 64,
                // Use the same canvas for reference padding, edit coordinates and decoding.
                QwenImage21 | MiniMaxH3Image | MiniMaxH3 | Ltx25 => 32,
                _ => 16,
            },
        }
    }

    pub(crate) fn wan_turbo(&self) -> bool {
        matches!(self.id.as_str(), WAN_T2V | WAN_I2V)
    }

    pub(crate) fn canvas(&self, (w, h): (u32, u32)) -> (u32, u32) {
        let grid = self.capabilities().preferred_dimension_multiple;
        (w.max(64).next_multiple_of(grid), h.max(64).next_multiple_of(grid))
    }

    pub fn input_size(&self, path: &Path) -> Option<(u32, u32)> {
        if self.id != PIKA_FL {
            return None;
        }
        let (w, h) = media::dimensions(path).ok()?;
        let scale = (f64::from(PIKA_SIZE.0 * PIKA_SIZE.1) / (w as f64 * h as f64)).sqrt();
        let scale = scale.min(4096. / w.max(h) as f64);
        let even = |x: u32| ((x as f64 * scale / 2.).round() as u32).clamp(32, 2048) * 2;
        Some((even(w), even(h)))
    }
    /// 이미지를 열면 그 비율에 맞춰 출력 비율만 바꾸는 비디오 모델인지. 해상도(총 픽셀)는 유지한다.
    pub fn auto_aspect(&self) -> bool {
        (self.family == Wan22 && self.id.to_ascii_lowercase().contains("i2v"))
            || self.h3_variant("fl2va")
    }

    pub(crate) fn sigmas(&self, s: &Settings) -> Option<&'static [f32]> {
        let values: &[f32] = match self.id.as_str() {
            PH3 => &[
                1., 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.,
            ],
            PIKA_FL | PIKA_REF => &[1., 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.],
            _ if self.family == Ltx25 => &[
                1., 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.,
            ],
            _ => return None,
        };
        (s.scheduler == "auto" && s.steps as usize + 1 == values.len()).then_some(values)
    }

    pub fn video(&self) -> bool {
        matches!(self.family, Wan22 | MiniMaxH3 | Ltx25)
    }
    /// The studio's edit badge identifies reference-image and inpaint models.
    pub fn edit_badge(&self) -> bool {
        matches!(self.capabilities().input_mode, InputMode::Inpaint | InputMode::References)
    }
    /// 선택 영역만 다시 그릴 때 주변을 함께 잘라 확대한 뒤 원본에 합성하는지.
    pub fn crop_edit(&self) -> bool {
        matches!(self.family, Sdxl | Anima | MossImage | ZImageTurbo | Krea2) && !self.reference()
    }
    /// Hires fix를 지원하는 패밀리인지.
    pub fn hires_fix_supported(&self) -> bool {
        self.capabilities().supports_hires
    }
    fn h3_variant(&self, variant: &str) -> bool {
        self.family == MiniMaxH3
            && self
                .id
                .rsplit('/')
                .next()
                .is_some_and(|name| name.to_ascii_lowercase().contains(variant))
    }

    /// Ordered start/end images, not a bank of interchangeable visual references.
    pub fn accepts_end_frame(&self) -> bool {
        self.capabilities().input_mode == InputMode::Endpoints
    }

    pub fn multiple_inputs(&self) -> bool {
        self.capabilities().allows_references(1)
    }

    pub fn reference(&self) -> bool {
        matches!(self.capabilities().input_mode, InputMode::References | InputMode::ReferenceVideo)
    }
    /// 입력 이미지 유무로 확장 프롬프트 모드를 고른다.
    pub fn enhance_mode(&self, input: bool) -> EnhanceMode {
        if self.video() {
            if self.reference() {
                EnhanceMode::ReferenceToVideo
            } else if input {
                EnhanceMode::ImageToVideo
            } else {
                EnhanceMode::TextToVideo
            }
        } else if input {
            EnhanceMode::Edit
        } else {
            EnhanceMode::Generate
        }
    }
    fn anima_turbo(&self) -> bool {
        self.family == Anima && self.id.to_lowercase().contains("turbo")
    }
    pub(crate) fn hires_fix_params(&self) -> (i32, f64) {
        (20, 5.)
    }
    pub(crate) fn hires_fix_denoise(&self) -> f64 {
        0.6
    }
    pub fn defaults(&self) -> Settings {
        // 이름에 turbo가 붙은 Anima 모델은 터보 LoRA가 합쳐진 배포판이라 8스텝·CFG 1을 쓴다.
        let turbo = self.anima_turbo();
        let (steps, cfg) = match self.family {
            Sdxl => (30, 7.),
            Sd15 => (25, 7.),
            Ideogram46 => (12, 1.),
            MossImage => (25, 2.5),
            QwenImage21 => (25, 1.),
            ZImageTurbo | Krea2 => (8, 1.),
            Flux1 => (20, 1.),
            Flux3Klein => (16, 1.),
            MiniMaxH3 => (20, 1.),
            MiniMaxH3Image => (6, 1.),
            Wan22 => (20, 3.5),
            Ltx25 => (8, 1.),
            Anima if turbo => (8, 1.),
            Anima => (30, 4.),
        };
        let (width, height, frames, fps) = match self.family {
            MiniMaxH3 => (1056, 608, 56, 24),
            Wan22 => (832, 480, 81, 16),
            Ltx25 => (1280, 720, 121, 24),
            // R13 uses the 1216 × 832 latent preset with invert enabled.
            Sdxl => (832, 1216, 1, 24),
            Sd15 => (512, 512, 1, 24),
            _ => (1024, 1024, 1, 24),
        };
        let mut settings = Settings {
            width,
            height,
            steps,
            cfg,
            strength: if self.family == Sdxl { 0.45 } else { 0.65 },
            seed: -1,
            sampler: match self.family {
                Sdxl | Ltx25 => "euler_a",
                Sd15 => "dpm++2m",
                Anima => "euler",
                _ => "auto",
            }
            .into(),
            scheduler: match self.family {
                Sdxl => "normal",
                Sd15 => "karras",
                Anima | MossImage | QwenImage21 => "simple",
                _ => "auto",
            }
            .into(),
            format: if self.video() { "mp4" } else { "png" }.into(),
            frames,
            fps,
            vram: 0.,
            tile: self.video(),
            sage: false,
            // At the SD 1.5 preset resolution, batching CFG saves a second
            // UNet dispatch. SDXL performed better with separate branches.
            batched_cfg: self.family == Sd15,
            hires_fix: false,
            loras: vec![],
            upscale: String::new(),
            upscale_scale: 2.,
        };
        if self.family == Ltx25 {
            settings.strength = 0.7;
        }
        if let Some(name) = &self.preset_lora {
            if self.wan_turbo() {
                settings.width = 1280;
                settings.height = 720;
                settings.frames = if self.id == WAN_I2V { 49 } else { 33 };
                settings.steps = 4;
                settings.cfg = 1.;
                settings.sampler = "euler".into();
                settings.scheduler = "simple".into();
                for (high, weight) in [(true, 2.5), (false, 1.5)] {
                    settings.loras.push(Lora {
                        name: name.clone(),
                        weight,
                        high,
                    });
                }
                return settings;
            }
            settings.loras.push(Lora {
                name: name.clone(),
                weight: 1.,
                high: false,
            });
            if self.id == PH3 {
                settings.width = 3360;
                settings.height = 2496;
                settings.seed = 573653164445910;
                settings.steps = 8;
                settings.sampler = "er_sde".into();
            } else {
                (settings.width, settings.height) = PIKA_SIZE;
                settings.frames = 124;
                settings.steps = 6;
                settings.sampler = "lcm".into();
            }
        }
        settings
    }
}
