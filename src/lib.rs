use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};
use walkdir::WalkDir;
pub mod diagnostics;
pub mod engine;
pub mod film;
mod ltx;
pub mod media;
pub mod prefetch;
pub mod session;
pub mod sysmon;

pub const ROOT: &str = r"D:\ComfyUI_windows_portable\ComfyUI\models";
pub const VIDEO_PIXEL_BUDGET: u64 = 512_000_000;
pub const DEFAULT_NEGATIVE: &str =
    "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, extra limbs, mutated";
static ENGLISH: AtomicBool = AtomicBool::new(false);

/// Returns true when English messages are active.
pub fn english() -> bool {
    ENGLISH.load(Ordering::Relaxed)
}

/// Uses the saved language ("ko"/"en"); unset follows the Windows display language.
pub fn apply_language(saved: Option<&str>) {
    let en = match saved {
        Some("en") => true,
        Some("ko") => false,
        _ => !system_korean(),
    };
    ENGLISH.store(en, Ordering::Relaxed);
}

/// Windows 표시 언어가 한국어인지 확인한다(기본 LANGID 0x12).
fn system_korean() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserDefaultUILanguage() -> u16;
    }
    (unsafe { GetUserDefaultUILanguage() } & 0x3ff) == 0x12
}

/// Picks Korean or English text for the current language.
pub fn t(ko: &'static str, en: &'static str) -> &'static str {
    if english() { en } else { ko }
}

#[macro_export]
macro_rules! tr {
    ($ko:literal, $en:literal $(, $arg:expr)* $(,)?) => {
        if $crate::english() {
            format!($en $(, $arg)*)
        } else {
            format!($ko $(, $arg)*)
        }
    };
}
pub fn home() -> PathBuf {
    std::env::var_os("IMAGEWORKER_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::current_exe()
                .unwrap()
                .parent()
                .unwrap()
                .to_owned()
        })
}
/// 파일명에 넣을 현재 로컬 시각을 `yyyyMMdd_HHmmss` 형식으로 만든다.
pub fn file_stamp() -> String {
    #[repr(C)]
    #[derive(Default)]
    struct WinTime {
        year: u16,
        month: u16,
        day_of_week: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        milliseconds: u16,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLocalTime(time: *mut WinTime);
    }
    let mut t = WinTime::default();
    unsafe { GetLocalTime(&mut t) };
    format!(
        "{:04}{:02}{:02}_{:02}{:02}{:02}",
        t.year, t.month, t.day, t.hour, t.minute, t.second
    )
}
/// 같은 이름의 파일이 이미 있으면 뒤에 `_01`, `_02` … 를 붙여 빈 경로를 찾는다.
pub fn unique_path(path: PathBuf) -> PathBuf {
    unique_path_avoiding(path, &[])
}
/// 아직 파일이 없어도 다른 작업이 쓰기로 한 `taken` 경로까지 피해 빈 경로를 찾는다.
pub fn unique_path_avoiding(path: PathBuf, taken: &[PathBuf]) -> PathBuf {
    let free = |p: &Path| !p.exists() && !taken.iter().any(|t| t == p);
    if free(&path) {
        return path;
    }
    let stem = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let ext = path
        .extension()
        .map(|x| format!(".{}", x.to_string_lossy()))
        .unwrap_or_default();
    let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    // 이미 붙은 `_01` 번호는 떼고 다시 매겨 `_01_01` 같은 이름이 생기지 않게 한다.
    let base = match stem.rsplit_once('_') {
        Some((head, tail))
            if !tail.is_empty()
                && tail.len() <= 3
                && tail.bytes().all(|b| b.is_ascii_digit()) =>
        {
            head.to_string()
        }
        _ => stem,
    };
    (1u32..)
        .map(|i| dir.join(format!("{base}_{i:02}{ext}")))
        .find(|p| free(p))
        .unwrap()
}
/// Rule-based positive prompt expansion.
pub fn enhance_prompt(prompt: &str) -> String {
    let base = prompt.trim().trim_end_matches(['.', '!']).trim();
    if base.is_empty() {
        return String::new();
    }
    let lower = base.to_lowercase();
    let mut out = String::from(base);
    for (phrase, keys) in [
        ("highly detailed", &["detail"][..]),
        ("sharp focus", &["focus"][..]),
        ("rich colors", &["color", "vibrant"][..]),
        ("cinematic lighting", &["light", "cinematic"][..]),
        ("professional composition", &["composition"][..]),
    ] {
        if !keys.iter().any(|k| lower.contains(k)) {
            out.push_str(", ");
            out.push_str(phrase);
        }
    }
    out
}
pub const ENHANCE_SYSTEM_PROMPT: &str = r#"You turn a user's image idea into one detailed caption for a text-to-image model. The model learned from captions that describe finished images, so write the caption as a description of the image itself, not as instructions.

Keep the request
- Keep everything the user specified: character name, subjects, counts, actions, relationships, medium, style, mood, colors and anything they excluded. Never contradict or drop it.
- Fill in what they left open with concrete visual choices: setting, composition and framing, viewpoint, lighting, materials and textures, color palette, and the artistic medium.
- Describe only what can be seen. Leave out sounds, smells, backstory and intentions.
- Do not invent real-world facts the user did not give, such as specific dates, prices, names or specifications.

Text in the image
- Quote every piece of visible text exactly, in double quotes. Keep the user's wording, language, spelling, capitalization, punctuation and line breaks; never translate it.
- If the user asks for a designed image (poster, cover, menu, label, sign, infographic) without giving its text, write short, specific copy that fits instead of placeholders.
- Describe where each text sits and how it looks: position, reading order, alignment, line breaks, relative size, font style, color and spacing.
- Do not mention watermarks or artist signatures.

Writing
- Write in English, in plain prose: one to three paragraphs, usually 80 to 200 words, longer only when there is a lot of text to place.
- Open with the medium and the main subject, then the setting and composition, then lighting, colors and finer details.
- Give positions with words such as left, right, top, bottom, foreground and background. No coordinates, lists, headings, JSON or Markdown.
- No quality keywords such as "masterpiece", "best quality", "8k" or "highly detailed", and no negative prompt.

Reply with the caption only: no title, introduction, explanation or surrounding quotes."#;
pub const ENHANCE_EDIT_PROMPT: &str = r#"You rewrite a user's editing idea into one detailed prompt for an image editing model that redraws an existing image. The model already sees the original image, so describe the change and the finished result instead of the whole scene from scratch.

Keep the request
- Keep everything the user specified: which elements to change, add, remove or keep, their appearance, counts, actions, relationships, style, colors and anything they excluded. Never contradict or drop it.
- Describe the intended change first, then the visual details that make the result fit the original: composition, viewpoint, scale, lighting, materials, color palette and style.
- Keep everything the user did not ask to change consistent with the original image; the framing, perspective, background and surrounding objects stay the same.
- Describe only what can be seen. Leave out sounds, smells, backstory and intentions.
- Do not invent real-world facts the user did not give, such as specific dates, prices, names or specifications.
- When the user asks to redo the whole image, describe the finished image as a new caption instead of an edit.

Text in the image
- Quote every piece of visible text exactly, in double quotes. Keep the user's wording, language, spelling, capitalization, punctuation and line breaks; never translate it.
- If the user asks for new or changed text without giving it, write short, specific copy that fits instead of placeholders.
- Describe where each text sits and how it looks: position, reading order, alignment, line breaks, relative size, font style, color and spacing.
- Do not mention watermarks or artist signatures.

Writing
- Write in English, in plain prose: one to three paragraphs, usually 60 to 180 words.
- Open with the change, then the details that make it blend with the original image, then lighting, colors and finer details.
- Give positions with words such as left, right, top, bottom, foreground and background. No coordinates, lists, headings, JSON or Markdown.
- No quality keywords such as "masterpiece", "best quality", "8k" or "highly detailed", and no negative prompt.

Reply with the prompt only: no title, introduction, explanation or surrounding quotes."#;
pub const ENHANCE_T2V_PROMPT: &str = r#"You turn a user's idea into one detailed video caption for a text-to-video model. The model learned from captions that describe finished clips, so write the caption as a description of the video itself, not as instructions.

Keep the request
- Keep everything the user specified: character name, subjects, counts, actions, relationships, medium, style, mood, colors and anything they excluded. Never contradict or drop it.
- Fill in what they left open with concrete visual choices: setting, composition and framing, viewpoint, lighting, materials and textures, color palette, and the artistic medium.
- Describe only what can be seen in the clip. Leave out smells, backstory and intentions, and include sounds only when the user asked for them.
- Do not invent real-world facts the user did not give, such as specific dates, prices, names or specifications.

Motion
- State the main action first, then how it develops to the end of the clip.
- Describe visible movement of the subject and the environment, and how the camera moves: static, pan, tilt, push in, pull back, orbit or handheld.
- Keep one continuous shot unless the user asked for cuts, and keep the subjects and the setting consistent from the first frame to the last.
- Fit one action or beat that can finish within the clip, not a sequence of unrelated scenes.

Text in the image
- Quote every piece of visible text exactly, in double quotes. Keep the user's wording, language, spelling, capitalization, punctuation and line breaks; never translate it.
- If the user asks for a designed image (poster, cover, menu, label, sign, infographic) without giving its text, write short, specific copy that fits instead of placeholders.
- Describe where each text sits and how it looks: position, reading order, alignment, line breaks, relative size, font style, color and spacing.
- Do not mention watermarks or artist signatures.

Writing
- Write in English, in plain prose: one to three paragraphs, usually 80 to 200 words.
- Open with the medium and the main subject, then the setting and composition, then the action and camera movement, then lighting, colors and finer details.
- Give positions with words such as left, right, top, bottom, foreground and background, and time with words such as first, then and finally. No coordinates, lists, headings, JSON or Markdown.
- No quality keywords such as "masterpiece", "best quality", "8k" or "highly detailed", and no negative prompt.

Reply with the caption only: no title, introduction, explanation or surrounding quotes."#;
pub const ENHANCE_I2V_PROMPT: &str = r#"You turn a user's idea into one detailed motion caption for an image-to-video model. The model animates the image the user supplied, so describe how that image comes to life instead of inventing a new scene.

Keep the request
- Keep everything the user specified: character name, subjects, counts, actions, relationships, medium, style, mood, colors and anything they excluded. Never contradict or drop it.
- The supplied image is the first frame. Describe the subject as it already appears there and keep its identity, clothing, colors, framing and background consistent across the clip.
- Fill in what they left open with concrete choices of movement, camera motion, lighting changes and atmosphere.
- Describe only what can be seen in the clip. Leave out smells, backstory and intentions, and include sounds only when the user asked for them.
- Do not invent real-world facts the user did not give, such as specific dates, prices, names or specifications.

Motion
- State the main action first, then how it develops to the end of the clip.
- Describe visible movement of the subject and the environment, and how the camera moves: static, pan, tilt, push in, pull back, orbit or handheld.
- Keep one continuous shot unless the user asked for cuts, and do not cut to unrelated places or new subjects.
- Fit one action or beat that can finish within the clip, not a sequence of unrelated scenes.

Text in the image
- Quote every piece of visible text exactly, in double quotes. Keep the user's wording, language, spelling, capitalization, punctuation and line breaks; never translate it.
- If the user asks for new visible text without giving it, write short, specific copy that fits instead of placeholders.
- Describe where each text sits and how it looks: position, reading order, alignment, line breaks, relative size, font style, color and spacing.
- Do not mention watermarks or artist signatures.

Writing
- Write in English, in plain prose: one to three paragraphs, usually 80 to 200 words.
- Open with the main action and the subject as seen in the supplied image, then the setting and composition, then the camera movement, then lighting, colors and finer details.
- Give positions with words such as left, right, top, bottom, foreground and background, and time with words such as first, then and finally. No coordinates, lists, headings, JSON or Markdown.
- No quality keywords such as "masterpiece", "best quality", "8k" or "highly detailed", and no negative prompt.

Reply with the caption only: no title, introduction, explanation or surrounding quotes."#;
pub const ENHANCE_REF2V_PROMPT: &str = r#"You turn a user's idea into one detailed video caption for a reference-to-video model. The model receives reference images and generates a new clip that keeps the referenced subjects, so describe the clip and how it uses those references.

Keep the request
- Keep everything the user specified: character name, subjects, counts, actions, relationships, medium, style, mood, colors and anything they excluded. Never contradict or drop it.
- Treat the reference images as the source for each subject's identity, appearance, outfit and props. Describe those subjects consistently and never swap or merge their features.
- Name which reference supplies which subject, object or style when the user provided several.
- Fill in what they left open with concrete visual choices: setting, composition and framing, viewpoint, lighting, materials and textures, color palette, and the artistic medium.
- Describe only what can be seen in the clip. Leave out smells, backstory and intentions, and include sounds only when the user asked for them.
- Do not invent real-world facts the user did not give, such as specific dates, prices, names or specifications.

Motion
- State the main action first, then how it develops to the end of the clip.
- Describe how the referenced subjects move and behave, then how the camera moves: static, pan, tilt, push in, pull back, orbit or handheld.
- Place the references in a new setting only when the user asked for one; otherwise keep the reference setting.
- Keep one continuous shot unless the user asked for cuts, and keep the subjects consistent from the first frame to the last.
- Fit one action or beat that can finish within the clip, not a sequence of unrelated scenes.

Text in the image
- Quote every piece of visible text exactly, in double quotes. Keep the user's wording, language, spelling, capitalization, punctuation and line breaks; never translate it.
- If the user asks for a designed image (poster, cover, menu, label, sign, infographic) without giving its text, write short, specific copy that fits instead of placeholders.
- Describe where each text sits and how it looks: position, reading order, alignment, line breaks, relative size, font style, color and spacing.
- Do not mention watermarks or artist signatures.

Writing
- Write in English, in plain prose: one to three paragraphs, usually 80 to 200 words.
- Open with the medium, the referenced subject and which reference it comes from, then the setting and composition, then the action and camera movement, then lighting, colors and finer details.
- Give positions with words such as left, right, top, bottom, foreground and background, and time with words such as first, then and finally. No coordinates, lists, headings, JSON or Markdown.
- No quality keywords such as "masterpiece", "best quality", "8k" or "highly detailed", and no negative prompt.

Reply with the caption only: no title, introduction, explanation or surrounding quotes."#;
/// 프롬프트 확장이 대상으로 하는 생성 모드.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnhanceMode {
    Generate,
    Edit,
    TextToVideo,
    ImageToVideo,
    ReferenceToVideo,
}
impl EnhanceMode {
    pub fn system_prompt(self) -> &'static str {
        match self {
            Self::Generate => ENHANCE_SYSTEM_PROMPT,
            Self::Edit => ENHANCE_EDIT_PROMPT,
            Self::TextToVideo => ENHANCE_T2V_PROMPT,
            Self::ImageToVideo => ENHANCE_I2V_PROMPT,
            Self::ReferenceToVideo => ENHANCE_REF2V_PROMPT,
        }
    }
}
#[derive(Clone, Serialize, Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f64,
    pub strength: f64,
    pub seed: i64,
    pub sampler: String,
    pub scheduler: String,
    pub format: String,
    pub frames: u32,
    pub fps: u32,
    pub vram: f64,
    pub tile: bool,
    #[serde(default)]
    pub sage: bool,
    #[serde(default)]
    pub batched_cfg: bool,
    #[serde(default)]
    pub hires_fix: bool,
    #[serde(default)]
    pub loras: Vec<Lora>,
    /// Upscaler id from the catalog; empty disables upscaling.
    #[serde(default)]
    pub upscale: String,
    /// Requested total scale factor; 0 keeps the upscaler's native scale.
    #[serde(default)]
    pub upscale_scale: f32,
}
#[derive(Clone, Serialize, Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Lora {
    pub name: String,
    pub weight: f32,
    #[serde(default)]
    pub high: bool,
}
/// An upscaler weight file that stable-diffusion.cpp can load.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Upscaler {
    pub path: PathBuf,
    /// Architecture name detected from the weights: esrgan, mosr or kandinsky.
    pub arch: String,
    /// FLUX VAE used by diffusion upscalers (Kandinsky ImageSR).
    #[serde(default)]
    pub vae: Option<PathBuf>,
}
impl Upscaler {
    /// Diffusion upscalers run through a DGL script instead of sd_upscale.
    pub fn diffusion(&self) -> bool {
        self.arch == "kandinsky"
    }
}
/// Upscale pass resolved for one job.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Upscale {
    pub path: PathBuf,
    #[serde(default)]
    pub diffusion: bool,
    #[serde(default)]
    pub vae: Option<PathBuf>,
    /// Requested total scale factor; 0 uses the model's native scale once.
    #[serde(default)]
    pub scale: f32,
}
#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq)]
pub struct SizeChoice {
    pub mp: f32,
    pub ratio: [f32; 2],
    /// Written for older readers; the GUI derives orientation from pixel dimensions.
    #[serde(default)]
    pub landscape: bool,
}
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Workflow {
    pub model: String,
    pub settings: Settings,
    pub prompt: String,
    pub negative: String,
    pub count: u32,
    pub enhance: bool,
    /// Backward-compatible projection of settings.width > settings.height, not an override.
    #[serde(default)]
    pub landscape: bool,
}
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Config {
    pub root: PathBuf,
    #[serde(default)]
    pub output: PathBuf,
    #[serde(default)]
    pub size: Option<SizeChoice>,
    #[serde(default)]
    pub presets: BTreeMap<String, Settings>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub workflows: BTreeMap<String, Workflow>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_files: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(default)]
    pub last: String,
    #[serde(default, skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    pub favorites: std::collections::BTreeSet<String>,
    /// Last upscale model chosen in the editor toolbar.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub upscale: String,
    /// UI language ("ko" or "en"); unset follows the Windows display language.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
    /// CUDA runtime folder prepended to the worker PATH; empty keeps the default.
    #[serde(default, skip_serializing_if = "empty_path")]
    pub cuda: PathBuf,
    /// Last megapixel size entered in the editor toolbar resize field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resize_mp: Option<f32>,
}
fn empty_path(path: &PathBuf) -> bool {
    path.as_os_str().is_empty()
}
impl Default for Config {
    fn default() -> Self {
        Self {
            root: ROOT.into(),
            output: PathBuf::new(),
            size: None,
            presets: BTreeMap::new(),
            workflows: BTreeMap::new(),
            model_files: BTreeMap::new(),
            last: String::new(),
            favorites: Default::default(),
            upscale: String::new(),
            lang: None,
            cuda: PathBuf::new(),
            resize_mp: None,
        }
    }
}
impl Config {
    pub fn catalog(&self) -> Result<Catalog> {
        Catalog::scan_config(self)
    }
    pub fn output_dir(&self) -> PathBuf {
        if self.output.as_os_str().is_empty() {
            home().join("output")
        } else {
            self.output.clone()
        }
    }
    pub fn read() -> Result<Self> {
        Self::read_from(&home())
    }
    fn read_from(dir: &Path) -> Result<Self> {
        let p = dir.join("settings.json");
        match fs::read(&p) {
            Ok(data) => Ok(serde_json::from_slice(&data).context("settings.json")?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e.into()),
        }
    }
    pub fn save(&self) -> Result<()> {
        self.save_to(&home())
    }
    fn save_to(&self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)?;
        let mut f = tempfile::NamedTempFile::new_in(dir)?;
        serde_json::to_writer_pretty(&mut f, self)?;
        f.persist(dir.join("settings.json"))?;
        Ok(())
    }
    pub fn settings(&self, m: &Model) -> Settings {
        self.presets
            .get(&m.id)
            .cloned()
            .unwrap_or_else(|| m.defaults())
    }
}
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
const PH3: &str = "p_h3_image";
const PIKA_FL: &str = "pika_h3_flex_fl2va";
const PIKA_REF: &str = "pika_h3_flex_ref2va";

const WAN_T2V: &str = "wan2.2_t2v_turbo";
const WAN_I2V: &str = "wan2.2_i2v_turbo";

impl Model {
    fn wan_turbo(&self) -> bool {
        matches!(self.id.as_str(), WAN_T2V | WAN_I2V)
    }

    pub fn input_size(&self, path: &Path) -> Option<(u32, u32)> {
        if self.id != PIKA_FL {
            return None;
        }
        let (w, h) = media::dimensions(path).ok()?;
        let scale = (0.98 * 1024.0 * 1024.0 / (w as f64 * h as f64)).sqrt();
        let snap = |x: u32| ((x as f64 * scale / 32.).round_ties_even() as u32).clamp(2, 128) * 32;
        Some((snap(w), snap(h)))
    }
    /// 이미지를 열면 그 비율에 맞춰 출력 비율만 바꾸는 비디오 모델인지. 해상도(총 픽셀)는 유지한다.
    pub fn auto_aspect(&self) -> bool {
        (self.family == Wan22 && self.id.to_ascii_lowercase().contains("i2v"))
            || self.h3_variant("fl2va")
    }

    fn sigmas(&self, s: &Settings) -> Option<&'static [f32]> {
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
    /// 선택 영역만 다시 그릴 때 주변을 함께 잘라 확대한 뒤 원본에 합성하는지.
    pub fn crop_edit(&self) -> bool {
        matches!(self.family, Sdxl | Anima | MossImage | ZImageTurbo | Krea2)
            && !self.reference()
    }
    /// Hires fix를 지원하는 패밀리인지.
    pub fn hires_fix_supported(&self) -> bool {
        matches!(self.family, Sdxl | Sd15)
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
        self.family == Ltx25 || self.h3_variant("fl2va")
    }

    pub fn multiple_inputs(&self) -> bool {
        self.accepts_end_frame() || self.reference()
    }

    pub fn reference(&self) -> bool {
        matches!(
            self.family,
            Ideogram46 | QwenImage21 | Flux3Klein | MiniMaxH3Image
        ) || self.h3_variant("ref2va")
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
            MossImage => (20, 3.),
            QwenImage21 => (20, 6.),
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
            Ltx25 => (1280, 704, 121, 24),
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
                Anima => "simple",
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
                settings.width = 1344;
                settings.height = 768;
                settings.frames = 124;
                settings.steps = 6;
                settings.sampler = "lcm".into();
            }
        }
        settings
    }
}
const MOSS_LLM: &str = "qwen3.5_9b_int8";
const MOSS_TOKENIZER: &str = "tokenizer_qwen3.5.json";

#[derive(Default, Serialize, Debug)]
pub struct Catalog {
    #[serde(skip)]
    pub combinations: BTreeMap<String, Vec<ModelFile>>,
    #[serde(skip)]
    moss_llm: Option<PathBuf>,
    #[serde(skip)]
    moss_tokenizer: Option<PathBuf>,
    pub models: Vec<Model>,
    pub loras: BTreeMap<String, PathBuf>,
    pub upscalers: BTreeMap<String, Upscaler>,
}
mod model_files;
pub use model_files::ModelFile;
use model_files::Resolver;

impl Catalog {
    pub fn scan(root: &Path) -> Result<Self> {
        Config { root: root.into(), ..Default::default() }.catalog()
    }
    fn scan_config(cfg: &Config) -> Result<Self> {
        let root = &cfg.root;
        ensure!(
            root.is_dir(),
            "{}",
            tr!(
                "모델 폴더를 찾을 수 없습니다 {}",
                "Model folder not found {}",
            root.display()
            )
        );
        let root = std::path::absolute(root)?;
        let mut cat = Self::default();
        let mut parts = Vec::new();
        let mut weights = vec![];
        let mut upscale_files = Vec::new();
        for dir in [
            "checkpoints",
            "diffusion_models",
            "unet",
            "clip",
            "text_encoders",
            "vae",
            "loras",
            "latent_upscale_models",
            "upscale_models",
            "upscalers",
            "esrgan",
        ] {
            let base = root.join(dir);
            if !base.is_dir() {
                continue;
            }
            for e in WalkDir::new(&base).sort_by_file_name() {
                let e = e?;
                if !e.file_type().is_file() {
                    continue;
                }
                let p = e.into_path();
                let n = p.file_name().unwrap().to_string_lossy().to_lowercase();
                if !n.ends_with(".safetensors") && !n.ends_with(".gguf") && !n.ends_with(".pth") {
                    continue;
                }
                let id = p.strip_prefix(&root)?.to_string_lossy().replace('\\', "/");
                match dir {
                    "loras" => {
                        cat.loras.insert(id[6..].into(), p);
                    }
                    "checkpoints" | "diffusion_models" | "unet" => weights.push((id, n, p)),
                    "upscale_models" | "upscalers" | "esrgan" => upscale_files.push((id, p)),
                    _ => parts.push((n, p)),
                }
            }
        }
        cat.moss_llm = parts
            .iter()
            .find(|(name, _)| name.starts_with(MOSS_LLM))
            .map(|(_, path)| path.clone());
        cat.moss_tokenizer = [
            root.join("tokenizers").join(MOSS_TOKENIZER),
            std::env::current_exe()?.with_file_name(MOSS_TOKENIZER),
        ]
        .into_iter()
        .find(|path| path.is_file());
        let flux_vae = parts
            .iter()
            .find(|(name, _)| name.starts_with("ae."))
            .map(|(_, path)| path.clone());
        for (id, p) in upscale_files {
            if let Some((arch, diffusion)) = upscaler_architecture(&p) {
                cat.upscalers.insert(
                    id,
                    Upscaler {
                        path: p,
                        arch: arch.into(),
                        vae: diffusion.then(|| flux_vae.clone()).flatten(),
                    },
                );
            }
        }
        let resolver = Resolver::new(cfg, &root, &cat.loras);
        // Preserve the workflow identity and family when its original weight is renamed.
        let scanned = weights.len();
        for id in cfg.model_files.keys()
            .chain(cfg.presets.keys())
            .chain(std::iter::once(&cfg.last))
        {
            if matches!(id.split('/').next(), Some("checkpoints" | "diffusion_models" | "unet"))
                && !id.contains(['\\', ':'])
                && id.split('/').all(|part| !matches!(part, "" | "." | ".."))
                && !weights.iter().any(|(key, _, _)| key == id)
            {
                weights.push((id.clone(), id.rsplit('/').next().unwrap().to_lowercase(), root.join(id)));
            }
        }
        let highs: Vec<_> = weights[..scanned]
            .iter()
            .filter(|(_, n, _)| n.contains("wan2.2") && n.contains("high"))
            .collect();
        for (i, (id, n, p)) in weights.iter().enumerate() {
            let xl = id.to_lowercase().contains("xl");
            let family = if id.starts_with("checkpoints/") {
                if xl { Sdxl } else { Sd15 }
            } else if n.starts_with("sdxl-inpaint") {
                Sdxl
            } else if n.starts_with("sd15-inpaint") {
                Sd15
            } else if n.contains("ideogram_4.6") {
                Ideogram46
            } else if n.contains("moss") {
                MossImage
            } else if n.contains("qwen_image_2.1") {
                QwenImage21
            } else if n.contains("z_image_turbo") {
                ZImageTurbo
            } else if n.contains("anima") && !n.contains("animat") {
                // Wan Animate / AnimateDiff처럼 "animat"으로 이어지는 이름은 Anima가 아니다.
                Anima
            } else if n.contains("flux1") {
                Flux1
            } else if n.contains("flux3") && n.contains("klein") {
                Flux3Klein
            } else if n.contains("krea2") {
                Krea2
            } else if n.starts_with("ltx-2.5-22b-distilled") {
                Ltx25
            } else if n.contains("minimax_h3_image") {
                MiniMaxH3Image
            } else if n.contains("minimax_h3") {
                MiniMaxH3
            } else if n.contains("wan2.2") && n.contains("low") {
                Wan22
            } else if let Some((arch, true)) = upscaler_architecture(p) {
                // Diffusion upscalers (Kandinsky ImageSR) are not generators.
                cat.upscalers.insert(
                    id.clone(),
                    Upscaler {
                        path: p.clone(),
                        arch: arch.into(),
                        vae: flux_vae.clone(),
                    },
                );
                continue;
            } else {
                continue;
            };
            let mut m = Model {
                id: id.clone(),
                family,
                files: BTreeMap::new(),
                missing: vec![],
                preset_lora: None,
            };
            let rows = cat.combinations.entry(id.clone()).or_default();
            let primary = if id.starts_with("checkpoints/") {
                "model_path"
            } else {
                "diffusion_model_path"
            };
            resolver.bind(&mut m, rows, primary, id, (i < scanned).then_some(p));
            if primary == "diffusion_model_path" {
                let mut part = |key: &str, prefix: &str| {
                    let file = parts.iter()
                        .find(|(name, _)| name.starts_with(prefix))
                        .map(|(_, p)| p);
                    resolver.bind(&mut m, rows, key, prefix, file);
                };
                let (llm, vae) = match family {
                    Sdxl => {
                        part("clip_l_path", "clip_l.");
                        part("clip_g_path", "clip_g.");
                        ("", "sdxl_vae.")
                    }
                    Sd15 => {
                        part("clip_l_path", "clip_l.");
                        ("", "vae-ft-mse-")
                    }
                    Ideogram46 => ("qwen3vl_8b", "flux2-vae"),
                    MossImage => ("", "flux2-vae"),
                    QwenImage21 => ("qwen3vl_8b", "qwen_image_2.1_vae"),
                    ZImageTurbo => ("qwen_3_4b", "ae."),
                    Flux1 => {
                        part("clip_l_path", "clip_l.");
                        part("t5xxl_path", "t5xxl");
                        ("", "ae.")
                    }
                    Flux3Klein => ("qwen3vl_4b", "flux2-vae"),
                    Krea2 => ("qwen3vl_4b", "wan_2.1_vae"),
                    Ltx25 => {
                        part("audio_vae_path", "ltx-2.5-audio-vae-");
                        ("gemma4-12b-with-proj-ltx-2.5-", "ltx-2.5-video-vae-conv-")
                    }
                    MiniMaxH3 => {
                        part("audio_vae_path", "minimax_h3_audio_vae");
                        ("p-h3-image_text_encoder", "minimax_h3_video_vae")
                    }
                    MiniMaxH3Image => ("p-h3-image_text_encoder", "minimax_h3_image_vae"),
                    Wan22 => {
                        part("t5xxl_path", "umt5_xxl");
                        ("", "wan_2.1_vae")
                    }
                    Anima => ("qwen_3_06b", "qwen_image_vae"),
                };
                if !llm.is_empty() {
                    part("llm_path", llm)
                }
                part("vae_path", vae);
                if family == Ltx25 {
                    part("ltx_spatial", "ltx-2.5-latent-spatial-upscaler-x2-");
                }
                if family == MossImage {
                    for (key, name, file) in [
                        ("llm_path", MOSS_LLM, &cat.moss_llm),
                        ("tokenizer", MOSS_TOKENIZER, &cat.moss_tokenizer),
                    ] {
                        resolver.bind(&mut m, rows, key, name, file.as_ref());
                    }
                }
                if family == Wan22 {
                    let high = highs.iter().find(|(_, h, _)| h.contains("i2v") == n.contains("i2v"))
                        .map(|(_, _, p)| p);
                    resolver.bind(&mut m, rows, "high_noise_diffusion_model_path", "Wan high noise", high);
                }
            }
            cat.models.push(m);
        }
        // Each workflow is independently selectable even when it shares the diffusion weights.
        for (id, base, lora) in [
            (
                WAN_T2V,
                "t2v",
                "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank256_bf16.safetensors",
            ),
            (
                WAN_I2V,
                "i2v",
                "lightx2v_I2V_14B_480p_cfg_step_distill_rank256_bf16.safetensors",
            ),
            (PH3, "fl2va", "p-h3-image_lora_bf16.safetensors"),
            (PIKA_FL, "fl2va", "pika_h3_flex_fl2va_v1_bf16.safetensors"),
            (
                PIKA_REF,
                "ref2va",
                "pika_h3_flex_ref2va_v1_bf16.safetensors",
            ),
        ] {
            let adapter = cat.loras.values()
                .find(|p| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(lora)));
            let mut model = Model {
                id: id.into(),
                family: match id {
                    PH3 => MiniMaxH3Image,
                    WAN_T2V | WAN_I2V => Wan22,
                    _ => MiniMaxH3,
                },
                files: BTreeMap::new(),
                missing: vec![],
                preset_lora: None,
            };
            let rows = cat.combinations.entry(id.into()).or_default();
            resolver.bind(&mut model, rows, "lora", lora, adapter);
            let enabled = model.preset_lora.is_some() || cfg.model_files.contains_key(id);
            let family = model.family;
            let mut require = |key: &str, file: &str, path: Option<&PathBuf>| {
                resolver.bind(&mut model, rows, key, file, path);
            };
            let mut weight = |key: &str, file: &str| {
                require(
                    key,
                    file,
                    weights[..scanned]
                        .iter()
                        .find(|(_, n, _)| n == file)
                        .map(|(_, _, p)| p),
                )
            };
            if family == Wan22 {
                weight(
                    "diffusion_model_path",
                    &format!("wan2.2_{base}_low_noise_14b_q4_k_m.gguf"),
                );
                weight(
                    "high_noise_diffusion_model_path",
                    &format!("wan2.2-{base}-a14b-highnoise-q4_k_m.gguf"),
                );
            } else {
                weight(
                    "diffusion_model_path",
                    &format!("minimax_h3_{base}_pruned_int8_convrot.safetensors"),
                );
            }
            let mut part = |key: &str, file: &str| {
                require(
                    key,
                    file,
                    parts.iter().find(|(n, _)| n == file).map(|(_, p)| p),
                )
            };
            if family == Wan22 {
                part("t5xxl_path", "umt5_xxl_fp8_e4m3fn_scaled.safetensors");
                part("vae_path", "wan_2.1_vae.safetensors");
                if enabled {
                    cat.models.push(model);
                }
                continue;
            }
            // The bundled loader cannot decode the 32B NVFP4-AWQ block scales.
            // P-H3 includes the 4B -> 5120 connector used by the H3 video runner.
            part(
                "llm_path",
                "p-h3-image_text_encoder_int8_convrot.safetensors",
            );
            if id == PH3 {
                part("vae_path", "p-h3-image_vae_int8_convrot.safetensors");
            } else {
                part("vae_path", "minimax_h3_video_vae_int8_convrot.safetensors");
                part("audio_vae_path", "minimax_h3_audio_vae_fp32.safetensors");
            }
            if enabled {
                cat.models.push(model);
            }
        }
        cat.models.sort_by_key(|m| {
            (
                match m.family {
                    ZImageTurbo => 0,
                    Sdxl | Sd15 => 2,
                    _ => 1,
                },
                m.id.clone(),
            )
        });
        Ok(cat)
    }
    pub fn enhance_job(&self, prompt: &str, vram: f64, mode: EnhanceMode) -> Result<TextJob> {
        Ok(TextJob {
            llm_path: self
                .moss_llm
                .clone()
                .with_context(|| {
                    tr!(
                        "MOSS Image 텍스트 인코더 누락: {}",
                        "MOSS Image text encoder missing: {}",
                        MOSS_LLM
                    )
                })?,
            tokenizer: self
                .moss_tokenizer
                .clone()
                .with_context(|| {
                    tr!(
                        "MOSS Image 토크나이저 누락: {}",
                        "MOSS Image tokenizer missing: {}",
                        MOSS_TOKENIZER
                    )
                })?,
            vram,
            prompt: prompt.trim().to_owned(),
            images: Vec::new(),
            region: None,
            system: mode.system_prompt().to_string(),
            max_tokens: 320,
            temperature: 0.7,
            top_k: 64,
            top_p: 0.95,
            min_p: 0.05,
            repetition_penalty: 1.0,
            seed: -1,
        })
    }
    /// Snapshot the same primary and ordered references that the GUI will generate with.
    pub fn enhance_with_input(
        &self, prompt: &str, vram: f64, model: &Model,
        input: Option<&Path>, refs: &[PathBuf], region: Option<[f32; 4]>,
    ) -> Result<TextJob> {
        let mut job = self.enhance_job(prompt, vram, model.enhance_mode(input.is_some()))?;
        if let Some(primary) = input {
            job.images.push(primary.to_owned());
            if model.multiple_inputs() {
                job.images.extend_from_slice(refs);
            }
            if !model.video() {
                job.region = region;
            }
            if model.accepts_end_frame() && job.images.len() == 2 {
                job.system.push_str("\nThe first image is the opening frame and the second is the ending frame. Describe the requested transition in that order, grounded in the visible images.");
            } else {
                job.system.push_str("\nThe supplied images are the visual references, in order. Ground your caption in what is actually visible and prioritize the user's requested change; don't invent unrequested differences.");
            }
            if job.region.is_some() {
                job.system.push_str(" The last image is a close-up of the selected area in the first image, not another reference: apply the requested edit there.");
            }
        }
        job.validate_images()?;
        Ok(job)
    }
    pub fn find(&self, query: &str) -> Result<&Model> {
        ensure!(
            !query.trim().is_empty(),
            "{}",
            tr!("모델을 선택하세요", "Select a model")
        );
        let q = query.to_lowercase();
        // Preserve the existing CLI shortcuts for the original Wan weights.
        let base_wan = matches!(q.as_str(), "wan2.2_t2v" | "wan2.2_i2v");
        let mut hits = self.models.iter().filter(|m| {
            if base_wan && m.wan_turbo() {
                return false;
            }
            m.id.to_lowercase().contains(&q) || format!("{:?}", m.family).to_lowercase() == q
        });
        let m = hits
            .next()
            .context(tr!("모델을 찾을 수 없습니다", "Model not found"))?;
        if hits.next().is_some() {
            return self
                .models
                .iter()
                .find(|m| m.id.eq_ignore_ascii_case(query))
                .context(tr!(
                    "두 개 이상 일치합니다. models 목록의 id를 사용하세요",
                    "More than one match. Use an id from the models list"
                ));
        }
        Ok(m)
    }
    pub fn upscaler(&self, query: &str) -> Result<&Upscaler> {
        ensure!(
            !query.trim().is_empty(),
            "{}",
            tr!("업스케일 모델을 선택하세요", "Select an upscale model")
        );
        if let Some(found) = self.upscalers.get(query) {
            return Ok(found);
        }
        let q = query.to_lowercase();
        let hits: Vec<_> = self
            .upscalers
            .iter()
            .filter(|(id, _)| id.to_lowercase().contains(&q))
            .collect();
        ensure!(
            !hits.is_empty(),
            "{}",
            tr!(
                "업스케일 모델을 찾을 수 없습니다: {}",
                "Upscale model not found: {}",
                query
            )
        );
        ensure!(
            hits.len() == 1,
            "{}",
            tr!(
                "두 개 이상 일치합니다. upscalers 목록의 id를 사용하세요 {:?}",
                "More than one match. Use an id from the upscalers list {:?}",
                hits.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>()
            )
        );
        Ok(hits[0].1)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub model: Model,
    pub settings: Settings,
    pub prompt: String,
    pub negative: String,
    pub input: Option<PathBuf>,
    /// 추가 레퍼런스 이미지. `input`이 첫 번째다.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refs: Vec<PathBuf>,
    pub mask: Option<PathBuf>,
    pub region: Option<[u32; 4]>,
    pub output: PathBuf,
    pub adapters: Vec<(PathBuf, f32, bool)>,
    /// Upscale pass applied to the generated image.
    #[serde(default)]
    pub upscale: Option<Upscale>,
}
/// Standalone upscale request handled by the worker without a diffusion model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpscaleJob {
    pub input: PathBuf,
    pub output: PathBuf,
    pub format: String,
    pub upscale: Upscale,
    /// Backend VRAM budget in GiB for diffusion upscalers; 0 selects automatic.
    #[serde(default)]
    pub vram: f64,
}
impl UpscaleJob {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.input.is_file(),
            "{}",
            tr!("파일을 찾을 수 없습니다 {}", "File not found {}", self.input.display())
        );
        ensure!(
            self.upscale.path.is_file(),
            "{}",
            tr!(
                "업스케일 모델을 찾을 수 없습니다 {}",
                "Upscale model not found {}",
                self.upscale.path.display()
            )
        );
        ensure!(
            matches!(self.format.as_str(), "png" | "jpeg" | "webp"),
            "{}",
            tr!("이미지 형식 오류", "Invalid image format")
        );
        ensure!(
            (0.0..=8.0).contains(&self.upscale.scale),
            "{}",
            tr!(
                "업스케일 배율은 0~8 사이여야 합니다",
                "Upscale factor must be between 0 and 8"
            )
        );
        let ext = self
            .output
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase();
        ensure!(
            ext == self.format || (self.format == "jpeg" && ext == "jpg"),
            "{}",
            tr!(
                "출력 확장자가 형식과 다릅니다",
                "Output extension does not match format"
            )
        );
        ensure!(
            !self.output.exists(),
            "{}",
            tr!(
                "이미 존재하는 파일입니다 {}",
                "File already exists {}",
                self.output.display()
            )
        );
        if self.upscale.diffusion {
            ensure!(
                self.upscale.vae.is_some(),
                "{}",
                tr!(
                    "Kandinsky ImageSR에는 FLUX VAE(ae.safetensors)가 필요합니다",
                    "Kandinsky ImageSR requires a FLUX VAE (ae.safetensors)"
                )
            );
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextJob {
    /// Local image pixels are read by the worker, never by a remote service.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<PathBuf>,
    /// Optional normalized GUI selection in the primary image (x, y, width, height).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<[f32; 4]>,
    pub llm_path: PathBuf,
    pub tokenizer: PathBuf,
    pub vram: f64,
    pub prompt: String,
    pub system: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: i64,
}
impl TextJob {
    pub(crate) fn image_count(&self) -> usize {
        self.images.len() + usize::from(self.region.is_some())
    }
    pub(crate) fn validate_images(&self) -> Result<()> {
        ensure!(self.image_count() <= 16, "{}", tr!(
            "프롬프트 확장에는 영역 확대를 포함해 최대 16개의 이미지를 사용할 수 있습니다",
            "Enhance supports at most 16 images including the selection close-up"
        ));
        if let Some([x, y, w, h]) = self.region {
            ensure!(!self.images.is_empty() && [x,y,w,h].iter().all(|n| n.is_finite()) &&
                    x >= 0. && y >= 0. && w > 0. && h > 0. && x < 1. && y < 1. &&
                    x + w <= 1.00001 && y + h <= 1.00001, "{}", tr!(
                    "확장할 이미지의 선택 영역을 확인하세요", "Invalid Enhance image selection"));
        }
        Ok(())
    }
}
impl Job {
    /// Additional sampling pass requested by the generation graph.
    pub fn refinement_steps(&self) -> Option<u32> {
        let s = &self.settings;
        if s.hires_fix {
            Some(self.model.hires_fix_params().0 as u32)
        } else {
            ltx::plan(&self.model, (s.width, s.height), s.frames)
                .ok().flatten().map(|_| 3)
        }
    }

    pub fn validate(&self) -> Result<()> {
        let s = &self.settings;
        let m = &self.model;
        ensure!(
            m.missing.is_empty(),
            "{}",
            tr!("누락된 파일 {:?}", "Missing files {:?}", m.missing)
        );
        ensure!(
            !self.prompt.trim().is_empty(),
            "{}",
            tr!("프롬프트를 입력하세요", "Enter a prompt")
        );
        s.validate(m)?;
        ensure!(
            self.refs.is_empty() || m.multiple_inputs(),
            "{}",
            tr!(
                "이 모델은 추가 입력 이미지를 지원하지 않습니다",
                "This model does not accept additional input images"
            )
        );
        ensure!(
            self.refs.is_empty() || self.input.is_some(),
            "{}",
            tr!(
                "첫 번째 이미지를 input으로 지정하세요",
                "Specify the first image as input"
            )
        );
        ensure!(
            !m.accepts_end_frame() || self.refs.len() <= 1,
            "{}",
            tr!(
                "이 모델은 첫 프레임과 마지막 프레임, 최대 두 장만 받습니다",
                "This model accepts at most two images: the first and last frames"
            )
        );
        let edit = self.mask.is_some() || self.region.is_some();
        ensure!(
            !edit || (!m.video() && self.input.is_some()),
            "{}",
            tr!(
                "영역 편집은 입력 이미지가 필요합니다",
                "Region editing requires an input image"
            )
        );
        ensure!(
            !(self.mask.is_some() && self.region.is_some()),
            "{}",
            tr!(
                "마스크와 영역 중 하나만 지정하세요",
                "Specify either a mask or a region"
            )
        );
        if let Some([x, y, w, h]) = self.region {
            ensure!(
                w > 0 && h > 0 && x.saturating_add(w) <= s.width && y.saturating_add(h) <= s.height,
                "{}",
                tr!("영역 범위를 확인하세요", "Check the region bounds")
            )
        }
        if m.id.contains("inpaint") {
            ensure!(
                edit,
                "{}",
                tr!(
                    "inpaint 모델에 마스크가 필요합니다",
                    "Inpaint models require a mask"
                )
            )
        }

        if m.family == Wan22 {
            ensure!(
                m.id.to_lowercase().contains("i2v") == self.input.is_some(),
                "{}",
                tr!(
                    "이미지 입력에는 Wan I2V, 텍스트 입력에는 T2V를 선택하세요",
                    "Use Wan I2V for image input and T2V for text input"
                )
            )
        }
        let ext = self
            .output
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase();
        ensure!(
            ext == s.format || (s.format == "jpeg" && ext == "jpg"),
            "{}",
            tr!(
                "출력 확장자가 형식과 다릅니다",
                "Output extension does not match format"
            )
        );
        ensure!(
            !self.output.exists(),
            "{}",
            tr!(
                "이미 존재하는 파일입니다 {}",
                "File already exists {}",
                self.output.display()
            )
        );
        for path in self.input.iter().chain(&self.refs).chain(self.mask.iter()) {
            ensure!(
                path.is_file(),
                "{}",
                tr!("파일을 찾을 수 없습니다 {}", "File not found {}", path.display())
            )
        }
        if let Some(ups) = &self.upscale {
            ensure!(
                !m.video(),
                "{}",
                tr!(
                    "동영상 모델은 업스케일을 지원하지 않습니다",
                    "Video models do not support upscaling"
                )
            );
            ensure!(
                !ups.diffusion || ups.vae.is_some(),
                "{}",
                tr!(
                    "Kandinsky ImageSR에는 FLUX VAE(ae.safetensors)가 필요합니다",
                    "Kandinsky ImageSR requires a FLUX VAE (ae.safetensors)"
                )
            );
        }
        Ok(())
    }
}
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Request {
    pub model: String,
    pub prompt: String,
    pub negative: String,
    pub input: Option<PathBuf>,
    pub refs: Vec<PathBuf>,
    pub mask: Option<PathBuf>,
    pub region: Option<[u32; 4]>,
    pub output: Option<PathBuf>,
    pub output_dir: Option<PathBuf>,
    pub settings: BTreeMap<String, serde_json::Value>,
}
impl Request {
    pub fn job(self, cat: &Catalog, cfg: &Config) -> Result<Job> {
        ensure!(
            !(self.output.is_some() && self.output_dir.is_some()),
            "{}",
            tr!(
                "output과 output_dir 중 하나만 지정하세요",
                "Specify either output or output_dir"
            )
        );
        let m = cat.find(&self.model)?;
        let mut v = serde_json::to_value(cfg.settings(m))?;
        // CLI·MCP는 요청에서 업스케일을 명시한 경우에만 업스케일한다.
        v["upscale"] = "".into();
        if !self.settings.contains_key("format")
            && let Some(ext) = self
                .output
                .as_ref()
                .and_then(|p| p.extension())
                .and_then(|x| x.to_str())
        {
            let ext = ext.to_ascii_lowercase();
            v["format"] = if ext == "jpg" {
                "jpeg".into()
            } else {
                ext.into()
            };
        }
        if !cfg.presets.contains_key(&m.id)
            && !self.settings.contains_key("width")
            && !self.settings.contains_key("height")
            && let Some((w, h)) = self.input.as_deref().and_then(|p| m.input_size(p))
        {
            v["width"] = w.into();
            v["height"] = h.into();
        }
        v.as_object_mut().unwrap().extend(self.settings);
        let mut s: Settings = serde_json::from_value(v)?;
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        if s.seed == -1 {
            s.seed = (stamp % 2147483647) as i64
        }
        let dir = self.output_dir.unwrap_or_else(|| cfg.output_dir());
        let output = self
            .output
            .unwrap_or_else(|| unique_path(dir.join(format!("iw_{}.{}", file_stamp(), s.format))));
        let mut adapters = vec![];
        for l in &s.loras {
            adapters.push((
                cat.loras
                    .get(&l.name)
                    .context(tr!("LoRA 누락 {}", "Missing LoRA {}", l.name))?
                    .clone(),
                l.weight,
                l.high,
            ))
        }
        let upscale = if s.upscale.trim().is_empty() {
            None
        } else {
            let ups = cat.upscaler(&s.upscale)?;
            ensure!(
                !m.video(),
                "{}",
                tr!(
                    "동영상 모델은 업스케일할 수 없습니다",
                    "Video models cannot be upscaled"
                )
            );
            if ups.diffusion() {
                ensure!(
                    matches!(s.upscale_scale, 0. | 1. | 2. | 4.),
                    "{}",
                    tr!(
                        "Kandinsky ImageSR 배율은 0(기본 2), 1, 2, 4만 지원합니다",
                        "Kandinsky ImageSR supports only scales 0 (default 2), 1, 2, and 4"
                    )
                );
            }
            Some(Upscale {
                path: ups.path.clone(),
                diffusion: ups.diffusion(),
                vae: ups.vae.clone(),
                scale: s.upscale_scale,
            })
        };
        let job = Job {
            model: m.clone(),
            settings: s,
            prompt: self.prompt,
            negative: if self.negative.trim().is_empty() {
                DEFAULT_NEGATIVE.to_string()
            } else {
                self.negative
            },
            input: self.input,
            refs: self.refs,
            mask: self.mask,
            region: self.region,
            output: std::path::absolute(output)?,
            adapters,
            upscale,
        };
        job.validate()?;
        Ok(job)
    }
}

impl Settings {
    pub fn validate(&self, m: &Model) -> Result<()> {
        let s = self;
        ensure!(
            !s.hires_fix || m.hires_fix_supported(),
            "{}",
            tr!(
                "Hires fix는 SDXL/SD 1.5에서만 사용할 수 있습니다",
                "Hires fix is available only for SDXL and SD 1.5"
            )
        );
        if m.family == Ltx25 {
            ltx::plan(m, (s.width, s.height), s.frames)?;
            ensure!(
                s.frames % 8 == 1,
                "{}",
                tr!("LTX 2.5는 8n+1 프레임이 필요합니다", "LTX 2.5 requires 8n+1 frames")
            );
        } else {
            ensure!(
                (64..=4096).contains(&s.width)
                    && (64..=4096).contains(&s.height)
                    && s.width.is_multiple_of(16)
                    && s.height.is_multiple_of(16),
                "{}",
                tr!(
                    "가로·세로는 64~4096 사이 16의 배수",
                    "Width and height must be multiples of 16 between 64 and 4096"
                )
            );
        }
        ensure!(
            (1..=200).contains(&s.steps)
                && (0.0..=50.).contains(&s.cfg)
                && s.strength > 0.
                && s.strength <= 1.
                && (-32.0..=128.).contains(&s.vram)
                && s.seed >= -1,
            "{}",
            tr!(
                "steps / cfg / strength / vram / seed 범위 오류",
                "steps / cfg / strength / vram / seed out of range"
            )
        );
        if m.video() {
            ensure!(
                matches!(s.format.as_str(), "mp4" | "webp" | "avif")
                    && (1..=60).contains(&s.fps)
                    && (2..=481).contains(&s.frames)
                    && s.width as u64 * s.height as u64 * s.frames as u64 <= VIDEO_PIXEL_BUDGET,
                "{}",
                tr!("동영상 설정 범위 오류", "Video settings out of range")
            );
        } else {
            ensure!(
                matches!(s.format.as_str(), "png" | "jpeg" | "webp"),
                "{}",
                tr!("이미지 형식 오류", "Invalid image format")
            )
        }
        ensure!(
            !s.sampler.trim().is_empty() && !s.scheduler.trim().is_empty(),
            "{}",
            tr!(
                "샘플러와 스케줄러를 지정하세요",
                "Specify a sampler and scheduler"
            )
        );
        for l in &s.loras {
            ensure!(
                (-4.0..=4.).contains(&l.weight) && (!l.high || m.family == Wan22),
                "{}",
                tr!(
                    "LoRA 강도 또는 high 설정 오류",
                    "Invalid LoRA strength or high setting"
                )
            );
        }
        ensure!(
            (0.0..=8.0).contains(&s.upscale_scale),
            "{}",
            tr!(
                "업스케일 배율은 0~8 사이여야 합니다",
                "Upscale factor must be between 0 and 8"
            )
        );
        Ok(())
    }
}

/// Reads safetensors tensor names without touching tensor data.
fn safetensors_header(path: &Path) -> Option<serde_json::Value> {
    use std::io::Read;
    let mut file = fs::File::open(path).ok()?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len).ok()?;
    let size = u64::from_le_bytes(len);
    if size == 0 || size > 64 << 20 {
        return None;
    }
    let mut buf = vec![0u8; size as usize];
    file.read_exact(&mut buf).ok()?;
    serde_json::from_slice(&buf).ok()
}

fn safetensors_keys(path: &Path) -> Option<Vec<String>> {
    let value = safetensors_header(path)?;
    let keys = value
        .as_object()?
        .keys()
        .filter(|key| key.as_str() != "__metadata__")
        .cloned()
        .collect();
    Some(keys)
}

/// Older ImageSR exports omit the seven lowest timesteps.
fn kandinsky_short_schedule(path: &Path) -> bool {
    safetensors_header(path)
        .and_then(|h| h["time_embed_table"]["shape"][0].as_u64())
        == Some(19)
}

/// Mirrors the image upscalers bundled stable-diffusion.cpp can load.
/// Returns the architecture name and whether it is a diffusion upscaler.
pub fn upscaler_architecture(path: &Path) -> Option<(&'static str, bool)> {
    if let Some(keys) = safetensors_keys(path) {
        let has = |name: &str| keys.iter().any(|key| key == name);
        if has("time_embed_table")
            && keys
                .iter()
                .any(|key| key.starts_with("visual_transformer_blocks.0."))
        {
            return Some(("kandinsky", true));
        }
        if has("gblocks.0.weight") {
            return Some(("mosr", false));
        }
        if has("conv_first.weight") && has("conv_last.weight") && has("body.0.rdb1.conv1.weight") {
            return Some(("esrgan", false));
        }
        return None;
    }
    let name = path.file_name()?.to_string_lossy().to_lowercase();
    if name.contains("kandinsky") && name.contains("sr") {
        Some(("kandinsky", true))
    } else if name.ends_with(".pth") || name.ends_with(".gguf") {
        Some(("esrgan", false))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ltx25_workflows() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        for file in [
            "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
            "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
            "vae/ltx-2.5-video-vae-bf16.safetensors",
            "vae/ltx-2.5-audio-vae-bf16.safetensors",
            "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        ] {
            let path = root.join(file);
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, [])?;
        }
        let conv = root.join("vae/ltx-2.5-video-vae-conv-bf16.safetensors");
        assert_eq!(
            Catalog::scan(root)?.find("ltx25")?.missing,
            ["ltx-2.5-video-vae-conv-"]
        );
        fs::write(&conv, [])?;
        let cat = Catalog::scan(root)?;
        let model = cat.find("ltx25")?;
        assert!(model.video() && model.multiple_inputs() && !model.reference());
        assert_eq!(model.files["vae_path"], conv);
        let spatial = &model.files["ltx_spatial"];
        let cfg = Config {
            root: root.into(),
            ..Default::default()
        };
        let edit = |value: &str| {
            [(
                model.id.clone(),
                [("ltx_spatial".into(), value.into())].into(),
            )]
            .into()
        };
        let alt = "latent_upscale_models/custom.safetensors";
        fs::write(root.join(alt), [])?;
        let (custom, changed) = cfg.edit_files(&cat, &edit(alt))?;
        assert_eq!(changed.find("ltx25")?.files["ltx_spatial"], root.join(alt));
        let (_, reset) = custom.edit_files(&changed, &edit(""))?;
        assert_eq!(&reset.find("ltx25")?.files["ltx_spatial"], spatial);
        let input = root.join("input.png");
        image::RgbImage::new(16, 9).save(&input)?;
        for count in 0..=3usize {
            let job = Request {
                model: model.id.clone(),
                prompt: "test".into(),
                input: (count > 0).then(|| input.clone()),
                refs: vec![input.clone(); count.saturating_sub(1)],
                ..Default::default()
            }
            .job(&cat, &cfg);
            if count == 3 {
                assert!(job.is_err());
                continue;
            }
            let mut s = job?.settings;
            assert_eq!((s.steps, s.cfg, s.frames, s.fps), (8, 1., 121, 24));
            assert_eq!(model.sigmas(&s).unwrap().len(), 9);
            s.frames = 120;
            assert!(s.validate(model).is_err());
        }
        fs::remove_file(spatial)?;
        let single = cfg.catalog()?;
        assert_eq!(cfg.missing_count(&single, &model.id), 0);
        assert!(single.find("ltx25")?.missing.is_empty());
        assert!(
            single.combinations[&model.id]
                .iter()
                .any(|r| r.key == "ltx_spatial" && r.value.is_empty())
        );
        Ok(())
    }

    #[test]
    fn wan_turbo_workflows() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        for file in [
            "unet/wan2.2_t2v_low_noise_14B_Q4_K_M.gguf",
            "unet/wan2.2_i2v_low_noise_14B_Q4_K_M.gguf",
            "unet/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf",
            "unet/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf",
            "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "vae/wan_2.1_vae.safetensors",
            "loras/WAN/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank256_bf16.safetensors",
            "loras/WAN/lightx2v_I2V_14B_480p_cfg_step_distill_rank256_bf16.safetensors",
        ] {
            let path = root.join(file);
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, [])?;
        }
        let cat = Catalog::scan(root)?;
        let cfg = Config::read_from(root)?;
        let input = root.join("input.png");
        image::RgbImage::new(16, 9).save(&input)?;
        for (id, mode, frames) in [(WAN_T2V, "T2V", 33), (WAN_I2V, "I2V", 49)] {
            let job = Request {
                model: id.into(),
                input: (id == WAN_I2V).then(|| input.clone()),
                prompt: "test".into(),
                ..Default::default()
            }
            .job(&cat, &cfg)?;
            let s = job.settings;
            assert_eq!(
                (s.width, s.height, s.frames, s.fps),
                (1280, 720, frames, 16)
            );
            assert_eq!((s.steps, s.cfg), (4, 1.));
            assert_eq!(s.sampler, "euler");
            assert_eq!(s.scheduler, "simple");
            assert!(
                job.model.files["high_noise_diffusion_model_path"]
                    .to_string_lossy()
                    .contains(mode)
            );
            assert!(s.loras[0].name.starts_with(&format!("WAN/lightx2v_{mode}")));
            let path = cat.loras[&s.loras[0].name].clone();
            assert_eq!(
                job.adapters,
                vec![(path.clone(), 2.5, true), (path, 1.5, false)]
            );
            let base = cat.find(id.trim_end_matches("_turbo"))?;
            assert_eq!(base.defaults().steps, 20);
            assert!(base.defaults().loras.is_empty());
        }
        Ok(())
    }

    fn h3_workflow_catalog(root: &Path) -> Result<Catalog> {
        for file in [
            "unet/minimax_h3_fl2va_pruned_int8_convrot",
            "unet/minimax_h3_ref2va_pruned_int8_convrot",
            "text_encoders/p-h3-image_text_encoder_int8_convrot",
            "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq",
            "vae/p-h3-image_vae_int8_convrot",
            "vae/minimax_h3_video_vae_int8_convrot",
            "vae/minimax_h3_audio_vae_fp32",
            "loras/h3/p-h3-image_lora_bf16",
            "loras/h3/pika_h3_flex_fl2va_v1_bf16",
            "loras/h3/pika_h3_flex_ref2va_v1_bf16",
        ] {
            let path = root.join(format!("{file}.safetensors"));
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, [])?;
        }
        Catalog::scan(root)
    }

    #[test]
    fn h3_workflow_models() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let cat = h3_workflow_catalog(root)?;
        assert_eq!(cat.models.len(), 5);
        let cfg = Config::read_from(root)?;
        let input = root.join("input.png");
        image::RgbImage::new(16, 9).save(&input)?;
        for (id, sampler, steps, size) in [
            (PH3, "er_sde", 8, (3360, 2496)),
            (PIKA_FL, "lcm", 6, (1344, 768)),
            (PIKA_REF, "lcm", 6, (1344, 768)),
        ] {
            let job = Request {
                model: id.into(),
                input: (id != PH3).then(|| input.clone()),
                prompt: "test".into(),
                ..Default::default()
            }.job(&cat, &cfg)?;
            let m = job.model;
            let mut s = job.settings;
            assert_eq!(m.video(), id != PH3);
            assert!(
                m.files["llm_path"].ends_with("p-h3-image_text_encoder_int8_convrot.safetensors")
            );
            assert_eq!(m.reference(), id != PIKA_FL);
            let defaults = m.defaults();
            assert_eq!((defaults.width, defaults.height), size);
            assert_eq!((s.width, s.height), size);
            assert_eq!(s.sampler, sampler);
            assert_eq!(s.steps, steps);
            assert_eq!(job.adapters.len(), 1);
            assert_eq!(job.adapters[0].1, 1.);
            assert!(s.loras[0].name.starts_with("h3/"));
            assert_eq!(m.sigmas(&s).unwrap().len(), steps as usize + 1);
            s.steps += 1;
            assert!(m.sigmas(&s).is_none());
        }
        Ok(())
    }

    #[test]
    fn h3_endpoints_and_references_are_distinct() -> Result<()> {
        use image::{Rgb, RgbImage};
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let mut cat = h3_workflow_catalog(root)?;
        let cfg = Config::read_from(root)?;
        let (first, last) = (root.join("wide.png"), root.join("tall.png"));
        let red = Rgb([220, 30, 10]);
        let blue = Rgb([10, 30, 220]);
        let edge = Rgb([10, 240, 10]);
        RgbImage::from_fn(128, 64, |x, _| {
            if (32..96).contains(&x) { red } else { edge }
        })
        .save(&first)?;
        RgbImage::from_fn(64, 128, |_, y| {
            if (32..96).contains(&y) { blue } else { edge }
        })
        .save(&last)?;
        cat.moss_llm = Some(first.clone());
        cat.moss_tokenizer = Some(last.clone());

        for id in [PIKA_FL, "minimax_h3_fl2va", PIKA_REF, "minimax_h3_ref2va"] {
            let m = cat.find(id)?;
            let endpoints = id.contains("fl2va");
            assert_eq!(m.accepts_end_frame(), endpoints);
            assert_eq!(m.reference(), !endpoints);
            let request = |input: Option<&Path>, refs: &[PathBuf]| Request {
                model: id.into(),
                prompt: "transition".into(),
                input: input.map(Path::to_owned),
                refs: refs.to_vec(),
                ..Default::default()
            };
            let end = std::slice::from_ref(&last);
            assert!(request(None, end).job(&cat, &cfg).is_err());
            assert_eq!(
                request(Some(&first), &[last.clone(), last.clone()])
                    .job(&cat, &cfg)
                    .is_err(),
                endpoints,
            );
            if endpoints {
                request(None, &[]).job(&cat, &cfg)?;
                request(Some(&first), &[]).job(&cat, &cfg)?;
            }
            if id == PIKA_FL {
                for (a, b) in [(&first, &last), (&last, &first)] {
                    let expected = m.input_size(a).unwrap();
                    let j = request(Some(a), std::slice::from_ref(b)).job(&cat, &cfg)?;
                    assert_eq!((j.settings.width, j.settings.height), expected);
                }
            }
            let mut req = request(Some(&first), end);
            req.settings.insert("width".into(), 64.into());
            req.settings.insert("height".into(), 64.into());
            let v = media::Inputs::new(&req.job(&cat, &cfg)?)?;
            let start = v.rgb.unwrap();
            let finish = &v.refs[0];
            if endpoints {
                assert_eq!((start.dimensions(), finish.dimensions()), ((64, 64), (64, 64)));
                assert!(start.pixels().all(|p| *p == red));
                assert!(finish.pixels().all(|p| *p == blue));
            } else {
                assert_eq!((start.dimensions(), finish.dimensions()), ((128, 64), (64, 128)));
                assert_eq!((start[(0, 0)], finish[(0, 0)]), (edge, edge));
            }
            let enhance = cat.enhance_with_input("transition", 0., m, Some(&first), end, None)?;
            assert_eq!(enhance.images, [first.clone(), last.clone()]);
            assert_eq!(
                enhance.system.contains("opening frame and the second"),
                endpoints
            );
        }
        assert!(!cat.find(PH3)?.accepts_end_frame());
        Ok(())
    }

    #[test]
    fn preset_round_trip_and_reset() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut config = Config::read_from(dir.path())?;
        let m = Model {
            id: "example".into(),
            files: Default::default(),
            missing: vec![],
            preset_lora: None,
            family: Family::Sdxl,
        };
        let mut s = m.defaults();
        s.format = "jpeg".into();
        s.steps = 12;
        s.loras.push(Lora {
            name: "test".into(),
            weight: 0.75,
            high: false,
        });
        config.root = dir.path().to_owned();
        config.presets.insert(m.id.clone(), s.clone());
        config.save_to(dir.path())?;
        let mut loaded = Config::read_from(dir.path())?;
        assert_eq!(loaded.root, dir.path());
        assert_eq!(loaded.settings(&m), s);
        loaded.presets.remove(&m.id);
        loaded.save_to(dir.path())?;
        assert_eq!(Config::read_from(dir.path())?.settings(&m), m.defaults());
        Ok(())
    }
}
