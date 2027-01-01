use crate::{InputMode, Model, Settings, Upscale, ltx, tr};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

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
            tr!(
                "파일을 찾을 수 없습니다 {}",
                "File not found {}",
                self.input.display()
            )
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
    /// Empty for the tokenizer embedded in a Gemma 4 Unified checkpoint.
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
        ensure!(
            self.image_count() <= 16,
            "{}",
            tr!(
                "프롬프트 확장에는 영역 확대를 포함해 최대 16개의 이미지를 사용할 수 있습니다",
                "Enhance supports at most 16 images including the selection close-up"
            )
        );
        if let Some([x, y, w, h]) = self.region {
            ensure!(
                !self.images.is_empty()
                    && [x, y, w, h].iter().all(|n| n.is_finite())
                    && x >= 0.
                    && y >= 0.
                    && w > 0.
                    && h > 0.
                    && x < 1.
                    && y < 1.
                    && x + w <= 1.00001
                    && y + h <= 1.00001,
                "{}",
                tr!(
                    "확장할 이미지의 선택 영역을 확인하세요",
                    "Invalid Enhance image selection"
                )
            );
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
                .ok()
                .flatten()
                .map(|_| 3)
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.validate_input(false)
    }

    // The queue checks the source separately. Session::run validates the decoded PNG again.
    pub(crate) fn validate_input(&self, pending_frame: bool) -> Result<()> {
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
        let caps = m.capabilities();
        let has_input = pending_frame || self.input.is_some();
        let mixed = caps.accepts_reference_audio;
        ensure!(mixed || !self.input.iter().chain(&self.refs).any(|p| crate::film::is_audio(p)),
            "{}", tr!("오디오 참조는 REF2VA에서만 지원합니다", "Audio references require REF2VA"));
        if !mixed && self.input.as_deref().is_some_and(crate::film::is_video) {
            ensure!(m.video() && self.refs.is_empty(), "{}", tr!(
                "동영상 입력은 동영상 모델에서 단독으로 사용하세요",
                "Use a video input alone with a video model"
            ));
        }
        ensure!(mixed || !self.refs.iter().any(|p| crate::film::is_video(p)), "{}", tr!(
            "동영상은 기본 입력으로 지정하세요", "Specify the video as the primary input"
        ));
        ensure!(
            self.refs.is_empty() || m.multiple_inputs(),
            "{}",
            tr!(
                "이 모델은 추가 입력 이미지를 지원하지 않습니다",
                "This model does not accept additional input images"
            )
        );
        ensure!(
            self.refs.is_empty() || has_input,
            "{}",
            tr!(
                "첫 번째 이미지를 input으로 지정하세요",
                "Specify the first image as input"
            )
        );
        ensure!(
            caps.allows_references(self.refs.len()),
            "{}",
            tr!("입력 파일은 총 {}개까지 가능합니다", "At most {} input files allowed",
                caps.max_references.unwrap_or_default() + 1)
        );
        let edit = self.mask.is_some() || self.region.is_some();
        ensure!(
            !edit || (self.input.is_some()
                && (self.mask.is_none() || caps.supports_mask)
                && (self.region.is_none() || caps.supports_region)),
            "{}",
            tr!("영역 편집은 입력 이미지가 필요합니다", "Region editing requires an input image")
        );
        ensure!(
            !(self.mask.is_some() && self.region.is_some()),
            "{}",
            tr!("마스크와 영역 중 하나만 지정하세요", "Specify either mask or region")
        );
        if let Some([x, y, w, h]) = self.region {
            ensure!(
                w > 0 && h > 0 && x.saturating_add(w) <= s.width && y.saturating_add(h) <= s.height,
                "{}",
                tr!("영역 범위를 확인하세요", "Check the region bounds")
            )
        }
        if caps.requires_edit {
            ensure!(
                edit,
                "{}",
                tr!(
                    "inpaint 모델에 마스크가 필요합니다",
                    "Inpaint models require a mask"
                )
            )
        }

        if matches!(caps.input_mode, InputMode::ImageToVideo | InputMode::TextToVideo) {
            ensure!(
                (caps.input_mode == InputMode::ImageToVideo) == has_input,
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
                tr!(
                    "파일을 찾을 수 없습니다 {}",
                    "File not found {}",
                    path.display()
                )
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
