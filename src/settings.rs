use crate::{
    Family::{Ltx25, Wan22},
    Model, ltx, tr,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

pub const VIDEO_PIXEL_BUDGET: u64 = 512_000_000;
pub const DEFAULT_NEGATIVE: &str = "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, extra limbs, mutated";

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

impl Settings {
    pub fn validate(&self, m: &Model) -> Result<()> {
        let s = self;
        let caps = m.capabilities();
        ensure!(
            !s.hires_fix || caps.supports_hires,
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
                tr!(
                    "LTX 2.5는 8n+1 프레임이 필요합니다",
                    "LTX 2.5 requires 8n+1 frames"
                )
            );
        } else {
            ensure!(
                (64..=4096).contains(&s.width)
                    && (64..=4096).contains(&s.height)
                    && s.width.is_multiple_of(caps.dimension_multiple)
                    && s.height.is_multiple_of(caps.dimension_multiple),
                "{}",
                tr!(
                    "가로·세로는 64~4096, 동영상은 짝수",
                    "Use 64–4096 pixels per side and even dimensions for video"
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
            let (cw, ch) = m.canvas((s.width, s.height));
            ensure!(
                crate::media::VIDEO_FORMATS.contains(&s.format.as_str())
                    && (1..=60).contains(&s.fps)
                    && (2..=481).contains(&s.frames)
                    && cw as u64 * ch as u64 * s.frames as u64 <= VIDEO_PIXEL_BUDGET,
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
