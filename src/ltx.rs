//! Spatial ×2 runs on a half-size, 32-pixel-aligned latent-grid canvas.
//! Keep the requested field of view: extend keyframe edges and remove exactly
//! the same pixels after decoding, rather than stretching the endpoints/video.
use crate::{Family, Model, Result, ensure, tr};
use image::RgbImage;
use std::path::Path;

pub(crate) const VIDEO_PIXEL_BUDGET: u64 = 512_000_000;

#[derive(Clone, Copy)]
pub(crate) struct Spatial<'a> {
    pub model: &'a Path,
    pub output: (u32, u32),
    pub canvas: (u32, u32),
}

pub(crate) fn plan(model: &Model, (w, h): (u32, u32), frames: u32) -> Result<Option<Spatial<'_>>> {
    if model.family != Family::Ltx25 {
        return Ok(None);
    }
    let in_range = (64..=4096).contains(&w) && (64..=4096).contains(&h);
    let native = w.is_multiple_of(32) && h.is_multiple_of(32);
    let Some(path) = model.files.get("ltx_spatial") else {
        ensure!(
            in_range && native,
            "{}",
            tr!(
                "LTX 공간 ×2 모델이 없으면 가로·세로는 64~4096 사이 32의 배수여야 합니다",
                "Without the LTX spatial ×2 model, width and height must be multiples of 32 between 64 and 4096"
            )
        );
        return Ok(None);
    };
    // Even output sizes remain compatible with the standard 4:2:0 video encoders.
    ensure!(
        in_range && w.is_multiple_of(2) && h.is_multiple_of(2),
        "{}",
        tr!(
            "LTX 공간 ×2 출력의 가로·세로는 64~4096 사이 짝수여야 합니다",
            "LTX spatial ×2 output width and height must be even and between 64 and 4096"
        )
    );
    let canvas = (
        w.next_multiple_of(64).max(128),
        h.next_multiple_of(64).max(128),
    );
    if u64::from(canvas.0) * u64::from(canvas.1) * u64::from(frames) > VIDEO_PIXEL_BUDGET {
        // Don't break a formerly valid one-pass job near the video size limit.
        ensure!(
            native,
            "{}",
            tr!(
                "LTX ×2 내부 캔버스가 동영상 크기 한도를 넘습니다. 해상도 또는 프레임 수를 줄이세요",
                "The padded LTX ×2 canvas exceeds the video size limit; reduce the dimensions or frame count"
            )
        );
        return Ok(None);
    }
    Ok(Some(Spatial {
        model: path,
        output: (w, h),
        canvas,
    }))
}

impl Spatial<'_> {
    pub fn draft(&self) -> (u32, u32) {
        (self.canvas.0 / 2, self.canvas.1 / 2)
    }

    pub fn pad_keyframe(&self, image: &mut RgbImage) -> Result<()> {
        ensure!(
            image.dimensions() == self.output,
            "LTX endpoint dimensions do not match the requested output"
        );
        if self.output != self.canvas {
            let (w, h) = self.output;
            let (cw, ch) = self.canvas;
            let (dx, dy) = ((cw - w) / 2, (ch - h) / 2);
            let padded = RgbImage::from_fn(cw, ch, |x, y| {
                *image.get_pixel(
                    x.saturating_sub(dx).min(w - 1),
                    y.saturating_sub(dy).min(h - 1),
                )
            });
            *image = padded;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Model {
        Model {
            id: "test-ltx".into(),
            family: Family::Ltx25,
            files: [("ltx_spatial".into(), "spatial.safetensors".into())].into(),
            missing: vec![],
            preset_lora: None,
        }
    }

    #[test]
    fn planned_canvas_preserves_output_and_native_limits() -> Result<()> {
        let mut model = model();
        for (size, expected) in [
            ((1280, 704), (1280, 704)),
            ((1920, 1080), (1920, 1088)),
            ((720, 1280), (768, 1280)),
            ((352, 544), (384, 576)),
            ((64, 96), (128, 128)),
            ((102, 86), (128, 128)),
        ] {
            let plan = plan(&model, size, 121)?.unwrap();
            assert_eq!(plan.output, size);
            assert_eq!(plan.canvas, expected);
            assert_eq!(plan.draft(), (expected.0 / 2, expected.1 / 2));
        }
        for size in [(1279, 720), (32, 64), (4160, 128)] {
            assert!(plan(&model, size, 9).is_err());
        }
        // The request fits the budget but rounding the canvas up does not.
        assert!(plan(&model, (1344, 1120), 337)?.is_none());
        assert!(plan(&model, (1346, 1120), 337).is_err());
        model.files.clear();
        assert!(plan(&model, (544, 352), 9)?.is_none());
        assert!(plan(&model, (1920, 1080), 9).is_err());
        Ok(())
    }

    #[test]
    fn both_keyframes_keep_exact_pixels_after_removing_padding() -> Result<()> {
        let model = model();
        let (w, h) = (178, 142);
        let pass = plan(&model, (w, h), 9)?.unwrap();
        let (cw, ch) = pass.canvas;
        let (x0, y0) = ((cw - w) / 2, (ch - h) / 2);
        for n in [37, 190] {
            let input = RgbImage::from_fn(w, h, |x, y| image::Rgb([x as u8, y as u8, n]));
            let mut padded = input.clone();
            pass.pad_keyframe(&mut padded)?;
            assert_eq!(padded.dimensions(), (cw, ch));
            assert_eq!(padded[(0, 0)], input[(0, 0)]);
            assert_eq!(padded[(cw - 1, ch - 1)], input[(w - 1, h - 1)]);
            assert_eq!(
                image::imageops::crop_imm(&padded, x0, y0, w, h).to_image(),
                input
            );
        }
        Ok(())
    }
}
