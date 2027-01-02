//! Spatial ×2 runs on a half-size, 32-pixel-aligned latent-grid canvas.
//! Keep the requested field of view: extend keyframe edges and remove exactly
//! the same pixels after decoding, rather than stretching the endpoints/video.
use crate::{Family, Model, VIDEO_PIXEL_BUDGET, tr};
use anyhow::{Result, ensure};
#[cfg(test)]
use image::RgbImage;
use std::path::Path;

#[derive(Clone, Copy)]
pub(crate) struct Spatial<'a> {
    pub model: &'a Path,
    pub canvas: (u32, u32),
}

pub(crate) fn plan(model: &Model, (w, h): (u32, u32), frames: u32) -> Result<Option<Spatial<'_>>> {
    if model.family != Family::Ltx25 {
        return Ok(None);
    }
    let in_range = (64..=4096).contains(&w) && (64..=4096).contains(&h);
    let multiple = model.capabilities().dimension_multiple;
    let aligned = w.is_multiple_of(multiple) && h.is_multiple_of(multiple);
    let native = w.is_multiple_of(32) && h.is_multiple_of(32);
    let Some(path) = model.files.get("ltx_spatial") else {
        ensure!(
            in_range && aligned,
            "{}",
            tr!(
                "LTX 가로·세로는 64~4096 사이 짝수여야 합니다",
                "LTX needs even dimensions between 64 and 4096"
            )
        );
        return Ok(None);
    };
    // Even output sizes remain compatible with the standard 4:2:0 video encoders.
    ensure!(
        in_range && aligned,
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
        canvas,
    }))
}

impl Spatial<'_> {
    pub fn draft(&self) -> (u32, u32) {
        (self.canvas.0 / 2, self.canvas.1 / 2)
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
        let defaults = model.defaults();
        assert_eq!((defaults.width, defaults.height), (1280, 720));
        for (size, expected) in [
            ((1280, 720), (1280, 768)),
            ((1280, 704), (1280, 704)),
            ((1920, 1080), (1920, 1088)),
            ((720, 1280), (768, 1280)),
            ((352, 544), (384, 576)),
            ((64, 96), (128, 128)),
            ((102, 86), (128, 128)),
        ] {
            let plan = plan(&model, size, 121)?.unwrap();
            assert_eq!(plan.canvas, expected);
            assert_eq!(plan.draft(), (expected.0 / 2, expected.1 / 2));
        }
        for size in [(1279, 720), (32, 64), (4160, 128)] {
            assert!(plan(&model, size, 9).is_err());
        }
        // The request fits the budget but rounding the canvas up does not.
        assert!(plan(&model, (1344, 1120), 337)?.is_none());
        assert!(plan(&model, (1346, 1120), 337).is_err());

        let (w, h) = (178, 142);
        let pass = plan(&model, (w, h), 9)?.unwrap();
        let (cw, ch) = pass.canvas;
        let (x0, y0) = ((cw - w) / 2, (ch - h) / 2);
        for n in [37, 190] {
            let input = RgbImage::from_fn(w, h, |x, y| image::Rgb([x as u8, y as u8, n]));
            let padded = crate::media::pad_rgb(&input, pass.canvas).into_owned();
            assert_eq!(padded.dimensions(), (cw, ch));
            assert_eq!(padded[(0, 0)], input[(0, 0)]);
            assert_eq!(padded[(cw - 1, ch - 1)], input[(w - 1, h - 1)]);
            assert_eq!(
                image::imageops::crop_imm(&padded, x0, y0, w, h).to_image(),
                input
            );
        }

        model.files.clear();
        assert!(plan(&model, (544, 352), 9)?.is_none());
        assert!(plan(&model, (1920, 1080), 9)?.is_none());
        Ok(())
    }
}
