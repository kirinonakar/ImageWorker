use crate::{Job, TextJob};
#[cfg(test)]
use crate::{Family, Model};
use anyhow::{Context, Result, bail, ensure};
use std::{fs, path::{Path, PathBuf}, time::SystemTime};
use image::{GrayImage, ImageDecoder, RgbImage, imageops::FilterType, metadata::Orientation};
pub mod animation;
mod seam;
mod reference_video;
pub(crate) use reference_video::ReferenceVideo;
pub(crate) mod video_color;
#[cfg(test)]
mod orientation_tests;
use std::{
    io::{BufWriter, Read, Write},
    os::windows::process::CommandExt,
    process::{Child, ChildStdout, Command, Stdio},
    sync::{Mutex, OnceLock},
};
pub struct Inputs {
    pub rgb: Option<RgbImage>,
    /// input 외에 함께 지정한 레퍼런스 이미지.
    pub refs: Vec<RgbImage>,
    pub mask: Option<GrayImage>,
    region: Option<[u32; 4]>,
    detail: Option<Detail>,
    /// 선택 영역 편집 결과를 합성할 원본 해상도 입력. 캔버스와 크기가 다를 때만 둔다.
    original: Option<RgbImage>,
}

struct Detail {
    canvas: RgbImage,
    crop: [u32; 4],
}

pub(crate) fn hires_canvas((w, h): (u32, u32)) -> (u32, u32) {
    // SDXL and SD 1.5 round both passes to the nearest 64 pixels.
    // Pad first so that the 3/2 scale is exact on that grid too.
    (w.next_multiple_of(128), h.next_multiple_of(128))
}

pub(crate) fn hires_size(n: u32) -> u32 {
    n * 3 / 2
}

fn hires_rect([x, y, w, h]: [u32; 4]) -> [u32; 4] {
    let left = hires_size(x);
    let top = hires_size(y);
    [left, top, hires_size(x + w) - left, hires_size(y + h) - top]
}
// Preserve a size already rounded by the MP controls, including even video sizes.
pub(crate) fn fit_size((iw, ih): (u32, u32), (w, h): (u32, u32), video: bool) -> (u32, u32) {
    let (iw, ih) = (iw as f64, ih as f64);
    let tolerance = if video { 1. } else { 0.5 };
    if (iw * h as f64 - ih * w as f64).abs() <= tolerance * (iw + ih) {
        return (w, h);
    }
    let scale = (w as f64 / iw).min(h as f64 / ih);
    let side = |v: f64| (v * scale).round().max(1.) as u32;
    (side(iw), side(ih))
}

pub(crate) fn pad_rgb(src: &RgbImage, (cw, ch): (u32, u32)) -> std::borrow::Cow<'_, RgbImage> {
    let (w, h) = src.dimensions();
    if (w, h) == (cw, ch) {
        return std::borrow::Cow::Borrowed(src);
    }
    let (dx, dy) = ((cw - w) / 2, (ch - h) / 2);
    std::borrow::Cow::Owned(RgbImage::from_fn(cw, ch, |x, y| {
        *src.get_pixel(x.saturating_sub(dx).min(w - 1), y.saturating_sub(dy).min(h - 1))
    }))
}

pub(crate) fn unpad(pixels: image::DynamicImage, (w, h): (u32, u32)) -> Result<image::DynamicImage> {
    let (cw, ch) = (pixels.width(), pixels.height());
    ensure!(cw >= w && ch >= h, "Decoded canvas {cw}x{ch} is smaller than {w}x{h}");
    if (cw, ch) == (w, h) {
        return Ok(pixels);
    }
    Ok(pixels.crop_imm((cw - w) / 2, (ch - h) / 2, w, h))
}

impl Inputs {
    pub(crate) fn finish_hires(
        mut self,
        pixels: image::DynamicImage,
        width: u32,
        height: u32,
    ) -> Result<image::DynamicImage> {
        let (w, h) = (hires_size(width), hires_size(height));
        self.region = self.region.map(hires_rect);
        // 원본 해상도 캔버스도 함께 키워 최종 합성 크기를 맞춘다.
        self.original = self.original.take().map(|original| {
            let (ow, oh) = original.dimensions();
            image::imageops::resize(
                &original,
                hires_size(ow),
                hires_size(oh),
                FilterType::Lanczos3,
            )
        });
        if let Some(detail) = &mut self.detail {
            // The second pass refined only the crop. Composite it directly
            // onto the larger canvas to preserve the newly sampled detail.
            let (nw, nh) = detail.canvas.dimensions();
            detail.canvas = image::imageops::resize(
                &detail.canvas,
                hires_size(nw),
                hires_size(nh),
                FilterType::Lanczos3,
            );
            detail.crop = hires_rect(detail.crop);
            let mut rgb = pixels.into_rgb8();
            self.blend(&mut rgb)?;
            return Ok(rgb.into());
        }
        if let (Some(src), Some(mask)) = (&mut self.rgb, &mut self.mask) {
            *src = image::imageops::resize(src, w, h, FilterType::Lanczos3);
            *mask = image::imageops::resize(mask, w, h, FilterType::Nearest);
        }
        // The backend rounds diffusion dimensions to its model alignment.
        let pixels = if (pixels.width(), pixels.height()) == (w, h) {
            pixels
        } else {
            pixels.resize_exact(w, h, FilterType::Lanczos3)
        };
        flatten_image(&self, pixels)
    }

    pub fn new(j: &Job) -> Result<Self> {
        Self::prepare(j, &std::sync::atomic::AtomicBool::new(false))
    }

    pub(crate) fn prepare(j: &Job, cancel: &std::sync::atomic::AtomicBool) -> Result<Self> {
        let (w, h) = (j.settings.width, j.settings.height);
        // 레퍼런스(에디트) 모델은 레퍼런스 이미지 해상도를 출력 크기와 따로 관리한다.
        let reference = j.model.reference();
        let editing = (j.mask.is_some() || j.region.is_some()) && !j.model.video();
        let mixed = j.model.capabilities().accepts_reference_audio;
        let mut pictures = j.input.iter().chain(&j.refs)
            .filter(|p| !mixed || !(crate::film::is_video(p) || crate::film::is_audio(p)));
        let first = pictures.next();
        let clip = first.filter(|p| crate::film::is_video(p));
        let input = match clip {
            Some(path) => Some(ffmpeg_frame(path)?),
            None => first.map(|p| load_image(p)).transpose()?,
        };
        if j.mask.is_none()
            && let Some([x, y, a, b]) = j.region
        {
            ensure!(
                a > 0 && b > 0 && x.saturating_add(a) <= w && y.saturating_add(b) <= h,
                "{}",
                crate::tr!("영역 범위를 확인하세요", "Check the region bounds")
            );
            if j.model.crop_edit() && (a, b) != (w, h) {
                let original = input.context(crate::tr!(
                    "영역 편집에는 원본 이미지가 필요합니다",
                    "Region editing requires a source image"
                ))?;
                return Ok(Self::crop_detail(
                    original.into_rgb8(),
                    [x, y, a, b],
                    (w, h),
                ));
            }
        }
        // 선택 영역 편집은 결과를 원본 해상도에 합성하므로 원본 픽셀을 따로 보관한다.
        let source = input
            .as_ref()
            .filter(|_| editing)
            .map(|image| image.to_rgb8());
        let requested = (w, h);
        let fit = |image: image::DynamicImage, (w, h): (u32, u32)| -> RgbImage {
            if reference {
                // Native VAE and vision paths each sample the unpadded original.
                image.into_rgb8()
            } else {
                let size = fit_size((image.width(), image.height()), (w, h), j.model.video());
                image.resize_exact(size.0, size.1, FilterType::Lanczos3).into_rgb8()
            }
        };
        let rgb = input.map(|im| fit(im, requested));
        let (w, h) = if reference {
            source.as_ref().map_or(requested, |im| fit_size(im.dimensions(), requested, false))
        } else {
            rgb.as_ref().map_or(requested, RgbImage::dimensions)
        };
        let region = j.region.map(|r| scale_region(r, requested, (w, h)));
        let mut refs = pictures
            .map(|p| load_image(p).map(|im| fit(im, (w, h))))
            .collect::<Result<Vec<_>>>()?;
        if let Some(path) = clip && j.model.accepts_end_frame() {
            let dir = tempfile::tempdir()?;
            let last = dir.path().join("last.png");
            crate::film::capture_last_frame(path, &last, cancel)?;
            refs.push(fit(load_image(&last)?, (w, h)));
        }
        let mask = if let Some(p) = &j.mask {
            Some(
                load_image(p)?
                    .resize_exact(w, h, FilterType::Nearest)
                    .into_luma8(),
            )
        } else {
            region.map(|rect| region_mask(w, h, rect))
        };
        let original = source.filter(|image| image.dimensions() != (w, h));
        if let Some(m) = &mask {
            ensure!(
                m.iter().any(|v| *v != 0),
                "{}",
                crate::tr!("빈 마스크입니다", "Mask is empty")
            )
        }
        Ok(Self {
            rgb,
            refs,
            mask,
            region,
            detail: None,
            original,
        })
    }

    /// 선택 영역을 크롭해 확대한 뒤 생성하는지.
    pub(crate) fn cropped(&self) -> bool {
        self.detail.is_some()
    }

    /// 프롬프트에 알려 줄 작업 이미지 크기와 편집 영역.
    /// 크롭 편집은 확대한 크롭 안에서 선택 영역이 차지하는 위치를 돌려준다.
    pub(crate) fn prompt_area(&self, width: u32, height: u32) -> Option<([u32; 4], u32, u32)> {
        let region = self.region?;
        let Some(detail) = &self.detail else {
            return Some((region, width, height));
        };
        let (sw, sh) = self.rgb.as_ref()?.dimensions();
        let [left, top, cw, ch] = detail.crop;
        let [x, y, w, h] = region;
        Some((
            sampler_rect([x - left, y - top, w, h], (cw, ch), (sw, sh)),
            sw,
            sh,
        ))
    }

    fn crop_detail(canvas: RgbImage, region: [u32; 4], size: (u32, u32)) -> Self {
        let [x, y, w, h] = region;
        // Include surrounding features even for a narrow selection. Shift the
        // crop inward at image edges instead of padding it with artificial pixels.
        let span = w.max(h).max(128);
        let cw = (2 * w).max(span).min(size.0);
        let ch = (2 * h).max(span).min(size.1);
        let left = x.saturating_sub((cw - w) / 2).min(size.0 - cw);
        let top = y.saturating_sub((ch - h) / 2).min(size.1 - ch);
        // The settings canvas sets the work budget, not an intermediate image.
        // Crop the native pixels once; a small output canvas must not erase fine
        // texture before the edit, or downsample it again on the way back.
        let area = f64::from(cw) * f64::from(ch);
        let budget = (1024.0_f64.powi(2)).clamp(area, area * 64.);
        let native = canvas.dimensions();
        let [left, top, cw, ch] = scale_region([left, top, cw, ch], size, native);
        let region = scale_region(region, size, native);
        let [x, y, w, h] = region;
        // Nearest rounding can collapse a narrow selection to one pixel at the
        // far edge of the mapped crop. Keep that pixel inside the working view.
        let cw = cw.max(x + w - left);
        let ch = ch.max(y + h - top);
        let scale = (budget / (f64::from(cw) * f64::from(ch)))
            .sqrt()
            .min(8.)
            .min(4096. / f64::from(cw.max(ch)));
        let scaled = |n| ((f64::from(n) * scale).round() as u32).clamp(1, 4096);
        let (sw, sh) = (scaled(cw), scaled(ch));
        let crop = image::imageops::crop_imm(&canvas, left, top, cw, ch);
        let rgb = image::imageops::resize(&*crop, sw, sh, FilterType::Lanczos3);
        // Round both bounds outward before adding the latent-space margin.
        let sampled = sampler_rect([x - left, y - top, w, h], (cw, ch), (sw, sh));
        Self {
            rgb: Some(rgb),
            refs: Vec::new(),
            mask: Some(region_mask(sw, sh, sampled)),
            region: Some(region),
            detail: Some(Detail {
                canvas,
                crop: [left, top, cw, ch],
            }),
            original: None,
        }
    }

    pub fn blend(&self, out: &mut RgbImage) -> Result<()> {
        if let (Some(detail), Some(region)) = (&self.detail, self.region) {
            let [left, top, w, h] = detail.crop;
            let patch = image::imageops::resize(out, w, h, FilterType::Lanczos3);
            let [x, y, rw, rh] = region;
            let selected = image::imageops::crop_imm(&patch, x - left, y - top, rw, rh);
            *out = composite_patch(&detail.canvas, &*selected, region);
            return Ok(());
        }
        if let (Some(src), Some(mask)) = (&self.rgb, &self.mask) {
            ensure!(
                out.dimensions() == mask.dimensions(),
                "{}",
                crate::tr!(
                    "출력과 마스크 크기가 다릅니다",
                    "Output and mask sizes differ"
                )
            );
            if let Some(original) = &self.original {
                *out = match self.region {
                    Some(region) => restore_native(original, &*out, region),
                    None => blend_native_mask(original, &*out, mask),
                };
                return Ok(());
            }
            ensure!(src.dimensions() == out.dimensions(), "Edit source and mask sizes differ");
            if let Some(region) = self.region {
                blend_region(src, out, region);
                return Ok(());
            }
            for ((dst, orig), alpha) in out.pixels_mut().zip(src.pixels()).zip(mask.iter()) {
                let a = *alpha as u32;
                for i in 0..3 {
                    dst[i] = ((dst[i] as u32 * a + orig[i] as u32 * (255 - a) + 127) / 255) as u8
                }
            }
        }
        Ok(())
    }
}

/// 영역을 다른 해상도의 같은 비율 위치로 옮긴다. 가장자리는 캔버스 안으로 자른다.
fn scale_region([x, y, w, h]: [u32; 4], from: (u32, u32), to: (u32, u32)) -> [u32; 4] {
    if from == to {
        return [x, y, w, h];
    }
    let map = |v: u32, from: u32, to: u32| -> u32 {
        ((u64::from(v) * u64::from(to) + u64::from(from) / 2) / u64::from(from)) as u32
    };
    let (fw, fh) = from;
    let (tw, th) = to;
    let left = map(x, fw, tw).min(tw - 1);
    let top = map(y, fh, th).min(th - 1);
    let right = map(x + w, fw, tw).clamp(left + 1, tw);
    let bottom = map(y + h, fh, th).clamp(top + 1, th);
    [left, top, right - left, bottom - top]
}

// Unlike output placement, sampler bounds round outward so even a one-pixel
// edit is represented. Native image coordinates may exceed the settings canvas.
fn sampler_rect([x, y, w, h]: [u32; 4], from: (u32, u32), to: (u32, u32)) -> [u32; 4] {
    let axis = |x: u32, w: u32, from: u32, to: u32| {
        let (from, to) = (u64::from(from), u64::from(to));
        let lo = u64::from(x) * to / from;
        let hi = (u64::from(x + w) * to).div_ceil(from);
        (lo as u32, (hi - lo) as u32)
    };
    let (x, w) = axis(x, w, from.0, to.0);
    let (y, h) = axis(y, h, from.1, to.1);
    [x, y, w, h]
}

/// 선택 영역 편집 결과를 원본 해상도에 합성한다. 영역 밖은 원본 픽셀을 그대로 쓴다.
fn restore_native(original: &RgbImage, edited: &RgbImage, region: [u32; 4]) -> RgbImage {
    let (nw, nh) = original.dimensions();
    let (ew, eh) = edited.dimensions();
    let mut out = if (nw, nh) == (ew, eh) {
        edited.clone()
    } else {
        image::imageops::resize(edited, nw, nh, FilterType::Lanczos3)
    };
    let rect = scale_region(region, (ew, eh), (nw, nh));
    blend_region(original, &mut out, rect);
    out
}

/// 마스크 편집을 원본 해상도에서 합성한다. 마스크도 같은 비율로 맞춘다.
fn blend_native_mask(original: &RgbImage, edited: &RgbImage, mask: &GrayImage) -> RgbImage {
    let (nw, nh) = original.dimensions();
    let edited = image::imageops::resize(edited, nw, nh, FilterType::Lanczos3);
    let alpha = image::imageops::resize(mask, nw, nh, FilterType::Nearest);
    let mut out = original.clone();
    for ((dst, (made, src)), a) in out
        .pixels_mut()
        .zip(edited.pixels().zip(original.pixels()))
        .zip(alpha.iter())
    {
        let a = u32::from(*a);
        for i in 0..3 {
            dst[i] = ((made[i] as u32 * a + src[i] as u32 * (255 - a) + 127) / 255) as u8;
        }
    }
    out
}

/// The sampler mask covers a margin around the selection so objects that reach
/// the border are generated to completion. blend() still composites the selection.
fn region_mask(width: u32, height: u32, [x, y, w, h]: [u32; 4]) -> GrayImage {
    // The engine snaps the mask to latent resolution, so keep its edge off the selection.
    let margin = (w.min(h) / 8).clamp(8, 64);
    let left = x.saturating_sub(margin);
    let top = y.saturating_sub(margin);
    let right = x.saturating_add(w).saturating_add(margin).min(width);
    let bottom = y.saturating_add(h).saturating_add(margin).min(height);
    let mut mask = GrayImage::new(width, height);
    for row in mask.rows_mut().skip(top as usize).take((bottom - top) as usize) {
        for pixel in row.skip(left as usize).take((right - left) as usize) {
            pixel[0] = 255;
        }
    }
    mask
}
pub(crate) fn edit_prompt<'a>(j: &'a Job, inputs: &Inputs) -> std::borrow::Cow<'a, str> {
    let (w, h) = (j.settings.width, j.settings.height);
    if !j.model.reference() {
        return (&j.prompt).into();
    }
    let (mw, mh) = inputs.mask.as_ref().map_or((w, h), GrayImage::dimensions);
    let Some(([x, y, a, b], width, height)) = inputs.prompt_area(mw, mh) else {
        return (&j.prompt).into();
    };
    if (a, b) == (width, height) {
        return (&j.prompt).into();
    }
    let (cw, ch) = j.model.canvas(if inputs.cropped() { (width, height) } else { (w, h) });
    let (x, y) = (x + (cw - width) / 2, y + (ch - height) / 2);
    let (width, height) = (cw, ch);
    let percent = |v: u32, total: u32| 100.0 * v as f32 / total as f32;
    format!("{}\nEdit only the area from {:.1}% to {:.1}% across from the left and {:.1}% to {:.1}% down from the top. Keep the framing and surroundings unchanged. Match the surrounding lighting, perspective and texture. Continue edges naturally.",
        j.prompt, percent(x,width), percent(x+a,width), percent(y,height), percent(y+b,height)).into()
}

// Use the original as the backing image: sampler padding is context, not part
// of the edit. Explicit grayscale masks keep their own separate alpha pipeline.
fn blend_region(src: &RgbImage, out: &mut RgbImage, rect @ [x, y, w, h]: [u32; 4]) {
    if (w, h) == src.dimensions() {
        return;
    }
    let selected = image::imageops::crop_imm(&*out, x, y, w, h);
    *out = composite_patch(src, &*selected, rect);
}

// High frequencies (lines/grain) transition across just a few pixels so that
// nearby contours aren't doubled. Low frequencies (lighting/colour) settle
// over a wider collar *inside* the selection. Estimate the low band from the
// selected pixels themselves: the decoder can copy the context perfectly and
// still introduce a cast inside. No global colour match or centre retouch.
fn composite_patch(
    src: &RgbImage,
    patch: &impl image::GenericImageView<Pixel = image::Rgb<u8>>,
    [x, y, w, h]: [u32; 4],
) -> RgbImage {
    debug_assert_eq!(patch.dimensions(), (w, h));
    let mut result = src.clone();
    let short = w.min(h) as f32;
    let fine = (short / 32.).clamp(1., 8.);
    let broad = (short / 6.).clamp(4., 64.);
    let wx = seam_weights(x, w, src.width(), fine, broad);
    let wy = seam_weights(y, h, src.height(), fine, broad);
    let pitch = (broad * 0.5).round() as u32;
    let (gw, gh) = (w.div_ceil(pitch), h.div_ceil(pitch));
    let orig = image::imageops::crop_imm(src, x, y, w, h);
    let low_orig = image::imageops::resize(&*orig, gw, gh, FilterType::Triangle);
    let low_made = image::imageops::resize(patch, gw, gh, FilterType::Triangle);
    for (j, &(fy, by)) in wy.iter().enumerate() {
        let j = j as u32;
        let v = (j as f32 + 0.5) / h as f32;
        for (i, &(fx, bx)) in wx.iter().enumerate() {
            let (i, detail, tone) = (i as u32, fx * fy, bx * by);
            if detail == 0. {
                continue;
            }
            let dst = result.get_pixel_mut(x + i, y + j);
            if tone == 1. {
                *dst = patch.get_pixel(i, j);
                continue;
            }
            // The mandatory crop-to-canvas resize has already placed the edit.
            // Never offset individual samples to chase nearby source contours:
            // even a good local match can bend a straight line in the collar.
            let made = patch.get_pixel(i, j);
            if made == *dst {
                continue;
            }
            // Interpolate the coarse tone at the native pixel centre.
            let u = (i as f32 + 0.5) / w as f32;
            let a = image::imageops::sample_bilinear(&low_orig, u, v).unwrap();
            let b = image::imageops::sample_bilinear(&low_made, u, v).unwrap();
            let (grain, stroke) = if w.min(h) >= 24 {
                (
                    seam::texture_delta(&*orig, patch, i, j, made),
                    seam::stroke_hold(&*orig, patch, (i, j), bx <= by),
                )
            } else {
                ([0.; 3], 0.)
            };
            // Ramp the contrast of a continuing outline, not just its average
            // colour. Do not broaden the crossfade across unrelated contours.
            let contour = detail - stroke * (detail - tone);
            // Don't restore the same high-pass signal twice on a matched stroke.
            let grain_weight = detail * (1. - tone) * (1. - stroke);
            for c in 0..3 {
                let orig = f32::from(dst[c]);
                let change = f32::from(made[c]) - orig;
                // Limit the correction to colour actually changed here. A dark
                // object near a white wall must not leave a bright/dark halo.
                let low = (f32::from(b[c]) - f32::from(a[c])).clamp(change.min(0.), change.max(0.));
                dst[c] = (orig
                    + contour * (change - low)
                    + tone * low
                    + grain_weight * grain[c])
                    .round() as u8;
            }
        }
    }
    result
}

// Only fade a side if the image continues past it. Keep a solid centre on
// narrow selections and don't erase one- or two-pixel strokes.
fn seam_weights(start: u32, len: u32, total: u32, fine: f32, broad: f32) -> Vec<(f32, f32)> {
    let (left, right) = (start != 0, start + len < total);
    if (!left && !right) || len <= 2 {
        return vec![(1., 1.); len as usize];
    }
    let room = if left && right {
        (len - 1) / 2
    } else {
        len - 1
    } as f32;
    let smooth = |d: f32, span: f32| {
        let t = (d / span.min(room)).min(1.);
        t * t * (3. - 2. * t)
    };
    (0..len)
        .map(|i| {
            let d =
                (if left { i } else { u32::MAX }).min(if right { len - 1 - i } else { u32::MAX });
            let d = d as f32 + if len <= 8 { 0.5 } else { 0. };
            (smooth(d, fine), smooth(d, broad))
        })
        .collect()
}

/// Edge of the brush dab that fades out; the core stays solid.
const BRUSH_FEATHER: f32 = 0.45;

/// Paints one soft round dab into a per-stroke coverage buffer. Overlapping dabs
/// keep only the strongest value so a single stroke does not darken where it is slow.
pub fn brush_stamp(coverage: &mut [u8], width: u32, height: u32, x: f32, y: f32, radius: f32) {
    if width == 0 || height == 0 || coverage.len() < (width as usize * height as usize) {
        return;
    }
    let r = radius.max(1.);
    let left = (x - r).floor().max(0.) as u32;
    let right = (x + r).ceil().clamp(0., width as f32 - 1.) as u32;
    let top = (y - r).floor().max(0.) as u32;
    let bottom = (y + r).ceil().clamp(0., height as f32 - 1.) as u32;
    if left > right || top > bottom {
        return;
    }
    let stride = width as usize;
    for j in top..=bottom {
        let dy = j as f32 + 0.5 - y;
        for i in left..=right {
            let dx = i as f32 + 0.5 - x;
            let d = (dx * dx + dy * dy).sqrt();
            if d >= r {
                continue;
            }
            let t = ((1. - d / r) / BRUSH_FEATHER).min(1.);
            let a = (t * t * (3. - 2. * t) * 255.).round() as u8;
            let slot = &mut coverage[j as usize * stride + i as usize];
            if a > *slot {
                *slot = a;
            }
        }
    }
}

/// Stamps dabs along a segment so fast pointer movement leaves a continuous stroke.
pub fn brush_segment(
    coverage: &mut [u8],
    width: u32,
    height: u32,
    from: (f32, f32),
    to: (f32, f32),
    radius: f32,
) {
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let step = (radius * 0.25).max(1.);
    let count = ((dx * dx + dy * dy).sqrt() / step).ceil().clamp(1., 4096.);
    for k in 0..=count as u32 {
        let t = k as f32 / count;
        brush_stamp(
            coverage,
            width,
            height,
            from.0 + dx * t,
            from.1 + dy * t,
            radius,
        );
    }
}

/// Folds a finished stroke into the accumulated restore mask. Opacity raises the
/// mask toward full restoration without jumping past it.
pub fn restore_fold(mask: &mut [u8], coverage: &[u8], opacity: f32) {
    let opacity = opacity.clamp(0., 1.);
    for (m, c) in mask.iter_mut().zip(coverage) {
        let a = *m as f32 / 255.;
        let b = *c as f32 / 255. * opacity;
        *m = ((a + (1. - a) * b) * 255.).round() as u8;
    }
}

/// Folds a finished stroke into the accumulated restore mask inside `rect`
/// (`[x, y, width, height]`), so undo replay stays local to what the stroke touched.
pub fn restore_fold_rect(
    mask: &mut [u8],
    coverage: &[u8],
    width: u32,
    height: u32,
    rect: [u32; 4],
    opacity: f32,
) {
    let [x, y, w, h] = rect;
    let stride = width as usize;
    if stride == 0 || height == 0 || w == 0 || h == 0 {
        return;
    }
    if mask.len() < stride * height as usize || coverage.len() < mask.len() {
        return;
    }
    let opacity = opacity.clamp(0., 1.);
    let right = x.saturating_add(w).min(width) as usize;
    let bottom = y.saturating_add(h).min(height) as usize;
    for j in y as usize..bottom {
        for i in x as usize..right {
            let idx = j * stride + i;
            let a = mask[idx] as f32 / 255.;
            let b = coverage[idx] as f32 / 255. * opacity;
            mask[idx] = ((a + (1. - a) * b) * 255.).round() as u8;
        }
    }
}

/// Composites the original pixels back over the result where the brush passed.
/// `mask` is the finished coverage and `coverage` the stroke still being drawn.
pub fn restore_composite(
    base: &RgbImage,
    original: &RgbImage,
    mask: &[u8],
    coverage: &[u8],
    opacity: f32,
    out: &mut RgbImage,
) {
    if base.dimensions() != original.dimensions()
        || out.dimensions() != base.dimensions()
        || coverage.len() != mask.len()
        || mask.len() != base.as_raw().len() / 3
    {
        *out = base.clone();
        return;
    }
    let opacity = opacity.clamp(0., 1.);
    for (dst, (src, (orig, (m, c)))) in out.pixels_mut().zip(base.pixels().zip(
        original
            .pixels()
            .zip(mask.iter().zip(coverage.iter())),
    )) {
        let a = *m as f32 / 255.;
        let b = *c as f32 / 255. * opacity;
        let alpha = a + (1. - a) * b;
        for i in 0..3 {
            dst[i] = (src[i] as f32 + (orig[i] as f32 - src[i] as f32) * alpha).round() as u8;
        }
    }
}

pub fn decode_image(
    width: u32,
    height: u32,
    channels: i64,
    data: &[u8],
) -> Result<image::DynamicImage> {
    ensure!(
        matches!(channels, 3 | 4)
            && data.len() as u64 == width as u64 * height as u64 * channels as u64,
        "invalid image tensor shape"
    );
    // ImageBuffer::from_raw accepts trailing data, so select the stride explicitly.
    Ok(if channels == 4 {
        image::RgbaImage::from_raw(width, height, data.to_vec())
            .context("invalid RGBA")?
            .into()
    } else {
        RgbImage::from_raw(width, height, data.to_vec())
            .context("invalid RGB")?
            .into()
    })
}
/// Blends an edited result back onto the original image when a mask is present.
pub fn flatten_image(inputs: &Inputs, pixels: image::DynamicImage) -> Result<image::DynamicImage> {
    if let Some(mask) = &inputs.mask {
        let mut rgb = pixels.into_rgb8();
        // Full-canvas edits must align with their mask after backend rounding.
        // For a crop, blend() resamples straight from the decoder to native pixels.
        if !inputs.cropped() && rgb.dimensions() != mask.dimensions() {
            rgb = image::imageops::resize(&rgb, mask.width(), mask.height(), FilterType::Lanczos3);
        }
        inputs.blend(&mut rgb)?;
        return Ok(rgb.into());
    }
    Ok(pixels)
}
/// True for AVIF paths, which the bundled `image` features cannot decode.
pub fn is_avif(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("avif"))
}
/// Decodes the first frame with FFmpeg. Used for AVIF stills and video posters.
fn ffmpeg_frame(path: &Path) -> Result<image::DynamicImage> {
    if animation::animated(path) {
        return Ok(animation::Animation::open(path, u32::MAX)?.frame_at(0., 0)?.into());
    }
    let decoded = Command::new("ffmpeg")
        .creation_flags(0x08000000)
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(path)
        .args([
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-c:v",
            "png",
            "-f",
            "image2pipe",
            "pipe:1",
        ])
        .output()
        .context(crate::tr!(
            "FFmpeg가 PATH에 필요합니다",
            "FFmpeg must be on PATH"
        ))?;
    ensure!(
        decoded.status.success(),
        "FFmpeg {}",
        String::from_utf8_lossy(&decoded.stderr).trim()
    );
    Ok(image::load_from_memory(&decoded.stdout)?)
}
/// Gemma Unified uses one token per 48x48 RGB patch. Choose the smallest
/// supported budget that preserves source detail, bounding the total for
/// multiple references (including the optional region close-up).
fn gemma_vision_size(w: u32, h: u32, count: usize) -> (u32, u32) {
    const PATCH: u32 = 48;
    let area = f64::from(w) * f64::from(h);
    let budget = if count <= 2 && area > f64::from(560 * PATCH * PATCH) {
        1120
    } else if count <= 4 && area > f64::from(280 * PATCH * PATCH) {
        560
    } else {
        280
    };
    let scale = (f64::from(budget) / area).sqrt();
    // U8 inputs to the native image decoder have a 16384 pixel side limit.
    let side = |n| ((f64::from(n) * scale) as u32).clamp(1, budget.min(16384 / PATCH)) * PATCH;
    (side(w), side(h))
}

/// Qwen3.5 merges 2x2 patches of 16 pixels each. Match Gemma's peak pixel
/// budget per image, leaving at least 3152 of the 8192 input tokens for text
/// and picture markers. The native encoder rounds each side to the nearest grid.
fn qwen_vision_size(w: u32, h: u32, count: usize) -> (u32, u32) {
    const GRID: u32 = 32;
    let budget = 5040 / count.max(2) as u32;
    let cells = |n: u32| ((u64::from(n) + u64::from(GRID / 2)) / u64::from(GRID)).max(1);
    if w.max(h) <= 16384 && cells(w) * cells(h) <= u64::from(budget) {
        // Let the encoder handle small images, including its minimum area.
        return (w, h);
    }
    let scale = (f64::from(budget) / (f64::from(w) * f64::from(h))).sqrt();
    let side = |n| ((f64::from(n) * scale) as u32).clamp(1, budget.min(16384 / GRID));
    let (cols, rows) = (side(w), side(h));
    (cols.min(rows * 200) * GRID, rows.min(cols * 200) * GRID)
}

/// Bound the vision token count independently of the generation canvas. Decode
/// each source only once; the optional crop is taken from the original pixels.
pub(crate) fn enhance_pixels(job: &TextJob) -> Result<Vec<RgbImage>> {
    job.validate_images()?;
    let size = if job.tokenizer.as_os_str().is_empty() {
        gemma_vision_size
    } else {
        qwen_vision_size
    };
    let thumbnail = |img: &image::DynamicImage| {
        let (w, h) = size(img.width(), img.height(), job.image_count());
        if (w, h) == (img.width(), img.height()) {
            img.to_rgb8()
        } else {
            img.resize_exact(w, h, FilterType::CatmullRom).into_rgb8()
        }
    };
    let mut pictures = Vec::with_capacity(job.image_count());
    let mut selection = None;
    for (i, path) in job.images.iter().enumerate() {
        let image = if crate::film::is_video(path) {
            ffmpeg_frame(path)
        } else {
            load_image(path)
        }.with_context(|| crate::tr!(
            "확장용 이미지를 열 수 없습니다: {}", "Cannot open Enhance image: {}", path.display()
        ))?;
        pictures.push(thumbnail(&image));
        if i == 0 && let Some([x,y,w,h]) = job.region {
            let (iw,ih) = (image.width(),image.height());
            let (left,top) = ((x * iw as f32) as u32, (y * ih as f32) as u32);
            let (left,top) = (left.min(iw - 1),top.min(ih - 1));
            let right = (((x+w) * iw as f32).ceil() as u32).clamp(left+1, iw);
            let bottom = (((y+h) * ih as f32).ceil() as u32).clamp(top+1, ih);
            selection = Some(thumbnail(&image.crop_imm(left,top,right-left,bottom-top)));
        }
    }
    pictures.extend(selection);
    Ok(pictures)
}

/// Reads an input in its displayed orientation, matching GPUI's still-image
/// decoder. AVIF goes through FFmpeg (which already autorotates).
pub fn load_image(path: &Path) -> Result<image::DynamicImage> {
    if is_avif(path) {
        return ffmpeg_frame(path);
    }
    let mut decoder = image::ImageReader::open(path)?.into_decoder()?;
    // Retain the same allocation limit as ImageReader::decode.
    let mut limits = image::Limits::default();
    limits.reserve(decoder.total_bytes())?;
    decoder.set_limits(limits)?;
    let orientation = decoder.orientation()?;
    let mut pixels = image::DynamicImage::from_decoder(decoder)?;
    pixels.apply_orientation(orientation);
    Ok(pixels)
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct SizeStamp {
    modified: SystemTime,
    len: u64,
}
/// Dimensions in displayed coordinates (including EXIF transpose). No full
/// pixel decode for ordinary files; AVIF still needs an FFmpeg frame.
pub fn dimensions(path: &Path) -> Result<(u32, u32)> {
    // GUI layout repeatedly queries the same images while moving the mouse.
    // Do not reopen a JPEG and scan its EXIF headers on every paint.
    let stamp = fs::metadata(path).ok().and_then(|meta| {
        Some(SizeStamp {
            modified: meta.modified().ok()?,
            len: meta.len(),
        })
    });
    type Entry = (PathBuf, SizeStamp, (u32, u32));
    static CACHE: OnceLock<Mutex<Vec<Entry>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(stamp) = stamp
        && let Some((_, _, size)) = cache
            .lock()
            .unwrap()
            .iter()
            .find(|(p, s, _)| p == path && *s == stamp)
    {
        return Ok(*size);
    }
    let size = if is_avif(path) {
        let frame = ffmpeg_frame(path)?;
        (frame.width(), frame.height())
    } else {
        let mut decoder = image::ImageReader::open(path)?.into_decoder()?;
        let (w, h) = decoder.dimensions();
        match decoder.orientation()? {
            Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH => (h, w),
            _ => (w, h),
        }
    };
    if let Some(stamp) = stamp {
        let mut cache = cache.lock().unwrap();
        cache.retain(|(p, _, _)| p != path);
        cache.insert(0, (path.to_owned(), stamp, size));
        cache.truncate(32);
    }
    Ok(size)
}
pub fn save_image(path: &Path, format: &str, pixels: impl Into<image::DynamicImage>) -> Result<()> {
    write_image(path, format, pixels, false)
}
/// Saves the image, replacing an existing file at `path`.
pub fn replace_image(path: &Path, format: &str, pixels: impl Into<image::DynamicImage>) -> Result<()> {
    write_image(path, format, pixels, true)
}
fn write_image(
    path: &Path,
    format: &str,
    pixels: impl Into<image::DynamicImage>,
    replace: bool,
) -> Result<()> {
    let pixels = pixels.into();
    let pixels = if format == "jpeg" && pixels.color().has_alpha() {
        pixels.into_rgb8().into()
    } else {
        pixels
    };
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    {
        let mut writer = BufWriter::new(tmp.as_file_mut());
        match format {
            "jpeg" => image::codecs::jpeg::JpegEncoder::new_with_quality(&mut writer, 95)
                .encode_image(&pixels)?,
            "webp" => pixels.write_to(&mut writer, image::ImageFormat::WebP)?,
            _ => pixels.write_to(&mut writer, image::ImageFormat::Png)?,
        }
        writer.flush()?;
    }
    if replace {
        tmp.persist(path)?;
    } else {
        tmp.persist_noclobber(path)?;
    }
    Ok(())
}
/// Lanczos로 목표 크기에 맞춰 리사이즈해 새 파일로 저장한다.
pub fn resize_image(
    input: &Path,
    output: &Path,
    format: &str,
    width: u32,
    height: u32,
) -> Result<()> {
    let pixels = load_image(input)?.resize_exact(width, height, FilterType::Lanczos3);
    save_image(output, format, pixels)
}
pub struct Sound<'a> {
    pub rate: u32,
    pub channels: usize,
    pub samples: &'a [u8],
}
/// Decode one frame for the GUI without retaining the full video or writing sidecars.
pub fn video_poster(path: &Path) -> Result<image::RgbaImage> {
    let frame = if path.extension().is_some_and(|ext| ext == "webp") {
        image::open(path)?
    } else {
        ffmpeg_frame(path)?
    };
    Ok(frame.thumbnail(1280, 720).into_rgba8())
}
/// 영상 스트림 정보. FFmpeg의 `-i` 출력에서 읽는다.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub duration: f32,
}

/// "832x480" 같은 크기 토큰을 읽는다. 코덱의 16진수(`0x31637661`)는 걸러 낸다.
fn parse_size(token: &str) -> Option<(u32, u32)> {
    let (w, h) = token.split_once('x')?;
    let (w, h) = (w.parse::<u32>().ok()?, h.parse::<u32>().ok()?);
    ((16..=16384).contains(&w) && (16..=16384).contains(&h)).then_some((w, h))
}

/// FFmpeg 출력에서 크기·프레임레이트·길이를 뽑는다.
fn parse_video_info(text: &str) -> Option<VideoInfo> {
    let line = text.lines().find(|l| l.contains("Video:"))?;
    let (width, height) = line
        .split_whitespace()
        .map(|t| t.trim_matches(|c: char| !c.is_ascii_digit() && c != 'x'))
        .find_map(parse_size)?;
    // "24 fps"처럼 숫자 뒤에 단위가 붙는다.
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let fps = tokens
        .windows(2)
        .find(|p| p[1].starts_with("fps") || p[1].starts_with("tbr"))
        .and_then(|p| p[0].parse::<f32>().ok())
        .unwrap_or(24.);
    let duration = text
        .lines()
        .find_map(|l| {
            let rest = l.trim().strip_prefix("Duration:")?.trim();
            let mut parts = rest.split(',').next()?.trim().split(':');
            let h: f32 = parts.next()?.parse().ok()?;
            let m: f32 = parts.next()?.parse().ok()?;
            let s: f32 = parts.next()?.parse().ok()?;
            Some(h * 3600. + m * 60. + s)
        })
        .unwrap_or(0.);
    Some(VideoInfo {
        width,
        height,
        fps: fps.max(1.),
        duration,
    })
}

// Prefer stream metadata: audio can outlast the picture and a rounded FPS
// multiplied by the container duration is unreliable for variable-rate clips.
pub fn video_metadata(path: &Path) -> Result<(VideoInfo, Option<u64>)> {
    if animation::animated(path) {
        let clip = animation::Animation::open(path, 720)?;
        return Ok((clip.info, Some(clip.count as u64)));
    }
    if let Some(metadata) = probe_video_metadata(path) {
        return Ok(metadata);
    }
    // Playback still works on installations with only ffmpeg on PATH.
    video_info(path).map(|info| (info, None))
}

pub fn audio_duration(path: &Path) -> Result<f32> {
    let out = Command::new("ffprobe").creation_flags(0x08000000)
        .args(["-v", "error", "-select_streams", "a:0", "-show_entries",
            "stream=duration:format=duration", "-of", "json"])
        .arg(path).stdin(Stdio::null()).output()?;
    let data: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let stream = data["streams"].get(0).context("Missing audio stream")?;
    [&stream["duration"], &data["format"]["duration"]].into_iter()
        .filter_map(|x| x.as_str()?.parse::<f32>().ok())
        .find(|d| d.is_finite() && *d > 0.).context("Missing audio duration")
}

fn probe_video_metadata(path: &Path) -> Option<(VideoInfo, Option<u64>)> {
    let output = Command::new("ffprobe")
        .creation_flags(0x08000000)
        .args(["-v", "error", "-select_streams", "V:0", "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,duration,nb_frames:format=duration",
            "-of", "json"])
        .arg(path)
        .stdin(Stdio::null())
        .output().ok()?;
    if !output.status.success() { return None; }
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;
    let stream = &json["streams"][0];
    let frames = stream["nb_frames"].as_str().and_then(|s| s.parse::<u64>().ok()).filter(|&n| n > 0);
    let fps = ["avg_frame_rate", "r_frame_rate"].into_iter()
        .find_map(|key| reference_video::ratio(&stream[key]))? as f32;
    let duration = [&stream["duration"], &json["format"]["duration"]].into_iter()
        .filter_map(|value| value.as_str()?.parse::<f32>().ok())
        .find(|s| s.is_finite() && *s > 0.)
        .or_else(|| frames.map(|n| n as f32 / fps))
        .unwrap_or_default();
    let dimension = |key: &str| stream[key].as_u64().filter(|n| (1..=65535).contains(n)).map(|n| n as u32);
    let info = VideoInfo { width: dimension("width")?, height: dimension("height")?, fps, duration };
    Some((info, frames))
}

/// FFmpeg로 영상 크기·프레임레이트·길이를 읽는다. 디코딩은 하지 않는다.
pub fn video_info(path: &Path) -> Result<VideoInfo> {
    if animation::animated(path) {
        return Ok(animation::Animation::open(path, 720)?.info);
    }
    let out = Command::new("ffmpeg")
        .creation_flags(0x08000000)
        .args(["-hide_banner", "-i"])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .context(crate::tr!(
            "FFmpeg가 PATH에 필요합니다",
            "FFmpeg must be on PATH"
        ))?;
    parse_video_info(&String::from_utf8_lossy(&out.stderr)).context(crate::tr!(
        "영상 정보를 읽지 못했습니다",
        "Could not read video info"
    ))
}

/// 앱 안 재생용으로 영상 프레임을 RGB24로 스트리밍하는 FFmpeg 프로세스.
pub struct VideoStream {
    child: Child,
    stdout: ChildStdout,
    timestamps: Option<std::sync::mpsc::Receiver<f32>>,
    pub width: u32,
    pub height: u32,
}

impl VideoStream {
    /// 가장 긴 변을 `max_side` 이하로 줄여 `start`초부터 디코딩한다.
    pub fn open(path: &Path, info: &VideoInfo, max_side: u32, start: f32) -> Result<Self> {
        Self::open_track(path, info, max_side, start, None)
    }

    /// An explicit track loops continuously for timed AVIF playback.
    pub fn open_track(
        path: &Path,
        info: &VideoInfo,
        max_side: u32,
        start: f32,
        track: Option<u64>,
    ) -> Result<Self> {
        Self::open_impl(path, info, max_side, start, track, false, None)
    }

    pub fn open_timed(path: &Path, info: &VideoInfo, max_side: u32, start: f32) -> Result<Self> {
        Self::open_impl(path, info, max_side, start, None, true, None)
    }

    fn open_impl(
        path: &Path,
        info: &VideoInfo,
        max_side: u32,
        start: f32,
        track: Option<u64>,
        timed: bool,
        reference_selection: Option<&str>,
    ) -> Result<Self> {
        let longest = info.width.max(info.height).max(1) as f32;
        let scale = (max_side as f32 / longest).min(1.);
        let width = ((info.width as f32 * scale).round() as u32).max(2) & !1;
        let height = ((info.height as f32 * scale).round() as u32).max(2) & !1;
        let (width, height) = if track.is_some() && scale == 1. {
            (info.width, info.height)
        } else { (width, height) };
        let mut cmd = Command::new("ffmpeg");
        cmd.creation_flags(0x08000000)
            .args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
        if track.is_some() {
            cmd.args(["-stream_loop", "-1"]);
        }
        if start > 0. {
            cmd.args(["-ss", &format!("{start:.3}")]);
        }
        cmd.arg("-i").arg(path);
        if let Some(index) = track {
            cmd.args(["-map", &format!("0:{index}")]);
        } else if reference_selection.is_some() {
            cmd.args(["-map", "0:V:0"]);
        } else {
            cmd.args(["-map", "0:v:0"]);
        }
        let mut filter = format!("scale={width}:{height}");
        if let Some(selection) = reference_selection {
            cmd.arg("-xerror");
            filter = format!("select='{selection}',{filter}");
        }
        if timed {
            // Raw RGB has no timestamps. Read the PTS from the same decoder,
            // including the offset to the first frame after an accurate seek.
            filter.push_str(",showinfo=checksum=0");
            cmd.args(["-nostats", "-loglevel", "info"]);
        }
        cmd.args([
            "-an",
            "-vf",
            &filter,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(if timed { Stdio::piped() } else { Stdio::null() });
        let mut child = cmd.spawn().context(crate::tr!(
            "FFmpeg가 PATH에 필요합니다",
            "FFmpeg must be on PATH"
        ))?;
        let stdout = child
            .stdout
            .take()
            .context(crate::tr!("FFmpeg 출력이 없습니다", "No FFmpeg output"))?;
        let timestamps = child.stderr.take().map(|stderr| {
            use std::io::{BufRead, BufReader};
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                for line in BufReader::new(stderr).split(b'\n').map_while(Result::ok) {
                    let line = String::from_utf8_lossy(&line);
                    if line.contains("showinfo")
                        && let Some((_, rest)) = line.split_once("pts_time:")
                        && let Some(pts) = rest.split_whitespace().next()
                    {
                        // Keep draining stderr even if timing has fallen back to FPS.
                        let _ = tx.send(pts.parse::<f32>().unwrap_or(f32::NAN));
                    }
                }
            });
            rx
        });
        Ok(Self {
            child,
            stdout,
            timestamps,
            width,
            height,
        })
    }
    /// Relative presentation time of the frame just read from a timed stream.
    pub fn frame_time(&mut self) -> Option<f32> {
        let rx = self.timestamps.as_ref()?;
        match rx.recv_timeout(std::time::Duration::from_millis(250)) {
            Ok(pts) => pts.is_finite().then_some(pts),
            Err(_) => {
                self.timestamps = None;
                None
            }
        }
    }
    /// 다음 프레임을 `buf`에 채운다. 스트림이 끝나면 false.
    pub fn read_frame(&mut self, buf: &mut [u8]) -> Result<bool> {
        let mut filled = 0;
        while filled < buf.len() {
            match self.stdout.read(&mut buf[filled..]) {
                Ok(0) => return Ok(false),
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(true)
    }
}

impl Drop for VideoStream {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 재생용으로 오디오를 WAV(PCM) 임시 파일로 뽑는다. 오디오가 없는 영상이면 None.
/// 파이프로 내보내면 RIFF/데이터 크기가 자리표시자로 남아 MCI가 재생하지 못한다.
pub fn video_audio(path: &Path) -> Option<tempfile::TempPath> {
    // 핸들을 닫고 경로만 남겨 FFmpeg가 그대로 덮어쓰게 한다.
    let temp = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .ok()?
        .into_temp_path();
    let status = Command::new("ffmpeg")
        .creation_flags(0x08000000)
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i"])
        .arg(path)
        .args(["-vn", "-af", "aresample=async=1:first_pts=0", "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2"])
        .arg(&*temp)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()?;
    (status.success() && std::fs::metadata(&temp).is_ok_and(|m| m.len() > 44)).then_some(temp)
}
/// FFmpeg encodes every video format. Checked once before a render starts so a
/// long generation does not fail only when the encoder spawns.
pub fn ffmpeg_available() -> bool {
    static FOUND: OnceLock<bool> = OnceLock::new();
    *FOUND.get_or_init(|| {
        Command::new("ffmpeg")
            .creation_flags(0x08000000)
            .arg("-version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}
pub const VIDEO_FORMATS: [&str; 4] = ["mp4", "webp", "avif", "gif"];

pub fn video_format(value: &str) -> Option<&'static str> {
    VIDEO_FORMATS.into_iter().find(|f| f.eq_ignore_ascii_case(value))
}

pub(crate) fn video_encoder(
    cmd: &mut Command,
    format: &str,
    color: &video_color::SdrColor,
    crop: Option<&str>,
    pix: &str,
) -> Result<()> {
    if matches!(format, "mp4" | "avif") {
        color.encode(cmd, crop, pix);
    } else if format == "gif" {
        // Per-frame palettes keep the streaming pipeline bounded even on long clips.
        let prefix = crop.map_or_else(String::new, |c| format!("{c},"));
        let filter = format!("{prefix}split[a][b];[a]palettegen=stats_mode=single[p];[b][p]paletteuse=new=1:dither=bayer:bayer_scale=3");
        cmd.args(["-vf", &filter]);
    } else if let Some(crop) = crop {
        // Lossy WebP has its own fixed YUV convention.
        cmd.args(["-vf", crop]);
    }
    match format {
        "mp4" => cmd.args(["-c:v", "libx264", "-crf", "17", "-pix_fmt", pix, "-movflags", "+faststart"]),
        "avif" => cmd.args(["-c:v", "libaom-av1", "-cpu-used", "7", "-crf", "26", "-pix_fmt", pix, "-f", "avif"]),
        // Let the muxer time each frame. libwebp_anim merges identical frames,
        // including the final pair produced by FILM.
        "webp" => cmd.args(["-c:v", "libwebp", "-quality", "90", "-loop", "0"]),
        "gif" => cmd.args(["-c:v", "gif", "-loop", "0"]),
        _ => bail!("Unsupported video format: {format}"),
    };
    Ok(())
}

pub fn save_video(
    path: &Path,
    format: &str,
    w: u32,
    h: u32,
    fps: u32,
    bytes: &[u8],
    audio: Option<Sound>,
) -> Result<()> {
    save_video_centered(path, format, (w, h), (w, h), fps, bytes, audio)
}

/// Crop in the existing encoder pipeline instead of copying the full clip.
/// The centered RGB crop is applied before chroma subsampling; audio is unchanged.
pub(crate) fn save_video_centered(
    path: &Path,
    format: &str,
    (w, h): (u32, u32),
    (ow, oh): (u32, u32),
    fps: u32,
    bytes: &[u8],
    audio: Option<Sound>,
) -> Result<()> {
    ensure!(
        fps > 0
            && ow > 0
            && oh > 0
            && ow <= w
            && oh <= h
            && !bytes.is_empty()
            && bytes.len().is_multiple_of(w as usize * h as usize * 3),
        "{}",
        crate::tr!("비디오 크기 오류", "Invalid video size")
    );
    let parent = path.parent().unwrap();
    let tmp = tempfile::Builder::new()
        .suffix(&format!(".{format}"))
        .tempfile_in(parent)?;
    let mut cmd = Command::new("ffmpeg");
    cmd.creation_flags(0x08000000).args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{w}x{h}"),
        "-framerate",
        &fps.to_string(),
        "-i",
        "pipe:0",
    ]);
    let mut sound = None;
    if format == "mp4"
        && let Some(a) = audio
    {
        let mut file = tempfile::NamedTempFile::new_in(parent)?;
        file.write_all(a.samples)?;
        file.flush()?;
        cmd.args([
            "-f",
            "f32le",
            "-ar",
            &a.rate.to_string(),
            "-ac",
            &a.channels.to_string(),
            "-i",
        ])
        .arg(file.path())
        .args(["-c:a", "aac"]);
        sound = Some(file);
    }
    let crop = ((w, h) != (ow, oh))
        .then(|| format!("crop={ow}:{oh}:{}:{}:exact=1", (w - ow) / 2, (h - oh) / 2));
    video_encoder(&mut cmd, format, &video_color::SdrColor::bt709(), crop.as_deref(), "yuv420p")?;
    if format == "mp4" {
        cmd.args(["-preset", "fast"]);
    }
    let mut child = cmd
        .arg(tmp.path())
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .context(crate::tr!(
            "FFmpeg가 PATH에 필요합니다",
            "FFmpeg must be on PATH"
        ))?;
    let mut stdin = child.stdin.take().unwrap();
    let (written, result) = std::thread::scope(|scope| {
        let feed = scope.spawn(move || stdin.write_all(bytes));
        let result = child.wait_with_output();
        (feed.join().unwrap(), result)
    });
    let result = result?;
    ensure!(
        result.status.success(),
        "FFmpeg {}",
        String::from_utf8_lossy(&result.stderr)
    );
    written?;
    drop(sound);
    tmp.persist_noclobber(path)?;
    Ok(())
}

#[cfg(test)]
mod region_tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn edit_canvas_fits_native_grid_without_hires() -> Result<()> {
        use Family::*;
        let inputs = Inputs::crop_detail(RgbImage::new(1024, 1024), [360, 360, 300, 264], (1024, 1024));
        let content = inputs.rgb.as_ref().unwrap().dimensions();
        assert_eq!(content, (1092, 961));
        // VAE spatial scale × diffusion down factor in the native model definitions.
        for (family, grid) in [
            (Sdxl, 64), (Sd15, 64), (Anima, 8), (ZImageTurbo, 8), (Krea2, 8),
            (Flux1, 8), (MossImage, 16), (Ideogram46, 16), (Flux3Klein, 16),
            (QwenImage21, 32), (MiniMaxH3Image, 32),
        ] {
            let model = Model {
                id: format!("{family:?}"),
                family,
                files: Default::default(),
                missing: vec![],
                preset_lora: None,
            };
            let (w, h) = model.canvas(content);
            assert!(w >= content.0 && h >= content.1, "{family:?}");
            assert_eq!((w % grid, h % grid), (0, 0), "{family:?}");
            if !model.crop_edit() {
                continue;
            }
            let pixels = unpad(RgbImage::new(w, h).into(), content)?;
            let result = flatten_image(&inputs, pixels)?;
            assert_eq!((result.width(), result.height()), (1024, 1024));
        }
        Ok(())
    }

    #[test]
    fn hires_crop_fits_both_native_passes() -> Result<()> {
        let inputs = Inputs::crop_detail(RgbImage::new(1024, 1024), [360, 360, 302, 279], (1024, 1024));
        let content = inputs.rgb.as_ref().unwrap().dimensions();
        assert_eq!(content, (1065, 984));
        let (w, h) = hires_canvas(content);
        let (hw, hh) = (hires_size(w), hires_size(h));
        for side in [w, h, hw, hh] {
            assert_eq!(side % 64, 0);
        }
        let pixels = unpad(RgbImage::new(hw, hh).into(), (1597, 1476))?;
        let result = inputs.finish_hires(pixels, content.0, content.1)?;
        assert_eq!((result.width(), result.height()), (1536, 1536));
        Ok(())
    }

    #[test]
    fn hires_preserves_scaled_selection_and_mask_after_alignment() -> Result<()> {
        let src = RgbImage::from_pixel(320, 240, Rgb([20; 3]));
        let inputs = Inputs::crop_detail(src.clone(), [255, 175, 65, 65], (320, 240));
        let generated = RgbImage::from_pixel(512, 384, Rgb([220; 3]));
        let out = inputs.finish_hires(generated.clone().into(), 320, 240)?.into_rgb8();
        assert_eq!(out.dimensions(), (480, 360));
        assert_eq!(out[(381, 359)].0, [20; 3]);
        assert_eq!(out[(479, 261)].0, [20; 3]);
        assert_eq!(out[(479, 359)].0, [220; 3]);

        let inputs = Inputs {
            rgb: Some(src),
            refs: vec![],
            mask: Some(GrayImage::from_fn(320, 240, |x, _| {
                image::Luma([if x < 160 { 0 } else { 255 }])
            })),
            region: None,
            detail: None,
            original: None,
        };
        let out = inputs.finish_hires(generated.into(), 320, 240)?.into_rgb8();
        assert_eq!(out.dimensions(), (480, 360));
        assert_eq!(out[(239, 180)].0, [20; 3]);
        assert_eq!(out[(240, 180)].0, [220; 3]);
        Ok(())
    }

    #[test]
    fn opacity_raises_restore_and_folding_matches_the_live_composite() {
        let base = RgbImage::from_pixel(4, 4, Rgb([255; 3]));
        let original = RgbImage::from_pixel(4, 4, Rgb([0; 3]));
        let mut mask = vec![0u8; 16];
        let cov = vec![255u8; 16];
        let mut out = RgbImage::new(4, 4);
        restore_composite(&base, &original, &mask, &cov, 0.5, &mut out);
        assert_eq!(out[(0, 0)][0], 128);
        restore_fold(&mut mask, &cov, 0.5);
        assert!((mask[0] as i32 - 128).abs() <= 1);
        let mut folded = RgbImage::new(4, 4);
        let empty = vec![0u8; 16];
        restore_composite(&base, &original, &mask, &empty, 1., &mut folded);
        assert!((folded[(0, 0)][0] as i32 - out[(0, 0)][0] as i32).abs() <= 1);
        restore_fold(&mut mask, &cov, 0.5);
        assert!((mask[0] as i32 - 192).abs() <= 1);
        restore_fold(&mut mask, &empty, 1.);
        assert_eq!(mask[0], 192);
    }

    #[test]
    fn asymmetric_padding_round_trip() -> Result<()> {
        let src = RgbImage::from_fn(101, 73, |x, y| image::Rgb([x as u8, y as u8, 33]));
        let padded = pad_rgb(&src, (112, 80)).into_owned();
        assert_eq!(padded[(0, 0)], src[(0, 0)]);
        assert_eq!(padded[(111, 79)], src[(100, 72)]);
        assert_eq!(unpad(padded.into(), src.dimensions())?.into_rgb8(), src);
        Ok(())
    }

    #[test]
    fn references_reach_native_at_original_resolution() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("chart.png");
        let src = RgbImage::from_fn(1112, 1886, |x, y| Rgb([x as u8, y as u8, 42]));
        src.save(&path)?;
        let model = Model {
            id: "qwen".into(),
            family: Family::QwenImage21,
            files: Default::default(),
            missing: vec![],
            preset_lora: None,
        };
        let mut job = Job {
            settings: model.defaults(),
            model,
            prompt: "edit".into(),
            negative: String::new(),
            input: Some(path.clone()),
            refs: vec![path],
            mask: None,
            region: None,
            output: dir.path().join("out.png"),
            adapters: vec![],
            upscale: None,
        };
        (job.settings.width, job.settings.height) = src.dimensions();
        for family in [Family::QwenImage21, Family::Flux3Klein, Family::Ideogram46, Family::MiniMaxH3Image] {
            job.model.family = family;
            for size in [src.dimensions(), (556, 943), (943, 943)] {
                (job.settings.width, job.settings.height) = size;
                let inputs = Inputs::new(&job)?;
                assert_eq!(inputs.rgb.as_ref(), Some(&src));
                assert_eq!(inputs.refs[0], src);
            }
        }
        assert_eq!(fit_size(src.dimensions(), (556, 943), false), (556, 943));
        assert_eq!(fit_size(src.dimensions(), (943, 943), false), (556, 943));
        Ok(())
    }

    #[test]
    fn sdxl_crop_preserves_native_detail_and_exact_exterior() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("source.png");
        let src = RgbImage::from_fn(1024, 1024, |x, y| {
            if (x + y) % 2 == 0 {
                Rgb([32, 128, 180])
            } else {
                Rgb([224, 96, 0])
            }
        });
        src.save(&path)?;
        let model = Model {
            id: "sdxl".into(),
            family: Family::Sdxl,
            files: Default::default(),
            missing: vec![],
            preset_lora: None,
        };
        let mut settings = model.defaults();
        settings.width = 128;
        settings.height = 128;
        let job = Job {
            model,
            settings,
            prompt: "edit".into(),
            negative: String::new(),
            input: Some(path),
            refs: vec![],
            mask: None,
            region: Some([32, 32, 32, 32]),
            output: dir.path().join("out.png"),
            adapters: vec![],
            upscale: None,
        };
        job.validate()?;
        let inputs = Inputs::new(&job)?;
        let (w, h) = inputs.mask.as_ref().unwrap().dimensions();
        assert_eq!((w, h), (1024, 1024));
        let identity = flatten_image(&inputs, inputs.rgb.clone().unwrap().into())?.into_rgb8();
        assert!(
            identity == src,
            "an identity edit must not soften one-pixel native texture"
        );
        let out =
            flatten_image(&inputs, RgbImage::from_pixel(w, h, Rgb([190; 3])).into())?.to_rgb8();
        assert_eq!(out.dimensions(), src.dimensions());
        for (x, y, p) in out.enumerate_pixels() {
            if !(256..512).contains(&x) || !(256..512).contains(&y) {
                assert_eq!(*p, src[(x, y)]);
            }
        }
        assert_eq!(out[(384, 384)].0, [190; 3]);
        Ok(())
    }
}

#[cfg(test)]
mod video_tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn gif_video_preserves_crop_frames_and_loop() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("result.gif");
        let mut pixels = Vec::new();
        for color in [[240, 0, 0], [0, 210, 0], [0, 0, 220], [0, 0, 220]] {
            pixels.extend(RgbImage::from_pixel(48, 32, Rgb(color)).into_raw());
        }
        save_video_centered(&path, "gif", (48, 32), (31, 25), 20, &pixels, None)?;
        let clip = animation::Animation::open(&path, 720)?;
        assert_eq!((clip.info.width, clip.info.height, clip.count), (31, 25, 4));
        assert!((clip.info.duration - 0.2).abs() < 0.001);
        let mut frames = (clip.frames)();
        for channel in [0, 1, 2, 2] {
            assert!(frames.next().unwrap()?.0[(0, 0)][channel] > 190);
        }
        let reader = gif::DecodeOptions::new().read_info(fs::File::open(path)?)?;
        assert_eq!(reader.repeat(), gif::Repeat::Infinite);
        Ok(())
    }

    #[test]
    fn encoder_center_crop_keeps_frame_geometry_and_audio() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("center.mp4");
        let (w, h) = (128u32, 128u32);
        let (ow, oh) = (82u32, 74u32);
        let (x0, y0) = ((w - ow) / 2, (h - oh) / 2); // odd offsets, before 4:2:0
        let frame = RgbImage::from_fn(w, h, |x, y| {
            let inside = (x0..x0 + ow).contains(&x) && (y0..y0 + oh).contains(&y);
            let value = if !inside {
                243
            } else if x < x0 + 24 && y < y0 + 32 {
                177
            } else {
                42
            };
            Rgb([value; 3])
        });
        let video = frame.as_raw().repeat(4);
        let silence = vec![0u8; 24_000 * 4];
        save_video_centered(
            &path,
            "mp4",
            (w, h),
            (ow, oh),
            8,
            &video,
            Some(Sound {
                rate: 48_000,
                channels: 1,
                samples: &silence,
            }),
        )?;
        let probe = Command::new("ffprobe")
            .args([
                "-loglevel",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=codec_type,width,height,avg_frame_rate,nb_read_frames,sample_rate,channels",
                "-of",
                "json",
            ])
            .arg(&path)
            .output()?;
        ensure!(
            probe.status.success(),
            "ffprobe: {}",
            String::from_utf8_lossy(&probe.stderr)
        );
        let info: serde_json::Value = serde_json::from_slice(&probe.stdout)?;
        let streams = info["streams"].as_array().unwrap();
        let v = streams.iter().find(|s| s["codec_type"] == "video").unwrap();
        assert_eq!(
            (v["width"].as_u64(), v["height"].as_u64()),
            (Some(ow as u64), Some(oh as u64))
        );
        assert_eq!(v["nb_read_frames"], "4");
        assert_eq!(v["avg_frame_rate"], "8/1");
        let a = streams.iter().find(|s| s["codec_type"] == "audio").unwrap();
        assert_eq!(a["sample_rate"], "48000");
        assert_eq!(a["channels"], 1);
        let decoded = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&path)
            .args([
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ])
            .output()?;
        ensure!(
            decoded.status.success(),
            "ffmpeg: {}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        let rgb = RgbImage::from_raw(ow, oh, decoded.stdout).unwrap();
        for &(x, y, expected) in &[
            (0, 0, 177),
            (23, 31, 177),
            (24, 32, 42),
            (ow - 1, oh - 1, 42),
        ] {
            assert!(
                rgb[(x, y)][0].abs_diff(expected) <= 10,
                "({x},{y}): {:?}",
                rgb[(x, y)]
            );
        }
        Ok(())
    }

    #[test]
    fn parses_video_metadata_and_handles_missing_fields() {
        let text = "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'coast.mp4':\n  Duration: 00:00:03.20, start: 0.000000, bitrate: 1234 kb/s\n  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709), 832x480 [SAR 1:1 DAR 26:15], 24 fps, 24 tbr, 12288 tbn\n";
        let info = parse_video_info(text).unwrap();
        assert_eq!((info.width, info.height), (832, 480));
        assert_eq!(info.fps, 24.);
        assert!((info.duration - 3.2).abs() < 0.001);

        let fallback = parse_video_info("Stream #0:0: Video: webp, yuv420p, 512x512").unwrap();
        assert_eq!((fallback.fps, fallback.duration), (24., 0.));
        assert!(parse_video_info("Stream #0:0: Audio: aac, 44100 Hz, stereo").is_none());
    }
}
