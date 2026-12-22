use crate::*;
use image::{GrayImage, RgbImage, imageops::FilterType};
use std::{
    io::{BufWriter, Write},
    os::windows::process::CommandExt,
    process::{Command, Stdio},
};
pub struct Inputs {
    pub rgb: Option<RgbImage>,
    pub mask: Option<GrayImage>,
    region: Option<[u32; 4]>,
}
impl Inputs {
    pub fn new(j: &Job) -> Result<Self> {
        let (w, h) = (j.settings.width, j.settings.height);
        let rgb = if let Some(p) = &j.input {
            Some(
                image::open(p)?
                    .resize_exact(w, h, FilterType::Lanczos3)
                    .into_rgb8(),
            )
        } else {
            None
        };
        let mask = if let Some(p) = &j.mask {
            Some(
                image::open(p)?
                    .resize_exact(w, h, FilterType::Nearest)
                    .into_luma8(),
            )
        } else if let Some([x, y, a, b]) = j.region {
            ensure!(
                a > 0 && b > 0 && x.saturating_add(a) <= w && y.saturating_add(b) <= h,
                "영역 범위를 확인하세요"
            );
            Some(region_mask(w, h, [x, y, a, b]))
        } else {
            None
        };
        if let Some(m) = &mask {
            ensure!(m.iter().any(|v| *v != 0), "빈 마스크입니다")
        }
        Ok(Self {
            rgb,
            mask,
            region: j.region,
        })
    }
    pub fn blend(&self, out: &mut RgbImage) -> Result<()> {
        if let (Some(src), Some(mask)) = (&self.rgb, &self.mask) {
            ensure!(
                src.dimensions() == out.dimensions() && src.dimensions() == mask.dimensions(),
                "출력과 마스크 크기가 다릅니다"
            );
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
pub(crate) fn edit_prompt(j: &Job) -> std::borrow::Cow<'_, str> {
    let (w, h) = (j.settings.width, j.settings.height);
    let Some([x, y, a, b]) = j.region else {
        return (&j.prompt).into();
    };
    if !j.model.reference() || (a, b) == (w, h) {
        return (&j.prompt).into();
    }
    let percent = |v: u32, total: u32| 100.0 * v as f32 / total as f32;
    format!("{}\nEdit only the area from {:.1}% to {:.1}% across from the left and {:.1}% to {:.1}% down from the top. Keep the framing and surroundings unchanged. Match the surrounding lighting, perspective and texture. Continue edges naturally.",
        j.prompt, percent(x,w), percent(x+a,w), percent(y,h), percent(y+b,h)).into()
}

// Estimate local colour drift from unchanged pixels immediately outside each side.
// Reject large differences (moved objects) and taper the correction into the edit.
fn blend_region(src: &RgbImage, out: &mut RgbImage, [x, y, w, h]: [u32; 4]) {
    let (width, height) = src.dimensions();
    let (right, bottom) = (x + w, y + h);
    if (w, h) == (width, height) {
        return;
    }
    // Keep the seam tight: a wide ramp visibly fades generated detail near the border.
    let feather = (w.min(h) / 16).clamp(2, 12);
    // Only sample outside the rectangle, before those pixels are restored.
    if feather >= 2 {
        for j in y..bottom {
            for i in x..right {
                let sides = [
                    (i - x, x > 0, -1, 0),
                    (right - 1 - i, right < width, 1, 0),
                    (j - y, y > 0, 0, -1),
                    (bottom - 1 - j, bottom < height, 0, 1),
                ];
                let mut alpha = 1.0_f32;
                let mut delta = [0.0; 3];
                let mut weight = 0.0;
                for (distance, active, dx, dy) in sides {
                    if !active || distance >= feather {
                        continue;
                    }
                    let t = (distance as f32 + 0.5) / feather as f32;
                    let fade = t * t * (3.0 - 2.0 * t);
                    alpha *= fade;
                    let radius = feather as i32 / 2;
                    for k in -2..=2 {
                        let offset = k * radius / 2;
                        let step = distance as i32 + 1;
                        let u = i
                            .saturating_add_signed(dx * step + dy * offset)
                            .min(width - 1);
                        let v = j
                            .saturating_add_signed(dy * step + dx * offset)
                            .min(height - 1);
                        let a = src.get_pixel(u, v);
                        let b = out.get_pixel(u, v);
                        weight += 1.0 - fade;
                        if (0..3).all(|c| a[c].abs_diff(b[c]) <= 40) {
                            for c in 0..3 {
                                delta[c] += (1.0 - fade) * (a[c] as f32 - b[c] as f32);
                            }
                        }
                    }
                }
                if weight > 0.0 {
                    let dst = out.get_pixel_mut(i, j);
                    let orig = src.get_pixel(i, j);
                    for c in 0..3 {
                        let corrected = dst[c] as f32 + (1.0 - alpha) * delta[c] / weight;
                        dst[c] = (orig[c] as f32 * (1.0 - alpha) + corrected * alpha).round() as u8;
                    }
                }
            }
        }
    }
    for (j, (dst, orig)) in out.rows_mut().zip(src.rows()).enumerate() {
        for (i, (d, s)) in dst.zip(orig).enumerate() {
            if !(y..bottom).contains(&(j as u32)) || !(x..right).contains(&(i as u32)) {
                *d = *s;
            }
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
    if inputs.mask.is_some() {
        let mut rgb = pixels.into_rgb8();
        if let Some(src) = &inputs.rgb {
            // SDXL/UNet models round the init canvas up to a multiple of 64, so
            // align the generated size to the input before compositing the edit.
            if rgb.dimensions() != src.dimensions() {
                rgb = image::imageops::resize(
                    &rgb,
                    src.width(),
                    src.height(),
                    FilterType::Lanczos3,
                );
            }
        }
        inputs.blend(&mut rgb)?;
        return Ok(rgb.into());
    }
    Ok(pixels)
}
pub fn save_image(path: &Path, format: &str, pixels: impl Into<image::DynamicImage>) -> Result<()> {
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
    tmp.persist_noclobber(path)?;
    Ok(())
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
            .output()?;
        ensure!(decoded.status.success(), "영상 미리보기 실패");
        image::load_from_memory(&decoded.stdout)?
    };
    Ok(frame.thumbnail(1280, 720).into_rgba8())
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
    ensure!(
        fps > 0
            && w > 0
            && h > 0
            && !bytes.is_empty()
            && bytes.len().is_multiple_of(w as usize * h as usize * 3),
        "비디오 크기 오류"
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
    cmd.args(match format {
        "mp4" => &[
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ][..],
        "avif" => &[
            "-c:v",
            "libaom-av1",
            "-cpu-used",
            "7",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "avif",
        ],
        "webp" => &["-c:v", "libwebp_anim", "-quality", "90", "-loop", "0"],
        _ => bail!("unknown format"),
    });
    let mut child = cmd
        .arg(tmp.path())
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .context("FFmpeg가 PATH에 필요합니다")?;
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
    fn smooths_local_cast_without_changing_center_or_exterior() {
        let src = RgbImage::from_pixel(96, 96, Rgb([100; 3]));
        let mut out = RgbImage::from_pixel(96, 96, Rgb([132, 68, 100]));
        blend_region(&src, &mut out, [12, 12, 72, 72]);
        for (x, y, p) in out.enumerate_pixels() {
            if !(12..84).contains(&x) || !(12..84).contains(&y) {
                assert_eq!(*p, src[(x, y)]);
            }
        }
        // The ramp stays a few pixels wide so generated detail survives near the edge.
        for (edge, inner) in [
            ((12, 48), (16, 48)),
            ((83, 48), (79, 48)),
            ((48, 12), (48, 16)),
            ((48, 83), (48, 79)),
        ] {
            assert_eq!(out[inner].0, [132, 68, 100]);
            let [r, g, b] = out[edge].0;
            assert!((95..106).contains(&r) && (94..105).contains(&g));
            assert_eq!(b, 100);
        }
        assert_eq!(out[(48, 48)].0, [132, 68, 100]);
    }

    #[test]
    fn only_feathers_sides_with_neighbors() {
        let src = RgbImage::new(64, 64);
        let edited = RgbImage::from_pixel(64, 64, Rgb([220; 3]));
        let mut out = edited.clone();
        blend_region(&src, &mut out, [0, 0, 64, 64]);
        assert_eq!(out, edited);
        blend_region(&src, &mut out, [0, 0, 48, 48]);
        assert_eq!(out[(0, 0)], edited[(0, 0)]);
        assert!(out[(47, 20)][0] < out[(46, 20)][0]);
        assert!(out[(46, 20)][0] < out[(45, 20)][0]);
        assert!(out[(45, 20)][0] < out[(44, 20)][0]);
        assert_eq!(out[(44, 20)][0], 220);
        assert_eq!(out[(48, 20)], src[(48, 20)]);
    }

    #[test]
    fn sampler_mask_leaves_room_around_the_selection() {
        let mask = region_mask(64, 64, [20, 20, 16, 16]);
        for (x, y, p) in mask.enumerate_pixels() {
            let inside = (12..44).contains(&x) && (12..44).contains(&y);
            assert_eq!(p[0] == 255, inside, "mask at {x},{y}");
        }
        let full = region_mask(64, 64, [0, 0, 64, 64]);
        assert!(full.iter().all(|v| *v == 255));
    }

    #[test]
    fn aligns_larger_engine_output_to_the_input_canvas() -> Result<()> {
        let src = RgbImage::from_pixel(64, 64, Rgb([20, 30, 40]));
        let inputs = Inputs {
            rgb: Some(src.clone()),
            mask: Some(GrayImage::from_pixel(64, 64, image::Luma([255]))),
            region: Some([16, 16, 32, 32]),
        };
        let out = flatten_image(&inputs, RgbImage::from_pixel(128, 128, Rgb([220; 3])).into())?
            .to_rgb8();
        assert_eq!(out.dimensions(), (64, 64));
        assert_eq!(out[(4, 4)], src[(4, 4)]);
        assert_eq!(out[(32, 32)].0, [220; 3]);
        Ok(())
    }
}
