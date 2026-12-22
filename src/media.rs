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
            // Soft edge: blend ramps across the rectangle border so edits meet the original.
            let feather = (a.min(b) / 6).clamp(4, 48) as f32;
            let (cx, cy) = (x as f32 + a as f32 * 0.5, y as f32 + b as f32 * 0.5);
            let (hw, hh) = (a as f32 * 0.5, b as f32 * 0.5);
            Some(GrayImage::from_fn(w, h, |i, k| {
                let qx = (i as f32 + 0.5 - cx).abs() - hw;
                let qy = (k as f32 + 0.5 - cy).abs() - hh;
                let sd =
                    (qx.max(0.).powi(2) + qy.max(0.).powi(2)).sqrt() + qx.max(qy).min(0.);
                let t = (0.5 - sd / (2. * feather)).clamp(0., 1.);
                let alpha = t * t * (3. - 2. * t);
                image::Luma([(alpha * 255.).round() as u8])
            }))
        } else {
            None
        };
        if let Some(m) = &mask {
            ensure!(m.iter().any(|v| *v != 0), "빈 마스크입니다")
        }
        Ok(Self { rgb, mask })
    }
    pub fn blend(&self, out: &mut RgbImage) -> Result<()> {
        if let (Some(src), Some(mask)) = (&self.rgb, &self.mask) {
            ensure!(
                src.dimensions() == out.dimensions() && src.dimensions() == mask.dimensions(),
                "출력과 마스크 크기가 다릅니다"
            );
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
        inputs.blend(&mut rgb)?;
        return Ok(rgb.into());
    }
    Ok(pixels)
}
pub fn save_image(
    path: &Path,
    format: &str,
    pixels: impl Into<image::DynamicImage>,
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
