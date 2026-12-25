use image::{ImageEncoder, Rgb, RgbImage};
use std::{fs::File, path::Path};

pub fn quadrants() -> RgbImage {
    RgbImage::from_fn(160, 96, |x, y| {
        Rgb(match (x < 80, y < 48) {
            (true, true) => [220, 30, 20],
            (false, true) => [25, 210, 30],
            (true, false) => [20, 40, 220],
            (false, false) => [220, 200, 20],
        })
    })
}

pub fn write(path: &Path, pixels: &RgbImage, orientation: u8) -> anyhow::Result<()> {
    // A little-endian TIFF header followed by one IFD entry (EXIF tag 0x0112).
    let exif = vec![
        b'I',
        b'I',
        42,
        0,
        8,
        0,
        0,
        0,
        1,
        0,
        0x12,
        1,
        3,
        0,
        1,
        0,
        0,
        0,
        orientation,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let file = File::create(path)?;
    let (w, h) = pixels.dimensions();
    let color = image::ExtendedColorType::Rgb8;
    match path.extension().and_then(|ext| ext.to_str()) {
        Some("jpg") => {
            let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(file, 96);
            encoder.set_exif_metadata(exif)?;
            encoder.write_image(pixels.as_raw(), w, h, color)?;
        }
        Some("webp") => {
            let mut encoder = image::codecs::webp::WebPEncoder::new_lossless(file);
            encoder.set_exif_metadata(exif)?;
            encoder.write_image(pixels.as_raw(), w, h, color)?;
        }
        Some("png") => {
            let mut encoder = image::codecs::png::PngEncoder::new(file);
            encoder.set_exif_metadata(exif)?;
            encoder.write_image(pixels.as_raw(), w, h, color)?;
        }
        _ => anyhow::bail!("unknown fixture image format"),
    }
    Ok(())
}
