use crate::media;
use anyhow::{Context, Result, ensure};
use std::{
    fs::File,
    io::{BufReader, Read},
    os::windows::process::CommandExt,
    path::Path,
    process::Command,
};

fn is_gif(path: &Path) -> bool {
    path.extension()
        .is_some_and(|x| x.eq_ignore_ascii_case("gif"))
}

// Skip compressed pixels when checking for a second frame or reading timings.
fn gif_metadata(path: &Path) -> Result<gif::Decoder<BufReader<File>>> {
    let mut options = gif::DecodeOptions::new();
    options.skip_frame_decoding(true);
    Ok(options.read_info(BufReader::new(File::open(path)?))?)
}

pub fn animated(path: &Path) -> bool {
    if is_gif(path) {
        return gif_metadata(path).is_ok_and(|mut reader| {
            matches!(reader.next_frame_info(), Ok(Some(_)))
                && matches!(reader.next_frame_info(), Ok(Some(_)))
        });
    }
    let webp = path
        .extension()
        .is_some_and(|x| x.eq_ignore_ascii_case("webp"));
    if !webp && !media::is_avif(path) {
        return false;
    }
    let mut header = [0; 21];
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    if file.read_exact(&mut header[..16]).is_err() {
        return false;
    }
    if webp {
        return &header[..4] == b"RIFF"
            && &header[8..16] == b"WEBPVP8X"
            && file.read_exact(&mut header[16..]).is_ok()
            && header[20] & 2 != 0;
    }
    // AVIF sequences advertise avis as the major or a compatible brand.
    if &header[4..8] != b"ftyp" {
        return false;
    }
    if &header[8..12] == b"avis" {
        return true;
    }
    let len = u32::from_be_bytes(header[..4].try_into().unwrap());
    let mut brand = [0; 4];
    (16..len.min(4096))
        .step_by(4)
        .any(|_| file.read_exact(&mut brand).is_ok() && &brand == b"avis")
}

pub type Frames = Box<dyn Iterator<Item = Result<(image::RgbaImage, f32)>>>;

pub struct Animation {
    pub info: media::VideoInfo,
    pub(crate) color: Result<media::video_color::SdrColor>,
    pub count: usize,
    // Construct the non-Send GIF iterator on the thread consuming it.
    pub frames: Box<dyn FnOnce() -> Frames + Send>,
    pub(crate) delays: Option<std::sync::Arc<[f32]>>,
}

impl Animation {
    pub fn frame_at(self, start: f32, index: u64) -> Result<image::RgbaImage> {
        let mut end = 0.;
        let mut skip = (index % self.count as u64) as usize;
        for frame in (self.frames)().take(self.count) {
            let (pixels, delay) = frame?;
            end += delay;
            if end > start {
                if skip == 0 {
                    return Ok(pixels);
                }
                skip -= 1;
            }
        }
        anyhow::bail!("Missing animation frame")
    }

    pub fn open(path: &Path, max_side: u32) -> Result<Self> {
        if is_gif(path) {
            return Self::gif(path, max_side);
        }
        if media::is_avif(path) {
            return Self::avif(path, max_side);
        }
        let mut decoder = image_webp::WebPDecoder::new(BufReader::new(File::open(path)?))?;
        let (width, height) = decoder.dimensions();
        let count = decoder.num_frames();
        let duration = decoder.loop_duration() as f32 / 1000.;
        ensure!(
            decoder.is_animated()
                && count > 0
                && u64::from(width) * u64::from(height) <= 64 * 1024 * 1024,
            "Invalid WebP canvas"
        );
        let info = media::VideoInfo {
            width,
            height,
            fps: count as f32 / duration.max(0.001),
            duration,
        };
        let len = decoder
            .output_buffer_size()
            .context("Invalid WebP buffer")?;
        let frames = (0..count).cycle().map(move |i| {
            if i == 0 {
                decoder.reset_animation();
            }
            let mut buf = vec![0; len];
            let delay = decoder.read_frame(&mut buf)?;
            let frame = if decoder.has_alpha() {
                image::DynamicImage::ImageRgba8(
                    image::RgbaImage::from_raw(width, height, buf).unwrap(),
                )
            } else {
                image::DynamicImage::ImageRgb8(
                    image::RgbImage::from_raw(width, height, buf).unwrap(),
                )
            };
            let frame = if width.max(height) > max_side {
                frame.thumbnail(max_side, max_side)
            } else {
                frame
            };
            Ok((frame.into_rgba8(), delay.max(1) as f32 / 1000.))
        });
        Ok(Self {
            info,
            color: Ok(media::video_color::SdrColor::bt709()),
            count: count as usize,
            delays: None,
            frames: Box::new(move || Box::new(frames)),
        })
    }

    fn gif(path: &Path, max_side: u32) -> Result<Self> {
        use image::{AnimationDecoder, ImageDecoder, codecs::gif::GifDecoder};
        let mut metadata = gif_metadata(path)?;
        let (width, height) = (u32::from(metadata.width()), u32::from(metadata.height()));
        let mut delays = Vec::new();
        while let Some(frame) = metadata.next_frame_info()? {
            // At 60 fps, GIF alternates between one and two centiseconds.
            // Only substitute a delay when none was specified.
            delays.push(if frame.delay == 0 {
                0.1
            } else {
                f32::from(frame.delay) / 100.
            });
        }
        let count = delays.len();
        ensure!(count > 1, "Missing GIF animation frames");
        let duration = delays.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
        let info = media::VideoInfo {
            width,
            height,
            fps: count as f32 / duration,
            duration,
        };
        let path = path.to_owned();
        let timing: std::sync::Arc<[f32]> = delays.into();
        let delays = timing.clone();
        let frames = move || -> Frames {
            let mut decoded = None;
            // The image decoder composites partial frames and applies GIF disposal rules.
            let frames = (0..count).cycle().map(move |i| {
                if i == 0 {
                    let mut decoder = GifDecoder::new(BufReader::new(File::open(&path)?))?;
                    decoder.set_limits(image::Limits::default())?;
                    decoded = Some(decoder.into_frames());
                }
                let frame = decoded
                    .as_mut()
                    .and_then(Iterator::next)
                    .context("Incomplete GIF sequence")??;
                let pixels = frame.into_buffer();
                let pixels = if width.max(height) > max_side {
                    image::DynamicImage::ImageRgba8(pixels)
                        .thumbnail(max_side, max_side)
                        .into_rgba8()
                } else {
                    pixels
                };
                Ok((pixels, delays[i]))
            });
            Box::new(frames)
        };
        Ok(Self {
            info,
            color: Ok(media::video_color::SdrColor::bt709()),
            count,
            delays: Some(timing),
            frames: Box::new(frames),
        })
    }

    fn avif(path: &Path, max_side: u32) -> Result<Self> {
        // Newer FFmpeg builds expose the standalone cover before the timed track.
        let output = Command::new("ffprobe")
            .creation_flags(0x08000000)
            .args([
                "-v",
                "error",
                "-select_streams",
                "v",
                "-show_entries",
                "stream=index,width,height,color_space,color_primaries,color_transfer:packet=stream_index,duration_time",
                "-of",
                "json",
            ])
            .arg(path)
            .output()
            .context("AVIF animation requires ffprobe on PATH")?;
        ensure!(
            output.status.success(),
            "ffprobe: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let json: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        let packets = json["packets"].as_array().context("Missing AVIF packets")?;
        let track = json["streams"]
            .as_array()
            .context("Missing AVIF streams")?
            .iter()
            .find(|s| {
                packets
                    .iter()
                    .filter(|p| p["stream_index"] == s["index"])
                    .nth(1)
                    .is_some()
            })
            .context("Missing AVIF animation track")?;
        let index = track["index"]
            .as_u64()
            .context("Missing AVIF track index")?;
        let delays: Vec<f32> = packets
            .iter()
            .filter(|p| p["stream_index"] == index)
            .map(|p| {
                p["duration_time"]
                    .as_str()
                    .and_then(|s| s.parse::<f32>().ok())
                    .filter(|v| v.is_finite() && *v > 0.)
                    .unwrap_or(1. / 24.)
            })
            .collect();
        let duration = delays.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
        let info = media::VideoInfo {
            width: track["width"].as_u64().context("Missing width")? as u32,
            height: track["height"].as_u64().context("Missing height")? as u32,
            fps: delays.len() as f32 / duration,
            duration,
        };
        ensure!(
            (1..=16384).contains(&info.width) && (1..=16384).contains(&info.height),
            "Invalid AVIF dimensions"
        );
        let mut stream = media::VideoStream::open_track(path, &info, max_side, 0., Some(index))?;
        let mut buf = vec![0; stream.width as usize * stream.height as usize * 3];
        let count = delays.len();
        let timing: std::sync::Arc<[f32]> = delays.into();
        let delays = timing.clone();
        let frames = (0..count).cycle().map(move |i| {
            let delay = delays[i];
            ensure!(stream.read_frame(&mut buf)?, "Incomplete AVIF sequence");
            let mut frame = image::RgbaImage::new(stream.width, stream.height);
            for (pixel, rgb) in frame.pixels_mut().zip(buf.chunks_exact(3)) {
                pixel.0 = [rgb[0], rgb[1], rgb[2], 255];
            }
            Ok((frame, delay))
        });
        Ok(Self {
            delays: Some(timing),
            color: media::video_color::SdrColor::from_stream(track),
            info,
            count,
            frames: Box::new(move || Box::new(frames)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn animated_inputs_supply_reference_and_endpoints() -> Result<()> {
        use std::sync::atomic::AtomicBool;
        let dir = tempfile::tempdir()?;
        let cancel = AtomicBool::new(false);
        for extension in ["gif", "webp", "avif"] {
            let path = dir.path().join(format!("source.{extension}"));
            for count in [1, 10] {
                assert!(
                    Command::new("ffmpeg")
                        .creation_flags(0x08000000)
                        .args([
                            "-v",
                            "error",
                            "-y",
                            "-f",
                            "lavfi",
                            "-i",
                            "testsrc2=size=96x64:rate=10",
                            "-frames:v",
                            &count.to_string()
                        ])
                        .arg(&path)
                        .status()?
                        .success()
                );
                assert_eq!(crate::film::is_video(&path), count > 1, "{extension}");
            }
            let info = media::video_info(&path)?;
            assert!((info.duration - 1.).abs() < 0.01, "{extension} {info:?}");
            let first = media::ffmpeg_frame(&path)?.into_rgb8();
            let last = dir.path().join(format!("{extension}.png"));
            crate::film::capture_last_frame(&path, &last, &cancel)?;
            let last = image::open(last)?.into_rgb8();
            assert_ne!(first.as_raw(), last.as_raw());
            let clip = media::ReferenceVideo::decode(&path, 25, &cancel)?;
            assert_eq!((clip.width, clip.height), (96, 64));
            assert_eq!(clip.pixels.len(), 22 * first.len());
            assert!(clip.pixels.starts_with(first.as_raw()));
            assert!(clip.pixels.ends_with(last.as_raw()));
            assert!(clip.audio.is_none());
        }
        Ok(())
    }

    #[test]
    fn gif_still_and_variable_delays() -> Result<()> {
        use image::{Delay, Frame, Rgba, RgbaImage, codecs::gif::GifEncoder};
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("preview.GIF");
        let red = RgbaImage::from_pixel(16, 16, Rgba([255, 0, 0, 255]));
        let blue = RgbaImage::from_pixel(16, 16, Rgba([0, 0, 255, 255]));
        red.save(&path)?;
        assert!(!animated(&path));
        {
            let mut encoder = GifEncoder::new(File::create(&path)?);
            for (pixels, ms) in [(red.clone(), 10), (blue.clone(), 180)] {
                encoder.encode_frame(Frame::from_parts(
                    pixels,
                    0,
                    0,
                    Delay::from_numer_denom_ms(ms, 1),
                ))?;
            }
        }
        assert!(animated(&path));
        assert_eq!(media::load_image(&path)?.into_rgba8(), red);
        let animation = Animation::open(&path, 720)?;
        assert_eq!(animation.count, 2);
        let mut frames = (animation.frames)();
        for expected in [(red.clone(), 0.01), (blue, 0.18), (red, 0.01)] {
            assert_eq!(frames.next().unwrap()?, expected);
        }
        Ok(())
    }
}
