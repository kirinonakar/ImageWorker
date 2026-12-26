use super::*;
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

pub(in crate::studio) fn animated(path: &Path) -> bool {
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

pub(super) struct Animation {
    pub info: media::VideoInfo,
    count: usize,
    frames: Box<dyn Iterator<Item = Result<(image::RgbaImage, f32)>>>,
}

impl Animation {
    pub fn open(path: &Path) -> Result<Self> {
        if is_gif(path) {
            return Self::gif(path);
        }
        if media::is_avif(path) {
            return Self::avif(path);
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
            let frame = if width.max(height) > PLAY_MAX {
                frame.thumbnail(PLAY_MAX, PLAY_MAX)
            } else {
                frame
            };
            Ok((frame.into_rgba8(), delay.max(1) as f32 / 1000.))
        });
        Ok(Self {
            info,
            count: count as usize,
            frames: Box::new(frames),
        })
    }

    fn gif(path: &Path) -> Result<Self> {
        use image::{AnimationDecoder, ImageDecoder, codecs::gif::GifDecoder};
        let mut metadata = gif_metadata(path)?;
        let (width, height) = (u32::from(metadata.width()), u32::from(metadata.height()));
        let mut delays = Vec::new();
        while let Some(frame) = metadata.next_frame_info()? {
            // GIF stores centiseconds. Treat missing/very short delays like browsers.
            delays.push(if frame.delay < 2 {
                0.1
            } else {
                f32::from(frame.delay) / 100.
            });
        }
        let count = delays.len();
        ensure!(count > 1, "Missing GIF animation frames");
        let duration = delays.iter().sum::<f32>();
        let info = media::VideoInfo {
            width,
            height,
            fps: count as f32 / duration,
            duration,
        };
        let path = path.to_owned();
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
            let pixels = if width.max(height) > PLAY_MAX {
                image::DynamicImage::ImageRgba8(pixels)
                    .thumbnail(PLAY_MAX, PLAY_MAX)
                    .into_rgba8()
            } else {
                pixels
            };
            Ok((pixels, delays[i]))
        });
        Ok(Self {
            info,
            count,
            frames: Box::new(frames),
        })
    }

    fn avif(path: &Path) -> Result<Self> {
        // Newer FFmpeg builds expose the standalone cover before the timed track.
        let output = Command::new("ffprobe")
            .creation_flags(0x08000000)
            .args([
                "-v",
                "error",
                "-select_streams",
                "v",
                "-show_entries",
                "stream=index,width,height:packet=stream_index,duration_time",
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
        let duration = delays.iter().sum::<f32>();
        let info = media::VideoInfo {
            width: track["width"].as_u64().context("Missing width")? as u32,
            height: track["height"].as_u64().context("Missing height")? as u32,
            fps: delays.len() as f32 / duration,
            duration,
        };
        let mut stream = media::VideoStream::open_track(path, &info, PLAY_MAX, 0., Some(index))?;
        let mut buf = vec![0; stream.width as usize * stream.height as usize * 3];
        let count = delays.len();
        let frames = delays.into_iter().cycle().map(move |delay| {
            ensure!(stream.read_frame(&mut buf)?, "Incomplete AVIF sequence");
            let mut frame = image::RgbaImage::new(stream.width, stream.height);
            for (pixel, rgb) in frame.pixels_mut().zip(buf.chunks_exact(3)) {
                pixel.0 = [rgb[0], rgb[1], rgb[2], 255];
            }
            Ok((frame, delay))
        });
        Ok(Self {
            info,
            count,
            frames: Box::new(frames),
        })
    }

    pub fn stream(self, start: f32, tx: &Sender<PlaybackFrame>) -> Result<()> {
        let mut end = 0.;
        let mut start = start;
        for (i, frame) in self.frames.enumerate() {
            let restart = i != 0 && i % self.count == 0;
            if restart {
                end = 0.;
                start = 0.;
            }
            if tx.is_closed() {
                break;
            }
            let (mut pixels, delay) = frame?;
            end += delay;
            if end <= start {
                continue;
            }
            for p in pixels.pixels_mut() {
                p.0.swap(0, 2);
            }
            if tx
                .send_blocking(PlaybackFrame {
                    pixels,
                    restart,
                    delay: delay.min(end - start),
                    end,
                })
                .is_err()
            {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[core::prelude::v1::test]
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
            for (pixels, ms) in [(red.clone(), 40), (blue.clone(), 180)] {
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
        let mut animation = Animation::open(&path)?;
        assert_eq!(animation.count, 2);
        for expected in [(red.clone(), 0.04), (blue, 0.18), (red, 0.04)] {
            assert_eq!(animation.frames.next().unwrap()?, expected);
        }
        Ok(())
    }

    #[core::prelude::v1::test]
    fn animated_and_static_previews() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for ext in ["WEBP", "AVIF"] {
            let path = dir.path().join(format!("preview.{ext}"));
            for count in ["1", "8"] {
                let status = Command::new("ffmpeg")
                    .creation_flags(0x08000000)
                    .args([
                        "-v",
                        "error",
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        "testsrc2=size=96x64:rate=8",
                        "-frames:v",
                        count,
                    ])
                    .arg(&path)
                    .status()?;
                assert!(status.success());
                assert_eq!(animated(&path), count == "8");
            }
            let animation = Animation::open(&path)?;
            assert_eq!(animation.count, 8);
            assert!((animation.info.duration - 1.).abs() < 0.001);
            let (tx, rx) = async_channel::bounded(2);
            thread::scope(|scope| -> Result<()> {
                let worker = scope.spawn(move || Animation::open(&path)?.stream(0.0625, &tx));
                let first = rx.recv_blocking()?;
                assert!((first.delay - 0.0625).abs() < 0.001);
                assert!(!first.restart);
                let second = rx.recv_blocking()?;
                assert_ne!(first.pixels, second.pixels);
                for _ in 2..8 {
                    assert!(!rx.recv_blocking()?.restart);
                }
                let again = rx.recv_blocking()?;
                assert!(again.restart);
                assert_eq!(first.pixels, again.pixels);
                drop(rx);
                worker.join().unwrap()
            })?;
        }
        Ok(())
    }
}
