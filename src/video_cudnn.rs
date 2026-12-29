//! Optional cuDNN x4 inference. Keep the DLL and all CUDA calls on the worker
//! thread. A bounded handoff overlaps CPU Lanczos/pipe writes with inference.
use crate::video_resize::VideoResize;
use anyhow::{Context, Result, ensure};
use libloading::Library;
use std::{
    ffi::{CString, c_char, c_void},
    io::{Read, Write},
    path::Path,
    sync::mpsc,
    thread,
};

type Handle = *mut c_void;
type Create = unsafe extern "C" fn(*const u8, usize, i32, i32, i32) -> Handle;
type CreatePth = unsafe extern "C" fn(*const c_char, i32, i32) -> Handle;
type Run = unsafe extern "C" fn(Handle, *const u8, *mut u8, i32) -> i32;
type Free = unsafe extern "C" fn(Handle);
pub(super) struct Model {
    handle: Handle,
    run: Run,
    free: Free,
    _lib: Library,
    batch: usize,
    stride: usize,
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { (self.free)(self.handle) }
    }
}

fn pixel_budget(free: u64) -> usize {
    // Two full-resolution FP16 feature maps, RRDB scratch, workspace and
    // headroom for the driver, desktop, decoder and encoder.
    let budget = free.saturating_sub((free / 5).max(2 << 30));
    (budget / 5120).min(2_097_151) as usize
}

fn batch_size(pixels: usize, free: u64, requested: Option<usize>) -> usize {
    let limit = pixel_budget(free) / pixels;
    let auto = match pixels {
        0..=32768 => 4,
        32769..=65536 => 2,
        _ => 1,
    };
    requested.unwrap_or(auto).clamp(1, 4).min(limit)
}

impl Model {
    pub(super) fn load(path: &Path, w: u32, h: u32, free: u64) -> Result<Self> {
        let pixels = w as usize * h as usize;
        let requested = std::env::var("IW_ESRGAN_BATCH")
            .ok()
            .and_then(|s| s.parse().ok());
        let batch = batch_size(pixels, free, requested);
        ensure!(batch > 0, "Insufficient cuDNN workspace");
        let model = Self::create(path, w, h, batch, false)?;
        eprintln!("video cuDNN FP16 batch {batch}");
        Ok(model)
    }

    fn create(path: &Path, w: u32, h: u32, batch: usize, transformer: bool) -> Result<Self> {
        let pixels = w as usize * h as usize;
        let lib = crate::upscale::sr_library()?;
        unsafe {
            let run = *lib.get::<Run>(if transformer {
                b"transformer_run\0".as_slice()
            } else {
                b"sr_run\0"
            })?;
            let free = *lib.get::<Free>(if transformer {
                b"transformer_free\0".as_slice()
            } else {
                b"sr_free\0"
            })?;
            let handle = if transformer
                && path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("pth"))
            {
                // Open the archive directly to avoid buffering unselected training weights.
                let create = lib.get::<CreatePth>(b"transformer_create_pth\0")?;
                let path = CString::new(path.to_str().context("Invalid PTH path")?)?;
                create(path.as_ptr(), w as i32, h as i32)
            } else {
                ensure!(
                    path.metadata()?.len() <= (if transformer { 192 } else { 80 }) << 20,
                    "Unsupported weight size"
                );
                let bytes = std::fs::read(path)?;
                let create = lib.get::<Create>(if transformer {
                    b"transformer_create\0".as_slice()
                } else {
                    b"sr_create\0"
                })?;
                create(
                    bytes.as_ptr(),
                    bytes.len(),
                    w as i32,
                    h as i32,
                    batch as i32,
                )
            };
            ensure!(!handle.is_null(), "cuDNN model unavailable");
            Ok(Self {
                handle,
                run,
                free,
                _lib: lib,
                batch,
                stride: pixels * 3,
            })
        }
    }

    // Return any unprocessed input to replay on the original backend.
    pub(super) fn stream(
        &self,
        input: &mut impl Read,
        mut resize: Option<VideoResize>,
    ) -> Result<(u64, Vec<u8>)> {
        let stride = self.stride;
        thread::scope(|scope| {
            let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(0);
            let writer = scope.spawn(move || -> Result<u64> {
                let mut output = std::io::stdout().lock();
                let mut count = 0;
                for batch in rx {
                    for frame in batch.chunks_exact(stride * 16) {
                        if let Some(plan) = resize.as_mut() {
                            output.write_all(plan.resize(frame)?.as_raw())?;
                        } else {
                            output.write_all(frame)?;
                        }
                        output.flush()?;
                        count += 1;
                        eprintln!("frame {count}");
                    }
                }
                Ok(count)
            });
            let mut raw = vec![0; self.batch * stride];
            loop {
                let n = read_batch(input, &mut raw, stride)?;
                if n == 0 {
                    raw.clear();
                    break;
                }
                let mut out = vec![0; n * stride * 16];
                // The native model validates x4 RGB shapes before creation.
                if unsafe { (self.run)(self.handle, raw.as_ptr(), out.as_mut_ptr(), n as i32) } == 0
                {
                    raw.truncate(n * stride);
                    break;
                }
                if tx.send(out).is_err() {
                    break;
                }
            }
            drop(tx);
            let count = writer
                .join()
                .map_err(|_| anyhow::anyhow!("Video writer panicked"))??;
            Ok((count, raw))
        })
    }
}

// Use equally sized windows so all tiles share the same cuDNN model.
// Every interior edge gets at least 64 pixels of surrounding image context.
fn tile_grid(w: u32, h: u32, budget: usize) -> Result<(u32, u32, u32, u32)> {
    ensure!(budget >= 256 * 256, "Insufficient cuDNN workspace");
    let (mut nx, mut ny) = (1, 1);
    loop {
        let tw = (w.div_ceil(nx) + 128).min(w);
        let th = (h.div_ceil(ny) + 128).min(h);
        if tw as usize * th as usize <= budget {
            return Ok((nx, ny, tw, th));
        }
        if tw >= th {
            nx += 1;
        } else {
            ny += 1;
        }
    }
}

pub(super) fn upscale_image(
    path: &Path,
    image: &image::RgbImage,
    scale: f32,
    free: u64,
) -> Result<image::RgbImage> {
    let (w, h) = image.dimensions();
    TiledModel::new(path, w, h, scale, free, false)?.frame(image, true)
}

pub(super) struct TiledModel {
    model: Model,
    input: (u32, u32),
    grid: (u32, u32, u32, u32),
    transformer: bool,
    resize: Option<VideoResize>,
}

impl TiledModel {
    pub(super) fn new(
        path: &Path,
        w: u32,
        h: u32,
        scale: f32,
        free: u64,
        transformer: bool,
    ) -> Result<Self> {
        let native = super::scaled_dimensions(w, h, 4.)?;
        let target = super::scaled_dimensions(w, h, scale)?;
        // FP32 window attention needs a larger workspace than the FP16 CNNs.
        let budget = if transformer {
            (free.saturating_sub(2 << 30) / 36000).clamp(65536, 262144) as usize
        } else {
            pixel_budget(free)
        };
        let mut grid = tile_grid(w, h, budget)?;
        if transformer {
            // Keep window origins aligned even on the last row and column.
            grid.2 -= (32 - (w - grid.2) % 32) % 32;
            grid.3 -= (32 - (h - grid.3) % 32) % 32;
        }
        let (nx, ny, tw, th) = grid;
        let model = Model::create(path, tw, th, 1, transformer)?;
        let resize = if native == target {
            None
        } else {
            Some(VideoResize::new(native.0, native.1, target.0, target.1)?)
        };
        eprintln!(
            "{} {nx}x{ny} tiles",
            if transformer {
                "Transformer FP32"
            } else {
                "image cuDNN FP16"
            }
        );
        Ok(Self {
            model,
            input: (w, h),
            grid,
            transformer,
            resize,
        })
    }

    pub(super) fn frame(
        &mut self,
        image: &image::RgbImage,
        progress: bool,
    ) -> Result<image::RgbImage> {
        use image::{GenericImage, GenericImageView, RgbImage};
        let (w, h) = self.input;
        ensure!(
            image.dimensions() == self.input,
            "Unexpected input dimensions"
        );
        let (nw, nh) = (w * 4, h * 4);
        let (nx, ny, tw, th) = self.grid;
        let model = &self.model;
        let origin = |start: u32, limit: u32| {
            if self.transformer {
                // Rounding the tile size down costs up to 31 context pixels.
                // Center the remaining margin on a multiple of 32.
                (start.saturating_sub(32) / 32 * 32).min(limit)
            } else {
                start.saturating_sub(64).min(limit)
            }
        };
        let mut tile = RgbImage::new(tw * 4, th * 4);
        let mut merged = (nx * ny > 1).then(|| RgbImage::new(nw, nh));
        let mut input = merged.as_ref().map(|_| RgbImage::new(tw, th));
        if progress {
            super::report("tiling", 0, (nx * ny).into());
        }
        for iy in 0..ny {
            let y = iy * h / ny;
            let sy = origin(y, h - th);
            for ix in 0..nx {
                let x = ix * w / nx;
                let sx = origin(x, w - tw);
                let src = if let Some(buf) = &mut input {
                    buf.copy_from(&*image.view(sx, sy, tw, th), 0, 0)?;
                    &*buf
                } else {
                    image
                };
                // Model dimensions are fixed at construction, with packed RGB24
                // input and exactly 16 output pixels per input pixel.
                ensure!(
                    unsafe { (model.run)(model.handle, src.as_ptr(), tile.as_mut_ptr(), 1) } != 0,
                    "Image inference failed"
                );
                if let Some(dst) = &mut merged {
                    let cw = (ix + 1) * w / nx - x;
                    let ch = (iy + 1) * h / ny - y;
                    if self.transformer {
                        blend_tile(dst, &tile, (sx, sy), (x, y), (cw, ch));
                    } else {
                        dst.copy_from(
                            &*tile.view((x - sx) * 4, (y - sy) * 4, cw * 4, ch * 4),
                            x * 4,
                            y * 4,
                        )?;
                    }
                }
                if progress {
                    super::report("tiling", (iy * nx + ix + 1).into(), (nx * ny).into());
                }
            }
        }

        let pixels = merged.unwrap_or(tile);
        if let Some(resize) = &mut self.resize {
            resize.resize(&pixels)
        } else {
            Ok(pixels)
        }
    }
}
// Global pooling and channel attention see different context in adjacent tiles.
// Crossfade over 32 input pixels. The separable weights sum to one even at
// four-tile corners, so the zero-initialized RGB output doubles as accumulator.
fn blend_tile(
    dst: &mut image::RgbImage,
    tile: &image::RgbImage,
    (sx, sy): (u32, u32),
    (x, y): (u32, u32),
    (cw, ch): (u32, u32),
) {
    let (left, top, right, bottom) = (x * 4, y * 4, (x + cw) * 4, (y + ch) * 4);
    const M: u32 = 64;
    let weight = |i: u32, lo: u32, hi: u32, limit: u32| {
        if lo > 0 && i < lo + M {
            i + M - lo
        } else if hi < limit && i + M >= hi {
            hi + M - i
        } else {
            2 * M
        }
    };
    for j in top.saturating_sub(M)..(bottom + M).min(dst.height()) {
        let wy = weight(j, top, bottom, dst.height());
        for i in left.saturating_sub(M)..(right + M).min(dst.width()) {
            let a = wy * weight(i, left, right, dst.width());
            let src = tile.get_pixel(i - sx * 4, j - sy * 4);
            let out = dst.get_pixel_mut(i, j);
            if a == 4 * M * M {
                *out = *src;
                continue;
            }
            for k in 0..3 {
                out[k] =
                    out[k].saturating_add(((src[k] as u32 * a + 2 * M * M) / (4 * M * M)) as u8);
            }
        }
    }
}

fn read_batch(input: &mut impl Read, raw: &mut [u8], stride: usize) -> Result<usize> {
    let mut count = 0;
    for frame in raw.chunks_exact_mut(stride) {
        if input.read(&mut frame[..1])? == 0 {
            break;
        }
        input
            .read_exact(&mut frame[1..])
            .context("Incomplete RGB video frame")?;
        count += 1;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires release iw-sr.dll, cuDNN and IW_SR_MODEL"]
    fn image_tiles_match_one_pass_at_seams() -> Result<()> {
        let path = std::env::var_os("IW_SR_MODEL").context("Set IW_SR_MODEL")?;
        let input = image::RgbImage::from_fn(539, 359, |x, y| {
            image::Rgb([
                (x + y) as u8,
                ((x * 29 + y * 17) % 251) as u8,
                (x ^ y) as u8,
            ])
        });
        let full = upscale_image(path.as_ref(), &input, 1.5, 12 << 30)?;
        let budget = (2 << 30) + 5120 * 100000;
        let (nx, ny, ..) = tile_grid(539, 359, pixel_budget(budget))?;
        assert!(nx > 1 && ny > 1);
        let tiled = upscale_image(path.as_ref(), &input, 1.5, budget)?;
        assert_eq!(full.dimensions(), (809, 539));
        assert_eq!(tiled.dimensions(), full.dimensions());
        let mut diff = 0u64;
        let mut count = 0;
        for (x, y, p) in tiled.enumerate_pixels() {
            if (1..nx).any(|i| x.abs_diff(i * full.width() / nx) <= 8)
                || (1..ny).any(|i| y.abs_diff(i * full.height() / ny) <= 8)
            {
                for (a, b) in p.0.into_iter().zip(full.get_pixel(x, y).0) {
                    diff += u64::from(a.abs_diff(b));
                    count += 1;
                }
            }
        }
        assert!(
            diff < count,
            "Mean RGB difference at seams: {}",
            diff as f64 / count as f64
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires release iw-sr.dll and matching IW_SR_MODEL and IW_SR_PTH weights"]
    fn transformer_pth_matches_safetensors() -> Result<()> {
        let original = std::env::var_os("IW_SR_MODEL").context("Set IW_SR_MODEL")?;
        let pth = std::env::var_os("IW_SR_PTH").context("Set IW_SR_PTH")?;
        let arch = crate::upscaler_architecture(original.as_ref());
        assert!(matches!(arch, Some(("dat" | "hat", false))));
        assert_eq!(crate::upscaler_architecture(pth.as_ref()), arch);
        let input = image::RgbImage::from_fn(73, 51, |x, y| {
            image::Rgb([(x * 3) as u8, (y * 5) as u8, (x ^ y) as u8])
        });
        let render = |path: &Path| -> Result<_> {
            TiledModel::new(path, 73, 51, 4., 8 << 30, true)?.frame(&input, false)
        };
        let reference = render(original.as_ref())?;
        assert_eq!(reference.dimensions(), (292, 204));
        assert_eq!(render(pth.as_ref())?, reference);
        Ok(())
    }

    #[test]
    fn transformer_tile_blending_covers_edges_and_corners() {
        use image::{Rgb, RgbImage};
        let mut dst = RgbImage::new(512, 512);
        let tile = RgbImage::from_pixel(384, 384, Rgb([32, 128, 224]));
        for y in [0, 64] {
            for x in [0, 64] {
                blend_tile(&mut dst, &tile, (x / 2, y / 2), (x, y), (64, 64));
            }
        }
        for pixel in dst.pixels() {
            for (value, expected) in pixel.0.into_iter().zip([32, 128, 224]) {
                assert!(value.abs_diff(expected) <= 2);
            }
        }
    }

    #[test]
    fn image_tiles_cover_edges_and_respect_budget() -> Result<()> {
        for (w, h) in [
            (1, 1),
            (1280, 720),
            (2048, 2048),
            (257, 2049),
            (4095, 513),
            (16384, 128),
        ] {
            for budget in [65536, 1048576, 2097151] {
                let (nx, ny, tw, th) = tile_grid(w, h, budget)?;
                assert!(tw as usize * th as usize <= budget);
                for (n, len, tile) in [(nx, w, tw), (ny, h, th)] {
                    for i in 0..n {
                        let x = i * len / n;
                        let end = (i + 1) * len / n;
                        let origin = x.saturating_sub(64).min(len - tile);
                        assert!(origin <= x && origin + tile >= end);
                        assert!(origin == 0 || x - origin >= 64);
                        assert!(origin + tile == len || origin + tile - end >= 64);
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    fn batches_bound_memory_and_preserve_tail() -> Result<()> {
        assert_eq!(batch_size(160 * 90, 28 << 30, None), 4);
        assert_eq!(batch_size(640 * 360, 28 << 30, None), 1);
        assert_eq!(batch_size(1920 * 1080, 28 << 30, Some(4)), 1);
        assert_eq!(batch_size(1920 * 1080, 8 << 30, None), 0);
        let mut buf = [0; 12];
        let mut data = &[1, 2, 3, 4, 5, 6][..];
        assert_eq!(read_batch(&mut data, &mut buf, 3)?, 2);
        assert_eq!(&buf[..6], &[1, 2, 3, 4, 5, 6]);
        assert_eq!(read_batch(&mut data, &mut buf, 3)?, 0);
        assert!(read_batch(&mut &[1, 2][..], &mut buf, 3).is_err());
        Ok(())
    }
}
