//! Lanczos3 for sequences of packed RGB frames with fixed dimensions.
//! Matches imageops::resize's pixel centers, edge normalization, f32 sampling
//! order (vertical then horizontal) and final u8 rounding. Cache both kernels
//! for the entire video and keep only one intermediate RGB row per CPU worker.

use anyhow::{Result, ensure};
use image::RgbImage;
use std::thread;

struct Tap {
    first: usize,
    weights: std::ops::Range<usize>,
}

struct Axis {
    taps: Vec<Tap>,
    coefficients: Vec<f32>,
}

impl Axis {
    fn new(input: u32, output: u32) -> Self {
        let ratio = input as f32 / output as f32;
        let scale = ratio.max(1.);
        let support = 3. * scale;
        let mut taps = Vec::with_capacity(output as usize);
        let mut coefficients = Vec::new();
        for i in 0..output {
            let center = (i as f32 + 0.5) * ratio;
            let first = ((center - support).floor() as i64).clamp(0, i64::from(input) - 1) as u32;
            let end = ((center + support).ceil() as i64)
                .clamp(i64::from(first) + 1, i64::from(input)) as u32;
            let center = center - 0.5;
            let start = coefficients.len();
            let mut sum = 0.;
            for j in first..end {
                let x = (j as f32 - center) / scale;
                let weight = if x.abs() < 3. {
                    sinc(x) * sinc(x / 3.)
                } else {
                    0.
                };
                coefficients.push(weight);
                sum += weight;
            }
            for w in &mut coefficients[start..] {
                *w /= sum;
            }
            taps.push(Tap {
                first: first as usize,
                weights: start..coefficients.len(),
            });
        }
        Self { taps, coefficients }
    }

    fn weights(&self, tap: &Tap) -> &[f32] {
        &self.coefficients[tap.weights.clone()]
    }
}

fn sinc(x: f32) -> f32 {
    if x == 0. {
        1.
    } else {
        let a = x * std::f32::consts::PI;
        a.sin() / a
    }
}

fn rgb_len(w: u32, h: u32) -> Result<usize> {
    ensure!(w > 0 && h > 0, "RGB frame dimensions must be positive");
    (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(3))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| anyhow::anyhow!("RGB frame dimensions overflow"))
}

pub(crate) struct VideoResize {
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    input_len: usize,
    output_len: usize,
    x: Axis,
    y: Axis,
    scratch: Vec<Vec<f32>>,
}

impl VideoResize {
    pub(crate) fn new(sw: u32, sh: u32, dw: u32, dh: u32) -> Result<Self> {
        let input_len = rgb_len(sw, sh)?;
        let output_len = rgb_len(dw, dh)?;
        // Keep tiny frames single-threaded. Cap parallelism, including on
        // large workstations: the decoder, encoder and GPU driver share this CPU.
        let workers = thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8)
            .min(dh as usize)
            .min((dw as usize * dh as usize).div_ceil(32 * 1024));
        Ok(Self {
            sw,
            sh,
            dw,
            dh,
            input_len,
            output_len,
            x: Axis::new(sw, dw),
            y: Axis::new(sh, dh),
            scratch: (0..workers).map(|_| vec![0.; sw as usize * 3]).collect(),
        })
    }

    pub(crate) fn resize(&mut self, rgb: &[u8]) -> Result<RgbImage> {
        ensure!(
            rgb.len() == self.input_len,
            "Invalid packed RGB frame length"
        );
        let data = if (self.sw, self.sh) == (self.dw, self.dh) {
            rgb.to_vec()
        } else {
            let mut data = vec![0; self.output_len];
            let src_stride = self.sw as usize * 3;
            let dst_stride = self.dw as usize * 3;
            let x = &self.x;
            let y = &self.y;
            if self.scratch.len() == 1 {
                resize_band(
                    rgb,
                    src_stride,
                    x,
                    y,
                    0,
                    &mut self.scratch[0],
                    &mut data,
                    dst_stride,
                );
            } else {
                let rows = (self.dh as usize).div_ceil(self.scratch.len());
                thread::scope(|scope| {
                    for (i, (band, tmp)) in data
                        .chunks_mut(rows * dst_stride)
                        .zip(&mut self.scratch)
                        .enumerate()
                    {
                        scope.spawn(move || {
                            resize_band(rgb, src_stride, x, y, i * rows, tmp, band, dst_stride)
                        });
                    }
                });
            }
            data
        };
        Ok(RgbImage::from_raw(self.dw, self.dh, data).expect("validated RGB frame size"))
    }
}

#[allow(clippy::too_many_arguments)]
fn resize_band(
    source: &[u8],
    src_stride: usize,
    x_axis: &Axis,
    y_axis: &Axis,
    first_y: usize,
    tmp: &mut [f32],
    band: &mut [u8],
    dst_stride: usize,
) {
    for (y, row) in band.chunks_exact_mut(dst_stride).enumerate() {
        let yt = &y_axis.taps[first_y + y];
        tmp.fill(0.);
        // Lane-independent vertical accumulation. Row-major access permits
        // vectorization without regrouping any pixel's floating-point sum.
        for (input, &w) in source[yt.first * src_stride..]
            .chunks_exact(src_stride)
            .zip(y_axis.weights(yt))
        {
            if w != 0. {
                for (dst, &sample) in tmp.iter_mut().zip(input) {
                    *dst += f32::from(sample) * w;
                }
            }
        }
        for (dst, xt) in row.chunks_exact_mut(3).zip(&x_axis.taps) {
            let mut color = [0.; 3];
            for (pixel, &w) in tmp[xt.first * 3..].chunks_exact(3).zip(x_axis.weights(xt)) {
                color[0] += pixel[0] * w;
                color[1] += pixel[1] * w;
                color[2] += pixel[2] * w;
            }
            for (channel, value) in dst.iter_mut().zip(color) {
                // Saturating cast also applies the image crate's 0..255 clamp.
                *channel = value.round() as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::imageops::{FilterType, resize};

    fn patterned(w: u32, h: u32, mut seed: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            image::Rgb([
                (seed >> 24) as u8,
                ((31 * x + 13 * y) & 255) as u8,
                if (x + y) % 5 == 0 { 255 } else { 0 },
            ])
        })
    }

    #[test]
    fn matches_lanczos3_pixels_at_edges_interior_and_across_frames() {
        for (sw, sh, dw, dh) in [
            (1, 1, 1, 1),
            (1, 5, 4, 3),
            (11, 1, 1, 12),
            (7, 8, 7, 8),
            (7, 8, 7, 3),
            (19, 13, 17, 13),
            (64, 36, 32, 18),
            (19, 27, 47, 32),
            (73, 61, 31, 23),
            (83, 55, 1, 1),
            (512, 274, 272, 160),
        ] {
            let mut plan = VideoResize::new(sw, sh, dw, dh).unwrap();
            for seed in [17, 59] {
                let input = patterned(sw, sh, seed);
                let reference = resize(&input, dw, dh, FilterType::Lanczos3);
                let actual = plan.resize(input.as_raw()).unwrap();
                assert!(
                    actual.as_raw() == reference.as_raw(),
                    "mismatch: {sw}x{sh} -> {dw}x{dh}"
                );
            }
        }
    }

    #[test]
    fn matches_random_noninteger_ratios() {
        let mut state = 0x12ea9bd3u32;
        let mut dim = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) % 73 + 1
        };
        for seed in 0..24 {
            let (sw, sh, dw, dh) = (dim(), dim(), dim(), dim());
            let input = patterned(sw, sh, seed);
            let reference = resize(&input, dw, dh, FilterType::Lanczos3);
            let mut plan = VideoResize::new(sw, sh, dw, dh).unwrap();
            assert!(
                plan.resize(input.as_raw()).unwrap().as_raw() == reference.as_raw(),
                "mismatch: {sw}x{sh} -> {dw}x{dh}"
            );
        }
    }

    #[test]
    fn rejects_invalid_frames_and_sizes() {
        assert!(VideoResize::new(0, 8, 4, 4).is_err());
        assert!(VideoResize::new(8, 8, 4, 0).is_err());
        assert!(VideoResize::new(u32::MAX, u32::MAX, 4, 4).is_err());
        let mut plan = VideoResize::new(8, 8, 4, 4).unwrap();
        assert!(plan.resize(&[0; 191]).is_err());
        assert!(plan.resize(&[0; 193]).is_err());
    }

    #[test]
    #[ignore = "CPU microbenchmark, run manually in --release"]
    fn compare_hd_lanczos3() {
        compare_lanczos3_at(2560, 1440, 1280, 720);
        compare_lanczos3_at(5120, 2880, 2560, 1440);
    }

    fn compare_lanczos3_at(sw: u32, sh: u32, dw: u32, dh: u32) {
        use std::{hint::black_box, time::Instant};
        let input = patterned(sw, sh, 41);
        let mut plan = VideoResize::new(sw, sh, dw, dh).unwrap();
        let mut baseline = Vec::new();
        let mut optimized = Vec::new();
        for i in 0..4 {
            let start = Instant::now();
            let reference = black_box(resize(&input, dw, dh, FilterType::Lanczos3));
            let mid = Instant::now();
            let actual = black_box(plan.resize(input.as_raw()).unwrap());
            let end = Instant::now();
            assert!(reference.as_raw() == actual.as_raw());
            if i != 0 {
                baseline.push(mid - start);
                optimized.push(end - mid);
            }
        }
        baseline.sort();
        optimized.sort();
        eprintln!(
            "{sw}x{sh}->{dw}x{dh} (median of 3, warm): image {:?}, planned {:?}, {} workers",
            baseline[1],
            optimized[1],
            plan.scratch.len()
        );
    }
}
