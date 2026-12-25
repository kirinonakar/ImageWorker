//! Boundary-only registration and fine-grain transfer for rectangular edits.
//! The exterior is never resampled, and the caller bypasses both in the interior.
use image::{GenericImageView, Rgb};

type V = [f32; 2];
const ZERO: V = [0.; 2];
const STEP: usize = 8;
const HALF: usize = 5; // 11x11 native-pixel match
const SEARCH: usize = 5; // correct decoder drifts, not an intentionally moved object
const K: usize = 2 * HALF + 1;
const N: i32 = (K * K) as i32;
const S: usize = 2 * SEARCH + 1;
const M: usize = K + 2 * SEARCH;

fn luma(p: Rgb<u8>) -> i32 {
    (77 * i32::from(p[0]) + 150 * i32::from(p[1]) + 29 * i32::from(p[2]) + 128) >> 8
}

fn match_block(
    orig: &impl GenericImageView<Pixel = Rgb<u8>>,
    made: &impl GenericImageView<Pixel = Rgb<u8>>,
    cx: u32,
    cy: u32,
) -> Option<V> {
    let x = cx - HALF as u32;
    let y = cy - HALF as u32;
    let mut target = [[0; K]; K];
    let (mut sum, mut sum2) = (0, 0);
    for (j, row) in target.iter_mut().enumerate() {
        for (i, t) in row.iter_mut().enumerate() {
            *t = luma(orig.get_pixel(x + i as u32, y + j as u32));
            sum += *t;
            sum2 += *t * *t;
        }
    }
    let var = N * sum2 - sum * sum;
    // Flat or very faint: no correspondence to follow.
    if var < 25 * N * N {
        return None;
    }
    let search: [[i32; M]; M] = std::array::from_fn(|j| {
        std::array::from_fn(|i| {
            luma(made.get_pixel(x - SEARCH as u32 + i as u32, y - SEARCH as u32 + j as u32))
        })
    });
    // Zero-mean normalised correlation ignores exposure/contrast changes.
    let score = |dx: usize, dy: usize| {
        let (mut s, mut s2, mut dot) = (0, 0, 0);
        for (j, row) in target.iter().enumerate() {
            for (i, &a) in row.iter().enumerate() {
                let b = search[dy + j][dx + i];
                s += b;
                s2 += b * b;
                dot += a * b;
            }
        }
        let bv = N * s2 - s * s;
        if bv < 9 * N * N {
            return -1.;
        }
        (N * dot - sum * s) as f32 / ((var as f32) * (bv as f32)).sqrt()
    };
    let base = score(SEARCH, SEARCH);
    if base >= 0.98 {
        return Some(ZERO);
    }
    let mut scores = [[0.; S]; S];
    let (mut best, mut best_at) = (base, (0i32, 0i32));
    for (j, row) in scores.iter_mut().enumerate() {
        for (i, s) in row.iter_mut().enumerate() {
            let dx = i as i32 - SEARCH as i32;
            let dy = j as i32 - SEARCH as i32;
            *s = score(i, j);
            // Prefer the smallest equivalent displacement along a single straight edge.
            let ranked = *s - 0.001 * (dx * dx + dy * dy) as f32;
            if ranked > best {
                best = ranked;
                best_at = (dx, dy);
            }
        }
    }
    if best < 0.76 || best < base + 0.10 {
        return (base >= 0.76).then_some(ZERO);
    }
    let (dx, dy) = best_at;
    let peak = scores[(dy + SEARCH as i32) as usize][(dx + SEARCH as i32) as usize];
    // A repeating pattern may match an equally good copy in the opposite
    // direction. A better looking but arbitrary warp is worse than no warp.
    for (j, row) in scores.iter().enumerate() {
        for (i, &s) in row.iter().enumerate() {
            let (a, b) = (i as i32 - SEARCH as i32, j as i32 - SEARCH as i32);
            if a * dx + b * dy < 0 && s > peak - 0.035 {
                return None;
            }
        }
    }
    Some([dx as f32, dy as f32])
}

pub(super) struct Registration {
    // Left/right indexed by y, top/bottom by x. No full-frame flow buffers.
    sides: [Vec<V>; 4],
}

impl Registration {
    pub(super) fn new(
        orig: &impl GenericImageView<Pixel = Rgb<u8>>,
        made: &impl GenericImageView<Pixel = Rgb<u8>>,
        active: [bool; 4],
    ) -> Self {
        let (w, h) = orig.dimensions();
        let pad = (HALF + SEARCH) as u32;
        let sides = std::array::from_fn(|side| {
            if !active[side] || w.min(h) < 32 {
                return Vec::new();
            }
            let len = if side < 2 { h } else { w };
            let anchors: Vec<_> = (0..=(len as usize - 1).div_ceil(STEP))
                .map(|n| {
                    let k = (n * STEP) as u32;
                    let (i, j) = match side {
                        0 => (pad, k),
                        1 => (w - 1 - pad, k),
                        2 => (k, pad),
                        _ => (k, h - 1 - pad),
                    };
                    match_block(
                        orig,
                        made,
                        i.clamp(pad, w - 1 - pad),
                        j.clamp(pad, h - 1 - pad),
                    )
                })
                .collect();
            (0..len as usize)
                .map(|k| {
                    let a = anchors[k / STEP];
                    let b = anchors[(k / STEP + 1).min(anchors.len() - 1)];
                    let t = (k % STEP) as f32 / STEP as f32;
                    match (a, b) {
                        (Some(a), Some(b)) => [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])],
                        (Some(v), None) => v.map(|n| n * (2. * (1. - t)).min(1.)),
                        (None, Some(v)) => v.map(|n| n * (2. * t).min(1.)),
                        _ => ZERO,
                    }
                })
                .collect()
        });
        Self { sides }
    }

    pub(super) fn sample_at(&self, i: u32, j: u32, w: u32, h: u32, bx: f32, by: f32) -> (f32, f32) {
        let side = |lo: usize, pos, len, k: u32, blend: f32| {
            let hi = lo + 1;
            let s = if self.sides[lo].is_empty() || (!self.sides[hi].is_empty() && pos >= len / 2) {
                hi
            } else {
                lo
            };
            let weight = 1. - blend * blend;
            self.sides[s]
                .get(k as usize)
                .map_or((ZERO, 0.), |v| (v.map(|d| d * weight), weight))
        };
        let (vx, wx) = side(0, i, w, j, bx);
        let (vy, wy) = side(2, j, h, i, by);
        let norm = (wx + wy).max(1.);
        (
            (i as f32 + (vx[0] + vy[0]) / norm).clamp(0., (w - 1) as f32),
            (j as f32 + (vx[1] + vy[1]) / norm).clamp(0., (h - 1) as f32),
        )
    }
}

// Compare a short profile *along* the border: a line crossing the border
// makes a peak/dip here. Only matched shapes or a genuinely missing stroke
// get a softer contrast hand-off. Parallel edges and new objects don't gain
// a second, translucent outline.
pub(super) fn stroke_hold(
    orig: &impl GenericImageView<Pixel = Rgb<u8>>,
    made: &impl GenericImageView<Pixel = Rgb<u8>>,
    xy: (u32, u32),
    uv: (u32, u32),
    vertical_seam: bool,
) -> f32 {
    fn profile(
        im: &impl GenericImageView<Pixel = Rgb<u8>>,
        (x, y): (u32, u32),
        vertical: bool,
    ) -> [f32; 9] {
        let (w, h) = im.dimensions();
        std::array::from_fn(|k| {
            let d = k as i32 - 4;
            let (a, b) = if vertical {
                (x, y.saturating_add_signed(d).min(h - 1))
            } else {
                (x.saturating_add_signed(d).min(w - 1), y)
            };
            luma(im.get_pixel(a, b)) as f32
        })
    }
    let centred = |v: [f32; 9]| {
        let mean = v.iter().sum::<f32>() / 9.;
        let residual = v.map(|n| n - mean);
        let energy = residual.iter().map(|n| n * n).sum::<f32>();
        (mean, residual, energy)
    };
    let (a, av, aa) = centred(profile(orig, xy, vertical_seam));
    if aa < 9. * 4. * 4. {
        return 0.;
    }
    let (b, bv, bb) = centred(profile(made, uv, vertical_seam));
    let compatible = ((58. - (a - b).abs()) / 30.).clamp(0., 1.);
    let strong = (((aa / 9.).sqrt() - 4.) / 6.).clamp(0., 1.);
    if bb < 9. * 3. * 3. {
        // No matching generated line to ghost against: let the source one fade
        // a little farther inside, never all the way into the edited centre.
        return 0.35 * compatible * strong;
    }
    let dot: f32 = av.iter().zip(bv).map(|(a, b)| a * b).sum();
    let corr = dot / (aa * bb).sqrt();
    compatible * strong * ((corr - 0.54) / 0.38).clamp(0., 1.)
}

// The 3x3 binomial low pass isolates roughly one-pixel grain, not outlines or
// illumination. Transfer it only on a shared, low-contrast surface; hard edges,
// new foreground colours, and flat originals keep their own generated detail.
pub(super) fn texture_delta(
    orig: &impl GenericImageView<Pixel = Rgb<u8>>,
    made: &impl GenericImageView<Pixel = Rgb<u8>>,
    x: u32,
    y: u32,
    sx: u32,
    sy: u32,
    sample: Rgb<u8>,
) -> [f32; 3] {
    fn stats(im: &impl GenericImageView<Pixel = Rgb<u8>>, x: u32, y: u32) -> ([f32; 3], f32) {
        let (w, h) = im.dimensions();
        let (mut sum, mut lo, mut hi) = ([0u16; 3], [255u8; 3], [0u8; 3]);
        for (j, wy) in [(y.saturating_sub(1), 1), (y, 2), ((y + 1).min(h - 1), 1)] {
            for (i, wx) in [(x.saturating_sub(1), 1), (x, 2), ((x + 1).min(w - 1), 1)] {
                let p = im.get_pixel(i, j);
                for c in 0..3 {
                    sum[c] += u16::from(p[c]) * wy * wx;
                    hi[c] = hi[c].max(p[c]);
                    lo[c] = lo[c].min(p[c]);
                }
            }
        }
        let span = (0..3).map(|c| hi[c] - lo[c]).max().unwrap();
        (sum.map(|s| f32::from(s) / 16.), f32::from(span))
    }
    let (a, sa) = stats(orig, x, y);
    if !(2.0..64.).contains(&sa) {
        return [0.; 3];
    }
    let (b, sb) = stats(made, sx, sy);
    let base_change = (0..3).map(|c| (a[c] - b[c]).abs()).fold(0., f32::max);
    let gate = ((sa - 2.) / 5.).clamp(0., 1.)
        * ((64. - sa.max(sb)) / 28.).clamp(0., 1.)
        * ((52. - base_change) / 28.).clamp(0., 1.);
    let p = orig.get_pixel(x, y);
    std::array::from_fn(|c| {
        gate * ((f32::from(p[c]) - a[c]) - (f32::from(sample[c]) - b[c])).clamp(-20., 20.)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;

    #[test]
    fn ambiguous_repeated_lines_and_unrelated_patches_are_not_warped() {
        // Both +4 and -4 look perfect. Guessing a direction would invent a kink.
        let stripes = |phase| {
            RgbImage::from_fn(48, 48, |x, _| {
                Rgb([if (x + phase) % 8 < 3 { 42 } else { 200 }; 3])
            })
        };
        assert_eq!(match_block(&stripes(0), &stripes(4), 21, 21), None);
        assert_eq!(match_block(&stripes(0), &stripes(0), 21, 21), Some(ZERO));
        let horizontal =
            RgbImage::from_fn(48, 48, |_, y| Rgb([if y % 8 < 3 { 42 } else { 200 }; 3]));
        assert_eq!(match_block(&stripes(0), &horizontal, 21, 21), None);
        // Nor should the old outline bleed into an intentional new object.
        let surface = RgbImage::from_fn(48, 48, |x, y| Rgb([100 + ((x + y) % 2 * 20) as u8; 3]));
        let object = RgbImage::from_pixel(48, 48, Rgb([225, 22, 18]));
        assert_eq!(
            texture_delta(&surface, &object, 21, 21, 21, 21, object[(21, 21)]),
            [0.; 3]
        );
    }
}
