//! Coordinate-preserving appearance blending inside rectangular edit boundaries.
use image::{GenericImageView, Rgb};

fn luma(p: Rgb<u8>) -> i32 {
    (77 * i32::from(p[0]) + 150 * i32::from(p[1]) + 29 * i32::from(p[2]) + 128) >> 8
}

// Compare a short profile *along* the border: a line crossing the border
// makes a peak/dip here. Only a stroke already present
// at this location in both images gets a softer contrast hand-off.
pub(super) fn stroke_hold(
    orig: &impl GenericImageView<Pixel = Rgb<u8>>,
    made: &impl GenericImageView<Pixel = Rgb<u8>>,
    xy: (u32, u32),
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
    let (b, bv, bb) = centred(profile(made, xy, vertical_seam));
    let compatible = ((58. - (a - b).abs()) / 30.).clamp(0., 1.);
    let strong = (((aa / 9.).sqrt() - 4.) / 6.).clamp(0., 1.);
    if bb < 9. * 3. * 3. || av[4] * bv[4] <= 0. {
        // A missing, displaced or reversed stroke should not leave a shadow
        // at its OLD position across the broad colour-transition band.
        return 0.;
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
    let (b, sb) = stats(made, x, y);
    let base_change = (0..3).map(|c| (a[c] - b[c]).abs()).fold(0., f32::max);
    let gate = ((sa - 2.) / 5.).clamp(0., 1.)
        * ((64. - sa.max(sb)) / 28.).clamp(0., 1.)
        * ((52. - base_change) / 28.).clamp(0., 1.);
    let p = orig.get_pixel(x, y);
    std::array::from_fn(|c| {
        gate * ((f32::from(p[c]) - a[c]) - (f32::from(sample[c]) - b[c])).clamp(-20., 20.)
    })
}
