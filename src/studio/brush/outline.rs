/// 0.5% of the full input image's shorter side, rounded to the nearest
/// source pixel, with a 3 px floor. Independent of box bounds and display zoom.
pub(super) fn thickness(width: u32, height: u32) -> u32 {
    ((u64::from(width.min(height)) + 100) / 200).max(3) as u32
}

/// Disjoint strips inside the dragged image-pixel bounds. Preserve a hollow
/// center even on small boxes; a click or a drag too thin for an outline is a no-op.
pub(super) fn strips(
    start: (f32, f32),
    end: (f32, f32),
    width: u32,
    height: u32,
) -> Option<[[u32; 4]; 4]> {
    if width == 0 || height == 0 {
        return None;
    }
    let bound = |a: f32, b: f32, size: u32| {
        let pixel = |n: f32| (n.floor() as u32).min(size - 1);
        (pixel(a.min(b)), pixel(a.max(b)) + 1)
    };
    let (x, right) = bound(start.0, end.0, width);
    let (y, bottom) = bound(start.1, end.1, height);
    let (w, h) = (right - x, bottom - y);
    let edge = thickness(width, height);
    (w.min(h) > edge * 2).then(|| {
        [
            [x, y, w, edge],
            [x, bottom - edge, w, edge],
            [x, y + edge, edge, h - edge * 2],
            [right - edge, y + edge, edge, h - edge * 2],
        ]
    })
}
pub(super) fn raster(coverage: &mut [u8], width: u32, strips: [[u32; 4]; 4], value: u8) {
    for [x, y, w, h] in strips {
        for row in y..y + h {
            let start = row as usize * width as usize + x as usize;
            coverage[start..start + w as usize].fill(value);
        }
    }
}
