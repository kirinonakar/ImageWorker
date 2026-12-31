mod controls;
mod outline;
#[cfg(all(test, feature = "render-tests"))]
mod outline_tests;
#[cfg(all(test, feature = "render-tests"))]
mod reset_tests;

use super::*;

/// 브러시 크기 범위(이미지 짧은 변 대비 비율). 슬라이더는 로그 스케일이다.
const BRUSH_MIN: f32 = 0.004;
const BRUSH_MAX: f32 = 0.25;
fn brush_from_fraction(f: f32) -> f32 {
    BRUSH_MIN * (BRUSH_MAX / BRUSH_MIN).powf(f.clamp(0., 1.))
}
/// RGB 버퍼를 GPUI가 그리는 BGRA 프레임으로 바꾼다.
fn render_rgb(image: &image::RgbImage) -> Arc<RenderImage> {
    let (w, h) = image.dimensions();
    let mut rgba = image::RgbaImage::new(w, h);
    for (dst, src) in rgba.pixels_mut().zip(image.pixels()) {
        dst.0 = [src[2], src[1], src[0], 255];
    }
    Arc::new(RenderImage::new(vec![image::Frame::new(rgba)]))
}
/// 원본 이미지를 마스크 패널에 겹쳐 보여 줄 썸네일로 줄인다.
fn render_thumb(image: &image::RgbImage) -> Arc<RenderImage> {
    let (width, height) = image.dimensions();
    let longest = width.max(height).max(1) as f32;
    let scale = (MASK_THUMB / longest).min(1.);
    let tw = ((width as f32 * scale).round() as u32).max(1);
    let th = ((height as f32 * scale).round() as u32).max(1);
    let small = image::imageops::resize(image, tw, th, image::imageops::FilterType::Triangle);
    render_rgb(&small)
}
/// 브러시 마스크 패널의 너비와 썸네일 최대 변 길이.
pub(super) const MASK_PANEL: f32 = 208.;
const MASK_THUMB: f32 = 320.;
/// 브러시 복원 정도를 흑백 썸네일로 바꾼다. 흰색이 결과, 검정이 원본이다.
fn render_mask(
    mask: &[u8],
    coverage: &[u8],
    opacity: f32,
    width: u32,
    height: u32,
) -> Arc<RenderImage> {
    let opacity = opacity.clamp(0., 1.);
    let longest = width.max(height).max(1) as f32;
    let scale = (MASK_THUMB / longest).min(1.);
    let tw = ((width as f32 * scale).round() as u32).max(1);
    let th = ((height as f32 * scale).round() as u32).max(1);
    let mut rgba = image::RgbaImage::new(tw, th);
    for (x, y, pixel) in rgba.enumerate_pixels_mut() {
        let sx = (((x as f32 + 0.5) / tw as f32) * width as f32) as u32;
        let sy = (((y as f32 + 0.5) / th as f32) * height as f32) as u32;
        let i =
            (sy.min(height.saturating_sub(1)) * width + sx.min(width.saturating_sub(1))) as usize;
        let a = mask.get(i).copied().unwrap_or(0) as f32 / 255.;
        let c = coverage.get(i).copied().unwrap_or(0) as f32 / 255. * opacity;
        let restored = a + (1. - a) * c;
        let v = ((1. - restored) * 255.).round() as u8;
        *pixel = image::Rgba([v, v, v, 255]);
    }
    Arc::new(RenderImage::new(vec![image::Frame::new(rgba)]))
}
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum BrushTool {
    #[default]
    Freehand,
    RedBox,
}
/// One undo step: either a freehand path or two opposite rectangle corners.
struct Stroke {
    tool: BrushTool,
    points: Vec<(f32, f32)>,
    radius: f32,
    opacity: f32,
}
impl Stroke {
    fn outline(&self, w: u32, h: u32) -> Option<[[u32; 4]; 4]> {
        outline::strips(*self.points.first()?, *self.points.get(1)?, w, h)
    }
    fn raster(&self, coverage: &mut [u8], w: u32, h: u32) {
        if self.tool == BrushTool::RedBox {
            if let Some(edges) = self.outline(w, h) {
                outline::raster(coverage, w, edges, 255);
            }
        } else if let Some(&first) = self.points.first() {
            media::brush_stamp(coverage, w, h, first.0, first.1, self.radius);
            for pair in self.points.windows(2) {
                media::brush_segment(coverage, w, h, pair[0], pair[1], self.radius);
            }
        }
    }
    /// 이 획이 칠한 픽셀 영역 `[x, y, width, height]`.
    fn bounds(&self, width: u32, height: u32) -> [u32; 4] {
        let r = self.radius.max(1.);
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for &(x, y) in &self.points {
            x0 = x0.min(x - r);
            y0 = y0.min(y - r);
            x1 = x1.max(x + r);
            y1 = y1.max(y + r);
        }
        if x0 > x1 || y0 > y1 {
            return [0, 0, 0, 0];
        }
        let max_x = width.saturating_sub(1) as f32;
        let max_y = height.saturating_sub(1) as f32;
        let left = x0.clamp(0., max_x) as u32;
        let top = y0.clamp(0., max_y) as u32;
        let right = x1.clamp(0., max_x) as u32;
        let bottom = y1.clamp(0., max_y) as u32;
        [left, top, right - left + 1, bottom - top + 1]
    }
}
/// 브러시 미리보기의 긴 변 상한. 합성 비용을 원본 해상도와 분리한다.
pub(super) const PREVIEW_MAX: u32 = 2048;
/// 미리보기 크기. 원본이 상한보다 작으면 그대로 쓴다.
fn preview_size(width: u32, height: u32) -> (u32, u32) {
    let longest = width.max(height).max(1) as f32;
    let scale = (PREVIEW_MAX as f32 / longest).min(1.);
    (
        ((width as f32 * scale).round() as u32).max(1),
        ((height as f32 * scale).round() as u32).max(1),
    )
}
/// 축소본 위에서만 복원 결과를 합성한다. 원본 해상도 합성은 저장할 때만 한다.
fn render_preview(
    base: &image::RgbImage,
    original: &image::RgbImage,
    mask: &[u8],
    coverage: &[u8],
    opacity: f32,
    width: u32,
    height: u32,
) -> Arc<RenderImage> {
    let (tw, th) = base.dimensions();
    let mut rgba = image::RgbaImage::new(tw, th);
    let opacity = opacity.clamp(0., 1.);
    let (scale_x, scale_y) = (
        width as f32 / tw.max(1) as f32,
        height as f32 / th.max(1) as f32,
    );
    for (x, y, pixel) in rgba.enumerate_pixels_mut() {
        let sx = (((x as f32 + 0.5) * scale_x) as u32).min(width.saturating_sub(1));
        let sy = (((y as f32 + 0.5) * scale_y) as u32).min(height.saturating_sub(1));
        let i = sy as usize * width as usize + sx as usize;
        let a = mask.get(i).copied().unwrap_or(0) as f32 / 255.;
        let c = coverage.get(i).copied().unwrap_or(0) as f32 / 255. * opacity;
        let alpha = a + (1. - a) * c;
        let s = base.get_pixel(x, y).0;
        let o = original.get_pixel(x, y).0;
        let mut rgb = [0u8; 3];
        for k in 0..3 {
            rgb[k] = (s[k] as f32 + (o[k] as f32 - s[k] as f32) * alpha).round() as u8;
        }
        *pixel = image::Rgba([rgb[2], rgb[1], rgb[0], 255]);
    }
    Arc::new(RenderImage::new(vec![image::Frame::new(rgba)]))
}
/// Black ink and red outlines over a source, or original pixels over a result.
/// Keep RGBA for source paint: untouched transparent pixels must stay transparent.
enum BrushImages {
    Paint {
        base: image::RgbaImage,
        preview: image::RgbaImage,
        // Premultiplied red above the base; total ink alpha lives in mask.
        // Allocated only when a red outline is committed.
        red: Vec<u8>,
    },
    Restore {
        base: image::RgbImage,
        original: image::RgbImage,
        preview_base: image::RgbImage,
        preview_original: image::RgbImage,
        original_preview: Arc<RenderImage>,
    },
}
impl BrushImages {
    fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Paint { base, .. } => base.dimensions(),
            Self::Restore { base, .. } => base.dimensions(),
        }
    }
    fn clear_ink(&mut self) {
        if let Self::Paint { red, .. } = self {
            red.clear();
        }
    }
    fn fold(&mut self, mask: &mut [u8], coverage: &[u8], stroke: &Stroke) {
        let (w, h) = self.dimensions();
        let red_ink = stroke.tool == BrushTool::RedBox;
        let mut fold = |rect: [u32; 4]| {
            if let Self::Paint { red, .. } = self {
                if red_ink && red.is_empty() {
                    red.resize(mask.len(), 0);
                }
                if !red.is_empty() {
                    let [x, y, rw, rh] = rect;
                    for row in y..y + rh {
                        let i = row as usize * w as usize + x as usize;
                        for (r, &c) in red[i..i + rw as usize]
                            .iter_mut()
                            .zip(&coverage[i..i + rw as usize])
                        {
                            let a = f32::from(c) / 255. * stroke.opacity;
                            let target = if red_ink { 255. } else { 0. };
                            *r = (f32::from(*r) * (1. - a) + target * a).round() as u8;
                        }
                    }
                }
            }
            media::restore_fold_rect(mask, coverage, w, h, rect, stroke.opacity);
        };
        if red_ink {
            if let Some(edges) = stroke.outline(w, h) {
                for rect in edges {
                    fold(rect);
                }
            }
        } else {
            fold(stroke.bounds(w, h));
        }
    }
    fn frame(&self, mask: &[u8], coverage: &[u8], current: Option<&Stroke>) -> Arc<RenderImage> {
        let opacity = current.map_or(0., |s| s.opacity);
        let dims = self.dimensions();
        match self {
            Self::Paint { preview, red, .. } => {
                let mut rgba = paint_composite(preview, mask, red, coverage, current, dims);
                for pixel in rgba.pixels_mut() {
                    pixel.0.swap(0, 2);
                }
                Arc::new(RenderImage::new(vec![image::Frame::new(rgba)]))
            }
            Self::Restore {
                preview_base,
                preview_original,
                ..
            } => render_preview(
                preview_base,
                preview_original,
                mask,
                coverage,
                opacity,
                dims.0,
                dims.1,
            ),
        }
    }
}
fn paint_composite(
    base: &image::RgbaImage,
    mask: &[u8],
    red: &[u8],
    coverage: &[u8],
    current: Option<&Stroke>,
    (w, h): (u32, u32),
) -> image::RgbaImage {
    let opacity = current.map_or(0., |s| s.opacity);
    let red_ink = current.is_some_and(|s| s.tool == BrushTool::RedBox);
    let (pw, ph) = base.dimensions();
    let mut out = base.clone();
    // A preview may be smaller than the coverage map. Avoid per-pixel divides.
    let sample = |i: u32, full, preview| {
        ((u64::from(i) * 2 + 1) * u64::from(full) / (u64::from(preview) * 2)) as usize
    };
    let xs: Vec<_> = (0..pw).map(|x| sample(x, w, pw)).collect();
    for (y, row) in out.rows_mut().enumerate() {
        let offset = sample(y as u32, h, ph) * w as usize;
        for (&x, pixel) in xs.iter().zip(row) {
            let i = offset + x;
            if mask[i] == 0 && (coverage[i] == 0 || opacity == 0.) {
                continue;
            }
            let done = f32::from(mask[i]) / 255.;
            let wet = f32::from(coverage[i]) / 255. * opacity;
            let a = done + (1. - done) * wet;
            let ink_red = f32::from(red.get(i).copied().unwrap_or(0)) * (1. - wet)
                + if red_ink { 255. * wet } else { 0. };
            let keep = (1. - a) * f32::from(pixel[3]) / 255.;
            let alpha = a + keep;
            let source_red = pixel[0];
            for c in &mut pixel.0[..3] {
                *c = (f32::from(*c) * (keep / alpha)).round() as u8;
            }
            if ink_red > 0. {
                pixel[0] = ((f32::from(source_red) * keep + ink_red) / alpha).round() as u8;
            }
            pixel[3] = (alpha * 255.).round() as u8;
        }
    }
    out
}
pub(super) struct BrushState {
    images: BrushImages,
    tool: BrushTool,
    /// 누적 복원 정도(0~255).
    mask: Vec<u8>,
    /// 그리는 중인 획의 자국(0~255).
    coverage: Vec<u8>,
    pub(super) frame: Arc<RenderImage>,
    /// 우측 패널에 보여 줄 복원 마스크 흑백 썸네일.
    mask_preview: Option<Arc<RenderImage>>,
    strokes: Vec<Stroke>,
    // Each reset is an undo boundary, not a full-resolution image snapshot.
    // Only strokes after the most recent boundary contribute to this brush.
    resets: Vec<usize>,
    current: Option<Stroke>,
    shown: Instant,
}
impl BrushState {
    /// Draw only four GPU quads while dragging; do not repeatedly rebuild the
    /// entire preview bitmap when one corner of a rectangle moves.
    pub(super) fn box_preview(&self) -> Option<([[u32; 4]; 4], f32)> {
        let stroke = self
            .current
            .as_ref()
            .filter(|s| s.tool == BrushTool::RedBox)?;
        let (w, h) = self.images.dimensions();
        Some((stroke.outline(w, h)?, stroke.opacity))
    }
    pub(super) fn drawing(&self) -> bool {
        self.current.is_some()
    }

    pub(super) fn stroke_count(&self) -> usize {
        self.strokes.len() - self.resets.last().copied().unwrap_or(0)
    }

    fn can_reset(&self) -> bool {
        self.stroke_count() != 0 || self.drawing()
    }

    fn can_undo(&self) -> bool {
        !self.strokes.is_empty()
    }

    pub(super) fn restore(base: image::RgbImage, original: image::RgbImage) -> Self {
        let (w, h) = (base.width(), base.height());
        let (pw, ph) = preview_size(w, h);
        let (preview_base, preview_original) = if (pw, ph) == (w, h) {
            (base.clone(), original.clone())
        } else {
            (
                image::imageops::resize(&base, pw, ph, image::imageops::FilterType::Triangle),
                image::imageops::resize(&original, pw, ph, image::imageops::FilterType::Triangle),
            )
        };
        let original_preview = render_thumb(&original);
        Self::new(BrushImages::Restore {
            base,
            original,
            preview_base,
            preview_original,
            original_preview,
        })
    }
    pub(super) fn paint(base: image::RgbaImage) -> Self {
        let (pw, ph) = preview_size(base.width(), base.height());
        let preview = if (pw, ph) == base.dimensions() {
            base.clone()
        } else {
            image::imageops::resize(&base, pw, ph, image::imageops::FilterType::Triangle)
        };
        Self::new(BrushImages::Paint {
            base,
            preview,
            red: Vec::new(),
        })
    }
    fn new(images: BrushImages) -> Self {
        let (w, h) = images.dimensions();
        let len = w as usize * h as usize;
        let mask = vec![0; len];
        let coverage = vec![0; len];
        let frame = images.frame(&mask, &coverage, None);
        let mask_preview = matches!(images, BrushImages::Restore { .. })
            .then(|| render_mask(&mask, &coverage, 0., w, h));
        Self {
            images,
            tool: BrushTool::Freehand,
            mask,
            coverage,
            frame,
            mask_preview,
            strokes: vec![],
            resets: vec![],
            current: None,
            shown: Instant::now(),
        }
    }
    pub(super) fn size(&self) -> (f32, f32) {
        let (w, h) = self.images.dimensions();
        (w as f32, h as f32)
    }
    /// 새 획을 시작한다. 이전 획의 자국 버퍼를 비우고 첫 점을 찍는다.
    pub(super) fn begin(&mut self, point: (f32, f32), radius: f32, opacity: f32) {
        self.coverage.fill(0);
        self.current = Some(Stroke {
            tool: self.tool,
            points: vec![point],
            radius,
            opacity,
        });
        let (w, h) = self.images.dimensions();
        if self.tool == BrushTool::Freehand {
            media::brush_stamp(&mut self.coverage, w, h, point.0, point.1, radius);
            self.refresh(true);
        }
    }
    /// 끌고 있는 동안 이전 점과 이어 자국을 남긴다. 미리보기는 40ms 간격으로만 갱신한다.
    fn extend(&mut self, point: (f32, f32)) {
        let (w, h) = self.images.dimensions();
        if let Some(stroke) = self
            .current
            .as_mut()
            .filter(|s| s.tool == BrushTool::RedBox)
        {
            if stroke.points.get(1) == Some(&point) {
                return;
            }
            if let Some(previous) = stroke.outline(w, h) {
                outline::raster(&mut self.coverage, w, previous, 0);
            }
            stroke.points.truncate(1);
            stroke.points.push(point);
            stroke.raster(&mut self.coverage, w, h);
            return;
        }
        let (last, radius) = match &mut self.current {
            Some(stroke) => match stroke.points.last().copied() {
                Some(last) if last != point => {
                    stroke.points.push(point);
                    (last, stroke.radius)
                }
                _ => return,
            },
            None => return,
        };
        media::brush_segment(&mut self.coverage, w, h, last, point, radius);
        self.refresh(false);
    }
    /// 획을 끝내 복원 정도에 합친다.
    pub(super) fn end(&mut self) {
        let Some(stroke) = self.current.take() else {
            return;
        };
        let (w, h) = self.images.dimensions();
        if stroke.tool == BrushTool::RedBox && stroke.outline(w, h).is_none() {
            return;
        }
        self.images.fold(&mut self.mask, &self.coverage, &stroke);
        self.strokes.push(stroke);
        self.coverage.fill(0);
        self.refresh(true);
    }
    fn reset(&mut self) -> bool {
        if !self.can_reset() {
            return false;
        }
        if let Some(stroke) = self.current.take() {
            let (w, h) = self.images.dimensions();
            if stroke.tool == BrushTool::Freehand || stroke.outline(w, h).is_some() {
                self.strokes.push(stroke);
            }
        }
        if self.stroke_count() == 0 {
            return false;
        }
        self.images.clear_ink();
        self.resets.push(self.strokes.len());
        self.mask.fill(0);
        self.coverage.fill(0);
        self.refresh(true);
        true
    }

    /// Undo one stroke, or restore all strokes cleared by the latest reset.
    pub(super) fn undo(&mut self) -> bool {
        if self.resets.last() == Some(&self.strokes.len()) {
            self.resets.pop();
        } else if self.strokes.pop().is_none() {
            return false;
        }
        self.replay();
        true
    }
    fn replay(&mut self) {
        let start = self.resets.last().copied().unwrap_or(0);
        let (w, h) = self.images.dimensions();
        self.images.clear_ink();
        self.mask.fill(0);
        self.coverage.fill(0);
        self.current = None;
        for stroke in &self.strokes[start..] {
            self.coverage.fill(0);
            stroke.raster(&mut self.coverage, w, h);
            self.images.fold(&mut self.mask, &self.coverage, stroke);
        }
        self.coverage.fill(0);
        self.refresh(true);
    }
    /// 축소본 위에서 복원 결과를 합성해 미리보기 프레임을 만든다.
    fn refresh(&mut self, force: bool) {
        if !force && self.shown.elapsed() < Duration::from_millis(40) {
            return;
        }
        let (w, h) = self.images.dimensions();
        let opacity = self.current.as_ref().map_or(0., |s| s.opacity);
        self.frame = self
            .images
            .frame(&self.mask, &self.coverage, self.current.as_ref());
        if self.mask_preview.is_some() {
            self.mask_preview = Some(render_mask(&self.mask, &self.coverage, opacity, w, h));
        }
        self.shown = Instant::now();
    }
    /// 원본 해상도로 합성한 결과. 저장할 때만 계산한다.
    pub(super) fn composite(&self) -> image::DynamicImage {
        let opacity = self.current.as_ref().map_or(0., |s| s.opacity);
        match &self.images {
            BrushImages::Paint { base, red, .. } => paint_composite(
                base,
                &self.mask,
                red,
                &self.coverage,
                self.current.as_ref(),
                base.dimensions(),
            )
            .into(),
            BrushImages::Restore { base, original, .. } => {
                let mut out = base.clone();
                media::restore_composite(
                    base,
                    original,
                    &self.mask,
                    &self.coverage,
                    opacity,
                    &mut out,
                );
                out.into()
            }
        }
    }
}

impl Studio {
    pub(super) fn active_brush(&self) -> Option<&BrushState> {
        if self.source {
            self.source_paint.as_ref().filter(|_| self.painting)
        } else {
            self.brush.as_ref()
        }
    }
    pub(super) fn active_brush_mut(&mut self) -> Option<&mut BrushState> {
        if self.source {
            self.source_paint.as_mut().filter(|_| self.painting)
        } else {
            self.brush.as_mut()
        }
    }
    pub(super) fn brush_opacity(&self) -> f32 {
        if self.source {
            self.source_brush_opacity
        } else {
            self.result_brush_opacity
        }
    }
    pub(super) fn brush_available(&self) -> bool {
        if self.source {
            self.input.is_some()
        } else {
            self.result.is_some()
                && self.result_input.is_some()
                && !self.video_result
                && !self.is_video()
        }
    }
    /// Only materialize full-resolution painted pixels when a file-based operation
    /// needs them. Never mutate a path already handed to a worker.
    pub(super) fn effective_input(&mut self) -> Result<Option<PathBuf>> {
        let Some(paint) = self.source_paint.as_mut() else {
            return Ok(self.input.clone());
        };
        paint.end();
        if paint.stroke_count() == 0 {
            return Ok(self.input.clone());
        }
        if let Some(path) = &self.paint_snapshot {
            return Ok(Some(path.clone()));
        }
        if self.paint_dir.is_none() {
            self.paint_dir = Some(
                tempfile::Builder::new()
                    .prefix("ImageWorker-brush-")
                    .tempdir()?,
            );
        }
        let dir = self.paint_dir.as_ref().unwrap().path();
        let path = unique_path(dir.join(format!("source-{}.png", file_stamp())));
        media::save_image(&path, "png", paint.composite())?;
        self.paint_snapshot = Some(path.clone());
        Ok(Some(path))
    }
    pub(super) fn displayed_file(&mut self) -> Result<Option<PathBuf>> {
        if !self.source && self.result.is_some() {
            Ok(self.result.clone())
        } else {
            self.effective_input()
        }
    }
    pub(super) fn box_active(&self) -> bool {
        self.source
            && self
                .active_brush()
                .is_some_and(|b| b.tool == BrushTool::RedBox)
    }
    pub(super) fn brush_radius(&self) -> f32 {
        let (w, h) = self
            .active_brush()
            .map_or((1, 1), |b| b.images.dimensions());
        (self.brush_size * w.min(h) as f32).max(0.5)
    }
    /// 원본 탭에서는 검정으로 칠하고 결과 탭에서는 원본을 복원한다.
    pub(super) fn toggle_brush(&mut self) -> Result<()> {
        self.brush_slider = None;
        self.brush_hover = None;
        self.overlay_drag = None;
        self.start = None;
        if self.source {
            if self.painting {
                self.brush_end();
                self.painting = false;
                if self.source_paint.as_ref().is_some_and(|p| !p.can_undo()) {
                    self.source_paint = None;
                }
            } else {
                let input = self
                    .input
                    .as_deref()
                    .context(t("이미지를 여세요", "Open an image"))?;
                if self.source_paint.is_none() {
                    self.source_paint =
                        Some(BrushState::paint(media::load_image(input)?.into_rgba8()));
                }
                self.painting = true;
            }
            return Ok(());
        }
        if self.brush.is_some() {
            self.brush = None;
            return Ok(());
        }
        ensure!(
            !self.video_result,
            t(
                "동영상에는 브러시를 쓸 수 없습니다",
                "Brush is unavailable for video"
            )
        );
        let result = self
            .result
            .clone()
            .context(t("편집한 결과가 없습니다", "No edited result"))?;
        let input = self
            .result_input
            .clone()
            .context(t("원본 이미지가 없습니다", "No source image"))?;
        let base = media::load_image(&result)?.into_rgb8();
        let mut original = media::load_image(&input)?.into_rgb8();
        if original.dimensions() != base.dimensions() {
            original = image::imageops::resize(
                &original,
                base.width(),
                base.height(),
                image::imageops::FilterType::Lanczos3,
            );
        }
        self.brush = Some(BrushState::restore(base, original));
        Ok(())
    }
    pub(super) fn brush_begin(&mut self, pos: Point<Pixels>) {
        let opacity = self.brush_opacity();
        if self.active_brush().is_none() || !self.bounds.get().contains(&pos) || opacity == 0. {
            return;
        }
        let (x, y) = self.point(pos);
        let radius = self.brush_radius();
        if self.source {
            self.paint_snapshot = None;
        }
        if let Some(state) = self.active_brush_mut() {
            let (w, h) = state.size();
            state.begin((x * w, y * h), radius, opacity);
        }
        self.pan = None;
        self.start = None;
        self.scroll_drag = None;
    }
    pub(super) fn brush_move(&mut self, pos: Point<Pixels>) {
        let (x, y) = self.point(pos);
        if let Some(state) = self.active_brush_mut() {
            let (w, h) = state.size();
            state.extend((x * w, y * h));
        }
    }
    pub(super) fn brush_end(&mut self) {
        if let Some(state) = self.active_brush_mut() {
            state.end();
        }
    }
    pub(super) fn brush_undo(&mut self) {
        if self.active_brush_mut().is_some_and(|state| state.undo()) && self.source {
            self.paint_snapshot = None;
        }
    }
    fn brush_reset(&mut self) {
        if self.active_brush_mut().is_some_and(BrushState::reset) && self.source {
            self.paint_snapshot = None;
        }
    }
    /// 슬라이더 위치로 브러시 크기(0)나 불투명도(1)를 정한다.
    pub(super) fn brush_slide(&mut self, which: u8, pos: Point<Pixels>) {
        let track = if which == 0 {
            self.brush_size_track.clone()
        } else {
            self.brush_opacity_track.clone()
        };
        let b = track.get();
        let width = f32::from(b.size.width);
        if width <= 0. {
            return;
        }
        let f = ((pos.x - b.origin.x) / b.size.width).clamp(0., 1.);
        if which == 0 {
            self.brush_size = brush_from_fraction(f);
        } else if self.source {
            self.source_brush_opacity = f;
        } else {
            self.result_brush_opacity = f;
        }
    }
    /// 원본은 작업 사본만 내보낸다. 결과 복원은 저장한 파일을 새 기준으로 삼는다.
    pub(super) fn save_brush(&mut self) -> Result<()> {
        let format = match self.settings.format.as_str() {
            "jpeg" | "webp" | "png" => self.settings.format.clone(),
            _ => "png".into(),
        };
        let dir = self.cfg.output_dir();
        std::fs::create_dir_all(&dir)?;
        let path = unique_path(dir.join(format!("iw_{}-brush.{format}", file_stamp())));
        let state = self
            .active_brush_mut()
            .context(t("브러시를 먼저 켜세요", "Turn on the brush first"))?;
        state.end();
        let view = state.composite();
        if let BrushImages::Restore { original, .. } = &state.images {
            media::save_image(&path, &format, view.clone())?;
            self.brush = Some(BrushState::restore(view.into_rgb8(), original.clone()));
            self.result_status = size_status("", &path);
            self.result = Some(path.clone());
            self.poster = None;
            self.player = None;
        } else {
            media::save_image(&path, &format, view)?;
        }
        self.remember(path, false);
        self.set_status(t("브러시 결과를 저장했습니다", "Saved brushed result").into());
        Ok(())
    }
}
