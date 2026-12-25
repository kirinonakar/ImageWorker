#![windows_subsystem = "windows"]
mod editor;
use anyhow::{Context as _, Result, ensure};
use async_channel::Sender;
use editor::BlockEditor;
use gpui::{Context, prelude::*, *};
use imageworker::{session::Session, tr, *};
use serde_json::{Value, json};
use std::{
    cell::Cell,
    collections::{BTreeMap, HashMap, VecDeque},
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};
const BG: u32 = 0x10141b;
const PANEL: u32 = 0x1a202a;
const BORDER: u32 = 0x303847;
const TEXT: u32 = 0xe9eef7;
const SOFT: u32 = 0x9eacbf;
const ACCENT: u32 = 0x4da3ff;
const GREEN: u32 = 0x2eb872;
const STOP_RED: u32 = 0xab303e;
const STOP_HOVER: u32 = 0xbc3544;
const FONT: &str = "Malgun Gothic";
const ICON_FONT: &str = "Segoe UI Symbol";
type Field = Entity<BlockEditor>;
fn field(text: impl ToString, cx: &mut Context<Studio>) -> Field {
    cx.new(|cx| BlockEditor::new(text.to_string(), font(FONT), cx))
}
fn row() -> Div {
    div().flex().items_center().gap(px(8.))
}
fn column() -> Div {
    div().flex().flex_col().gap(px(8.))
}
fn label(s: impl Into<SharedString>) -> Div {
    div()
        .text_color(rgb(SOFT))
        .text_size(px(12.))
        .child(s.into())
}
fn button(id: impl Into<ElementId>, text: impl Into<SharedString>, active: bool) -> Stateful<Div> {
    button_style(id, active).child(text.into())
}
/// 폭이 정해진 버튼. 긴 텍스트는 말줄임표로 줄인다.
fn fit_button(
    id: impl Into<ElementId>,
    text: impl Into<SharedString>,
    active: bool,
    width: f32,
) -> Stateful<Div> {
    button_style(id, active)
        .w(px(width))
        .child(div().min_w(px(0.)).truncate().child(text.into()))
}
/// 잘린 이름 위에 마우스를 올리면 전체 이름을 보여 주는 툴팁.
struct Tip(SharedString);
impl Render for Tip {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .px(px(9.))
            .py(px(6.))
            .rounded(px(6.))
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .text_color(rgb(TEXT))
            .text_size(px(12.))
            .font_family(FONT)
            .child(self.0.clone())
    }
}
fn tip(text: impl Into<SharedString>) -> impl Fn(&mut Window, &mut App) -> AnyView + 'static {
    let text = text.into();
    move |_, cx| cx.new(|_| Tip(text.clone())).into()
}
fn button_style(id: impl Into<ElementId>, active: bool) -> Stateful<Div> {
    button_colors(
        id,
        if active { ACCENT } else { 0x293240 },
        if active { 0x0b1c30 } else { TEXT },
        if active { 0x86c1ff } else { 0x3b475a },
    )
}
fn stop_button(id: impl Into<ElementId>, text: impl Into<SharedString>) -> Stateful<Div> {
    button_colors(id, STOP_RED, TEXT, STOP_HOVER).child(text.into())
}
fn button_colors(
    id: impl Into<ElementId>,
    background: u32,
    foreground: u32,
    hover: u32,
) -> Stateful<Div> {
    row()
        .id(id)
        .justify_center()
        .cursor_pointer()
        .rounded(px(7.))
        .px(px(11.))
        .h(px(34.))
        .flex_none()
        .text_size(px(13.))
        .bg(rgb(background))
        .text_color(rgb(foreground))
        .hover(move |s| s.bg(rgb(hover)))
}
/// 한 그룹으로 묶어 표시하는 분할 버튼의 조각. 바깥 그룹이 테두리와 모서리를 맡는다.
fn segment(id: impl Into<ElementId>, text: impl Into<SharedString>, active: bool) -> Stateful<Div> {
    row()
        .id(id)
        .justify_center()
        .cursor_pointer()
        .px(px(12.))
        .h(px(32.))
        .flex_none()
        .text_size(px(13.))
        .bg(rgb(if active { ACCENT } else { 0x293240 }))
        .text_color(rgb(if active { 0x0b1c30 } else { TEXT }))
        .hover(move |s| s.bg(rgb(if active { 0x86c1ff } else { 0x3b475a })))
        .child(text.into())
}
/// 설정 하위 메뉴 항목. 왼쪽 정렬이고 호버 시 배경만 바뀐다.
fn menu_item(id: impl Into<ElementId>, text: impl Into<SharedString>, active: bool) -> Stateful<Div> {
    row()
        .id(id)
        .w_full()
        .cursor_pointer()
        .rounded(px(7.))
        .px(px(10.))
        .h(px(32.))
        .text_size(px(13.))
        .bg(rgb(if active { ACCENT } else { PANEL }))
        .text_color(rgb(if active { 0x0b1c30 } else { TEXT }))
        .hover(move |s| s.bg(rgb(if active { 0x86c1ff } else { 0x293240 })))
        .child(text.into())
}
const RATIOS: [(&str, u32, u32); 13] = [
    ("1:1", 1, 1),
    ("5:4", 5, 4),
    ("4:3", 4, 3),
    ("3:2", 3, 2),
    ("16:10", 16, 10),
    ("16:9", 16, 9),
    ("21:9", 21, 9),
    ("4:5", 4, 5),
    ("3:4", 3, 4),
    ("2:3", 2, 3),
    ("10:16", 10, 16),
    ("9:16", 9, 16),
    ("9:21", 9, 21),
];
/// 엔진(native/sd)이 받는 샘플러 이름. `auto`는 모델에 맞는 값을 엔진이 고른다.
const SAMPLERS: [&str; 22] = [
    "auto",
    "euler",
    "euler_a",
    "heun",
    "dpm2",
    "dpm++2s_a",
    "dpm++2m",
    "dpm++2mv2",
    "ipndm",
    "ipndm_v",
    "lcm",
    "ddim_trailing",
    "tcd",
    "res_multistep",
    "res_2s",
    "er_sde",
    "euler_cfg_pp",
    "euler_a_cfg_pp",
    "euler_ge",
    "dpm++2m_sde",
    "dpm++2m_sde_bt",
    "lms",
];
/// 엔진이 받는 스케줄러 이름. `normal`은 `discrete`의 별칭이고 `auto`는 엔진 선택이다.
const SCHEDULERS: [&str; 19] = [
    "auto",
    "normal",
    "discrete",
    "karras",
    "exponential",
    "ays",
    "gits",
    "sgm_uniform",
    "simple",
    "smoothstep",
    "kl_optimal",
    "lcm",
    "bong_tangent",
    "ltx2",
    "logit_normal",
    "flux2",
    "flux",
    "beta",
    "llada_image",
];
const MEGAPIXEL: f32 = 1024. * 1024.;
fn snap32(v: f32) -> u32 {
    (((v / 32.).round() as u32).max(2) * 32).clamp(64, 4096)
}
fn size_from(mp: f32, rw: f32, rh: f32) -> (u32, u32) {
    let area = mp.clamp(0.05, 16.) * MEGAPIXEL;
    let w = snap32((area * rw / rh).sqrt());
    (w, snap32(w as f32 * rh / rw))
}
fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}
fn fmt_num(v: f32) -> String {
    if (v - v.round()).abs() < 0.005 {
        format!("{:.0}", v.round())
    } else {
        let s = format!("{v:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}
fn mp_text(w: u32, h: u32) -> String {
    fmt_num(w as f32 * h as f32 / MEGAPIXEL)
}
/// "2", "2mp", "2 MP" 같은 리사이즈 크기 입력을 메가픽셀로 읽는다.
fn parse_mp(text: &str) -> Option<f32> {
    let text = text.trim().to_lowercase();
    let text = text.strip_suffix("mp").unwrap_or(&text).trim();
    let mp: f32 = text.parse().ok()?;
    (mp.is_finite() && mp > 0.).then_some(mp)
}
fn size_status(prefix: &str, path: &std::path::Path) -> String {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    match media::dimensions(path) {
        Ok((w, h)) => format!("{prefix}{name}   ·   {w} × {h} ({}MP)", mp_text(w, h)),
        Err(e) => format!("{prefix}{name}   ·   {e}"),
    }
}
fn display_name(id: &str) -> String {
    id.rsplit('/')
        .next()
        .unwrap_or(id)
        .trim_end_matches(".safetensors")
        .to_string()
}
const MIN_ZOOM: f32 = 0.1;
const MAX_ZOOM: f32 = 16.;
/// 배율을 슬라이더 위치(0~1)로, 또는 그 반대로 바꾼다(로그 스케일).
fn zoom_fraction(zoom: f32) -> f32 {
    (zoom.clamp(MIN_ZOOM, MAX_ZOOM) / MIN_ZOOM).ln() / (MAX_ZOOM / MIN_ZOOM).ln()
}
fn zoom_from_fraction(f: f32) -> f32 {
    MIN_ZOOM * (MAX_ZOOM / MIN_ZOOM).powf(f.clamp(0., 1.))
}
/// 막대 트랙 위 썸의 시작 위치와 길이. 확대하지 않아 스크롤할 내용이 없으면 None.
fn scroll_thumb(track: f32, view: f32, content: f32, offset: f32) -> Option<(f32, f32)> {
    if track <= 0. || content <= view {
        return None;
    }
    let len = (track * view / content).clamp(24., track);
    let travel = track - len;
    let progress = if travel <= 0. {
        0.
    } else {
        (offset / (content - view)).clamp(0., 1.)
    };
    Some((progress * travel, len))
}
fn app_icon() -> Option<Arc<RenderImage>> {
    let source = image::load_from_memory(include_bytes!("../app.png"))
        .ok()?
        .to_rgba8();
    let mut image = image::imageops::resize(&source, 64, 64, image::imageops::FilterType::Lanczos3);
    // GPUI render frames are BGRA, matching the video poster conversion.
    for pixel in image.pixels_mut() {
        pixel.0.swap(0, 2);
    }
    Some(Arc::new(RenderImage::new(vec![image::Frame::new(image)])))
}
fn fmt_duration(d: Duration) -> String {
    let secs = d.as_secs();
    let (h, m, s) = (secs / 3600, secs / 60 % 60, secs % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}
fn parse_ratio(text: &str) -> Option<(f32, f32)> {
    let t = text.trim().to_lowercase().replace(['x', '×', ':', '/'], ":");
    let mut parts = t.split(':').map(str::trim).filter(|s| !s.is_empty());
    let a: f32 = parts.next()?.parse().ok()?;
    let b: f32 = match parts.next() {
        Some(s) => s.parse().ok()?,
        None => 1.,
    };
    (parts.next().is_none() && a > 0. && b > 0. && a <= 64. && b <= 64.).then_some((a, b))
}
fn ratio_name(rw: f32, rh: f32) -> String {
    match RATIOS
        .iter()
        .find(|(_, w, h)| (*w as f32 / *h as f32 - rw / rh).abs() < 0.005)
    {
        Some((name, ..)) => (*name).to_string(),
        None => format!("{}:{}", fmt_num(rw), fmt_num(rh)),
    }
}
fn shape_box(rw: f32, rh: f32, side: f32) -> Div {
    let (bw, bh) = if rw >= rh {
        (side, side * rh / rw)
    } else {
        (side * rw / rh, side)
    };
    row()
        .justify_center()
        .items_center()
        .flex_none()
        .w(px(side + 6.))
        .h(px(side + 6.))
        .child(
            div()
                .w(px(bw.max(4.)))
                .h(px(bh.max(4.)))
                .rounded(px(3.))
                .border_1()
                .border_color(rgb(ACCENT))
                .bg(rgb(0x1d3a57)),
        )
}
fn apply_dark_titlebar() -> bool {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn FindWindowW(class: *const u16, title: *const u16) -> isize;
    }
    #[link(name = "dwmapi")]
    unsafe extern "system" {
        fn DwmSetWindowAttribute(
            hwnd: isize,
            attr: u32,
            value: *const core::ffi::c_void,
            size: u32,
        ) -> i32;
    }
    let title: Vec<u16> = "ImageWorker".encode_utf16().chain(std::iter::once(0)).collect();
    let hwnd = unsafe { FindWindowW(std::ptr::null(), title.as_ptr()) };
    if hwnd == 0 {
        return false;
    }
    // DWMWA_USE_IMMERSIVE_DARK_MODE first, then caption colours matching the panel.
    let on: i32 = 1;
    let caption: u32 = 0x2a201a;
    let border: u32 = 0x473830;
    let text: u32 = 0xf7eee9;
    unsafe {
        DwmSetWindowAttribute(hwnd, 20, (&on as *const i32).cast(), 4);
        DwmSetWindowAttribute(hwnd, 35, (&caption as *const u32).cast(), 4);
        DwmSetWindowAttribute(hwnd, 34, (&border as *const u32).cast(), 4);
        DwmSetWindowAttribute(hwnd, 36, (&text as *const u32).cast(), 4);
    }
    true
}
fn mcp_config() -> String {
    let exe = std::env::current_exe()
        .ok()
        .map(|p| p.with_file_name("iw.exe"))
        .unwrap_or_else(|| PathBuf::from("iw.exe"));
    let command = exe.to_string_lossy().replace('\\', "/");
    serde_json::to_string_pretty(&json!({
        "mcpServers": {
            "imageworker": {
                "command": command,
                "args": ["mcp"]
            }
        }
    }))
    .unwrap_or_default()
}
/// 편집 툴바의 Lanczos 리사이즈 작업.
#[derive(Clone, Debug)]
struct ResizeJob {
    input: PathBuf,
    output: PathBuf,
    format: String,
    /// 목표 크기. 32의 배수로 맞춘다.
    width: u32,
    height: u32,
    /// 리사이즈 대상이 현재 결과였는지.
    from_result: bool,
    /// 결과를 새 결과 이미지 대신 입력 이미지로 삼는다(동영상 입력).
    replace_input: bool,
}
/// 예약 큐에 넣는 작업. 생성과 업스케일을 같은 줄에 세운다.
enum Queued {
    Render(Job),
    Upscale {
        job: UpscaleJob,
        /// 업스케일 대상이 누른 시점의 결과 이미지였는지.
        from_result: bool,
        /// 진행 표시에 쓸 업스케일 모델 이름.
        name: String,
    },
}
impl Queued {
    fn output(&self) -> &PathBuf {
        match self {
            Self::Render(job) => &job.output,
            Self::Upscale { job, .. } => &job.output,
        }
    }
}
enum Command {
    Render(Vec<Job>),
    Enhance(TextJob),
    /// 업스케일 작업과, 업스케일 대상이 현재 결과였는지 여부.
    Upscale(UpscaleJob, bool),
    Resize(ResizeJob),
    Cuda(PathBuf),
    Clear,
    Reset,
}
enum Event {
    Loaded(Result<(Config, Catalog)>),
    Progress(String),
    Poster(PathBuf, image::RgbaImage),
    Source(PathBuf, image::RgbaImage),
    Done(Result<(Value, bool)>, Option<PathBuf>, bool),
    Enhanced(Result<String>),
    Upscaled(Result<Value>, PathBuf, bool),
    Resized(Result<Value>, ResizeJob),
    /// 동영상 디코더 준비 결과. 세션 번호와, Ok면 프레임 수신자가 들어 있다.
    Video(u64, PathBuf, Result<VideoData>),
    Cleared,
    Status(sysmon::Status),
}
/// 앱 안 재생 시 프레임의 최대 변 길이.
const PLAY_MAX: u32 = 720;
/// 재생 컨트롤 줄과 경로 표시가 차지하는 높이.
const PLAYER_CONTROLS: f32 = 70.;
/// 영역을 넘지 않으면서 비율을 유지하는 영상 표시 크기.
fn fit_video(image: &RenderImage, width: f32, height: f32) -> (f32, f32) {
    let size = image.size(0);
    let (iw, ih) = (size.width.0.max(1) as f32, size.height.0.max(1) as f32);
    let ratio = iw / ih;
    (width.min(height * ratio), height.min(width / ratio))
}
/// FFmpeg 디코더가 준비되면 GUI로 넘기는 값.
struct VideoData {
    width: u32,
    height: u32,
    fps: f32,
    duration: f32,
    frames: async_channel::Receiver<image::RgbaImage>,
    /// WAV(PCM)로 뽑은 오디오 파일. 오디오가 없는 영상이면 None.
    audio: Option<tempfile::TempPath>,
}
/// 앱 안에서 동영상을 재생하는 상태.
struct Player {
    path: PathBuf,
    /// 재생 세션 번호. 타이머가 자기 세션인지 확인한다.
    seq: u64,
    /// 디코더가 준비되기 전에는 None.
    frames: Option<async_channel::Receiver<image::RgbaImage>>,
    frame: Option<Arc<RenderImage>>,
    width: u32,
    height: u32,
    fps: f32,
    duration: f32,
    /// 탐색 위치(초)와 그 뒤로 받은 프레임 수.
    start: f32,
    index: u32,
    playing: bool,
    ended: bool,
    audio: Option<Audio>,
    audio_file: Option<tempfile::TempPath>,
}
impl Player {
    fn info(&self) -> media::VideoInfo {
        media::VideoInfo {
            width: self.width,
            height: self.height,
            fps: self.fps,
            duration: self.duration,
        }
    }
    /// 현재 재생 위치(초).
    fn position(&self) -> f32 {
        let pos = self.start + self.index as f32 / self.fps.max(1.);
        if self.duration > 0. {
            pos.min(self.duration)
        } else {
            pos
        }
    }
}
/// MCI(waveaudio)로 WAV를 재생한다. 영상에 소리가 있을 때만 쓴다.
struct Audio {
    alias: String,
}
impl Audio {
    /// 임시 WAV 파일을 열고 `from`초부터 재생한다. 실패하면 조용히 None.
    fn open(id: u64, file: &std::path::Path, from: f32) -> Option<Self> {
        let alias = format!("iw{id}");
        mci(&format!(
            "open \"{}\" type waveaudio alias {alias}",
            file.display()
        ))
        .ok()?;
        let audio = Self { alias };
        audio.play(from);
        Some(audio)
    }
    fn play(&self, from: f32) {
        let _ = mci(&format!(
            "play {} from {}",
            self.alias,
            (from.max(0.) * 1000.) as u32
        ));
    }
    fn pause(&self) {
        let _ = mci(&format!("pause {}", self.alias));
    }
    fn resume(&self) {
        let _ = mci(&format!("resume {}", self.alias));
    }
}
impl Drop for Audio {
    fn drop(&mut self) {
        let _ = mci(&format!("stop {}", self.alias));
        let _ = mci(&format!("close {}", self.alias));
    }
}
/// MCI 명령을 실행한다. 재생 장치가 없으면 오류 코드가 온다.
fn mci(command: &str) -> Result<()> {
    #[link(name = "winmm")]
    unsafe extern "system" {
        fn mciSendStringW(command: *const u16, ret: *mut u16, len: u32, callback: isize) -> u32;
    }
    let wide: Vec<u16> = command.encode_utf16().chain([0]).collect();
    let code = unsafe { mciSendStringW(wide.as_ptr(), std::ptr::null_mut(), 0, 0) };
    ensure!(code == 0, "{}", tr!("MCI 오류 {}", "MCI error {}", code));
    Ok(())
}
/// FFmpeg로 영상을 디코딩해 GUI로 프레임을 보낸다. 수신자가 사라지면 멈춘다.
fn stream_video(
    seq: u64,
    path: PathBuf,
    info: Option<media::VideoInfo>,
    start: f32,
    send: Sender<Event>,
) {
    let info = match info.map_or_else(|| media::video_info(&path), Ok) {
        Ok(info) => info,
        Err(e) => {
            let _ = send.send_blocking(Event::Video(seq, path, Err(e)));
            return;
        }
    };
    let mut stream = match media::VideoStream::open(&path, &info, PLAY_MAX, start) {
        Ok(stream) => stream,
        Err(e) => {
            let _ = send.send_blocking(Event::Video(seq, path, Err(e)));
            return;
        }
    };
    let (tx, rx) = async_channel::bounded(6);
    let data = VideoData {
        width: info.width,
        height: info.height,
        fps: info.fps,
        duration: info.duration,
        frames: rx,
        audio: media::video_audio(&path),
    };
    if send.send_blocking(Event::Video(seq, path, Ok(data))).is_err() {
        return;
    }
    let mut buf = vec![0u8; stream.width as usize * stream.height as usize * 3];
    while stream.read_frame(&mut buf).unwrap_or(false) {
        // GPUI가 그리는 BGRA 순서로 바꿔 보낸다.
        let mut image = image::RgbaImage::new(stream.width, stream.height);
        for (dst, src) in image.pixels_mut().zip(buf.chunks_exact(3)) {
            dst.0 = [src[2], src[1], src[0], 255];
        }
        if tx.send_blocking(image).is_err() {
            break;
        }
    }
}
#[derive(Clone, Copy, PartialEq)]
enum Page {
    Controls,
    Models,
    Loras,
    Upscalers,
}
#[derive(Clone, Copy)]
enum Pick {
    Image(bool),
    Root,
    Output,
    Cuda,
}
/// 브러시 크기 범위(이미지 짧은 변 대비 비율). 슬라이더는 로그 스케일이다.
const BRUSH_MIN: f32 = 0.004;
const BRUSH_MAX: f32 = 0.25;
fn brush_fraction(size: f32) -> f32 {
    (size.clamp(BRUSH_MIN, BRUSH_MAX) / BRUSH_MIN).ln() / (BRUSH_MAX / BRUSH_MIN).ln()
}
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
const MASK_PANEL: f32 = 208.;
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
        let i = (sy.min(height.saturating_sub(1)) * width + sx.min(width.saturating_sub(1))) as usize;
        let a = mask.get(i).copied().unwrap_or(0) as f32 / 255.;
        let c = coverage.get(i).copied().unwrap_or(0) as f32 / 255. * opacity;
        let restored = a + (1. - a) * c;
        let v = ((1. - restored) * 255.).round() as u8;
        *pixel = image::Rgba([v, v, v, 255]);
    }
    Arc::new(RenderImage::new(vec![image::Frame::new(rgba)]))
}
/// 브러시 크기·불투명도 슬라이더. 확대 슬라이더와 같은 모양이다.
fn brush_slider(
    id: &'static str,
    fraction: f32,
    track: Rc<Cell<Bounds<Pixels>>>,
    which: u8,
    cx: &mut Context<Studio>,
) -> Stateful<Div> {
    let f = fraction.clamp(0., 1.);
    div()
        .id(id)
        .relative()
        .flex_none()
        .w(px(110.))
        .h(px(22.))
        .cursor_pointer()
        .child(
            div()
                .absolute()
                .left_0()
                .right_0()
                .top(px(9.))
                .h(px(4.))
                .rounded(px(2.))
                .bg(rgb(0x293240)),
        )
        .child(
            div()
                .absolute()
                .left_0()
                .top(px(9.))
                .h(px(4.))
                .w(relative(f))
                .rounded(px(2.))
                .bg(rgb(ACCENT)),
        )
        .child(
            div()
                .absolute()
                .left(relative(f))
                .top(px(4.))
                .ml(px(-6.))
                .size(px(12.))
                .rounded(px(6.))
                .bg(rgb(TEXT)),
        )
        .child(
            canvas(move |b, _, _| track.set(b), |_, _, _, _| {})
                .absolute()
                .inset_0()
                .size_full(),
        )
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(move |s, e: &MouseDownEvent, _, cx| {
                s.brush_slider = Some(which);
                s.brush_slide(which, e.position);
                cx.notify()
            }),
        )
}
/// 브러시 한 획. 실행 취소 때 남은 획을 처음부터 다시 그린다.
struct Stroke {
    points: Vec<(f32, f32)>,
    radius: f32,
    opacity: f32,
}
impl Stroke {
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
const PREVIEW_MAX: u32 = 2048;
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
/// Solid black over a source image, or original pixels over an edited result.
/// Keep RGBA for source paint: untouched transparent pixels must stay transparent.
enum BrushImages {
    Paint { base: image::RgbaImage, preview: image::RgbaImage },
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
    fn frame(&self, mask: &[u8], coverage: &[u8], opacity: f32) -> Arc<RenderImage> {
        let dims = self.dimensions();
        match self {
            Self::Paint { preview, .. } => {
                let mut rgba = black_composite(preview, mask, coverage, opacity, dims);
                for pixel in rgba.pixels_mut() { pixel.0.swap(0, 2); }
                Arc::new(RenderImage::new(vec![image::Frame::new(rgba)]))
            }
            Self::Restore { preview_base, preview_original, .. } => {
                render_preview(preview_base, preview_original, mask, coverage, opacity, dims.0, dims.1)
            }
        }
    }
}
fn black_composite(
    base: &image::RgbaImage, mask: &[u8], coverage: &[u8], opacity: f32, (w, h): (u32, u32),
) -> image::RgbaImage {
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
            if mask[i] == 0 && (coverage[i] == 0 || opacity == 0.) { continue; }
            let done = f32::from(mask[i]) / 255.;
            let a = done + (1. - done) * f32::from(coverage[i]) / 255. * opacity;
            let keep = (1. - a) * f32::from(pixel[3]) / 255.;
            let alpha = a + keep;
            for c in &mut pixel.0[..3] { *c = (f32::from(*c) * (keep / alpha)).round() as u8; }
            pixel[3] = (alpha * 255.).round() as u8;
        }
    }
    out
}
struct BrushState {
    images: BrushImages,
    /// 누적 복원 정도(0~255).
    mask: Vec<u8>,
    /// 그리는 중인 획의 자국(0~255).
    coverage: Vec<u8>,
    frame: Arc<RenderImage>,
    /// 우측 패널에 보여 줄 복원 마스크 흑백 썸네일.
    mask_preview: Option<Arc<RenderImage>>,
    strokes: Vec<Stroke>,
    current: Option<Stroke>,
    shown: Instant,
}
impl BrushState {
    fn restore(base: image::RgbImage, original: image::RgbImage) -> Self {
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
        Self::new(BrushImages::Restore { base, original, preview_base, preview_original, original_preview })
    }
    fn paint(base: image::RgbaImage) -> Self {
        let (pw, ph) = preview_size(base.width(), base.height());
        let preview = if (pw, ph) == base.dimensions() { base.clone() } else {
            image::imageops::resize(&base, pw, ph, image::imageops::FilterType::Triangle)
        };
        Self::new(BrushImages::Paint { base, preview })
    }
    fn new(images: BrushImages) -> Self {
        let (w, h) = images.dimensions();
        let len = w as usize * h as usize;
        let mask = vec![0; len];
        let coverage = vec![0; len];
        let frame = images.frame(&mask, &coverage, 0.);
        let mask_preview = matches!(images, BrushImages::Restore { .. }).then(|| render_mask(&mask, &coverage, 0., w, h));
        Self {
            images,
            mask,
            coverage,
            frame,
            mask_preview,
            strokes: vec![],
            current: None,
            shown: Instant::now(),
        }
    }
    fn size(&self) -> (f32, f32) {
        let (w, h) = self.images.dimensions();
        (w as f32, h as f32)
    }
    /// 새 획을 시작한다. 이전 획의 자국 버퍼를 비우고 첫 점을 찍는다.
    fn begin(&mut self, point: (f32, f32), radius: f32, opacity: f32) {
        self.coverage.fill(0);
        self.current = Some(Stroke {
            points: vec![point],
            radius,
            opacity,
        });
        let (w, h) = self.images.dimensions();
        media::brush_stamp(&mut self.coverage, w, h, point.0, point.1, radius);
        self.refresh(true);
    }
    /// 끌고 있는 동안 이전 점과 이어 자국을 남긴다. 미리보기는 40ms 간격으로만 갱신한다.
    fn extend(&mut self, point: (f32, f32)) {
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
        let (w, h) = self.images.dimensions();
        media::brush_segment(&mut self.coverage, w, h, last, point, radius);
        self.refresh(false);
    }
    /// 획을 끝내 복원 정도에 합친다.
    fn end(&mut self) {
        let Some(stroke) = self.current.take() else {
            return;
        };
        let (w, h) = self.images.dimensions();
        media::restore_fold_rect(
            &mut self.mask,
            &self.coverage,
            w,
            h,
            stroke.bounds(w, h),
            stroke.opacity,
        );
        self.strokes.push(stroke);
        self.coverage.fill(0);
        self.refresh(true);
    }
    /// 마지막 획을 취소하고 남은 획을 처음부터 다시 그린다.
    fn undo(&mut self) -> bool {
        if self.strokes.pop().is_none() {
            return false;
        }
        self.replay();
        true
    }
    fn replay(&mut self) {
        let strokes = std::mem::take(&mut self.strokes);
        let (w, h) = self.images.dimensions();
        self.mask.fill(0);
        self.coverage.fill(0);
        self.current = None;
        for stroke in &strokes {
            self.coverage.fill(0);
            if let Some(&first) = stroke.points.first() {
                media::brush_stamp(&mut self.coverage, w, h, first.0, first.1, stroke.radius);
                for pair in stroke.points.windows(2) {
                    media::brush_segment(&mut self.coverage, w, h, pair[0], pair[1], stroke.radius);
                }
            }
            media::restore_fold_rect(
                &mut self.mask,
                &self.coverage,
                w,
                h,
                stroke.bounds(w, h),
                stroke.opacity,
            );
        }
        self.strokes = strokes;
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
        self.frame = self.images.frame(&self.mask, &self.coverage, opacity);
        if self.mask_preview.is_some() {
            self.mask_preview = Some(render_mask(&self.mask, &self.coverage, opacity, w, h));
        }
        self.shown = Instant::now();
    }
    /// 원본 해상도로 합성한 결과. 저장할 때만 계산한다.
    fn composite(&self) -> image::DynamicImage {
        let opacity = self.current.as_ref().map_or(0., |s| s.opacity);
        match &self.images {
            BrushImages::Paint { base, .. } => black_composite(base, &self.mask, &self.coverage, opacity, base.dimensions()).into(),
            BrushImages::Restore { base, original, .. } => {
                let mut out = base.clone();
                media::restore_composite(base, original, &self.mask, &self.coverage, opacity, &mut out);
                out.into()
            }
        }
    }
}
struct Studio {
    cfg: Config,
    cat: Catalog,
    current: usize,
    page: Page,
    settings: Settings,
    fields: BTreeMap<String, Field>,
    prompt: Field,
    negative: Field,
    search: Field,
    input: Option<PathBuf>,
    /// 현재 레퍼런스 모델에서 함께 선택한 추가 이미지. input이 첫 장이다.
    refs: Vec<PathBuf>,
    mask: Option<PathBuf>,
    result: Option<PathBuf>,
    /// 결과를 만들 때 쓴 원본 입력. 브러시는 현재 입력이 아니라 이 파일을 되살린다.
    result_input: Option<PathBuf>,
    video_result: bool,
    poster: Option<Arc<RenderImage>>,
    /// 동영상 재생 상태. 결과가 바뀌면 버린다.
    player: Option<Player>,
    /// 재생 세션 번호.
    player_seq: u64,
    /// 타이머 번호. 일시정지/재개가 겹쳐 타이머가 둘로 늘지 않게 한다.
    tick_seq: u64,
    /// 반복 재생 여부.
    loop_play: bool,
    /// 재생 막대 위치를 재는 데 쓴다.
    seek_track: Rc<Cell<Bounds<Pixels>>>,
    /// 동영상 히스토리 썸네일.
    thumbs: HashMap<PathBuf, Arc<RenderImage>>,
    /// AVIF 입력은 gpui가 직접 디코딩하지 못해 FFmpeg로 만든 미리보기를 쓴다.
    source_frame: Option<(PathBuf, Arc<RenderImage>)>,
    icon: Option<Arc<RenderImage>>,
    /// (경로, 동영상 여부)
    history: Vec<(PathBuf, bool)>,
    source: bool,
    bounds: Rc<Cell<Bounds<Pixels>>>,
    start: Option<(f32, f32)>,
    region: Option<[f32; 4]>,
    /// Result restoration and source painting have independent lifetimes across tabs.
    brush: Option<BrushState>,
    source_paint: Option<BrushState>,
    painting: bool,
    /// Workers take immutable paths, not live brush buffers. Keep their PNGs through
    /// queueing, changing inputs and result restoration; TempDir cleans up on exit.
    paint_dir: Option<tempfile::TempDir>,
    paint_snapshot: Option<PathBuf>,
    brush_size: f32,
    brush_opacity: f32,
    brush_size_track: Rc<Cell<Bounds<Pixels>>>,
    brush_opacity_track: Rc<Cell<Bounds<Pixels>>>,
    /// 드래그 중인 브러시 슬라이더(0=크기, 1=불투명도).
    brush_slider: Option<u8>,
    /// 브러시 커서 원을 그릴 위치(이미지 영역 0~1).
    brush_hover: Option<(f32, f32)>,
    /// 오버레이의 왼쪽 위 위치(미리보기 기준 px). 옮기기 전에는 기본 위치를 쓴다.
    brush_pos: Option<(f32, f32)>,
    mask_pos: Option<(f32, f32)>,
    /// 드래그 중인 오버레이(0=브러시 막대, 1=마스크), 시작 커서, 시작 위치.
    overlay_drag: Option<(u8, Point<Pixels>, (f32, f32))>,
    /// 오버레이의 실제 크기. 미리보기 밖으로 나가지 않게 제한할 때 쓴다.
    brush_panel_size: Rc<Cell<(f32, f32)>>,
    mask_panel_size: Rc<Cell<(f32, f32)>>,
    /// 선택 영역 프레임 표시 여부.
    frame_show: bool,
    zoom: f32,
    center: (f32, f32),
    pan: Option<(Point<Pixels>, (f32, f32))>,
    zoom_track: Rc<Cell<Bounds<Pixels>>>,
    zoom_drag: bool,
    /// 스크롤 막대 드래그: 축(0=가로, 1=세로), 시작 커서, 시작 중심.
    scroll_drag: Option<(u8, Point<Pixels>, (f32, f32))>,
    fit: Rc<Cell<(f32, f32)>>,
    area: Rc<Cell<(f32, f32)>>,
    status: String,
    busy: bool,
    queue: VecDeque<Queued>,
    count: u32,
    warm: bool,
    error: bool,
    stats: sysmon::Status,
    mp: Field,
    /// 편집 툴바 리사이즈 크기(MP) 입력.
    resize_mp: Field,
    ratio: Field,
    aspect: (f32, f32),
    landscape: bool,
    ratio_open: bool,
    /// 펼쳐 둔 선택지 항목(샘플러·스케줄러). 한 번에 하나만 연다.
    open_choice: Option<&'static str>,
    mp_synced: String,
    ratio_synced: String,
    /// 동영상 길이(초) 필드. 프레임·FPS와 서로 맞춘다.
    duration: Field,
    duration_synced: String,
    frames_synced: String,
    fps_synced: String,
    title_dark: bool,
    mcp_open: bool,
    settings_open: bool,
    about_open: bool,
    enhance: bool,
    /// 확장 후 바로 생성을 이어갈지 여부.
    enhance_generate: bool,
    /// 확장으로 덮어쓰기 전 프롬프트. 되돌리기에 사용한다.
    prompt_undo: Option<String>,
    started: Option<Instant>,
    progress: Option<(&'static str, u32, u32)>,
    loading: String,
    diffusion_upscale: bool,
    commands: mpsc::Sender<Command>,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
}
impl Studio {
    fn new(cx: &mut Context<Self>) -> Self {
        let (tx, rx) = mpsc::channel();
        let (events, inbox) = async_channel::unbounded();
        let send = events.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        thread::spawn(move || {
            let mut session = Session::default();
            loop {
                let cmd = if session.active() {
                    match rx.recv_timeout(imageworker::session::IDLE) {
                        Ok(c) => c,
                        Err(mpsc::RecvTimeoutError::Timeout) => Command::Clear,
                        Err(_) => break,
                    }
                } else {
                    let Ok(c) = rx.recv() else { break };
                    c
                };
                match cmd {
                    Command::Render(jobs) => {
                        let total = jobs.len();
                        for (index, job) in jobs.into_iter().enumerate() {
                            let input = job.input.clone();
                            let result = session.run(&job, &stop, |s| {
                                stop.load(Ordering::Relaxed)
                                    || send.send_blocking(Event::Progress(s.into())).is_ok()
                            });
                            let last = index + 1 == total
                                || result.is_err()
                                || stop.load(Ordering::Relaxed);
                            if send
                                .send_blocking(Event::Done(
                                    result.map(|v| (v, job.model.video())),
                                    input,
                                    last,
                                ))
                                .is_err()
                                || last
                            {
                                break;
                            }
                        }
                    }
                    Command::Clear => {
                        session.clear();
                        let _ = send.send_blocking(Event::Cleared);
                    }
                    Command::Reset => session.clear(),
                    Command::Cuda(cuda) => session.set_cuda(cuda),
                    Command::Enhance(job) => {
                        let result = session.generate_text(&job, &stop);
                        let _ = send.send_blocking(Event::Enhanced(result));
                    }
                    Command::Upscale(job, from_result) => {
                        let input = job.input.clone();
                        let result = session.upscale(&job, |s| {
                            send.send_blocking(Event::Progress(s.into())).is_ok()
                                && !stop.load(Ordering::Relaxed)
                        });
                        let _ = send.send_blocking(Event::Upscaled(result, input, from_result));
                    }
                    Command::Resize(job) => {
                        let result = media::resize_image(
                            &job.input,
                            &job.output,
                            &job.format,
                            job.width,
                            job.height,
                        )
                        .map(|()| {
                            json!({
                                "path": job.output,
                                "width": job.width,
                                "height": job.height,
                            })
                        });
                        let _ = send.send_blocking(Event::Resized(result, job));
                    }
                }
            }
        });
        cx.spawn(async move |this, cx| {
            while let Ok(event) = inbox.recv().await {
                if this.update(cx, |s, cx| s.event(event, cx)).is_err() {
                    break;
                }
            }
        })
        .detach();
        let cfg = Config::default();
        let settings = Model {
            id: String::new(),
            family: Family::ZImageTurbo,
            missing: vec![],
            preset_lora: None,
            files: BTreeMap::new(),
        }
        .defaults();
        let search = field("", cx);
        cx.observe(&search, |_, _, cx| cx.notify()).detach();
        let mp = field("1", cx);
        let resize_mp = field("2", cx);
        cx.observe(&resize_mp, |s, ev, cx| {
            let Some(mp) = parse_mp(&ev.read(cx).text()) else {
                return;
            };
            if s.cfg.resize_mp.is_some_and(|v| (v - mp).abs() < 0.005) {
                return;
            }
            let mut updated = s.cfg.clone();
            updated.resize_mp = Some(mp);
            match updated.save() {
                Ok(()) => s.cfg = updated,
                Err(e) => s.fail(e),
            }
        })
        .detach();
        let ratio = field("", cx);
        cx.observe(&mp, |s, e, cx| {
            let text = e.read(cx).text().trim().to_string();
            if text == s.mp_synced {
                return;
            }
            s.mp_synced = text.clone();
            let value = text.parse::<f32>().unwrap_or(1.);
            s.sync_size(value.max(0.05), cx);
            cx.notify()
        })
        .detach();
        cx.observe(&ratio, |s, e, cx| {
            let text = e.read(cx).text().trim().to_string();
            if text == s.ratio_synced {
                return;
            }
            s.ratio_synced = text.clone();
            if let Some(aspect) = parse_ratio(&text) {
                s.aspect = aspect;
                let value = s.mp.read(cx).text().trim().parse::<f32>().unwrap_or(1.);
                s.sync_size(value.max(0.05), cx);
                cx.notify()
            }
        })
        .detach();
        let duration = field("", cx);
        cx.observe(&duration, |s, e, cx| {
            let text = e.read(cx).text().trim().to_string();
            if text == s.duration_synced || !s.is_video() {
                return;
            }
            s.duration_synced = text.clone();
            if let Some(frames) = s.frames_from_duration(&text, cx) {
                s.set_frames(frames, cx);
            }
            cx.notify()
        })
        .detach();
        let monitor = events.clone();
        thread::spawn(move || {
            let mut sampler = sysmon::Monitor::new();
            loop {
                if monitor.send_blocking(Event::Status(sampler.sample())).is_err() {
                    break;
                }
                thread::sleep(std::time::Duration::from_millis(1500));
            }
        });
        let mut s = Self {
            search,
            mp,
            resize_mp,
            ratio,
            duration,
            cfg,
            cat: Catalog::default(),
            current: 0,
            page: Page::Controls,
            settings: settings.clone(),
            fields: BTreeMap::new(),
            prompt: cx.new(|cx| {
                BlockEditor::new(String::new(), font(FONT), cx)
                    .min_height(px(66.))
                    .max_height(px(66.))
            }),
            negative: cx.new(|cx| {
                BlockEditor::new(DEFAULT_NEGATIVE.to_string(), font(FONT), cx)
                    .min_height(px(34.))
                    .max_height(px(34.))
            }),
            input: None,
            refs: Vec::new(),
            mask: None,
            result: None,
            result_input: None,
            video_result: false,
            poster: None,
            player: None,
            player_seq: 0,
            tick_seq: 0,
            loop_play: false,
            seek_track: Default::default(),
            thumbs: HashMap::new(),
            source_frame: None,
            icon: app_icon(),
            history: vec![],
            source: false,
            bounds: Default::default(),
            start: None,
            region: None,
            brush: None,
            source_paint: None,
            painting: false,
            paint_dir: None,
            paint_snapshot: None,
            brush_size: 0.05,
            brush_opacity: 1.,
            brush_size_track: Default::default(),
            brush_opacity_track: Default::default(),
            brush_slider: None,
            brush_hover: None,
            brush_pos: None,
            mask_pos: None,
            overlay_drag: None,
            brush_panel_size: Default::default(),
            mask_panel_size: Default::default(),
            frame_show: true,
            zoom: 1.,
            center: (0.5, 0.5),
            pan: None,
            zoom_track: Default::default(),
            zoom_drag: false,
            scroll_drag: None,
            fit: Default::default(),
            area: Default::default(),
            status: t("모델 목록을 읽는 중…", "Reading model list…").into(),
            busy: false,
            queue: VecDeque::new(),
            count: 1,
            warm: false,
            error: false,
            stats: sysmon::Status::default(),
            aspect: (1., 1.),
            landscape: false,
            ratio_open: false,
            open_choice: None,
            mp_synced: String::new(),
            ratio_synced: String::new(),
            duration_synced: String::new(),
            frames_synced: String::new(),
            fps_synced: String::new(),
            title_dark: false,
            mcp_open: false,
            settings_open: false,
            about_open: false,
            enhance: false,
            enhance_generate: false,
            prompt_undo: None,
            started: None,
            progress: None,
            loading: String::new(),
            diffusion_upscale: false,
            commands: tx,
            events,
            cancel,
        };
        s.load(settings, cx);
        s.scan(None);
        s
    }
    fn scan(&self, root: Option<PathBuf>) {
        let send = self.events.clone();
        thread::spawn(move || {
            let _ = send.send_blocking(Event::Loaded((|| {
                let mut cfg = Config::read()?;
                if let Some(path) = root {
                    cfg.root = path;
                }
                let cat = Catalog::scan(&cfg.root)?;
                ensure!(
                    !cat.models.is_empty(),
                    t("지원하는 모델이 없습니다", "No supported models found")
                );
                Ok((cfg, cat))
            })()));
        });
    }
    fn event(&mut self, event: Event, cx: &mut Context<Self>) {
        if !matches!(
            event,
            Event::Poster(..) | Event::Source(..) | Event::Cleared | Event::Status(..)
        ) {
            self.error = false;
        }
        match event {
            Event::Status(s) => self.stats = s,
            Event::Enhanced(result) => {
                self.busy = false;
                self.progress = None;
                self.started = None;
                let generate = std::mem::take(&mut self.enhance_generate);
                match result {
                    _ if self.cancel.load(Ordering::Relaxed) => {
                        // Stop may race the last token/event: keep the original prompt and never dispatch.
                        self.prompt_undo = None;
                        self.status = t("취소됨", "Cancelled").into();
                    }
                    Ok(text) if !text.trim().is_empty() => {
                        let text = text.trim().to_string();
                        self.prompt.update(cx, |field, cx| field.set_text(text, cx));
                        if generate {
                            if let Err(e) = self.start(cx) {
                                self.fail(e)
                            }
                        } else {
                            self.status =
                                t("프롬프트를 확장했습니다", "Prompt enhanced").into();
                        }
                    }
                    Ok(_) => {
                        self.prompt_undo = None;
                        self.error = true;
                        self.status = t(
                            "프롬프트 확장 결과가 비어 있습니다",
                            "Prompt enhancement returned nothing",
                        )
                        .into();
                    }
                    Err(e) => {
                        self.prompt_undo = None;
                        self.fail(e)
                    }
                }
            }
            Event::Poster(path, mut image) => {
                for pixel in image.pixels_mut() {
                    pixel.0.swap(0, 2);
                }
                let frame = Arc::new(RenderImage::new(vec![image::Frame::new(image)]));
                // 히스토리 썸네일로도 쓴다.
                self.thumbs.insert(path.clone(), frame.clone());
                if self.result.as_ref() == Some(&path) {
                    self.poster = Some(frame);
                }
            }
            Event::Video(seq, path, result) => {
                let mut start = None;
                let mut still = None;
                let mut failed = None;
                // 이전 세션 스트림의 늦은 이벤트는 무시한다.
                if let Some(player) = self
                    .player
                    .as_mut()
                    .filter(|p| p.seq == seq && p.path == path)
                {
                    match result {
                        Ok(data) => {
                            player.frames = Some(data.frames);
                            player.width = data.width;
                            player.height = data.height;
                            player.fps = data.fps;
                            player.duration = data.duration;
                            // 오디오는 재생 중일 때만 시작한다. 일시정지 상태면 재개할 때 연다.
                            if let Some(wav) = data.audio {
                                if player.playing {
                                    player.audio = Audio::open(player.seq, &wav, player.start);
                                }
                                player.audio_file = Some(wav);
                            }
                            if player.playing {
                                start = Some(player.seq);
                            } else {
                                still = Some(player.seq);
                            }
                        }
                        Err(e) => failed = Some(e),
                    }
                }
                if let Some(e) = failed {
                    self.player = None;
                    self.fail(e);
                }
                if let Some(seq) = start {
                    self.spawn_ticker(seq, cx);
                } else if let Some(seq) = still {
                    // 일시정지 상태로 탐색했으면 그 위치의 프레임 한 장을 받아 온다.
                    self.spawn_still(seq, cx);
                }
            }
            Event::Source(path, mut image) => {
                if self.input.as_ref() == Some(&path) {
                    for pixel in image.pixels_mut() {
                        pixel.0.swap(0, 2);
                    }
                    self.source_frame = Some((
                        path,
                        Arc::new(RenderImage::new(vec![image::Frame::new(image)])),
                    ));
                }
            }
            Event::Loaded(Ok((cfg, cat))) => {
                self.current = cat
                    .models
                    .iter()
                    .position(|m| m.id == cfg.last)
                    .unwrap_or_default();
                self.cfg = cfg;
                let _ = self.commands.send(Command::Cuda(self.cfg.cuda.clone()));
                apply_language(self.cfg.lang.as_deref());
                if let Some(mp) = self.cfg.resize_mp.filter(|v| v.is_finite() && *v > 0.) {
                    self.resize_mp
                        .update(cx, |f, cx| f.set_text(fmt_num(mp), cx));
                }
                self.cat = cat;
                self.select(self.current, cx);
                self.status = tr!(
                    "모델 {}개   ·   LoRA {}개",
                    "{} models   ·   {} LoRAs",
                    self.cat.models.len(),
                    self.cat.loras.len()
                );
                if Config::read().is_ok_and(|c| c.root != self.cfg.root)
                    && let Err(e) = self.cfg.save()
                {
                    self.fail(e)
                }
            }
            Event::Loaded(Err(e)) => self.fail(e),
            Event::Progress(s) => {
                let mut words = s.split_whitespace();
                let stage = words.next().unwrap_or_default();
                let phase = if self.diffusion_upscale && stage != "loading" {
                    // The DGL tile pipeline alternates vae_encode/vae_decode per tile;
                    // keep one steady label while the diffusion upscaler runs.
                    t("업스케일 중", "Upscaling")
                } else {
                    match stage {
                        "sampling" => t("샘플링", "Sampling"),
                        "loading" => t("모델 불러오는 중", "Loading model"),
                        "tiling" => t("타일 처리", "Tiling"),
                        "vae_encode" => t("이미지 인코딩", "Encoding image"),
                        "vae_decode" => t("이미지 디코딩", "Decoding image"),
                        "executing" => t("실행 중", "Running"),
                        _ => t("준비 중", "Preparing"),
                    }
                };
                let done = words.next().and_then(|w| w.parse::<u32>().ok());
                let total = words.next().and_then(|w| w.parse::<u32>().ok());
                let mut text = if stage == "loading" && !self.loading.is_empty() {
                    format!("{phase}   ·   {}", self.loading)
                } else {
                    phase.to_owned()
                };
                if let (Some(current), Some(total)) = (done, total)
                    && total > 0
                {
                    text.push_str(&format!("   {current} / {total}"));
                }
                self.status = text;
                match (done, total) {
                    (Some(done), Some(total)) if total > 0 => {
                        self.progress = Some((phase, done, total));
                    }
                    _ if self.progress.is_some_and(|(p, ..)| p != phase) => {
                        self.progress = None
                    }
                    _ => {}
                }
            }
            Event::Done(result, input, last) => {
                self.busy = !last;
                self.warm = result.is_ok();
                self.progress = None;
                self.started = (!last).then(Instant::now);
                match result {
                    Ok((v, video)) => {
                        let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
                        self.status = tr!(
                            "완료   ·   {:.2}초   ·   Seed {}   ·   {}",
                            "Done   ·   {:.2}s   ·   Seed {}   ·   {}",
                            v["seconds"].as_f64().unwrap_or_default(),
                            v["seed"],
                            path.file_name().unwrap().to_string_lossy()
                        );
                        if video {
                            self.status.push_str(&format!(
                                "   ·   {} frames / {} fps",
                                v["frames"], v["fps"]
                            ));
                        }
                        self.result = Some(path.clone());
                        self.result_input = input;
                        self.video_result = video;
                        self.poster = None;
                        self.player = None;
                        self.switch_view(false);
                        self.reset_view();
                        self.brush = None;
                        if video {
                            let send = self.events.clone();
                            let target = path.clone();
                            thread::spawn(move || {
                                if let Ok(frame) = media::video_poster(&target) {
                                    let _ = send.send_blocking(Event::Poster(target, frame));
                                }
                            });
                        }
                        self.remember(path, video);
                    }
                    Err(e) => self.fail(e),
                }
                // 큐에 남은 작업이 있으면 하나만 꺼내 이어서 실행한다.
                if last && let Err(e) = self.advance() {
                    self.fail(e)
                }
            }
            Event::Upscaled(result, input, from_result) => {
                self.busy = false;
                self.warm = result.is_ok();
                self.progress = None;
                self.started = None;
                self.diffusion_upscale = false;
                match result {
                    Ok(v) => {
                        let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
                        self.status = tr!(
                            "업스케일 완료   ·   {}×{}   ·   {:.2}초   ·   {}",
                            "Upscale done   ·   {}×{}   ·   {:.2}s   ·   {}",
                            v["width"],
                            v["height"],
                            v["seconds"].as_f64().unwrap_or_default(),
                            path.file_name().unwrap().to_string_lossy()
                        );
                        self.result = Some(path.clone());
                        // 현재 결과를 업스케일한 경우에는 브러시가 되살릴 원본을 그대로 둔다.
                        if !from_result {
                            self.result_input = Some(input);
                        }
                        self.video_result = false;
                        self.poster = None;
                        self.player = None;
                        self.switch_view(false);
                        self.reset_view();
                        self.brush = None;
                        self.remember(path, false);
                    }
                    Err(e) => self.fail(e),
                }
                // 큐에 남은 작업이 있으면 하나만 꺼내 이어서 실행한다.
                if let Err(e) = self.advance() {
                    self.fail(e)
                }
            }
            Event::Resized(result, job) => {
                self.busy = false;
                self.progress = None;
                self.started = None;
                match result {
                    Ok(v) => {
                        let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
                        if job.replace_input {
                            // 동영상 입력 이미지는 리사이즈한 파일을 새 입력으로 삼는다.
                            self.input(Some(path.clone()), cx);
                            self.status = size_status(
                                t("리사이즈 완료   ·   ", "Resize done   ·   "),
                                &path,
                            );
                            self.remember(path, false);
                        } else {
                            self.status = tr!(
                                "리사이즈 완료   ·   {}×{}   ·   {}",
                                "Resize done   ·   {}×{}   ·   {}",
                                v["width"],
                                v["height"],
                                path.file_name().unwrap().to_string_lossy()
                            );
                            self.result = Some(path.clone());
                            if !job.from_result {
                                self.result_input = Some(job.input.clone());
                            }
                            self.video_result = false;
                            self.poster = None;
                            self.player = None;
                            self.switch_view(false);
                            self.reset_view();
                            self.brush = None;
                            self.remember(path, false);
                        }
                    }
                    Err(e) => self.fail(e),
                }
            }
            Event::Cleared => {
                self.warm = false;
                if !self.busy && !self.error {
                    self.status =
                        t("GPU 작업 메모리를 정리했습니다", "Cleared GPU working memory").into()
                }
            }
        }
        cx.notify()
    }
    fn fail(&mut self, e: anyhow::Error) {
        self.status = format!("{e:#}");
        self.error = true
    }
    fn select(&mut self, i: usize, cx: &mut Context<Self>) {
        self.current = i;
        if self.cat.models[i].video() {
            self.region = None;
            self.mask = None;
            self.brush = None;
        }
        self.page = Page::Controls;
        let m = &self.cat.models[i];
        let changed = self.cfg.last != m.id;
        let keep_size = !m.video() && m.preset_lora.is_none();
        let hires_fix_ok = m.hires_fix_supported();
        self.cfg.last = m.id.clone();
        self.status = if m.missing.is_empty() {
            m.id.clone()
        } else {
            tr!("누락 {:?}", "missing {:?}", m.missing)
        };
        self.error = !m.missing.is_empty();
        self.load(self.cfg.settings(m), cx);
        // 지원하지 않는 패밀리로 바꾸면 Hires fix를 끈다.
        if !hires_fix_ok {
            self.settings.hires_fix = false;
        }
        if keep_size {
            self.apply_saved_size(cx);
        }
        if changed && let Err(e) = self.cfg.save() {
            self.fail(e)
        }
    }
    /// 업스케일 모델 선택을 저장해 다음 실행에서도 이어지게 한다.
    fn remember_upscale(&mut self, id: String) {
        self.settings.upscale = id.clone();
        if self.cfg.upscale == id {
            return;
        }
        let mut updated = self.cfg.clone();
        updated.upscale = id;
        match updated.save() {
            Ok(()) => self.cfg = updated,
            Err(e) => self.fail(e),
        }
    }
    fn load(&mut self, s: Settings, cx: &mut Context<Self>) {
        self.fields.clear();
        for (k, v) in json!(&s).as_object().unwrap() {
            if v.is_number() || k == "sampler" || k == "scheduler" {
                self.fields.insert(
                    k.clone(),
                    field(
                        v.as_str()
                            .map(String::from)
                            .unwrap_or_else(|| v.to_string()),
                        cx,
                    ),
                );
            }
        }
        for (i, l) in s.loras.iter().enumerate() {
            self.fields.insert(format!("l{i}"), field(l.weight, cx));
        }
        let g = gcd(s.width, s.height).max(1);
        let (rw, rh) = ((s.width / g) as f32, (s.height / g) as f32);
        let preset = RATIOS
            .iter()
            .find(|(_, w, h)| (*w as f32 / *h as f32 - rw / rh).abs() < 0.005);
        self.aspect = preset.map_or((rw, rh), |(_, w, h)| (*w as f32, *h as f32));
        let custom = if preset.is_some() {
            String::new()
        } else {
            format!("{}:{}", rw as u32, rh as u32)
        };
        self.ratio_synced = custom.clone();
        self.ratio.update(cx, |f, cx| f.set_text(custom, cx));
        let text = mp_text(s.width, s.height);
        self.mp_synced = text.clone();
        self.mp.update(cx, |f, cx| f.set_text(text, cx));
        self.ratio_open = false;
        self.open_choice = None;
        self.settings = s;
        if !self.cfg.upscale.is_empty() && self.cat.upscalers.contains_key(&self.cfg.upscale) {
            self.settings.upscale = self.cfg.upscale.clone();
        }
        self.sync_video_fields(cx);
        self.apply_input_size(cx);
    }
    fn read(&self, cx: &App) -> Result<Settings> {
        let mut v = json!(&self.settings);
        for (k, input) in &self.fields {
            let text = input.read(cx).text();
            let text = text.trim();
            if let Some(i) = k.strip_prefix('l') {
                v["loras"][i.parse::<usize>()?]["weight"] =
                    json!(text.parse::<f32>().context(t("LoRA 강도", "LoRA strength"))?);
            } else if v[k].is_number() {
                v[k] = serde_json::from_str(text).context(k.clone())?
            } else {
                v[k] = json!(text)
            }
        }
        Ok(serde_json::from_value(v)?)
    }
    /// 현재 모델이 동영상인지.
    fn is_video(&self) -> bool {
        self.cat.models.get(self.current).is_some_and(Model::video)
    }
    /// 현재 모델이 레퍼런스 이미지를 받는지.
    fn reference(&self) -> bool {
        self.cat.models.get(self.current).is_some_and(Model::reference)
    }
    /// 여러 레퍼런스가 선택되어 원본 화면에 모두 표시 중인지.
    fn showing_references(&self) -> bool {
        self.source && !self.painting && self.reference() && !self.refs.is_empty()
    }
    /// 히스토리에서 선택된 입력인지. 레퍼런스 모델은 추가 레퍼런스도 포함한다.
    fn selected_input(&self, path: &std::path::Path) -> bool {
        self.input.as_deref() == Some(path)
            || (self.reference() && self.refs.iter().any(|p| p == path))
    }
    /// 숫자 필드 값을 읽는다.
    fn field_number(&self, k: &str, cx: &App) -> Option<f32> {
        self.fields
            .get(k)?
            .read(cx)
            .text()
            .trim()
            .parse::<f32>()
            .ok()
    }
    /// 입력한 길이(초)를 현재 FPS 기준 프레임 수로 바꾼다.
    fn frames_from_duration(&self, text: &str, cx: &App) -> Option<u32> {
        let seconds = text.trim().parse::<f32>().ok()?;
        let fps = self.field_number("fps", cx)?;
        if !(seconds.is_finite() && seconds > 0. && fps.is_finite() && fps > 0.) {
            return None;
        }
        Some(((seconds * fps).round() as i64).clamp(2, 481) as u32)
    }
    /// 프레임 필드를 바꾼다. 이 변경으로 길이가 되돌아 덮이지 않게 표시를 남긴다.
    fn set_frames(&mut self, frames: u32, cx: &mut Context<Self>) {
        let text = frames.to_string();
        self.frames_synced = text.clone();
        if let Some(f) = self.fields.get("frames")
            && f.read(cx).text().trim() != text.as_str()
        {
            f.update(cx, |f, cx| f.set_text(text, cx));
        }
    }
    /// 프레임·FPS 필드 값으로 길이(초) 필드를 갱신한다.
    fn sync_duration(&mut self, cx: &mut Context<Self>) {
        if !self.is_video() {
            return;
        }
        let (Some(frames), Some(fps)) =
            (self.field_number("frames", cx), self.field_number("fps", cx))
        else {
            return;
        };
        if !(frames.is_finite() && frames > 0. && fps.is_finite() && fps > 0.) {
            return;
        }
        let text = fmt_num(frames / fps);
        self.duration_synced = text.clone();
        if self.duration.read(cx).text().trim() != text.as_str() {
            self.duration.update(cx, |f, cx| f.set_text(text, cx));
        }
    }
    /// 길이 필드를 현재 프레임·FPS에 맞추고, 세 필드의 변경을 서로 연결한다.
    fn sync_video_fields(&mut self, cx: &mut Context<Self>) {
        self.frames_synced = self.settings.frames.to_string();
        self.fps_synced = self.settings.fps.to_string();
        let seconds = if self.settings.fps > 0 && self.settings.frames > 0 {
            fmt_num(self.settings.frames as f32 / self.settings.fps as f32)
        } else {
            String::new()
        };
        self.duration_synced = seconds.clone();
        if self.duration.read(cx).text().trim() != seconds.as_str() {
            self.duration.update(cx, |f, cx| f.set_text(seconds, cx));
        }
        for (key, frames_field) in [("frames", true), ("fps", false)] {
            let Some(f) = self.fields.get(key).cloned() else {
                continue;
            };
            cx.observe(&f, move |s, e, cx| {
                if !s.is_video() {
                    return;
                }
                let text = e.read(cx).text().trim().to_string();
                let synced = if frames_field {
                    &mut s.frames_synced
                } else {
                    &mut s.fps_synced
                };
                if text == *synced {
                    return;
                }
                *synced = text;
                s.sync_duration(cx);
                cx.notify()
            })
            .detach();
        }
    }
    fn run(&mut self, cx: &mut Context<Self>) -> Result<()> {
        ensure!(!self.busy, t("이미 생성 중입니다", "Already generating"));
        if self.enhance && !self.prompt.read(cx).text().trim().is_empty() {
            return self.enhance_now(cx, true);
        }
        self.start(cx)
    }
    /// 프롬프트를 확장한다. `generate`가 참이면 확장 후 바로 생성을 시작한다.
    fn enhance_now(&mut self, cx: &mut Context<Self>, generate: bool) -> Result<()> {
        ensure!(!self.busy, t("이미 생성 중입니다", "Already generating"));
        let prompt = self.prompt.read(cx).text();
        ensure!(
            !prompt.trim().is_empty(),
            t("프롬프트를 입력하세요", "Enter a prompt")
        );
        let s = self.read(cx)?;
        let input = self.effective_input()?;
        let model = self.cat.models.get(self.current)
            .context(t("모델을 선택하세요", "Select a model"))?;
        let job = self.cat.enhance_with_input(
            &prompt, s.vram, model, input.as_deref(), &self.refs,
            self.region.filter(|_| self.mask.is_none()),
        )?;
        self.prompt_undo = Some(prompt);
        self.enhance_generate = generate;
        self.loading = job
            .llm_path
            .file_name()
            .map(|n| {
                n.to_string_lossy()
                    .trim_end_matches(".safetensors")
                    .to_string()
            })
            .unwrap_or_else(|| "MOSS".into());
        self.cancel.store(false, Ordering::Relaxed);
        self.commands.send(Command::Enhance(job))?;
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.diffusion_upscale = false;
        self.status = t("프롬프트 확장 중…", "Enhancing prompt…").into();
        Ok(())
    }
    /// 현재 설정으로 실행할 작업 묶음을 만든다.
    fn jobs(&mut self, cx: &mut Context<Self>) -> Result<Vec<Job>> {
        let mut s = self.read(cx)?;
        // 업스케일은 편집 모드 툴바에서 독립 실행한다.
        s.upscale.clear();
        let input = self.effective_input()?;
        let model = self
            .cat
            .models
            .get(self.current)
            .context(t("모델을 선택하세요", "Select a model"))?;
        let region = self.region.map(|[x, y, w, h]| {
            let x0 = (x * s.width as f32) as u32;
            let y0 = (y * s.height as f32) as u32;
            [
                x0,
                y0,
                (((x + w) * s.width as f32).ceil() as u32)
                    .min(s.width)
                    .saturating_sub(x0),
                (((y + h) * s.height as f32).ceil() as u32)
                    .min(s.height)
                    .saturating_sub(y0),
            ]
        });
        let prompt = self.prompt.read(cx).text();
        let refs = if model.reference() {
            self.refs.clone()
        } else {
            Vec::new()
        };
        let req = Request {
            model: model.id.clone(),
            prompt,
            negative: self.negative.read(cx).text(),
            input,
            refs,
            mask: self.mask.clone(),
            region,
            settings: serde_json::from_value(json!(s))?,
            output: None,
            output_dir: None,
        };
        let job = req.job(&self.cat, &self.cfg)?;
        let mut jobs = vec![];
        for i in 0..self.count {
            let mut next = job.clone();
            if self.count > 1 {
                next.settings.seed = job
                    .settings
                    .seed
                    .checked_add(i as i64)
                    .context(t("시드 범위 초과", "Seed out of range"))?;
                let stem = job.output.file_stem().unwrap_or_default().to_string_lossy();
                next.output = unique_path(job.output.with_file_name(format!(
                    "{stem}_{:02}.{}",
                    i + 1,
                    next.settings.format
                )));
            }
            jobs.push(next);
        }
        Ok(jobs)
    }
    /// 실행 중일 때 현재 설정을 예약 큐에 넣는다.
    fn enqueue(&mut self, cx: &mut Context<Self>) -> Result<()> {
        let jobs = self.jobs(cx)?;
        let queued = jobs.len();
        self.queue.extend(jobs.into_iter().map(Queued::Render));
        self.status = tr!("예약 {}개", "{} queued", queued);
        Ok(())
    }
    /// 작업 하나를 워커로 보내 실행을 시작한다. 나머지는 큐 맨 앞에 되돌려 둔다.
    fn dispatch(&mut self, mut jobs: Vec<Job>) -> Result<()> {
        // 예약해 둔 작업은 실행 시점에 다른 작업이 같은 이름을 이미 썼을 수 있으므로
        // 빈 이름(`_01`, `_02` …)으로 다시 맞춘 뒤 보낸다.
        let mut taken: Vec<PathBuf> = self.queue.iter().map(|j| j.output().clone()).collect();
        for job in &mut jobs {
            job.output = unique_path_avoiding(job.output.clone(), &taken);
            taken.push(job.output.clone());
        }
        let mut rest = VecDeque::from(jobs);
        let first = rest
            .pop_front()
            .context(t("실행할 작업이 없습니다", "No job to run"))?;
        for job in rest.into_iter().rev() {
            self.queue.push_front(Queued::Render(job));
        }
        self.loading = display_name(&first.model.id);
        self.diffusion_upscale = false;
        self.cancel.store(false, Ordering::Relaxed);
        self.commands.send(Command::Render(vec![first]))?;
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.status = t("CUDA 준비 중…", "Preparing CUDA…").into();
        Ok(())
    }
    fn start(&mut self, cx: &mut Context<Self>) -> Result<()> {
        let jobs = self.jobs(cx)?;
        self.dispatch(jobs)
    }
    /// 편집 모드 툴바에서 선택한 이미지를 업스케일한다. 작업 중이면 예약한다.
    fn upscale(&mut self, cx: &mut Context<Self>) -> Result<()> {
        ensure!(
            !self.settings.upscale.trim().is_empty(),
            t("업스케일 모델을 선택하세요", "Select an upscale model")
        );
        // 누른 시점에 보고 있는 이미지를 그대로 작업에 담아 둔다.
        let from_result = !self.source && self.result.is_some();
        let source = self.displayed_file()?
        .context(t("업스케일할 이미지가 없습니다", "No image to upscale"))?;
        let settings = self.read(cx)?;
        let upscaler = self.cat.upscaler(&self.settings.upscale)?;
        let name = display_name(&self.settings.upscale);
        let format = if matches!(settings.format.as_str(), "png" | "jpeg" | "webp") {
            settings.format.clone()
        } else {
            "png".into()
        };
        let taken: Vec<PathBuf> = self.queue.iter().map(|j| j.output().clone()).collect();
        let output = unique_path_avoiding(
            self.cfg
                .output_dir()
                .join(format!("iw_{}-up.{format}", file_stamp())),
            &taken,
        );
        let job = UpscaleJob {
            input: source,
            output: std::path::absolute(output)?,
            format,
            upscale: Upscale {
                path: upscaler.path.clone(),
                diffusion: upscaler.diffusion(),
                vae: upscaler.vae.clone(),
                scale: settings.upscale_scale,
            },
            vram: settings.vram,
        };
        job.validate()?;
        if self.busy {
            self.queue
                .push_back(Queued::Upscale { job, from_result, name });
            self.status = tr!("업스케일 예약 {}개", "{} upscale queued", self.queue.len());
            return Ok(());
        }
        self.dispatch_upscale(job, from_result, name)
    }
    /// 업스케일 작업 하나를 워커로 보내 실행한다.
    fn dispatch_upscale(
        &mut self,
        mut job: UpscaleJob,
        from_result: bool,
        name: String,
    ) -> Result<()> {
        // 예약해 둔 작업이 같은 이름을 쓸 수 있으므로 빈 이름으로 다시 맞춘다.
        let taken: Vec<PathBuf> = self.queue.iter().map(|j| j.output().clone()).collect();
        job.output = unique_path_avoiding(job.output.clone(), &taken);
        job.validate()?;
        self.loading = name;
        self.diffusion_upscale = job.upscale.diffusion;
        self.cancel.store(false, Ordering::Relaxed);
        self.commands.send(Command::Upscale(job, from_result))?;
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.status = t("업스케일 준비 중…", "Preparing upscale…").into();
        Ok(())
    }
    /// 예약 큐에서 작업 하나를 꺼내 이어서 실행한다.
    fn advance(&mut self) -> Result<()> {
        match self.queue.pop_front() {
            Some(Queued::Render(job)) => self.dispatch(vec![job]),
            Some(Queued::Upscale {
                job,
                from_result,
                name,
            }) => self.dispatch_upscale(job, from_result, name),
            None => Ok(()),
        }
    }
    /// 편집 툴바에서 현재 이미지를 입력한 MP 크기로 Lanczos 리사이즈한다.
    fn resize(&mut self, cx: &mut Context<Self>) -> Result<()> {
        ensure!(!self.busy, t("이미 작업 중입니다", "Already working"));
        let video = self.cat.models.get(self.current).is_some_and(Model::video);
        ensure!(
            !video || self.source,
            t(
                "동영상은 입력 이미지만 리사이즈할 수 있습니다",
                "Only the video input image can be resized"
            )
        );
        let from_result = !self.source && self.result.is_some();
        let source = self.displayed_file()?
        .context(t("리사이즈할 이미지가 없습니다", "No image to resize"))?;
        let mp = parse_mp(&self.resize_mp.read(cx).text()).context(t(
            "리사이즈 크기를 MP로 입력하세요 (예: 2)",
            "Enter the resize size in MP (e.g. 2)",
        ))?;
        let (iw, ih) = media::dimensions(&source)?;
        // 목표 크기는 32의 배수로 맞춘다.
        let (width, height) = size_from(mp, iw as f32, ih as f32);
        let format = if matches!(self.settings.format.as_str(), "png" | "jpeg" | "webp") {
            self.settings.format.clone()
        } else {
            "png".into()
        };
        let output = unique_path(
            self.cfg
                .output_dir()
                .join(format!("iw_{}-resize.{format}", file_stamp())),
        );
        let output = std::path::absolute(output)?;
        std::fs::create_dir_all(output.parent().unwrap())?;
        let job = ResizeJob {
            input: source,
            output,
            format,
            width,
            height,
            from_result,
            replace_input: video,
        };
        self.commands.send(Command::Resize(job))?;
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.status = t("리사이즈 중…", "Resizing…").into();
        Ok(())
    }
    /// 확대 배율과 중심을 표시 영역 안으로 맞춘다.
    fn clamp_view(&mut self) {
        self.zoom = self.zoom.clamp(MIN_ZOOM, MAX_ZOOM);
        let (vw, vh) = self.area.get();
        let (pw, ph) = self.fit.get();
        let (sw, sh) = (pw * self.zoom, ph * self.zoom);
        let half_x = if sw > vw && sw > 0. { vw / 2. / sw } else { 0.5 };
        let half_y = if sh > vh && sh > 0. { vh / 2. / sh } else { 0.5 };
        self.center = (
            self.center.0.clamp(half_x, 1. - half_x),
            self.center.1.clamp(half_y, 1. - half_y),
        );
    }
    /// 배율을 한 단계 확대/축소한다.
    fn zoom_by(&mut self, factor: f32) {
        self.zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        self.clamp_view();
    }
    /// 슬라이더 위치로 확대 배율을 정한다.
    fn zoom_slider(&mut self, pos: Point<Pixels>) {
        let b = self.zoom_track.get();
        let width = f32::from(b.size.width);
        if width <= 0. {
            return;
        }
        let f = (f32::from(pos.x - b.origin.x) / width).clamp(0., 1.);
        self.zoom = zoom_from_fraction(f);
        self.clamp_view();
    }
    /// 커서 위치를 기준으로 이미지를 확대/축소한다.
    fn zoom_at(&mut self, pos: Point<Pixels>, delta: f32) {
        let next = (self.zoom * (delta * 0.0015).exp()).clamp(0.1, 16.);
        let factor = next / self.zoom;
        if (factor - 1.).abs() < f32::EPSILON {
            return;
        }
        let b = self.bounds.get();
        let (sw, sh) = (f32::from(b.size.width), f32::from(b.size.height));
        self.zoom = next;
        if sw > 0. && sh > 0. {
            let cursor = (f32::from(pos.x), f32::from(pos.y));
            let origin = (f32::from(b.origin.x), f32::from(b.origin.y));
            let (px, py) = ((cursor.0 - origin.0) / sw, (cursor.1 - origin.1) / sh);
            let view = (
                origin.0 + self.center.0 * sw,
                origin.1 + self.center.1 * sh,
            );
            self.center = (
                px - (cursor.0 - view.0) / (sw * factor),
                py - (cursor.1 - view.1) / (sh * factor),
            );
        }
        self.clamp_view();
    }
    /// 확대/축소와 이동을 초기 상태로 되돌린다.
    fn reset_view(&mut self) {
        self.zoom = 1.;
        self.center = (0.5, 0.5);
        self.pan = None;
        self.scroll_drag = None;
    }
    fn start_pan(&mut self, pos: Point<Pixels>) {
        self.pan = Some((pos, self.center));
        self.scroll_drag = None;
        self.start = None;
    }
    /// 스크롤 막대 썸을 끌어 확대된 이미지를 이동한다. 썸이 커서를 따라가도록 이동량을 환산한다.
    fn drag_scrollbar(
        &mut self,
        axis: u8,
        start: Point<Pixels>,
        from: (f32, f32),
        pointer: Point<Pixels>,
    ) {
        let (vw, vh) = self.area.get();
        let b = self.bounds.get();
        let (sw, sh) = (f32::from(b.size.width), f32::from(b.size.height));
        let (view, content, track, delta) = if axis == 0 {
            (vw, sw, (vw - 4.).max(0.), f32::from(pointer.x - start.x))
        } else {
            (vh, sh, (vh - 4.).max(0.), f32::from(pointer.y - start.y))
        };
        if track <= 0. || content <= view || content <= 0. {
            return;
        }
        let len = (track * view / content).clamp(24., track);
        let travel = track - len;
        if travel <= 0. {
            return;
        }
        let shift = delta * (content - view) / (travel * content);
        self.center = if axis == 0 {
            (from.0 + shift, from.1)
        } else {
            (from.0, from.1 + shift)
        };
        self.clamp_view();
    }
    fn point(&self, pos: Point<Pixels>) -> (f32, f32) {
        let b = self.bounds.get();
        (
            ((pos.x - b.origin.x) / b.size.width).clamp(0., 1.),
            ((pos.y - b.origin.y) / b.size.height).clamp(0., 1.),
        )
    }
    fn drag(&mut self, pos: Point<Pixels>) {
        if let Some((x, y)) = self.start {
            let (a, b) = self.point(pos);
            self.region = Some([a.min(x), b.min(y), (a - x).abs(), (b - y).abs()]);
        }
    }
    /// 측정한 오버레이 크기. 아직 측정 전이면 0이다.
    fn panel_size(&self, which: u8) -> (f32, f32) {
        let size = if which == 0 {
            self.brush_panel_size.get()
        } else {
            self.mask_panel_size.get()
        };
        if size.0 > 0. && size.1 > 0. {
            size
        } else {
            (0., 0.)
        }
    }
    /// 오버레이 왼쪽 위 위치를 미리보기 안으로 제한한다.
    fn clamp_panel(&self, which: u8, pos: (f32, f32), area: (f32, f32)) -> (f32, f32) {
        let (pw, ph) = self.panel_size(which);
        let max_x = (area.0 - pw).max(0.);
        let max_y = (area.1 - ph).max(0.);
        (pos.0.clamp(0., max_x), pos.1.clamp(0., max_y))
    }
    /// 저장된 위치가 없으면 브러시는 왼쪽 위, 마스크는 오른쪽 위에 둔다.
    fn panel_position(&self, which: u8, area: (f32, f32)) -> (f32, f32) {
        let raw = if which == 0 {
            self.brush_pos.unwrap_or((8., 8.))
        } else {
            let width = self.panel_size(1).0;
            let width = if width > 0. { width } else { MASK_PANEL };
            self.mask_pos
                .unwrap_or(((area.0 - width - 10.).max(0.), 58.))
        };
        self.clamp_panel(which, raw, area)
    }
    /// 미리보기 오버레이 끌기를 시작한다.
    fn begin_panel_drag(&mut self, which: u8, pos: Point<Pixels>) {
        let area = self.area.get();
        let from = self.panel_position(which, area);
        if which == 0 {
            self.brush_pos = Some(from);
        } else {
            self.mask_pos = Some(from);
        }
        self.overlay_drag = Some((which, pos, from));
        self.brush_slider = None;
        self.zoom_drag = false;
        self.pan = None;
        self.start = None;
        self.scroll_drag = None;
    }
    /// 끄는 동안의 커서 이동량만큼 오버레이를 옮긴다.
    fn drag_panel(&mut self, pos: Point<Pixels>) {
        let Some((which, start, from)) = self.overlay_drag else {
            return;
        };
        let moved = (
            from.0 + f32::from(pos.x - start.x),
            from.1 + f32::from(pos.y - start.y),
        );
        let next = self.clamp_panel(which, moved, self.area.get());
        if which == 0 {
            self.brush_pos = Some(next);
        } else {
            self.mask_pos = Some(next);
        }
    }
    /// 오버레이 위에서도 진행 중인 슬라이더·패널 드래그를 이어 간다.
    fn drag_overlay_pointer(
        &mut self,
        pos: Point<Pixels>,
        pressed: Option<MouseButton>,
    ) -> bool {
        if let Some(which) = self.brush_slider {
            self.brush_slide(which, pos);
            true
        } else if self.overlay_drag.is_some() {
            if pressed == Some(MouseButton::Left) {
                self.drag_panel(pos);
            } else {
                self.overlay_drag = None;
            }
            true
        } else {
            false
        }
    }
    /// 오버레이 위에서 왼쪽 버튼을 떼면 진행 중인 드래그를 끝낸다.
    fn end_overlay_pointer(&mut self) -> bool {
        let mut changed = false;
        if self.overlay_drag.take().is_some() {
            changed = true;
        }
        if self.brush_slider.take().is_some() {
            changed = true;
        }
        changed
    }
    fn active_brush(&self) -> Option<&BrushState> {
        if self.source {
            self.source_paint.as_ref().filter(|_| self.painting)
        } else {
            self.brush.as_ref()
        }
    }
    fn active_brush_mut(&mut self) -> Option<&mut BrushState> {
        if self.source {
            self.source_paint.as_mut().filter(|_| self.painting)
        } else {
            self.brush.as_mut()
        }
    }
    fn brush_available(&self) -> bool {
        if self.source {
            self.input.is_some()
        } else {
            self.result.is_some() && self.result_input.is_some() && !self.video_result && !self.is_video()
        }
    }
    /// Only materialize full-resolution painted pixels when a file-based operation
    /// needs them. Never mutate a path already handed to a worker.
    fn effective_input(&mut self) -> Result<Option<PathBuf>> {
        let Some(paint) = self.source_paint.as_mut() else { return Ok(self.input.clone()) };
        paint.end();
        if paint.strokes.is_empty() { return Ok(self.input.clone()); }
        if let Some(path) = &self.paint_snapshot { return Ok(Some(path.clone())); }
        if self.paint_dir.is_none() {
            self.paint_dir = Some(tempfile::Builder::new().prefix("ImageWorker-brush-").tempdir()?);
        }
        let dir = self.paint_dir.as_ref().unwrap().path();
        let path = unique_path(dir.join(format!("source-{}.png", file_stamp())));
        media::save_image(&path, "png", paint.composite())?;
        self.paint_snapshot = Some(path.clone());
        Ok(Some(path))
    }
    fn displayed_file(&mut self) -> Result<Option<PathBuf>> {
        if !self.source && self.result.is_some() { Ok(self.result.clone()) } else { self.effective_input() }
    }
    /// 브러시 반지름(이미지 픽셀). 이미지 짧은 변에 비례해 확대나 크기와 무관하게 같은 부위를 칠한다.
    fn brush_radius(&self) -> f32 {
        let (w, h) = self
            .active_brush()
            .map_or((1, 1), |b| b.images.dimensions());
        (self.brush_size * w.min(h) as f32).max(0.5)
    }
    /// 원본 탭에서는 검정으로 칠하고 결과 탭에서는 원본을 복원한다.
    fn toggle_brush(&mut self) -> Result<()> {
        self.brush_slider = None;
        self.brush_hover = None;
        self.overlay_drag = None;
        self.start = None;
        if self.source {
            if self.painting {
                self.brush_end();
                self.painting = false;
                if self.source_paint.as_ref().is_some_and(|p| p.strokes.is_empty()) {
                    self.source_paint = None;
                }
            } else {
                let input = self.input.as_deref().context(t("이미지를 여세요", "Open an image"))?;
                if self.source_paint.is_none() {
                    self.source_paint = Some(BrushState::paint(media::load_image(input)?.into_rgba8()));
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
            t("동영상에는 브러시를 쓸 수 없습니다", "Brush is unavailable for video")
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
    fn brush_begin(&mut self, pos: Point<Pixels>) {
        if self.active_brush().is_none() || !self.bounds.get().contains(&pos) || self.brush_opacity == 0. {
            return;
        }
        let (x, y) = self.point(pos);
        let radius = self.brush_radius();
        let opacity = self.brush_opacity;
        if self.source { self.paint_snapshot = None; }
        if let Some(state) = self.active_brush_mut() {
            let (w, h) = state.size();
            state.begin((x * w, y * h), radius, opacity);
        }
        self.pan = None;
        self.start = None;
        self.scroll_drag = None;
    }
    fn brush_move(&mut self, pos: Point<Pixels>) {
        let (x, y) = self.point(pos);
        if let Some(state) = self.active_brush_mut() {
            let (w, h) = state.size();
            state.extend((x * w, y * h));
        }
    }
    fn brush_end(&mut self) {
        if let Some(state) = self.active_brush_mut() {
            state.end();
        }
    }
    fn brush_undo(&mut self) {
        if self.active_brush_mut().is_some_and(|state| state.undo()) && self.source {
            self.paint_snapshot = None;
        }
    }
    /// 슬라이더 위치로 브러시 크기(0)나 불투명도(1)를 정한다.
    fn brush_slide(&mut self, which: u8, pos: Point<Pixels>) {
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
        } else {
            self.brush_opacity = f;
        }
    }
    /// 원본은 작업 사본만 내보낸다. 결과 복원은 저장한 파일을 새 기준으로 삼는다.
    fn save_brush(&mut self) -> Result<()> {
        let format = match self.settings.format.as_str() {
            "jpeg" | "webp" | "png" => self.settings.format.clone(),
            _ => "png".into(),
        };
        let dir = self.cfg.output_dir();
        std::fs::create_dir_all(&dir)?;
        let path = unique_path(dir.join(format!("iw_{}-brush.{format}", file_stamp())));
        let state = self.active_brush_mut()
            .context(t("브러시를 먼저 켜세요", "Turn on the brush first"))?;
        state.end();
        let view = state.composite();
        if let BrushImages::Restore { original, .. } = &state.images {
            media::save_image(&path, &format, view.clone())?;
            self.brush = Some(BrushState::restore(view.into_rgb8(), original.clone()));
            self.result = Some(path.clone());
            self.poster = None;
            self.player = None;
        } else {
            media::save_image(&path, &format, view)?;
        }
        self.remember(path, false);
        self.status = t("브러시 결과를 저장했습니다", "Saved brushed result").into();
        Ok(())
    }
    fn apply_input_size(&mut self, cx: &mut Context<Self>) {
        let Some(m) = self.cat.models.get(self.current) else {
            return;
        };
        if self.cfg.presets.contains_key(&m.id) {
            return;
        }
        let Some(path) = self.input.clone() else {
            return;
        };
        let size = m.input_size(&path);
        let aspect = m.auto_aspect();
        if let Some((w, h)) = size {
            self.set_size(w, h, cx);
        } else if aspect {
            self.match_input_aspect(&path, cx);
        }
    }
    /// 이미지 비율에 맞춰 크기를 바꾸되 현재 해상도(총 픽셀)는 유지한다.
    fn match_input_aspect(&mut self, path: &std::path::Path, cx: &mut Context<Self>) {
        if !self
            .cat
            .models
            .get(self.current)
            .is_some_and(Model::auto_aspect)
        {
            return;
        }
        let Ok((iw, ih)) = media::dimensions(path) else {
            return;
        };
        let Ok(s) = self.read(cx) else {
            return;
        };
        let mp = s.width as f32 * s.height as f32 / MEGAPIXEL;
        let (w, h) = size_from(mp, iw as f32, ih as f32);
        if (w, h) != (s.width, s.height) {
            self.set_size(w, h, cx);
        }
    }
    /// 입력 이미지에 맞춰 출력 크기를 조정한다. 모델 전용 크기가 있으면 그 값을 쓴다.
    fn match_input_size(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.input.clone() else {
            return;
        };
        let Some(model) = self.cat.models.get(self.current) else {
            return;
        };
        let video = model.video();
        let (w, h) = match model.input_size(&path) {
            Some(size) => size,
            None => match media::dimensions(&path) {
                Ok((w, h)) => {
                    let mut scale = (4096. / (w.max(h) as f32)).min(1.);
                    // 동영상은 프레임 수까지 곱한 픽셀 예산(512M) 안으로 줄인다.
                    let frames = if video {
                        self.field_number("frames", cx).unwrap_or(1.).max(1.)
                    } else {
                        1.
                    };
                    let area = (512_000_000. / frames) / (w as f32 * h as f32);
                    if video {
                        scale = scale.min(area.sqrt());
                    }
                    let (mut mw, mut mh) = (snap32(w as f32 * scale), snap32(h as f32 * scale));
                    if video {
                        let frames = frames as u64;
                        while (mw as u64) * (mh as u64) * frames > 512_000_000
                            && mw > 64
                            && mh > 64
                        {
                            scale *= 0.95;
                            mw = snap32(w as f32 * scale);
                            mh = snap32(h as f32 * scale);
                        }
                    }
                    (mw, mh)
                }
                Err(e) => {
                    self.fail(e.into());
                    return;
                }
            },
        };
        self.set_size(w, h, cx);
    }
    /// 하단 썸네일 목록에 경로를 추가한다. 이미 있으면 맨 앞으로 옮긴다.
    fn remember(&mut self, path: PathBuf, video: bool) {
        self.history.retain(|(p, _)| p != &path);
        self.history.insert(0, (path, video));
        self.history.truncate(12);
        // 목록에서 밀려난 동영상 썸네일은 버린다.
        self.thumbs
            .retain(|p, _| self.history.iter().any(|(h, _)| h == p));
    }
    /// 동영상을 앱 안에서 재생한다. 이미 열린 영상이면 재생/일시정지를 전환한다.
    fn toggle_play(&mut self, path: &PathBuf, cx: &mut Context<Self>) {
        // 아직 열지 않았거나 끝까지 본 영상은 처음부터 다시 연다.
        let restart = match self.player.as_ref().filter(|p| &p.path == path) {
            Some(p) => p.ended,
            None => true,
        };
        if restart {
            self.start_stream(path.clone(), None, 0., true);
            cx.notify();
            return;
        }
        let Some(player) = self.player.as_mut() else {
            return;
        };
        let seq = player.seq;
        let mut resume = false;
        if player.playing {
            player.playing = false;
            if let Some(audio) = &player.audio {
                audio.pause();
            }
        } else {
            player.playing = true;
            // 디코더가 아직 준비 전이면 Event::Video에서 타이머를 시작한다.
            resume = player.frames.is_some();
            if let Some(audio) = &player.audio {
                audio.resume();
            } else if player.frames.is_some() {
                // 일시정지 중 탐색했다면 그 위치부터 소리를 다시 연다.
                let (seq, pos) = (player.seq, player.position());
                let file = player.audio_file.as_ref().map(|f| f.to_path_buf());
                if let Some(file) = file {
                    player.audio = Audio::open(seq, &file, pos);
                }
            }
        }
        if resume {
            self.spawn_ticker(seq, cx);
        }
        cx.notify()
    }
    /// FFmpeg 디코더 스레드를 시작한다. `info`가 있으면 다시 탐색하지 않는다.
    fn start_stream(
        &mut self,
        path: PathBuf,
        info: Option<media::VideoInfo>,
        start: f32,
        playing: bool,
    ) {
        self.player_seq += 1;
        let seq = self.player_seq;
        self.player = Some(Player {
            path: path.clone(),
            seq,
            frames: None,
            frame: None,
            width: info.map_or(0, |i| i.width),
            height: info.map_or(0, |i| i.height),
            fps: info.map_or(24., |i| i.fps),
            duration: info.map_or(0., |i| i.duration),
            start,
            index: 0,
            playing,
            ended: false,
            audio: None,
            audio_file: None,
        });
        let send = self.events.clone();
        thread::spawn(move || stream_video(seq, path, info, start, send));
    }
    /// 프레임 간격마다 `tick`을 부르는 타이머를 시작한다.
    fn spawn_ticker(&mut self, seq: u64, cx: &mut Context<Self>) {
        let fps = self.player.as_ref().map_or(24., |p| p.fps).max(1.);
        let interval = Duration::from_secs_f32(1. / fps);
        // 새 타이머가 이전 타이머를 밀어낸다.
        self.tick_seq += 1;
        let tick = self.tick_seq;
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(interval).await;
                match this.update(cx, |s, cx| s.tick(seq, tick, cx)) {
                    Ok(true) => {}
                    _ => break,
                }
            }
        })
        .detach();
    }
    /// 타이머 한 번. 다음 프레임을 꺼내 화면에 올린다. 계속 재생할지 돌려준다.
    fn tick(&mut self, seq: u64, tick: u64, cx: &mut Context<Self>) -> bool {
        enum Next {
            Continue,
            Stop,
            Loop(PathBuf, media::VideoInfo),
        }
        let next = {
            let Some(player) = self
                .player
                .as_mut()
                .filter(|p| p.seq == seq && p.playing && self.tick_seq == tick)
            else {
                return false;
            };
            let info = player.info();
            match player.frames.as_ref().map(|f| f.try_recv()) {
                Some(Ok(frame)) => {
                    player.frame = Some(Arc::new(RenderImage::new(vec![image::Frame::new(
                        frame,
                    )])));
                    player.index += 1;
                    Next::Continue
                }
                Some(Err(async_channel::TryRecvError::Closed)) if self.loop_play => {
                    Next::Loop(player.path.clone(), info)
                }
                Some(Err(async_channel::TryRecvError::Closed)) => {
                    player.playing = false;
                    player.ended = true;
                    Next::Stop
                }
                // 아직 프레임이 없으면 이전 프레임을 유지한다.
                _ => Next::Continue,
            }
        };
        match next {
            Next::Continue => {
                cx.notify();
                true
            }
            Next::Stop => {
                if let Some(player) = &self.player
                    && let Some(audio) = &player.audio
                {
                    audio.pause();
                }
                cx.notify();
                false
            }
            Next::Loop(path, info) => {
                // 반복 재생은 처음부터 디코더를 다시 연다.
                self.start_stream(path, Some(info), 0., true);
                false
            }
        }
    }
    /// 일시정지 상태에서 탐색했을 때 그 위치의 첫 프레임을 받아 온다.
    fn spawn_still(&mut self, seq: u64, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            for _ in 0..40 {
                cx.background_executor().timer(Duration::from_millis(25)).await;
                let Ok(true) = this.update(cx, |s, cx| s.still(seq, cx)) else {
                    break;
                };
            }
        })
        .detach();
    }
    /// 프레임을 한 장 받으면 true. 세션이 바뀌었으면 false.
    fn still(&mut self, seq: u64, cx: &mut Context<Self>) -> bool {
        let Some(player) = self.player.as_mut().filter(|p| p.seq == seq && !p.playing) else {
            return false;
        };
        let Some(frames) = &player.frames else {
            return true;
        };
        match frames.try_recv() {
            Ok(frame) => {
                player.frame = Some(Arc::new(RenderImage::new(vec![image::Frame::new(
                    frame,
                )])));
                player.index += 1;
                cx.notify();
                false
            }
            Err(async_channel::TryRecvError::Closed) => false,
            Err(_) => true,
        }
    }
    /// 재생 막대를 누른 위치로 이동한다.
    fn seek_at(&mut self, position: Point<Pixels>, cx: &mut Context<Self>) {
        let b = self.seek_track.get();
        let width = f32::from(b.size.width);
        let Some(player) = self.player.as_ref() else {
            return;
        };
        if width <= 0. || player.duration <= 0. {
            return;
        }
        let fraction = (f32::from(position.x - b.origin.x) / width).clamp(0., 1.);
        let time = fraction * player.duration;
        // 끝까지 본 영상을 탐색하면 그 지점부터 다시 재생한다.
        let (path, info, playing) = (
            player.path.clone(),
            player.info(),
            player.playing || player.ended,
        );
        self.start_stream(path, Some(info), time, playing);
        cx.notify()
    }
    /// 히스토리에서 동영상을 골라 재생 화면으로 연다.
    fn show_video(&mut self, path: PathBuf) {
        self.result = Some(path.clone());
        self.video_result = true;
        self.switch_view(false);
        self.player = None;
        self.poster = self.thumbs.get(&path).cloned();
        self.brush = None;
        self.reset_view();
        if self.poster.is_none() {
            // 썸네일이 아직 없으면 포스터를 새로 만든다.
            let send = self.events.clone();
            let target = path.clone();
            thread::spawn(move || {
                if let Ok(frame) = media::video_poster(&target) {
                    let _ = send.send_blocking(Event::Poster(target, frame));
                }
            });
        }
    }
    fn switch_view(&mut self, source: bool) {
        if self.source != source {
            self.brush_end();
            self.painting = false;
            self.brush_hover = None;
            self.brush_slider = None;
            self.overlay_drag = None;
            self.start = None;
            self.source = source;
        }
    }
    fn input(&mut self, path: Option<PathBuf>, cx: &mut Context<Self>) {
        self.refs.clear();
        self.source_paint = None;
        self.paint_snapshot = None;
        self.painting = false;
        self.brush_hover = None;
        self.brush_slider = None;
        self.overlay_drag = None;
        match &path {
            Some(p) => self.status = size_status("", p),
            None => {
                // 입력을 제거하면 미리보기도 닫아 결과 이미지가 남지 않게 한다.
                self.result = None;
                self.result_input = None;
                self.video_result = false;
                self.poster = None;
                self.player = None;
                self.status = self
                    .cat
                    .models
                    .get(self.current)
                    .map(|m| m.id.clone())
                    .unwrap_or_default();
            }
        }
        self.input = path;
        self.source = self.input.is_some();
        self.region = None;
        self.mask = None;
        self.start = None;
        self.brush = None;
        if !self.input.as_ref().is_some_and(|p| media::is_avif(p)) {
            self.source_frame = None;
        } else if let Some(p) = self.input.clone() {
            let send = self.events.clone();
            thread::spawn(move || {
                if let Ok(frame) = media::load_image(&p) {
                    let thumb = frame.thumbnail(PREVIEW_MAX, PREVIEW_MAX).into_rgba8();
                    let _ = send.send_blocking(Event::Source(p, thumb));
                }
            });
        }
        self.reset_view();
        if let Some(p) = self.input.clone() {
            self.match_input_aspect(&p, cx);
        }
    }
    fn pair(&self, a: (&str, &str), b: (&str, &str)) -> Div {
        let item = |(k, label_text): (&str, &str)| {
            column()
                .gap(px(3.))
                .flex_1()
                .min_w_0()
                .child(label(label_text.to_string()))
                .child(self.fields[k].clone())
        };
        row().child(item(a)).child(item(b))
    }
    /// 샘플러·스케줄러처럼 정해진 값만 쓰는 항목을 드롭다운으로 표시한다.
    /// 값은 기존 입력 필드에 넣어 두어 `read`가 그대로 읽는다.
    fn choice_cell(
        &self,
        key: &'static str,
        title: &str,
        options: &'static [&'static str],
        cx: &mut Context<Self>,
    ) -> Div {
        let current = self
            .fields
            .get(key)
            .map(|f| f.read(cx).text().trim().to_string())
            .unwrap_or_default();
        let open = self.open_choice == Some(key);
        let cell = column()
            .gap(px(3.))
            .flex_1()
            .min_w_0()
            .child(label(title.to_string()));
        let mut anchor = div().relative().child(
            row()
                .id(format!("{key}-choice"))
                .cursor_pointer()
                .justify_between()
                .rounded(px(8.))
                .px(px(9.))
                .h(px(34.))
                .bg(rgb(0x2b3544))
                .hover(|d| d.bg(rgb(0x364457)))
                .child(
                    div()
                        .min_w(px(0.))
                        .truncate()
                        .text_size(px(13.))
                        .child(current.clone()),
                )
                .child(
                    div()
                        .flex_none()
                        .font_family(ICON_FONT)
                        .text_size(px(11.))
                        .child(if open { "▴" } else { "▾" }),
                )
                .on_click(cx.listener(move |s, _, _, cx| {
                    s.open_choice = if s.open_choice == Some(key) {
                        None
                    } else {
                        Some(key)
                    };
                    cx.notify()
                })),
        );
        if open {
            // 목록이 길어 사이드바가 무한정 길어지지 않도록 높이를 제한하고 안에서 스크롤한다.
            // 아래 내용을 밀지 않도록 트리거 바로 아래에 겹쳐서 펼친다.
            // 휠을 먹은 뒤 전파를 막아 바깥 사이드바가 같이 움직이지 않게 한다.
            let mut list = column()
                .id(format!("{key}-options"))
                .absolute()
                .top(px(34.))
                .left(px(0.))
                .right(px(0.))
                .gap(px(4.))
                .p(px(4.))
                .max_h(px(224.))
                .overflow_y_scroll()
                .rounded(px(8.))
                .border_1()
                .border_color(rgb(BORDER))
                .bg(rgb(0x1b212b))
                .on_scroll(cx.listener(|_, _, _, cx| cx.stop_propagation()));
            for (i, option) in options.iter().enumerate() {
                let option = *option;
                let selected = current == option;
                list = list.child(
                    row()
                        .id((key, i))
                        .flex_none()
                        .cursor_pointer()
                        .rounded(px(7.))
                        .px(px(8.))
                        .h(px(28.))
                        .text_size(px(12.))
                        .bg(rgb(if selected { 0x1d3a57 } else { 0x232b36 }))
                        .hover(|d| d.bg(rgb(0x354455)))
                        .child(div().min_w(px(0.)).truncate().child(option))
                        .on_click(cx.listener(move |s, _, _, cx| {
                            if let Some(f) = s.fields.get(key) {
                                f.update(cx, |f, cx| f.set_text(option, cx));
                            }
                            s.open_choice = None;
                            cx.notify()
                        })),
                );
            }
            // 뒤따르는 사이드바 항목들에 가리지 않도록 최상단에 그린다.
            anchor = anchor.child(deferred(list));
        }
        cell.child(anchor)
    }
    /// 길이·프레임·FPS처럼 한 줄에 나란히 놓는 입력 칸.
    fn video_cell(&self, title: &str, input: Field) -> Div {
        column()
            .gap(px(3.))
            .flex_1()
            .min_w_0()
            .child(label(title.to_string()))
            .child(input)
    }
    fn set_dims(&mut self, w: u32, h: u32, cx: &mut Context<Self>) {
        for (k, v) in [("width", w), ("height", h)] {
            let updated = self
                .fields
                .get(k)
                .map(|f| f.update(cx, |f, cx| f.set_text(v.to_string(), cx)));
            if updated.is_none() {
                self.fields.insert(k.into(), field(v, cx));
            }
        }
    }
    fn sync_size(&mut self, mp: f32, cx: &mut Context<Self>) {
        let (w, h) = size_from(mp, self.aspect.0, self.aspect.1);
        self.set_dims(w, h, cx);
        self.remember_size(mp);
    }
    fn set_size(&mut self, w: u32, h: u32, cx: &mut Context<Self>) {
        let g = gcd(w, h).max(1);
        let (rw, rh) = ((w / g) as f32, (h / g) as f32);
        let preset = RATIOS
            .iter()
            .find(|(_, pw, ph)| (*pw as f32 / *ph as f32 - rw / rh).abs() < 0.005);
        self.aspect = preset.map_or((rw, rh), |(_, pw, ph)| (*pw as f32, *ph as f32));
        let custom = if preset.is_some() {
            String::new()
        } else {
            format!("{}:{}", rw as u32, rh as u32)
        };
        self.ratio_synced = custom.clone();
        self.ratio.update(cx, |f, cx| f.set_text(custom, cx));
        let text = mp_text(w, h);
        self.mp_synced = text.clone();
        self.mp.update(cx, |f, cx| f.set_text(text, cx));
        self.set_dims(w, h, cx);
        let mp = self.mp_synced.parse().unwrap_or(1.);
        self.remember_size(mp);
    }
    fn remember_size(&mut self, mp: f32) {
        if self
            .cat
            .models
            .get(self.current)
            .is_none_or(|m| m.video() || m.preset_lora.is_some())
        {
            return;
        }
        let size = SizeChoice {
            mp,
            ratio: [self.aspect.0, self.aspect.1],
            landscape: self.landscape,
        };
        if self.cfg.size == Some(size) {
            return;
        }
        self.cfg.size = Some(size);
        if let Err(e) = self.cfg.save() {
            self.fail(e)
        }
    }
    fn apply_saved_size(&mut self, cx: &mut Context<Self>) {
        let Some(saved) = self.cfg.size else {
            return;
        };
        let (mp, rw, rh) = (saved.mp, saved.ratio[0], saved.ratio[1]);
        if !(mp.is_finite() && mp > 0. && rw.is_finite() && rh.is_finite() && rw > 0. && rh > 0.) {
            return;
        }
        self.landscape = saved.landscape;
        let preset = RATIOS
            .iter()
            .find(|(_, w, h)| (*w as f32 / *h as f32 - rw / rh).abs() < 0.005);
        self.aspect = preset.map_or((rw, rh), |(_, w, h)| (*w as f32, *h as f32));
        let custom = if preset.is_some() {
            String::new()
        } else {
            format!("{}:{}", fmt_num(rw), fmt_num(rh))
        };
        self.ratio_synced = custom.clone();
        self.ratio.update(cx, |f, cx| f.set_text(custom, cx));
        let text = fmt_num(mp);
        self.mp_synced = text.clone();
        self.mp.update(cx, |f, cx| f.set_text(text, cx));
        let (w, h) = size_from(mp, self.aspect.0, self.aspect.1);
        self.set_dims(w, h, cx);
    }
    fn timing(&self) -> Option<String> {
        let started = self.started?;
        let elapsed = started.elapsed();
        let (remain, total) = match self.progress {
            Some((_, done, total)) if done > 0 && total > 0 => {
                let steps = total.saturating_sub(done);
                let remain = elapsed.mul_f64(steps as f64 / done as f64);
                (Some(remain), Some(elapsed + remain))
            }
            _ => (None, None),
        };
        Some(tr!(
            "경과 {}   ·   남음 {}   ·   총 {}",
            "Elapsed {}   ·   Left {}   ·   Total {}",
            fmt_duration(elapsed),
            remain.map_or_else(|| "–".to_string(), fmt_duration),
            total.map_or_else(|| "–".to_string(), fmt_duration),
        ))
    }
    fn percent(&self) -> Option<f32> {
        self.started?;
        Some(match self.progress {
            Some((_, done, total)) if total > 0 => {
                (done as f32 / total as f32 * 100.).clamp(0., 100.)
            }
            _ => 0.,
        })
    }
    fn size_controls(&self, cx: &mut Context<Self>) -> Div {
        let mp = self.mp.read(cx).text().trim().parse::<f32>().unwrap_or(1.);
        let dim = |k: &str| {
            self.fields
                .get(k)
                .and_then(|f| f.read(cx).text().trim().parse::<u32>().ok())
                .unwrap_or(1024)
        };
        let (w, h) = (dim("width"), dim("height"));
        let current = ratio_name(self.aspect.0, self.aspect.1);
        let mut block = column()
            .gap(px(6.))
            .child(
                row()
                    .items_end()
                    .child(
                        column()
                            .gap(px(3.))
                            .flex_1()
                            .min_w_0()
                            .child(label(t("이미지 크기 (MP)", "Image size (MP)")))
                            .child(self.mp.clone()),
                    )
                    .child(
                        button(
                            "landscape",
                            if self.landscape {
                                t("☑ 가로", "☑ Landscape")
                            } else {
                                t("☐ 가로", "☐ Landscape")
                            },
                            self.landscape,
                        )
                        .on_click(cx.listener(|s, _, _, cx| {
                            s.landscape ^= true;
                            // 현재 비율을 뒤집는다(4:3 → 3:4).
                            s.aspect = (s.aspect.1, s.aspect.0);
                            let preset = RATIOS.iter().any(|(_, w, h)| {
                                (*w as f32 / *h as f32 - s.aspect.0 / s.aspect.1).abs() < 0.005
                            });
                            let custom = if preset {
                                String::new()
                            } else {
                                format!("{}:{}", fmt_num(s.aspect.0), fmt_num(s.aspect.1))
                            };
                            s.ratio_synced = custom.clone();
                            s.ratio.update(cx, |f, cx| f.set_text(custom, cx));
                            let mp = s.mp.read(cx).text().trim().parse::<f32>().unwrap_or(1.);
                            s.sync_size(mp.max(0.05), cx);
                            cx.notify()
                        })),
                    ),
            );
        let mut anchor = div().relative().child(
            row()
                .id("ratio")
                .cursor_pointer()
                .justify_between()
                .rounded(px(8.))
                .p(px(9.))
                .bg(rgb(0x2b3544))
                .hover(|d| d.bg(rgb(0x364457)))
                .child(
                    row()
                        .gap(px(9.))
                        .child(shape_box(self.aspect.0, self.aspect.1, 22.))
                        .child(
                            column()
                                .gap(px(1.))
                                .child(div().text_size(px(13.)).child(current))
                                .child(label(format!(
                                    "{w} × {h}  ·  {:.2} MP",
                                    w as f32 * h as f32 / MEGAPIXEL
                                ))),
                        ),
                )
                .child(
                    div()
                        .flex_none()
                        .font_family(ICON_FONT)
                        .text_size(px(11.))
                        .child(if self.ratio_open { "▴" } else { "▾" }),
                )
                .on_click(cx.listener(|s, _, _, cx| {
                    s.ratio_open ^= true;
                    cx.notify()
                })),
        );
        if self.ratio_open {
            // 아래 내용을 밀지 않도록 트리거 바로 아래에 겹쳐서 펼친다.
            // 휠을 먹은 뒤 전파를 막아 바깥 사이드바가 같이 움직이지 않게 한다.
            let mut list = column()
                .id("ratios")
                .absolute()
                .top(relative(1.))
                .left(px(0.))
                .right(px(0.))
                .gap(px(4.))
                .p(px(4.))
                // 가로 모드는 7개(312px)가 다 보이도록 여유를 둔다.
                .max_h(px(320.))
                .overflow_y_scroll()
                .rounded(px(8.))
                .border_1()
                .border_color(rgb(BORDER))
                .bg(rgb(0x1b212b))
                .on_scroll(cx.listener(|_, _, _, cx| cx.stop_propagation()));
            for (i, (name, rw, rh)) in RATIOS.into_iter().enumerate() {
                // Square ratios stay visible in both modes.
                if self.landscape && rw < rh || !self.landscape && rw > rh {
                    continue;
                }
                let (pw, ph) = size_from(mp, rw as f32, rh as f32);
                let selected =
                    (self.aspect.0 / self.aspect.1 - rw as f32 / rh as f32).abs() < 0.005;
                list = list.child(
                    row()
                        .id(("ratio-option", i))
                        .flex_none()
                        .cursor_pointer()
                        .rounded(px(7.))
                        .px(px(8.))
                        .py(px(6.))
                        .bg(rgb(if selected { 0x1d3a57 } else { 0x232b36 }))
                        .hover(|d| d.bg(rgb(0x354455)))
                        .child(shape_box(rw as f32, rh as f32, 22.))
                        .child(div().text_size(px(12.)).w(px(46.)).child(name))
                        .child(label(format!(
                            "{pw} × {ph}  ·  {:.2} MP",
                            pw as f32 * ph as f32 / MEGAPIXEL
                        )))
                        .on_click(cx.listener(move |s, _, _, cx| {
                            s.aspect = (rw as f32, rh as f32);
                            s.ratio_open = false;
                            s.ratio_synced.clear();
                            s.ratio.update(cx, |f, cx| f.set_text("", cx));
                            let mp = s.mp.read(cx).text().trim().parse::<f32>().unwrap_or(1.);
                            s.sync_size(mp.max(0.05), cx);
                            cx.notify()
                        })),
                );
            }
            // 뒤따르는 사이드바 항목들에 가리지 않도록 최상단에 그린다.
            anchor = anchor.child(deferred(list));
        }
        block = block.child(anchor);
        block.child(
            column()
                .gap(px(3.))
                .child(label(t(
                    "사용자 비율  ·  예: 16:9, 2.35",
                    "Custom ratio  ·  e.g. 16:9, 2.35",
                )))
                .child(self.ratio.clone()),
        )
    }
}

impl Studio {
    fn sidebar(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let model = self.cat.models.get(self.current);
        let video = model.is_some_and(Model::video);
        let mut col = column()
            .id(match self.page {
                Page::Controls => "properties",
                Page::Models => "catalog",
                Page::Loras => "loras",
                Page::Upscalers => "upscalers",
            })
            .w(px(322.))
            .flex_none()
            .h_full()
            .p(px(16.))
            .gap(px(13.))
            .bg(rgb(PANEL));
        if self.page != Page::Controls {
            let models = self.page == Page::Models;
            let upscalers = self.page == Page::Upscalers;
            col = col.child(
                row()
                    .justify_between()
                    .child(if models {
                        t("모델 선택", "Select model")
                    } else if upscalers {
                        t("업스케일 모델 선택", "Select upscaler")
                    } else {
                        t("LoRA 추가", "Add LoRA")
                    })
                    .child(button("back", t("돌아가기", "Back"), false).on_click(cx.listener(
                        |s, _, _, cx| {
                            s.page = Page::Controls;
                            cx.notify()
                        },
                    ))),
            );
            let query = self.search.read(cx).text().trim().to_lowercase();
            col = col
                .child(label(t("이름 검색", "Search by name")))
                .child(self.search.clone());
            // Keep the search box pinned; only the list scrolls.
            let mut list = column()
                .id(if models {
                    "model-list"
                } else if upscalers {
                    "upscaler-list"
                } else {
                    "lora-list"
                })
                .gap(px(6.))
                .flex_1()
                .min_h_0()
                .overflow_y_scroll();
            if models {
                for (i, m) in self.cat.models.iter().enumerate() {
                    if !format!("{:?} {}", m.family, m.id)
                        .to_lowercase()
                        .contains(&query)
                    {
                        continue;
                    }
                    list = list.child(
                        column()
                            .id(("model", i))
                            .flex_none()
                            .cursor_pointer()
                            .rounded(px(8.))
                            .p(px(9.))
                            .bg(rgb(if i == self.current {
                                0x1d3a57
                            } else {
                                0x232b36
                            }))
                            .hover(|d| d.bg(rgb(0x354455)))
                            .child(
                                label(format!(
                                    "{:?}  {}",
                                    m.family,
                                    if m.missing.is_empty() {
                                        ""
                                    } else {
                                        t("· 누락", "· missing")
                                    }
                                ))
                                .text_color(rgb(ACCENT)),
                            )
                            .child(div().text_size(px(12.)).child(m.id.clone()))
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.select(i, cx);
                                cx.notify()
                            })),
                    )
                }
            } else if upscalers {
                if query.is_empty() {
                    list = list.child(
                        div()
                            .id("upscaler-none")
                            .flex_none()
                            .cursor_pointer()
                            .rounded(px(8.))
                            .p(px(9.))
                            .text_size(px(12.))
                            .bg(rgb(if self.settings.upscale.is_empty() {
                                0x1d3a57
                            } else {
                                0x232b36
                            }))
                            .hover(|d| d.bg(rgb(0x354455)))
                            .child(t("사용 안 함", "None"))
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.remember_upscale(String::new());
                                s.page = Page::Controls;
                                cx.notify()
                            })),
                    );
                }
                for (i, (id, u)) in self.cat.upscalers.iter().enumerate() {
                    if !id.to_lowercase().contains(&query) {
                        continue;
                    }
                    let name = id.clone();
                    let selected = self.settings.upscale == name;
                    list = list.child(
                        column()
                            .id(("upscaler", i))
                            .flex_none()
                            .cursor_pointer()
                            .rounded(px(8.))
                            .p(px(9.))
                            .gap(px(2.))
                            .bg(rgb(if selected { 0x1d3a57 } else { 0x232b36 }))
                            .hover(|d| d.bg(rgb(0x354455)))
                            .child(label(u.arch.clone()).text_color(rgb(ACCENT)))
                            .child(div().text_size(px(12.)).child(name.clone()))
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.remember_upscale(name.clone());
                                s.page = Page::Controls;
                                cx.notify()
                            })),
                    )
                }
            } else {
                for (i, name) in self.cat.loras.keys().enumerate() {
                    if !name.to_lowercase().contains(&query) {
                        continue;
                    }
                    let name = name.clone();
                    list = list.child(
                        div()
                            .id(("adapter", i))
                            .cursor_pointer()
                            .p(px(9.))
                            .rounded(px(6.))
                            .text_size(px(12.))
                            .bg(rgb(0x232b36))
                            .hover(|d| d.bg(rgb(0x354455)))
                            .child(name.clone())
                            .on_click(cx.listener(move |s, _, _, cx| {
                                let i = s.settings.loras.len();
                                s.fields.insert(format!("l{i}"), field("1", cx));
                                s.settings.loras.push(Lora {
                                    name: name.clone(),
                                    weight: 1.,
                                    high: false,
                                });
                                s.page = Page::Controls;
                                cx.notify()
                            })),
                    )
                }
            }
            return col.child(list);
        }
        let mut col = col.overflow_y_scroll();
        let desc = model
            .map(|m| format!("{:?}", m.family))
            .unwrap_or_else(|| t("폴더 선택", "Select folder").into());
        col = col
            .child(
                row()
                    .justify_between()
                    .child(label(t("모델", "Model")))
                    .child(label(desc).text_color(rgb(ACCENT))),
            )
            .child(
                row()
                    .id("models")
                    .cursor_pointer()
                    .rounded(px(8.))
                    .p(px(10.))
                    .bg(rgb(0x2b3544))
                    .hover(|d| d.bg(rgb(0x364457)))
                    .when_some(model, |d, m| d.tooltip(tip(m.id.clone())))
                    .child(
                        div().flex_1().truncate().child(
                            model
                                .map(|m| m.id.rsplit('/').next().unwrap().to_string())
                                .unwrap_or_else(|| t("모델 없음", "No model").into()),
                        ),
                    )
                    .child(
                        div()
                            .flex_none()
                            .font_family(ICON_FONT)
                            .text_size(px(11.))
                            .child("▾"),
                    )
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.page = Page::Models;
                        s.search.update(cx, |field, cx| field.clear(cx));
                        cx.notify()
                    })),
            )
            .child(self.size_controls(cx))
            .when(self.input.is_some(), |d| {
                d.child(
                    button(
                        "match",
                        t("입력 크기에 맞추기", "Match input size"),
                        false,
                    )
                    .on_click(cx.listener(
                        |s, _, _, cx| {
                            s.match_input_size(cx);
                            cx.notify()
                        },
                    )),
                )
            })
            .when(
                model.is_some_and(Model::hires_fix_supported),
                |c| {
                    c.child(
                        row().justify_between().child(label("Hires fix")).child(
                            button("hires-fix", "1.5×", self.settings.hires_fix)
                                .on_click(cx.listener(|s, _, _, cx| {
                                    s.settings.hires_fix ^= true;
                                    cx.notify()
                                })),
                        ),
                    )
                },
            )
            .child(self.pair(("steps", t("스텝", "Steps")), ("cfg", "CFG")))
            .child(
                row()
                    .items_start()
                    .child(self.choice_cell("sampler", t("샘플러", "Sampler"), &SAMPLERS, cx))
                    .child(self.choice_cell(
                        "scheduler",
                        t("스케줄러", "Scheduler"),
                        &SCHEDULERS,
                        cx,
                    )),
            )
            .child(self.pair(
                ("seed", t("시드  ·  -1 무작위", "Seed  ·  -1 random")),
                ("strength", t("변경 강도", "Strength")),
            ))
            .when(video, |c| {
                c.child(
                    row()
                        .child(self.video_cell(
                            t("길이 (초)", "Duration (s)"),
                            self.duration.clone(),
                        ))
                        .child(self.video_cell(
                            t("프레임", "Frames"),
                            self.fields["frames"].clone(),
                        ))
                        .child(self.video_cell("FPS", self.fields["fps"].clone())),
                )
            })
            .child(
                row().justify_between().child(label(t("출력 형식", "Output format"))).child(
                    row().gap(px(4.)).children(
                        (if video {
                            ["mp4", "webp", "avif"]
                        } else {
                            ["png", "jpeg", "webp"]
                        })
                        .into_iter()
                        .map(|f| {
                            button(f, f.to_uppercase(), self.settings.format == f).on_click(
                                cx.listener(move |s, _, _, cx| {
                                    s.settings.format = f.into();
                                    cx.notify()
                                }),
                            )
                        }),
                    ),
                ),
            )
            .child(div().h(px(1.)).bg(rgb(BORDER)))
            .child(row().justify_between().child(label("LoRA")).child(
                button("lora", t("+ 추가", "+ Add"), false).on_click(cx.listener(|s, _, _, cx| {
                    s.page = Page::Loras;
                    s.search.update(cx, |field, cx| field.clear(cx));
                    cx.notify()
                })),
            ));
        for (i, l) in self.settings.loras.iter().enumerate() {
            col = col.child(
                column().child(label(l.name.clone()).truncate()).child(
                    row()
                        .child(div().flex_1().child(self.fields[&format!("l{i}")].clone()))
                        .when(model.is_some_and(|m| m.family == Family::Wan22), |r| {
                            r.child(button(("high", i), "High", l.high).on_click(cx.listener(
                                move |s, _, _, cx| {
                                    s.settings.loras[i].high ^= true;
                                    cx.notify()
                                },
                            )))
                        })
                        .child(button(("remove", i), t("삭제", "Remove"), false).on_click(cx.listener(
                            move |s, _, _, cx| {
                                s.settings.loras.remove(i);
                                for n in i..s.settings.loras.len() {
                                    let f = s.fields[&format!("l{}", n + 1)].clone();
                                    s.fields.insert(format!("l{n}"), f);
                                }
                                s.fields.remove(&format!("l{}", s.settings.loras.len()));
                                cx.notify()
                            },
                        ))),
                ),
            );
        }
        col.child(label(t(
            "VRAM (GiB)  ·  음수는 여유 공간, 0은 자동",
            "VRAM (GiB)  ·  negative = free space, 0 = auto",
        )))
            .child(
                row().child(div().flex_1().child(self.fields["vram"].clone())),
            )
            .child(
                row()
                    .child(
                        button("sage", "Sage 3 · FP4", self.settings.sage)
                            .flex_1()
                            .px(px(4.))
                            .text_size(px(12.))
                            .whitespace_nowrap()
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.settings.sage ^= true;
                                cx.notify()
                            })),
                    )
                    .child(
                        button(
                            "batched",
                            t("CFG 병렬", "Batched CFG"),
                            self.settings.batched_cfg,
                        )
                        .flex_1()
                        .px(px(4.))
                        .text_size(px(12.))
                        .whitespace_nowrap()
                        .on_click(cx.listener(|s, _, _, cx| {
                            s.settings.batched_cfg ^= true;
                            cx.notify()
                        })),
                    )
                    .child(
                        button(
                            "tile",
                            t("VAE 타일링", "VAE tiling"),
                            self.settings.tile,
                        )
                        .flex_1()
                        .px(px(4.))
                        .text_size(px(12.))
                        .whitespace_nowrap()
                        .on_click(cx.listener(|s, _, _, cx| {
                            s.settings.tile ^= true;
                            cx.notify()
                        })),
                    ),
            )
            .child(
                row()
                    .child(
                        button(
                            "save",
                            t("모델 설정 저장", "Save model settings"),
                            false,
                        )
                        .on_click(cx.listener(
                            |s, _, _, cx| {
                                match s.read(cx).and_then(|mut settings| {
                                    let model = s
                                        .cat
                                        .models
                                        .get(s.current)
                                        .context(t("모델 없음", "No model"))?;
                                    settings.validate(model)?;
                                    // 업스케일 선택은 cfg.upscale에만 보관한다.
                                    settings.upscale.clear();
                                    let mut updated = s.cfg.clone();
                                    updated.presets.insert(model.id.clone(), settings);
                                    updated.save()?;
                                    s.cfg = updated;
                                    Ok(())
                                }) {
                                    Ok(()) => {
                                        s.error = false;
                                        s.status = t("설정을 저장했습니다", "Settings saved").into()
                                    }
                                    Err(e) => s.fail(e),
                                }
                                cx.notify()
                            },
                        )),
                    )
                    .child(button(
                        "reset",
                        t("기본값 복원", "Reset to defaults"),
                        false,
                    )
                    .on_click(cx.listener(
                        |s, _, _, cx| {
                            if let Some(m) = s.cat.models.get(s.current) {
                                let mut updated = s.cfg.clone();
                                updated.presets.remove(&m.id);
                                match updated.save() {
                                    Ok(()) => {
                                        s.cfg = updated;
                                        s.load(m.defaults(), cx);
                                        s.error = false;
                                        s.status =
                                            t("기본값을 복원했습니다", "Restored defaults").into();
                                    }
                                    Err(e) => s.fail(e),
                                }
                            }
                            cx.notify()
                        },
                    ))),
            )
            .child(label(self.cfg.root.to_string_lossy().to_string()).text_size(px(11.)))
    }
    fn mcp_panel(&self, cx: &mut Context<Self>) -> Div {
        let config = mcp_config();
        let copy = config.clone();
        column()
            .flex_1()
            .min_h_0()
            .gap(px(12.))
            .child(
                row()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(18.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(t("MCP 설정", "MCP Settings")),
                    )
                    .child(
                        row()
                            .child(button(
                                "mcp-copy",
                                t("JSON 복사", "Copy JSON"),
                                false,
                            )
                            .on_click(
                                cx.listener(move |s, _, _, cx| {
                                    cx.write_to_clipboard(ClipboardItem::new_string(copy.clone()));
                                    s.error = false;
                                    s.status = t(
                                        "MCP 설정 JSON을 클립보드에 복사했습니다",
                                        "Copied MCP settings JSON to clipboard",
                                    )
                                    .into();
                                    cx.notify()
                                }),
                            ))
                            .child(button(
                                "mcp-close",
                                t("닫기", "Close"),
                                false,
                            )
                            .on_click(cx.listener(
                                |s, _, _, cx| {
                                    s.mcp_open = false;
                                    cx.notify()
                                },
                            ))),
                    ),
            )
            .child(label(
                t("MCP 클라이언트의 stdio 서버 설정에 붙여넣습니다. iw.exe는 이 실행 파일과 같은 폴더에 있어야 합니다.",
                "Paste into your MCP client's stdio server settings. iw.exe must sit in the same folder as this executable.",
            )))
            .child(
                div()
                    .id("mcp-json")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .rounded(px(10.))
                    .p(px(14.))
                    .bg(rgb(0x141920))
                    .border_1()
                    .border_color(rgb(BORDER))
                    .font_family("Consolas")
                    .text_size(px(12.))
                    .child(config),
            )
    }
    /// 상단 설정 아이콘의 하위 메뉴. 바깥을 클릭하면 닫힌다.
    fn settings_menu(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        div()
            .id("settings-backdrop")
            .absolute()
            .inset_0()
            .size_full()
            .occlude()
            .on_click(cx.listener(|s, _, _, cx| {
                s.settings_open = false;
                cx.notify()
            }))
            .child(
                column()
                    .absolute()
                    .top(px(64.))
                    .right(px(20.))
                    .w(px(208.))
                    .gap(px(4.))
                    .p(px(8.))
                    .rounded(px(10.))
                    .bg(rgb(PANEL))
                    .border_1()
                    .border_color(rgb(BORDER))
                    .child(
                        menu_item("menu-mcp", t("MCP 설정", "MCP Settings"), self.mcp_open)
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.settings_open = false;
                                s.mcp_open = true;
                                cx.notify()
                            })),
                    )
                    .child(
                        menu_item("menu-cuda", t("CUDA 경로", "CUDA path"), false).on_click(
                            cx.listener(|s, _, _, cx| {
                                s.settings_open = false;
                                s.pick(Pick::Cuda, cx);
                                cx.notify()
                            }),
                        ),
                    )
                    .child(
                        menu_item("menu-root", t("모델 폴더", "Model folder"), false).on_click(
                            cx.listener(|s, _, _, cx| {
                                s.settings_open = false;
                                s.pick(Pick::Root, cx);
                                cx.notify()
                            }),
                        ),
                    )
                    .child(
                        menu_item("menu-out", t("출력 폴더", "Output folder"), false).on_click(
                            cx.listener(|s, _, _, cx| {
                                s.settings_open = false;
                                s.pick(Pick::Output, cx);
                                cx.notify()
                            }),
                        ),
                    ),
            )
    }
    fn about_overlay(&self, cx: &mut Context<Self>) -> Div {
        const REPO: &str = "https://github.com/kirinonakar/ImageWorker";
        div()
            .absolute()
            .inset_0()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .bg(rgba(0x000000aa))
            .occlude()
            .child(
                column()
                    .w(px(360.))
                    .items_center()
                    .gap(px(14.))
                    .p(px(26.))
                    .rounded(px(14.))
                    .bg(rgb(PANEL))
                    .border_1()
                    .border_color(rgb(BORDER))
                    .child(match self.icon.clone() {
                        Some(icon) => img(icon)
                            .size(px(72.))
                            .rounded(px(14.))
                            .object_fit(ObjectFit::Contain)
                            .into_any_element(),
                        None => div()
                            .bg(rgb(ACCENT))
                            .text_color(rgb(BG))
                            .rounded(px(14.))
                            .px(px(18.))
                            .py(px(12.))
                            .text_size(px(28.))
                            .font_weight(FontWeight::BOLD)
                            .child("IW")
                            .into_any_element(),
                    })
                    .child(
                        div()
                            .text_size(px(20.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("ImageWorker"),
                    )
                    .child(
                        div()
                            .id("about-github")
                            .cursor_pointer()
                            .text_size(px(13.))
                            .text_color(rgb(ACCENT))
                            .hover(|s| s.text_color(rgb(0x86c1ff)))
                            .child("github.com/kirinonakar/ImageWorker")
                            .on_click(cx.listener(|_, _, _, cx| cx.open_url(REPO))),
                    )
                    .child(
                        button("about-close", t("닫기", "Close"), false)
                            .w_full()
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.about_open = false;
                                cx.notify()
                            })),
                    ),
            )
    }
    fn preview(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        if self.mcp_open {
            return self.mcp_panel(cx);
        }
        let area = self.area.clone();
        let weak = cx.weak_entity();
        let probe = canvas(
            move |b, window, _| {
                let next = (f32::from(b.size.width), f32::from(b.size.height));
                if next.0 > 0. && next.1 > 0. && area.get() != next {
                    area.set(next);
                    window.on_next_frame(move |_, cx| {
                        if let Some(entity) = weak.upgrade() {
                            entity.update(cx, |_, cx| cx.notify());
                        }
                    });
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .inset_0()
        .size_full();
        let mut panel = column()
            .relative()
            .flex_1()
            .min_h_0()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .child(probe);
        let path = if self.source {
            &self.input
        } else {
            &self.result
        };
        let Some(path) = path else {
            return panel.child(
                column()
                    .items_center()
                    .gap(px(15.))
                    .child(
                        div()
                            .relative()
                            .size(px(86.))
                            .child(
                                div()
                                    .absolute()
                                    .size(px(62.))
                                    .border_2()
                                    .rounded(px(14.))
                                    .border_color(rgb(0x435362))
                                    .top(px(5.))
                                    .left(px(4.)),
                            )
                            .child(
                                row()
                                    .absolute()
                                    .justify_center()
                                    .size(px(62.))
                                    .rounded(px(14.))
                                    .top(px(20.))
                                    .left(px(19.))
                                    .border_2()
                                    .border_color(rgb(ACCENT))
                                    .text_color(rgb(ACCENT))
                                    .text_size(px(30.))
                                    .bg(rgb(0x14263a))
                                    .child("✦"),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(19.))
                            .child(t("새 이미지 만들기", "Create a new image")),
                    )
                    .child(label(t(
                        "아래에 프롬프트를 입력하거나 편집할 이미지를 열어 주세요.",
                        "Type a prompt below or open an image to edit.",
                    )))
                    .child(
                        button("open-center", t("이미지 열기", "Open image"), false)
                            .on_click(cx.listener(|s, _, _, cx| s.open(false, cx))),
                    ),
            );
        };
        // 레이아웃이 확정된 미리보기 패널의 실제 크기를 쓴다. 측정 전에는 추정값으로 대체한다.
        let (w, h) = match self.area.get() {
            (w, h) if w > 0. && h > 0. => (w, h),
            _ => {
                let viewport = window.viewport_size();
                (
                    (f32::from(viewport.width) - 406.).max(100.),
                    (f32::from(viewport.height)
                        - if self.history.is_empty() { 365. } else { 425. })
                    .max(80.),
                )
            }
        };
        if !self.source && self.video_result {
            return panel.child(self.player_view(path, w, h, cx));
        }
        if self.showing_references() {
            let mut paths = Vec::with_capacity(1 + self.refs.len());
            paths.push(path.clone());
            paths.extend(self.refs.iter().cloned());
            return panel.child(self.reference_gallery(&paths, w, h));
        }
        // 브러시를 켜도 이미지 영역 크기는 그대로 두고 조절 막대와 마스크를 위에 겹쳐 보여 준다.
        // 두 오버레이는 손잡이를 끌어 미리보기 안에서 위치를 옮길 수 있다.
        panel = panel.child(self.viewer(path, w, h, cx));
        let editing = self.active_brush().is_some();
        let show_restore_mask = self.brush.is_some() && !self.video_result && !(self.source && self.painting);
        if editing || show_restore_mask {
            let brush_pos = self.panel_position(0, (w, h));
            let mask_pos = self.panel_position(1, (w, h));
            let brush_size = self.brush_panel_size.clone();
            let mask_size = self.mask_panel_size.clone();
            let mask_dragging = self.overlay_drag.is_some_and(|(which, ..)| which == 1);
            panel = panel
                .when(show_restore_mask, |panel| panel.child(
                    div()
                        .id("mask-overlay")
                        .absolute()
                        .left(px(mask_pos.0))
                        .top(px(mask_pos.1))
                        .cursor(if mask_dragging {
                            CursorStyle::ClosedHand
                        } else {
                            CursorStyle::OpenHand
                        })
                        .occlude()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|s, e: &MouseDownEvent, _, cx| {
                                s.begin_panel_drag(1, e.position);
                                cx.stop_propagation();
                                cx.notify()
                            }),
                        )
                        .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                            if s.drag_overlay_pointer(e.position, e.pressed_button) {
                                cx.notify()
                            }
                        }))
                        .on_mouse_up(
                            MouseButton::Left,
                            cx.listener(|s, _, _, cx| {
                                if s.end_overlay_pointer() {
                                    cx.notify()
                                }
                            }),
                        )
                        .child(
                            canvas(
                                move |b, _, _| {
                                    mask_size.set((
                                        f32::from(b.size.width),
                                        f32::from(b.size.height),
                                    ))
                                },
                                |_, _, _, _| {},
                            )
                            .absolute()
                            .inset_0()
                            .size_full(),
                        )
                        .child(self.mask_panel()),
                ))
                .when(editing, |panel| panel.child(
                    div()
                        .id("brush-overlay")
                        .absolute()
                        .left(px(brush_pos.0))
                        .top(px(brush_pos.1))
                        .p(px(6.))
                        .rounded(px(9.))
                        .bg(rgb(PANEL))
                        .border_1()
                        .border_color(rgb(BORDER))
                        .occlude()
                        .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                            if s.drag_overlay_pointer(e.position, e.pressed_button) {
                                cx.notify()
                            }
                        }))
                        .on_mouse_up(
                            MouseButton::Left,
                            cx.listener(|s, _, _, cx| {
                                if s.end_overlay_pointer() {
                                    cx.notify()
                                }
                            }),
                        )
                        .child(
                            canvas(
                                move |b, _, _| {
                                    brush_size.set((
                                        f32::from(b.size.width),
                                        f32::from(b.size.height),
                                    ))
                                },
                                |_, _, _, _| {},
                            )
                            .absolute()
                            .inset_0()
                            .size_full(),
                        )
                        .child(self.brush_bar(cx)),
                ));
        }
        panel
    }
    /// 선택한 레퍼런스 이미지를 영역 크기에 맞춰 한 화면에 모두 표시한다.
    fn reference_gallery(&self, paths: &[PathBuf], w: f32, h: f32) -> Div {
        let cols = if paths.len() <= 1 {
            1
        } else if paths.len() <= 4 {
            2
        } else {
            3
        };
        let rows = paths.len().div_ceil(cols).max(1);
        let gap = 10.;
        let grid_h = (h - gap * rows.saturating_sub(1) as f32).max(1.);
        let cell_w = ((w - gap * cols.saturating_sub(1) as f32) / cols as f32).max(1.);
        let cell_h = (grid_h / rows as f32).max(1.);
        let caption = 18_f32.min((cell_h - 5.).max(0.));
        let image_h = (cell_h - caption - 4.).max(1.);
        let mut grid = column().w_full().gap(px(gap));
        for chunk in paths.chunks(cols) {
            let mut line = row().w_full().h(px(cell_h)).flex_none().gap(px(gap));
            for path in chunk {
                let frame = self.source_paint.as_ref().filter(|_| self.input.as_ref() == Some(path))
                    .map(|paint| paint.frame.clone()).or_else(|| self
                    .source_frame
                    .as_ref()
                    .filter(|(p, _)| p == path)
                    .map(|(_, frame)| frame.clone()));
                let dims = media::dimensions(path);
                let (iw, ih) = dims
                    .as_ref()
                    .map(|(w, h)| (*w, *h))
                    .unwrap_or((1, 1));
                let size = dims
                    .map(|(w, h)| format!("{w} × {h}"))
                    .unwrap_or_default();
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let scale = ((cell_w - 2.) / iw as f32).min((image_h - 2.) / ih as f32);
                let draw_w = (iw as f32 * scale.max(0.)).max(1.);
                let draw_h = (ih as f32 * scale.max(0.)).max(1.);
                let image = match frame {
                    Some(frame) => img(frame),
                    None => img(path.clone()),
                };
                line = line.child(
                    column()
                        .w(px(cell_w))
                        .h(px(cell_h))
                        .flex_none()
                        .gap(px(4.))
                        .child(
                            div()
                                .w_full()
                                .h(px(image_h))
                                .flex()
                                .items_center()
                                .justify_center()
                                .overflow_hidden()
                                .rounded(px(8.))
                                .border_1()
                                .border_color(rgb(BORDER))
                                .bg(rgb(PANEL))
                                .child(
                                    image
                                        .w(px(draw_w))
                                        .h(px(draw_h))
                                        .object_fit(ObjectFit::Contain),
                                ),
                        )
                        .child(
                            label(format!("{name}   ·   {size}"))
                                .h(px(caption))
                                .w_full()
                                .truncate(),
                        )
                );
            }
            grid = grid.child(line);
        }
        grid
    }
    /// 브러시가 칠한 복원 마스크를 흑백 썸네일로 보여 준다. 흰색은 결과, 검정은 원본이다.
    /// 선택 영역이 있으면 그 부분만 잘라 보여 준다.
    /// 원본 이미지를 반투명하게 겹쳐 어느 부위인지 알아보기 쉽게 한다.
    fn mask_panel(&self) -> Div {
        let Some(brush) = &self.brush else {
            return div();
        };
        let (BrushImages::Restore { original_preview, .. }, Some(mask_preview)) = (&brush.images, &brush.mask_preview) else { return div(); };
        let (mw, mh) = brush.size();
        let (box_w, box_h) = (MASK_PANEL - 24., 150.);
        let region = self.region.filter(|[_, _, w, h]| *w > 0.002 && *h > 0.002);
        let [rx, ry, rw, rh] = region.unwrap_or([0., 0., 1., 1.]);
        let ratio = (rw * mw / (rh * mh).max(1.)).clamp(0.05, 20.);
        let width = box_w.min(box_h * ratio);
        let height = width / ratio;
        // 전체 마스크를 영역보다 크게 그린 뒤 영역 밖을 잘라낸다.
        let (full_w, full_h) = (width / rw, height / rh);
        // 영역만 잘라 보여 준다. overlay를 켜면 원본을 반투명하게 겹친다.
        let crop = |overlay: bool| {
            let mut frame = div()
                .relative()
                .w(px(width))
                .h(px(height))
                .rounded(px(6.))
                .overflow_hidden()
                .child(
                    img(mask_preview.clone())
                        .absolute()
                        .left(px(-rx * full_w))
                        .top(px(-ry * full_h))
                        .w(px(full_w))
                        .h(px(full_h))
                        .object_fit(ObjectFit::Fill),
                );
            if overlay {
                frame = frame.child(
                    div()
                        .absolute()
                        .left(px(-rx * full_w))
                        .top(px(-ry * full_h))
                        .w(px(full_w))
                        .h(px(full_h))
                        .opacity(0.45)
                        .child(
                            img(original_preview.clone())
                                .size_full()
                                .object_fit(ObjectFit::Fill),
                        ),
                );
            }
            frame
        };
        column()
            .flex_none()
            .w(px(MASK_PANEL))
            .p(px(12.))
            .gap(px(6.))
            .rounded(px(10.))
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .child(label(t(
                "마스크  ·  흰색 = 결과, 검정 = 원본",
                "Mask  ·  white = result, black = original",
            )))
            .child(crop(true))
            .child(label(t("마스크만", "Mask only")))
            .child(crop(false))
    }
    /// 동영상 재생 화면. 프레임을 클릭하면 재생/일시정지한다.
    /// 컨트롤 아래에 영상을 비율에 맞춰 맞추고, 영역을 넘지 않게 한다.
    fn player_view(&self, path: &PathBuf, w: f32, h: f32, cx: &mut Context<Self>) -> Div {
        let player = self.player.as_ref().filter(|p| &p.path == path);
        let playing = player.is_some_and(|p| p.playing);
        let duration = player.map_or(0., |p| p.duration);
        let position = player.map_or(0., |p| p.position());
        let frame = player.and_then(|p| p.frame.clone());
        let fraction = if duration > 0. {
            (position / duration).clamp(0., 1.)
        } else {
            0.
        };
        let track = self.seek_track.clone();
        let image = frame.or_else(|| self.poster.clone());
        let (pw, ph) = image
            .as_ref()
            .map(|image| fit_video(image, (w - 4.).max(60.), (h - PLAYER_CONTROLS).max(60.)))
            .unwrap_or((0., 0.));
        let area = div()
            .id("video")
            .relative()
            .flex_1()
            .w_full()
            .min_h_0()
            .flex()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .cursor_pointer()
            .on_click(cx.listener(|s, _, _, cx| {
                if let Some(path) = s.result.clone().filter(|_| s.video_result) {
                    s.toggle_play(&path, cx);
                }
            }))
            .child(match image {
                Some(image) => img(image)
                    .w(px(pw))
                    .h(px(ph))
                    .object_fit(ObjectFit::Fill)
                    .into_any_element(),
                None => label(t("프레임을 불러오는 중…", "Loading frames…")).into_any_element(),
            });
        let seek = div()
            .id("seek")
            .relative()
            .flex_1()
            .h(px(24.))
            .cursor_pointer()
            .child(
                div()
                    .absolute()
                    .left_0()
                    .right_0()
                    .top(px(10.))
                    .h(px(4.))
                    .rounded(px(2.))
                    .bg(rgb(0x293240)),
            )
            .child(
                div()
                    .absolute()
                    .left_0()
                    .top(px(10.))
                    .h(px(4.))
                    .w(relative(fraction))
                    .rounded(px(2.))
                    .bg(rgb(ACCENT)),
            )
            .child(
                div()
                    .absolute()
                    .left(relative(fraction))
                    .top(px(5.))
                    .ml(px(-6.))
                    .size(px(12.))
                    .rounded(px(6.))
                    .bg(rgb(TEXT)),
            )
            .child(
                canvas(move |b, _, _| track.set(b), |_, _, _, _| {})
                    .absolute()
                    .inset_0()
                    .size_full(),
            )
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, e: &MouseDownEvent, _, cx| s.seek_at(e.position, cx)),
            );
        column()
            .w_full()
            .h_full()
            .gap(px(8.))
            .child(area)
            .child(
                row()
                    .flex_none()
                    .w_full()
                    .child(
                        button("play", if playing { "⏸" } else { "▶" }, false)
                            .w(px(42.))
                            .px(px(0.))
                            .font_family(ICON_FONT)
                            .on_click(cx.listener(|s, _, _, cx| {
                                if let Some(path) = s.result.clone().filter(|_| s.video_result) {
                                    s.toggle_play(&path, cx);
                                }
                            })),
                    )
                    .child(
                        label(format!("{:.1} / {:.1} s", position, duration))
                            .whitespace_nowrap(),
                    )
                    .child(seek)
                    .child(
                        button("loop", "↻", self.loop_play).on_click(cx.listener(
                            |s, _, _, cx| {
                                s.loop_play ^= true;
                                cx.notify()
                            },
                        )),
                    )
                    .child(button("video-open", "↗", false).on_click({
                        let open_path = path.clone();
                        move |_, _, _| {
                            let _ = std::process::Command::new("explorer.exe")
                                .arg(&open_path)
                                .spawn();
                        }
                    })),
            )
            .child(label(path.display().to_string()).truncate())
    }
    /// 이미지 표시 영역. w×h 전체를 뷰포트로 쓰고 그 안에 배율을 적용한 이미지를 배치한다.
    fn viewer(&self, path: &PathBuf, w: f32, h: f32, cx: &mut Context<Self>) -> Stateful<Div> {
        let ratio = media::dimensions(path)
            .map(|(x, y)| x as f32 / y as f32)
            .unwrap_or(1.);
        let (pw, ph) = (w.min(h * ratio), h.min(w / ratio));
        self.fit.set((pw, ph));
        let bounds = self.bounds.clone();
        let image_mode = !self.cat.models.get(self.current).is_some_and(Model::video);
        let region_mode = self.source && image_mode && !self.painting;
        let zoom = self.zoom.clamp(MIN_ZOOM, MAX_ZOOM);
        let (sw, sh) = (pw * zoom, ph * zoom);
        let half_x = if sw > w && sw > 0. { w / 2. / sw } else { 0.5 };
        let half_y = if sh > h && sh > 0. { h / 2. / sh } else { 0.5 };
        let center = (
            self.center.0.clamp(half_x, 1. - half_x),
            self.center.1.clamp(half_y, 1. - half_y),
        );
        // 브러시를 쓰는 동안에는 합성한 메모리 이미지를 보여 준다.
        let brush = self.active_brush().map(|b| b.frame.clone());
        // Closing the source brush returns to crop/pan without hiding the paint.
        let display = brush.clone().or_else(|| self.source_paint.as_ref()
            .filter(|p| self.source && !p.strokes.is_empty()).map(|p| p.frame.clone())).or_else(|| {
            self.source_frame
                .as_ref()
                .filter(|(p, _)| p == path)
                .map(|(_, frame)| frame.clone())
        });
        let mut surface = div()
            .id("surface")
            .absolute()
            .left(px(w / 2. - center.0 * sw))
            .top(px(h / 2. - center.1 * sh))
            .w(px(sw))
            .h(px(sh))
            .child(match display {
                Some(frame) => img(frame)
                    .size_full()
                    .object_fit(ObjectFit::Fill)
                    .into_any_element(),
                None => img(path.clone())
                    .size_full()
                    .object_fit(ObjectFit::Fill)
                    .into_any_element(),
            })
            .child(
                canvas(move |b, _, _| bounds.set(b), |_, _, _, _| {})
                    .absolute()
                    .inset_0()
                    .size_full(),
            );
        // 선택한 영역 프레임은 원본과 결과 화면 모두에 표시한다.
        if self.frame_show && image_mode && let Some([x, y, a, b]) = self.region {
            surface = surface.child(
                div()
                    .absolute()
                    .left(px(sw * x))
                    .top(px(sh * y))
                    .w(px(a * sw))
                    .h(px(b * sh))
                    .border_2()
                    .border_color(rgb(ACCENT))
                    .bg(rgba(0x4da3ff33)),
            );
        }
        // 브러시 크기를 반투명 원으로 보여 준다.
        if brush.is_some() && let Some((hx, hy)) = self.brush_hover {
            let (iw, _) = self
                .active_brush()
                .map_or((1., 1.), |b| b.size());
            let radius = (self.brush_radius() * sw / iw.max(1.)).max(2.);
            surface = surface.child(
                div()
                    .absolute()
                    .left(px(hx * sw - radius))
                    .top(px(hy * sh - radius))
                    .w(px(radius * 2.))
                    .h(px(radius * 2.))
                    .rounded(px(radius))
                    .border_1()
                    .border_color(rgba(0xffffff99))
                    .bg(rgba(0xffffff22)),
            );
        }
        let cursor = if self.pan.is_some() {
            CursorStyle::ClosedHand
        } else if brush.is_some() || region_mode {
            CursorStyle::Crosshair
        } else if zoom > 1. {
            CursorStyle::OpenHand
        } else {
            CursorStyle::Arrow
        };
        let mut viewport = div()
            .id("viewport")
            .relative()
            .flex_none()
            .w(px(w))
            .h(px(h))
            .overflow_hidden()
            .cursor(cursor)
            .on_scroll(cx.listener(|s, e: &ScrollEvent, _, cx| {
                let delta = match e.delta {
                    ScrollDelta::Pixels(p) => f32::from(p.y),
                    ScrollDelta::Lines(p) => p.y * 40.,
                };
                s.zoom_at(e.position, delta);
                cx.notify()
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                    s.start_pan(e.position);
                    cx.notify()
                }),
            )
            .child(surface);
        if region_mode {
            viewport = viewport.on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                    if !s.bounds.get().contains(&e.position) {
                        return;
                    }
                    s.start = Some(s.point(e.position));
                    s.pan = None;
                    s.scroll_drag = None;
                    s.region = None;
                    s.mask = None;
                    cx.notify()
                }),
            );
        }
        if brush.is_some() {
            viewport = viewport.on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                    s.brush_begin(e.position);
                    cx.notify()
                }),
            );
        }
        // 확대해 화면 밖으로 잘린 부분이 있으면 스크롤 막대를 그린다.
        let dragging = self.scroll_drag.map(|(axis, _, _)| axis);
        let bar = |axis: u8| rgb(if dragging == Some(axis) { 0x6f89a8 } else { 0x4a586e });
        if let Some((pos, len)) = scroll_thumb(w - 4., w, sw, center.0 * sw - w / 2.) {
            viewport = viewport.child(
                div()
                    .id("hscrollbar")
                    .absolute()
                    .left(px(2. + pos))
                    .bottom(px(2.))
                    .w(px(len))
                    .h(px(8.))
                    .rounded(px(4.))
                    .bg(bar(0))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|s, e: &MouseDownEvent, _, cx| {
                            cx.stop_propagation();
                            s.scroll_drag = Some((0, e.position, s.center));
                            s.pan = None;
                            s.start = None;
                            cx.notify()
                        }),
                    ),
            );
        }
        if let Some((pos, len)) = scroll_thumb(h - 4., h, sh, center.1 * sh - h / 2.) {
            viewport = viewport.child(
                div()
                    .id("vscrollbar")
                    .absolute()
                    .top(px(2. + pos))
                    .right(px(2.))
                    .w(px(8.))
                    .h(px(len))
                    .rounded(px(4.))
                    .bg(bar(1))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|s, e: &MouseDownEvent, _, cx| {
                            cx.stop_propagation();
                            s.scroll_drag = Some((1, e.position, s.center));
                            s.pan = None;
                            s.start = None;
                            cx.notify()
                        }),
                    ),
            );
        }
        viewport
    }
    /// 확대/축소 단계 버튼.
    fn zoom_buttons(&self, cx: &mut Context<Self>) -> Div {
        row()
            .flex_none()
            .gap(px(4.))
            .child(
                button("zoom-out", "−", false)
                    .w(px(30.))
                    .px(px(0.))
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.zoom_by(1. / 1.25);
                        cx.notify()
                    })),
            )
            .child(
                button("zoom-in", "+", false)
                    .w(px(30.))
                    .px(px(0.))
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.zoom_by(1.25);
                        cx.notify()
                    })),
            )
    }
    /// 브러시 모드에서만 보이는 크기·불투명도·실행 취소·저장 줄.
    fn brush_bar(&self, cx: &mut Context<Self>) -> Div {
        let radius = self.brush_radius().round() as u32;
        let opacity = self.brush_opacity.clamp(0., 1.);
        let strokes = self.active_brush().map_or(0, |b| b.strokes.len());
        let dragging = self.overlay_drag.is_some_and(|(which, ..)| which == 0);
        row()
            .flex_none()
            .gap(px(10.))
            .child(
                row()
                    .id("brush-drag")
                    .flex_none()
                    .gap(px(4.))
                    .cursor(if dragging {
                        CursorStyle::ClosedHand
                    } else {
                        CursorStyle::OpenHand
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|s, e: &MouseDownEvent, _, cx| {
                            s.begin_panel_drag(0, e.position);
                            cx.stop_propagation();
                            cx.notify()
                        }),
                    )
                    .child(
                        label("≡")
                            .font_family(ICON_FONT)
                            .text_color(rgb(ACCENT)),
                    )
                    .child(label(t("브러시", "Brush")).text_color(rgb(ACCENT))),
            )
            .child(label(t("크기", "Size")))
            .child(brush_slider(
                "brush-size",
                brush_fraction(self.brush_size),
                self.brush_size_track.clone(),
                0,
                cx,
            ))
            .child(label(format!("{radius} px")).min_w(px(48.)))
            .child(label(t("불투명도", "Opacity")))
            .child(brush_slider(
                "brush-opacity",
                opacity,
                self.brush_opacity_track.clone(),
                1,
                cx,
            ))
            .child(label(format!("{:.0}%", opacity * 100.)).min_w(px(40.)))
            .child(
                button("brush-undo", t("실행 취소", "Undo"), false)
                    .opacity(if strokes > 0 { 1. } else { 0.45 })
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.brush_undo();
                        cx.notify()
                    })),
            )
            .child(
                button("brush-save", t("결과 저장", "Save result"), false).on_click(
                    cx.listener(|s, _, _, cx| {
                        if let Err(e) = s.save_brush() {
                            s.fail(e)
                        }
                        cx.notify()
                    }),
                ),
            )
    }
    /// 슬라이더와 배율 표시. 슬라이더는 로그 스케일이다.
    fn zoom_controls(&self, cx: &mut Context<Self>) -> Div {
        let zoom = self.zoom.clamp(MIN_ZOOM, MAX_ZOOM);
        let fraction = zoom_fraction(zoom);
        let track = self.zoom_track.clone();
        row()
            .flex_none()
            .gap(px(6.))
            .child(self.zoom_buttons(cx))
            .child(
                div()
                    .id("zoom-track")
                    .relative()
                    .flex_none()
                    .w(px(150.))
                    .h(px(24.))
                    .cursor_pointer()
                    .child(
                        div()
                            .absolute()
                            .left_0()
                            .right_0()
                            .top(px(10.))
                            .h(px(4.))
                            .rounded(px(2.))
                            .bg(rgb(0x293240)),
                    )
                    .child(
                        div()
                            .absolute()
                            .left_0()
                            .top(px(10.))
                            .h(px(4.))
                            .w(relative(fraction))
                            .rounded(px(2.))
                            .bg(rgb(ACCENT)),
                    )
                    .child(
                        div()
                            .absolute()
                            .left(relative(fraction))
                            .top(px(5.))
                            .ml(px(-6.))
                            .size(px(12.))
                            .rounded(px(6.))
                            .bg(rgb(TEXT)),
                    )
                    .child(
                        canvas(move |b, _, _| track.set(b), |_, _, _, _| {})
                            .absolute()
                            .inset_0()
                            .size_full(),
                    )
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|s, e: &MouseDownEvent, _, cx| {
                            s.zoom_drag = true;
                            s.zoom_slider(e.position);
                            cx.notify()
                        }),
                    ),
            )
            .child(
                button(
                    "zoom-reset",
                    format!("{:.0}%", zoom * 100.),
                    (zoom - 1.).abs() > 0.001,
                )
                .w(px(58.))
                .px(px(0.))
                .on_click(cx.listener(|s, _, _, cx| {
                    s.reset_view();
                    cx.notify()
                })),
            )
    }
    fn open(&mut self, mask: bool, cx: &mut Context<Self>) {
        self.pick(Pick::Image(mask), cx)
    }
    fn validate_image(path: &std::path::Path) -> Result<()> {
        let ext = path
            .extension()
            .and_then(|x| x.to_str())
            .map(|x| x.to_ascii_lowercase())
            .unwrap_or_default();
        ensure!(
            matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp" | "avif"),
            "{}",
            tr!("이미지 파일이 아닙니다 {}", "Not an image file {}", path.display())
        );
        Ok(())
    }
    fn set_image(&mut self, path: PathBuf, mask: bool, cx: &mut Context<Self>) -> Result<()> {
        Self::validate_image(&path)?;
        if mask {
            self.status = size_status(t("마스크  ·  ", "Mask  ·  "), &path);
            self.mask = Some(path);
            self.region = None;
            self.switch_view(true);
        } else {
            self.remember(path.clone(), false);
            self.input(Some(path), cx);
        }
        Ok(())
    }
    /// 여러 레퍼런스 이미지를 한 번에 선택했을 때 첫 장을 입력으로 두고 나머지를 보관한다.
    fn set_references(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) -> Result<()> {
        ensure!(
            !paths.is_empty(),
            t("이미지를 선택하세요", "Select an image")
        );
        for path in &paths {
            Self::validate_image(path)?;
        }
        for path in paths.iter().rev() {
            self.remember(path.clone(), false);
        }
        let mut paths = paths.into_iter();
        let first = paths.next().unwrap();
        self.input(Some(first), cx);
        self.refs.extend(paths);
        self.show_reference_status();
        Ok(())
    }
    /// 여러 레퍼런스 선택 상태를 상태 표시줄에 반영한다.
    fn show_reference_status(&mut self) {
        let names = self
            .input
            .iter()
            .chain(self.refs.iter())
            .filter_map(|p| p.file_name())
            .map(|n| n.to_string_lossy())
            .collect::<Vec<_>>()
            .join(", ");
        self.status = tr!(
            "레퍼런스 {}장  ·  {}",
            "{} references  ·  {}",
            self.refs.len() + 1,
            names
        );
    }
    /// 레퍼런스 이미지 한 장을 선택에 추가하거나 선택에서 해제한다.
    fn toggle_reference(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.selected_input(&path) {
            if self.refs.is_empty() {
                self.input(None, cx);
                return;
            }
            if self.input.as_ref() == Some(&path) {
                let mut remaining = std::mem::take(&mut self.refs);
                let first = remaining.remove(0);
                self.input(Some(first), cx);
                self.refs = remaining;
            } else {
                self.refs.retain(|p| p != &path);
            }
        } else if self.input.is_none() {
            self.input(Some(path), cx);
            return;
        } else {
            self.refs.push(path);
        }
        self.switch_view(true);
        self.brush_end();
        self.painting = false;
        self.region = None;
        self.mask = None;
        self.brush = None;
        self.start = None;
        self.reset_view();
        if self.refs.is_empty() {
            if let Some(p) = &self.input {
                self.status = size_status("", p);
            }
        } else {
            self.show_reference_status();
        }
    }
    // Native dialogs run on their own thread; blocking here re-enters the app loop and crashes.
    fn pick(&mut self, kind: Pick, cx: &mut Context<Self>) {
        let image = matches!(kind, Pick::Image(_));
        let multiple = matches!(kind, Pick::Image(false)) && self.reference();
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: image,
            directories: !image,
            multiple,
            prompt: None,
        });
        cx.spawn(async move |this, cx| {
            let mut picked = match rx.await {
                Ok(Ok(Some(paths))) if !paths.is_empty() => paths,
                Ok(Ok(_)) => return,
                Ok(Err(e)) => {
                    let _ = this.update(cx, |s, _| s.fail(e));
                    return;
                }
                Err(_) => return,
            };
            let _ = this.update(cx, |s, cx| {
                if matches!(kind, Pick::Image(false)) && picked.len() > 1 && s.reference() {
                    if let Err(e) = s.set_references(picked, cx) {
                        s.fail(e)
                    }
                    cx.notify();
                    return;
                }
                let path = picked.pop().unwrap();
                match kind {
                    Pick::Image(mask) => {
                        if let Err(e) = s.set_image(path, mask, cx) {
                            s.fail(e)
                        }
                    }
                    Pick::Root => {
                        s.scan(Some(path));
                        s.error = false;
                        s.status = t("모델 목록을 읽는 중…", "Reading model list…").into();
                    }
                    Pick::Output => {
                        let mut updated = s.cfg.clone();
                        updated.output = path.clone();
                        match updated.save() {
                            Ok(()) => {
                                s.cfg = updated;
                                s.error = false;
                                s.status = tr!(
                                    "출력 폴더  ·  {}",
                                    "Output folder  ·  {}",
                                    path.display()
                                );
                            }
                            Err(e) => s.fail(e),
                        }
                    }
                    Pick::Cuda => {
                        let mut updated = s.cfg.clone();
                        updated.cuda = path.clone();
                        match updated.save() {
                            Ok(()) => {
                                s.cfg = updated;
                                let _ = s.commands.send(Command::Cuda(path.clone()));
                                s.error = false;
                                s.status = tr!(
                                    "CUDA 경로  ·  {}",
                                    "CUDA path  ·  {}",
                                    path.display()
                                );
                            }
                            Err(e) => s.fail(e),
                        }
                    }
                }
                cx.notify()
            });
        })
        .detach();
    }
}

impl Render for Studio {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if !self.title_dark {
            self.title_dark = apply_dark_titlebar();
        }
        let video = self.cat.models.get(self.current).is_some_and(Model::video);
        let editing = !video && self.input.is_some();
        let pct = |v: f32| {
            if v.is_finite() {
                format!("{v:.0}%")
            } else {
                "–".into()
            }
        };
        let hot = |v: f32| v.is_finite() && v >= 90.;
        let stat = |name: &'static str, value: String, alert: bool| {
            row()
                .gap(px(3.))
                .flex_none()
                .child(
                    label(name)
                        .text_size(px(11.))
                        .w(px(32.))
                        .whitespace_nowrap(),
                )
                .child(
                    div()
                        .w(px(34.))
                        .text_size(px(11.))
                        .whitespace_nowrap()
                        .text_color(rgb(if alert { 0xff6b6b } else { ACCENT }))
                        .child(value),
                )
        };
        let monitor = row()
            .gap(px(8.))
            .flex_none()
            .child(stat("CPU", pct(self.stats.cpu), hot(self.stats.cpu)))
            .child(stat("MEM", pct(self.stats.mem), hot(self.stats.mem)))
            .child(stat("GPU", pct(self.stats.gpu), hot(self.stats.gpu)))
            .child(stat("VRAM", pct(self.stats.vram), hot(self.stats.vram)))
            .child(stat(
                "TEMP",
                if self.stats.temp.is_finite() {
                    format!("{:.0}°C", self.stats.temp)
                } else {
                    "–".into()
                },
                hot(self.stats.temp),
            ));
        let top = row()
            .flex_none()
            .h(px(60.))
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(BORDER))
            .px(px(20.))
            .justify_between()
            .child(
                row()
                    .id("about-open")
                    .gap(px(11.))
                    .cursor_pointer()
                    .rounded(px(8.))
                    .hover(|s| s.opacity(0.85))
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.about_open = true;
                        cx.notify()
                    }))
                    .child(match self.icon.clone() {
                        Some(icon) => img(icon)
                            .size(px(30.))
                            .rounded(px(7.))
                            .object_fit(ObjectFit::Contain)
                            .into_any_element(),
                        None => div()
                            .bg(rgb(ACCENT))
                            .text_color(rgb(BG))
                            .rounded(px(8.))
                            .px(px(8.))
                            .py(px(5.))
                            .font_weight(FontWeight::BOLD)
                            .child("IW")
                            .into_any_element(),
                    })
                    .child(
                        div()
                            .text_size(px(17.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("ImageWorker"),
                    ),
            )
            .child(
                row()
                    .child(monitor)
                    .child(
                        label(if self.busy {
                            if self.queue.is_empty() {
                                t("●  생성 중", "●  Generating").to_string()
                            } else {
                                tr!(
                                    "●  생성 중 · 예약 {}",
                                    "●  Generating · {} queued",
                                    self.queue.len()
                                )
                            }
                        } else if self.warm {
                            t("●  모델 유지 중", "●  Model kept warm").to_string()
                        } else {
                            t("○  대기 중", "○  Idle").to_string()
                        })
                        .text_color(rgb(ACCENT)),
                    )
                    .child(
                        button("clear", t("메모리 정리", "Clear memory"), false)
                            .on_click(cx.listener(|s, _, _, cx| {
                                if s.busy {
                                    s.status = t(
                                        "현재 작업이 끝나면 메모리를 정리합니다",
                                        "Will clear memory after the current job finishes",
                                    )
                                    .into()
                                }
                                let _ = s.commands.send(Command::Clear);
                                cx.notify()
                            })),
                    )
                    .child(
                        button("lang", t("EN", "KO"), false)
                            .on_click(cx.listener(|s, _, _, cx| {
                                let en = !english();
                                s.cfg.lang = Some(if en { "en" } else { "ko" }.into());
                                apply_language(s.cfg.lang.as_deref());
                                // Loaded 이전에 저장하면 기본 설정으로 덮어쓰므로 막는다.
                                if !s.cat.models.is_empty()
                                    && let Err(e) = s.cfg.save()
                                {
                                    s.fail(e)
                                }
                                // 워커가 이전 언어로 실행 중이면 새 언어로 다시 시작한다.
                                s.warm = false;
                                let _ = s.commands.send(Command::Reset);
                                cx.notify()
                            })),
                    )
                    .child(div().w(px(1.)).h(px(22.)).bg(rgb(BORDER)))
                    .child(
                        button("settings", "⚙", self.settings_open)
                            .w(px(34.))
                            .px(px(0.))
                            .text_size(px(16.))
                            .font_family(ICON_FONT)
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.settings_open ^= true;
                                cx.notify()
                            })),
                    )
                    .child(button("out", "↗", false).on_click(cx.listener(|s, _, _, _| {
                            let path = s.cfg.output_dir();
                            let _ = std::fs::create_dir_all(&path);
                            let _ = std::process::Command::new("explorer.exe").arg(path).spawn();
                        }))),
            );
        let zoomable = (self.input.is_some() || self.result.is_some())
            && (self.source || !self.video_result)
            && !self.showing_references();
        // 동영상 재생 화면도 닫기 버튼으로 닫을 수 있게 한다.
        let video_open = !self.source && self.video_result && self.result.is_some();
        let toolbar = row()
            .flex_none()
            .child(
                button("open", "🗁", false)
                    .w(px(34.))
                    .px(px(0.))
                    .text_size(px(16.))
                    .font_family(ICON_FONT)
                    .on_click(cx.listener(|s, _, _, cx| s.open(false, cx))),
            )
            .when(self.input.is_some() || video_open, |r| {
                r.child(
                    button("close", t("닫기", "Close"), false).on_click(
                        cx.listener(|s, _, _, cx| {
                            s.input(None, cx);
                            cx.notify()
                        }),
                    ),
                )
            })
            .when(self.input.is_some() || self.result.is_some(), |r| {
                // 원본/결과는 하나의 분할 버튼 그룹으로 묶어 보여 준다.
                // 자식 배경은 둥근 테두리 밖으로 잘리지 않으므로 조각에 직접 안쪽 모서리를 준다.
                let (has_src, has_result) = (self.input.is_some(), self.result.is_some());
                let mut group = row()
                    .gap(px(0.))
                    .flex_none()
                    .rounded(px(7.))
                    .border_1()
                    .border_color(rgb(BORDER));
                if has_src {
                    let tab = segment("src", t("원본", "Source"), self.source).on_click(
                        cx.listener(|s, _, _, cx| {
                            s.switch_view(true);
                            cx.notify()
                        }),
                    );
                    group = group.child(if has_result {
                        tab.rounded_l(px(6.))
                    } else {
                        tab.rounded(px(6.))
                    });
                }
                if has_result {
                    let tab = segment("result", t("결과", "Result"), !self.source).on_click(
                        cx.listener(|s, _, _, cx| {
                            s.switch_view(false);
                            cx.notify()
                        }),
                    );
                    group = group.child(if has_src {
                        tab.border_l_1()
                            .border_color(rgb(BORDER))
                            .rounded_r(px(6.))
                    } else {
                        tab.rounded(px(6.))
                    });
                }
                r.child(group)
            })
            .when(self.brush_available(), |r| {
                r.child(
                    button("brush", t("브러시", "Brush"), self.active_brush().is_some()).on_click(
                        cx.listener(|s, _, _, cx| {
                            if let Err(e) = s.toggle_brush() {
                                s.fail(e)
                            }
                            cx.notify()
                        }),
                    ),
                )
            })
            .when(!video && self.region.is_some(), |r| {
                r.child(
                    button(
                        "frame",
                        if self.frame_show {
                            t("☑ 프레임", "☑ Frame")
                        } else {
                            t("☐ 프레임", "☐ Frame")
                        },
                        self.frame_show,
                    )
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.frame_show ^= true;
                        cx.notify()
                    })),
                )
            })
            .when(self.source && !video, |r| {
                r.when(self.region.is_some() || self.mask.is_some(), |r| {
                    r.child(
                        button(
                            "reset-mask",
                            t("선택 해제", "Clear selection"),
                            false,
                        )
                        .on_click(cx.listener(|s, _, _, cx| {
                            s.mask = None;
                            s.region = None;
                            cx.notify()
                        })),
                    )
                })
            })
            .when(self.input.is_some() && !video, |r| {
                let scale_field = self.fields.get("upscale_scale").cloned();
                let full = if self.settings.upscale.is_empty() {
                    String::from(t("업스케일 모델", "Upscale model"))
                } else {
                    self.settings.upscale.clone()
                };
                let model = if self.settings.upscale.is_empty() {
                    full.clone()
                } else {
                    self.settings
                        .upscale
                        .rsplit('/')
                        .next()
                        .unwrap_or_default()
                        .trim_end_matches(".safetensors")
                        .to_string()
                };
                r.child(
                    fit_button("upscale-model", model, false, 100.)
                        .tooltip(tip(full))
                        .on_click(cx.listener(
                        |s, _, _, cx| {
                            s.page = Page::Upscalers;
                            s.search.update(cx, |field, cx| field.clear(cx));
                            cx.notify()
                        },
                    )),
                )
                .when_some(scale_field, |r, f| {
                    r.child(label(t("배율", "Scale"))).child(div().w(px(56.)).child(f))
                })
                .child(
                    button("upscale-run", t("업스케일", "Upscale"), !self.settings.upscale.is_empty())
                        .on_click(cx.listener(|s, _, _, cx| {
                            if let Err(e) = s.upscale(cx) {
                                s.fail(e)
                            }
                            cx.notify()
                        })),
                )
            })
            .when(
                self.input.is_some() && (self.source || !self.video_result),
                |r| {
                    r.child(label("MP"))
                        .child(div().w(px(56.)).child(self.resize_mp.clone()))
                        .child(
                            button("resize-run", t("리사이즈", "Resize"), false).on_click(
                                cx.listener(|s, _, _, cx| {
                                    if let Err(e) = s.resize(cx) {
                                        s.fail(e)
                                    }
                                    cx.notify()
                                }),
                            ),
                        )
                },
            )
            .when(zoomable, |r| {
                r.child(div().flex_1()).child(self.zoom_controls(cx))
            });
        let note = if self.mcp_open {
            String::new()
        } else if self.source && self.painting {
            t("브러시  ·  입력 이미지에 검정으로 칠합니다", "Brush  ·  Paint black on the input image").into()
        } else if self.active_brush().is_some() {
            t(
                "브러시  ·  문질러 원본을 되살립니다",
                "Brush  ·  Rub to restore the original",
            )
            .into()
        } else if let Some(m) = &self.mask {
            tr!("마스크  ·  {}", "Mask  ·  {}", m.display())
        } else if let Some(m) = self
            .cat
            .models
            .get(self.current)
            .filter(|m| self.region.is_some() && m.crop_edit())
        {
            tr!(
                "{} · 주변을 참고해 선택 영역만 다시 그립니다",
                "{} · Redraw selection using surrounding context",
                match m.family {
                    Family::Anima => "Anima",
                    Family::MossImage => "MOSS",
                    Family::ZImageTurbo => "Z-Image",
                    Family::Krea2 => "Krea 2",
                    _ => "SDXL",
                }
            )
            .into()
        } else if self.region.is_some() {
            t("선택한 영역만 편집합니다", "Editing the selected region only").into()
        } else if self.reference() && !self.refs.is_empty() {
            tr!(
                "레퍼런스 {}장  ·  선택한 이미지를 모두 사용합니다",
                "{} references  ·  All selected images are used",
                self.refs.len() + 1
            )
        } else if let Some(p) = &self.input {
            format!(
                "{}    {}",
                p.file_name().unwrap().to_string_lossy(),
                if video {
                    ""
                } else {
                    t(
                        "·   원본에서 드래그해 영역 선택",
                        "·   Drag on the source to select a region",
                    )
                }
            )
        } else {
            String::new()
        };
        let history = row()
            .flex_none()
            .overflow_hidden()
            .children(self.history.iter().enumerate().map(|(i, (p, video))| {
                let path = p.clone();
                let video = *video;
                // 선택한 입력과 레퍼런스 이미지 썸네일을 모두 강조한다.
                let active = self.selected_input(p);
                div()
                    .id(("history", i))
                    .relative()
                    .size(px(46.))
                    .rounded(px(6.))
                    .cursor_pointer()
                    .overflow_hidden()
                    .border_1()
                    .border_color(rgb(BORDER))
                    .when(active, |d| d.border_3().border_color(rgb(ACCENT)))
                    .hover(|d| d.border_color(rgb(ACCENT)))
                    .child({
                        let style = |e: Img| e.size_full().object_fit(ObjectFit::Cover);
                        match self.source_frame.as_ref().filter(|(f, _)| f == p) {
                            Some((_, frame)) => style(img(frame.clone())).into_any_element(),
                            None if video => match self.thumbs.get(p) {
                                Some(frame) => style(img(frame.clone())).into_any_element(),
                                None => row()
                                    .justify_center()
                                    .size_full()
                                    .text_size(px(16.))
                                    .child("▶")
                                    .into_any_element(),
                            },
                            None => style(img(path.clone())).into_any_element(),
                        }
                    })
                    .when(video, |d| {
                        d.child(
                            div()
                                .absolute()
                                .bottom(px(1.))
                                .right(px(3.))
                                .text_size(px(10.))
                                .text_color(rgb(TEXT))
                                .child("▶"),
                        )
                    })
                    .on_click(cx.listener(move |s, e: &ClickEvent, _, cx| {
                        if video {
                            s.show_video(path.clone());
                        } else if s.reference() && (e.modifiers().control || s.selected_input(&path)) {
                            s.toggle_reference(path.clone(), cx);
                        } else if s.selected_input(&path) {
                            s.input(None, cx);
                        } else {
                            s.input(Some(path.clone()), cx);
                        }
                        cx.notify()
                    }))
            }))
            .child(label(t(
                "클릭: 선택/해제 · Ctrl+클릭: 여러 장 선택",
                "Click to select/deselect · Ctrl-click for multiple images",
            )));
        let footer = column()
            .flex_none()
            .p(px(14.))
            .rounded(px(12.))
            .bg(rgb(PANEL))
            .child(
                row()
                    .justify_between()
                    .child(
                        row()
                            .child(label(t(
                                "프롬프트   ·   Ctrl + Enter",
                                "Prompt   ·   Ctrl + Enter",
                            )))
                            .child(
                                button(
                                    "enhance",
                                    if self.enhance {
                                        "☑ Enhance"
                                    } else {
                                        "☐ Enhance"
                                    },
                                    self.enhance,
                                )
                                .h(px(24.))
                                .w(px(96.))
                                .on_click(cx.listener(|s, _, _, cx| {
                                    s.enhance ^= true;
                                    cx.notify()
                                })),
                            )
                            .child(
                                button("enhance-now", t("지금 확장", "Enhance now"), false)
                                    .h(px(24.))
                                    .text_size(px(12.))
                                    .on_click(cx.listener(|s, _, _, cx| {
                                        if let Err(e) = s.enhance_now(cx, false) {
                                            s.fail(e)
                                        }
                                        cx.notify()
                                    })),
                            )
                            .when_some(
                                self.prompt_undo.clone().filter(|_| !self.busy),
                                |r, _| {
                                    r.child(
                                        button("enhance-undo", t("되돌리기", "Undo"), false)
                                            .h(px(24.))
                                            .text_size(px(12.))
                                            .on_click(cx.listener(|s, _, _, cx| {
                                                if let Some(text) = s.prompt_undo.take() {
                                                    s.prompt.update(cx, |field, cx| {
                                                        field.set_text(text, cx)
                                                    });
                                                }
                                                cx.notify()
                                            })),
                                    )
                                },
                            ),
                    )
                    .child(row().child(label(t("연속 생성", "Batch count"))).children(
                        [1u32, 2, 4, 8].into_iter().map(|n| {
                            button(("count", n as usize), n.to_string(), self.count == n)
                                .h(px(24.))
                                .on_click(cx.listener(move |s, _, _, cx| {
                                    s.count = n;
                                    cx.notify()
                                }))
                        }),
                    ))
                    .child(
                        label(if video {
                            t("동영상", "Video")
                        } else if self.input.is_some() {
                            t("이미지 편집", "Image edit")
                        } else {
                            t("이미지 생성", "Image generation")
                        })
                        .text_color(rgb(if editing { GREEN } else { ACCENT })),
                    ),
            )
            .child(
                row()
                    .items_end()
                    .child(
                        column()
                            .flex_1()
                            .min_w_0()
                            .child(self.prompt.clone())
                            .child(label(t("제외할 내용", "Negative prompt")))
                            .child(self.negative.clone()),
                    )
                    .child(if self.busy {
                        let queued = self.queue.len();
                        column()
                            .w(px(124.))
                            .h(px(88.))
                            .gap(px(6.))
                            .child(
                                button(
                                    "queue",
                                    if queued > 0 {
                                        tr!("＋ 예약  {}", "＋ Queue  {}", queued)
                                    } else {
                                        t("＋ 예약", "＋ Queue").to_string()
                                    },
                                    true,
                                )
                                .w_full()
                                .h(px(41.))
                                .font_weight(FontWeight::BOLD)
                                .on_click(cx.listener(|s, _, _, cx| {
                                    if let Err(e) = s.enqueue(cx) {
                                        s.fail(e)
                                    }
                                    cx.notify()
                                })),
                            )
                            .child(
                                row()
                                    .w_full()
                                    .flex_1()
                                    .gap(px(6.))
                                    .child(
                                        stop_button("generate", t("중지", "Stop"))
                                            .flex_1()
                                            .h_full()
                                            .px(px(2.))
                                            .on_click(cx.listener(|s, _, _, cx| {
                                                s.cancel.store(true, Ordering::Relaxed);
                                                s.status =
                                                    t("취소 요청 중…", "Cancelling…").into();
                                                cx.notify()
                                            })),
                                    )
                                    .child(
                                        stop_button("stop-all", t("전체 중지", "Stop all"))
                                            .flex_1()
                                            .h_full()
                                            .px(px(2.))
                                            .text_size(px(11.))
                                            .on_click(cx.listener(|s, _, _, cx| {
                                                s.queue.clear();
                                                s.cancel.store(true, Ordering::Relaxed);
                                                s.status =
                                                    t("전체 취소 요청 중…", "Cancelling all…")
                                                        .into();
                                                cx.notify()
                                            })),
                                    ),
                            )
                    } else {
                        div().w(px(124.)).h(px(88.)).child(
                            button(
                                "generate",
                                if video {
                                    t("동영상 생성", "Generate video")
                                } else if self.input.is_some() {
                                    t("편집 실행", "Apply edit")
                                } else {
                                    t("✦   생성", "✦   Generate")
                                },
                                true,
                            )
                            .when(editing, |d| {
                                d.bg(rgb(GREEN))
                                    .hover(|s| s.bg(rgb(0x5fd19c)))
                            })
                            .w_full()
                            .h_full()
                            .font_weight(FontWeight::BOLD)
                            .on_click(cx.listener(|s, _, _, cx| {
                                if let Err(e) = s.run(cx) {
                                    s.fail(e)
                                }
                                cx.notify()
                            })),
                        )
                    }),
            );
        let settings = if self.settings_open {
            Some(self.settings_menu(cx))
        } else {
            None
        };
        let about = if self.about_open {
            Some(self.about_overlay(cx))
        } else {
            None
        };
        column()
            .gap_0()
            .size_full()
            .relative()
            .font_family(FONT)
            .text_size(px(14.))
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .on_drop(cx.listener(|s, paths: &ExternalPaths, _, cx| {
                let images: Vec<PathBuf> = paths
                    .paths()
                    .iter()
                    .filter(|p| {
                        p.extension().and_then(|x| x.to_str()).is_some_and(|x| {
                            matches!(
                                x.to_ascii_lowercase().as_str(),
                                "jpg" | "jpeg" | "png" | "webp" | "avif"
                            )
                        })
                    })
                    .cloned()
                    .collect();
                if images.is_empty() {
                    return;
                }
                if images.len() > 1 && s.reference() {
                    if let Err(e) = s.set_references(images, cx) {
                        s.fail(e)
                    }
                } else {
                    let path = images.into_iter().next().unwrap();
                    s.remember(path.clone(), false);
                    s.input(Some(path), cx);
                }
                cx.notify()
            }))
            .capture_key_down(cx.listener(|s, event: &KeyDownEvent, _, cx| {
                if event.keystroke.key == "enter" && event.keystroke.modifiers.control {
                    cx.stop_propagation();
                    let result = if s.busy { s.enqueue(cx) } else { s.run(cx) };
                    if let Err(e) = result {
                        s.fail(e)
                    }
                    cx.notify();
                }
            }))
            .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                if s.active_brush().is_some() && s.overlay_drag.is_none() {
                    let hover = s
                        .bounds
                        .get()
                        .contains(&e.position)
                        .then(|| s.point(e.position));
                    if s.brush_hover != hover {
                        s.brush_hover = hover;
                        cx.notify()
                    }
                }
                if let Some(which) = s.brush_slider {
                    s.brush_slide(which, e.position);
                    cx.notify()
                } else if s.zoom_drag {
                    s.zoom_slider(e.position);
                    cx.notify()
                } else if let Some((axis, start, center)) = s.scroll_drag {
                    s.drag_scrollbar(axis, start, center, e.position);
                    cx.notify()
                } else if s.overlay_drag.is_some() {
                    if e.pressed_button == Some(MouseButton::Left) {
                        s.drag_panel(e.position);
                    } else {
                        s.overlay_drag = None;
                    }
                    cx.notify()
                } else if let Some((start, center)) = s.pan {
                    let b = s.bounds.get();
                    let (sw, sh) = (
                        f32::from(b.size.width).max(1.),
                        f32::from(b.size.height).max(1.),
                    );
                    s.center = (
                        center.0 - f32::from(e.position.x - start.x) / sw,
                        center.1 - f32::from(e.position.y - start.y) / sh,
                    );
                    s.clamp_view();
                    cx.notify()
                } else if s.active_brush().is_some_and(|b| b.current.is_some()) {
                    // 창 밖에서 버튼을 떼면 mouse_up이 오지 않을 수 있어 이동 이벤트로 확인한다.
                    if e.pressed_button == Some(MouseButton::Left) {
                        s.brush_move(e.position);
                    } else {
                        s.brush_end();
                    }
                    cx.notify()
                } else if s.start.is_some() {
                    s.drag(e.position);
                    cx.notify()
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|s, e: &MouseUpEvent, _, cx| {
                    if s.zoom_drag {
                        s.zoom_drag = false;
                        cx.notify()
                    }
                    if s.overlay_drag.take().is_some() {
                        cx.notify()
                    }
                    if s.scroll_drag.take().is_some() {
                        cx.notify()
                    }
                    if s.brush_slider.take().is_some() {
                        cx.notify()
                    }
                    if s.active_brush().is_some_and(|b| b.current.is_some()) {
                        s.brush_end();
                        cx.notify()
                    }
                    if s.start.is_some() {
                        s.drag(e.position);
                        s.start = None;
                        if s.region.is_some_and(|r| r[2] < 0.002 || r[3] < 0.002) {
                            s.region = None
                        } else if s.region.is_some() {
                            // 숨겨 둔 프레임도 다시 선택하면 보여 준다.
                            s.frame_show = true
                        }
                        cx.notify()
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Right,
                cx.listener(|s, _, _, cx| {
                    if s.pan.is_some() {
                        s.pan = None;
                        cx.notify()
                    }
                }),
            )
            .child(top)
            .child(
                row()
                    .gap_0()
                    .flex_1()
                    .min_h_0()
                    .child(self.sidebar(cx))
                    .child(
                        column()
                            .p(px(18.))
                            .h_full()
                            .flex_1()
                            .min_w_0()
                            .child(toolbar)
                            .child(label(note).truncate())
                            .child(self.preview(window, cx))
                            .when(!self.history.is_empty(), |c| c.child(history))
                            .child(footer)
                            // Status bar stays one row tall: the bar sits inline instead of on its own row.
                            .child(
                                row()
                                    .justify_between()
                                    .gap_0()
                                    .items_center()
                                    .child(
                                        label(self.status.clone())
                                            .flex_1()
                                            .min_w_0()
                                            .text_color(rgb(if self.error {
                                                0xff927e
                                            } else {
                                                SOFT
                                            }))
                                            .max_h(px(48.))
                                            .overflow_hidden(),
                                    )
                                    .when_some(self.percent(), |d, percent| {
                                        d.child(
                                            row()
                                                .gap(px(6.))
                                                .flex_none()
                                                .child(
                                                    div()
                                                        .w(px(140.))
                                                        .h(px(5.))
                                                        .rounded(px(3.))
                                                        .bg(rgb(0x293240))
                                                        .child(
                                                            div()
                                                                .h_full()
                                                                .w(relative(percent / 100.))
                                                                .rounded(px(3.))
                                                                .bg(rgb(ACCENT)),
                                                        ),
                                                )
                                                .child(
                                                    div()
                                                        .flex_none()
                                                        .w(px(40.))
                                                        .text_size(px(11.))
                                                        .text_color(rgb(ACCENT))
                                                        .whitespace_nowrap()
                                                        .child(format!("{percent:.0}%")),
                                                ),
                                        )
                                    })
                                    // 시간 문구 길이가 변해도 진행률 바 위치가 흔들리지 않게 폭을 고정한다.
                                    .when_some(self.timing(), |d, timing| {
                                        d.child(
                                            row()
                                                .flex_none()
                                                .min_w(px(if english() { 356. } else { 300. }))
                                                .justify_end()
                                                .child(label(timing).whitespace_nowrap()),
                                        )
                                    }),
                            ),
                    ),
            )
            .when_some(settings, |d, overlay| d.child(overlay))
            .when_some(about, |d, overlay| d.child(overlay))
    }
}
fn main() {
    gpui_platform::application().run(|cx: &mut App| {
        let display = cx.primary_display().map(|d| d.bounds().size);
        let width = display.map_or(1280., |s| (f32::from(s.width) * 0.88).clamp(980., 1460.));
        let height = display.map_or(860., |s| (f32::from(s.height) * 0.88).clamp(650., 1020.));
        let bounds = Bounds::centered(None, size(px(width), px(height)), cx);
        // 저장된 언어를 창 생성 전에 적용해 첫 프레임부터 올바른 언어로 그린다.
        let saved = Config::read().ok().and_then(|c| c.lang);
        apply_language(saved.as_deref());
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit()
            }
        })
        .detach();
        let opening = cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(980.), px(650.))),
                titlebar: Some(TitlebarOptions {
                    title: Some("ImageWorker".into()),
                    ..Default::default()
                }),
                ..Default::default()
            },
            |_, cx| cx.new(Studio::new),
        );
        cx.spawn(async move |cx| {
            if let Err(e) = opening.await {
                rfd::MessageDialog::new()
                    .set_description(e.to_string())
                    .show();
                cx.update(|cx| cx.quit());
            }
        })
        .detach();
        cx.activate(true)
    });
}
#[cfg(all(test, feature = "render-tests"))]
mod render_tests;
