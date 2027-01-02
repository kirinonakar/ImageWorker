//! Studio는 창 상태와 초기화를 담당한다. 각 기능의 동작과 화면은 하위 모듈에서 구현한다.
//! 작업은 jobs에서 구성하고 worker에서 실행한 뒤 events에서 결과를 반영한다.

pub(crate) mod background;
mod brush;
mod dialogs;
mod diagnostics;
mod dimensions;
mod events;
mod footer;
mod header;
mod inputs;
mod jobs;
mod layout;
mod list_scroll;
mod model_files;
mod video_install;
mod playback;
mod prompts;
mod persistence;
mod preview;
mod progress;
mod recent;
mod settings;
mod sidebar;
mod toolbar;
mod viewport;
mod widgets;
mod worker;
mod workflows;

use crate::editor::BlockEditor;
use anyhow::{Context as _, Result, ensure};
use async_channel::Sender;
use brush::{BrushState, MASK_PANEL, PREVIEW_MAX};
use dialogs::app_icon;
use dimensions::{fmt_num, gcd, mp_text, parse_mp, parse_size_input, SizeInput, size_from, size_status};
use gpui::{Context, prelude::*, *};
use imageworker::{tr, *};
use inputs::Pick;
use jobs::{Enhancing, OutputKind, Queued};
use list_scroll::ListScroll;
use playback::Player;
use serde_json::json;
use settings::{SAMPLERS, SCHEDULERS, display_name};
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
use widgets::{
    ACCENT, BG, BORDER, FONT, Field, GREEN, ICON_FONT, PANEL, SOFT, TEXT, button, close_button, column,
    field, fit_button, icon_button, label, menu_item, row, segment, stop_button, tip,
};
use worker::{Command, Event, spawn_monitor, spawn_worker};

#[derive(Clone, Copy, PartialEq)]
enum HistoryKind {
    Audio,
    Image,
    Video,
    VideoResult,
}

#[derive(Clone, Copy, PartialEq)]
enum Page {
    Controls,
    Models,
    Workflows,
    SaveWorkflow,
    Loras,
    Upscalers,
    VideoUpscalers,
}

pub(super) struct Studio {
    cfg: Config,
    cfg_ready: bool,
    pending_save: persistence::PendingSave,
    recent_open: bool,
    recent_load: Option<Task<()>>,
    recent_thumbs: HashMap<PathBuf, recent::Thumbnail>,
    prompt_list: Option<prompts::List>,
    window_focus: FocusHandle,
    overlay_scroll: ListScroll,
    picker_scroll: ListScroll,
    scan_seq: u64,
    source_seq: u64,
    avif_size: Option<(u32, u32)>,
    diagnostics: Option<String>,
    diagnostic_seq: u64,
    cat: Catalog,
    current: usize,
    page: Page,
    settings: Settings,
    fields: BTreeMap<String, Field>,
    prompt: Field,
    prompt_expanded: bool,
    negative: Field,
    search: Field,
    workflow_form_mode: workflows::FormMode,
    workflow_name: Field,
    deleting_workflow: Option<String>,
    input: Option<PathBuf>,
    /// 현재 레퍼런스 모델에서 함께 선택한 추가 이미지. input이 첫 장이다.
    refs: Vec<PathBuf>,
    mask: Option<PathBuf>,
    result: Option<PathBuf>,
    /// Last result file caption, restored on explicit tab changes (keeps generation seed/time).
    result_status: String,
    /// 결과를 만들 때 쓴 원본 입력. 브러시는 현재 입력이 아니라 이 파일을 되살린다.
    result_input: Option<PathBuf>,
    source_video: Option<PathBuf>,
    video_result: bool,
    cut_marks: HashMap<PathBuf, [Option<f32>; 2]>,
    video_info: Option<media::VideoInfo>,
    video_frames: Option<u64>,
    poster: Option<Arc<RenderImage>>,
    /// 동영상 재생 상태. 결과가 바뀌면 버린다.
    player: Option<Player>,
    gallery: HashMap<PathBuf, playback::GalleryItem>,
    preview_group: Vec<PathBuf>,
    /// 재생 세션 번호.
    player_seq: u64,
    /// 타이머 번호. 일시정지/재개가 겹쳐 타이머가 둘로 늘지 않게 한다.
    tick_seq: u64,
    /// 반복 재생 여부.
    loop_play: bool,
    animation_loop: bool,
    /// 재생 막대 위치를 재는 데 쓴다.
    seek_track: Rc<Cell<Bounds<Pixels>>>,
    seek_drag: Option<playback::SeekDrag>,
    saving_frame: bool,
    /// 동영상 히스토리 썸네일.
    thumbs: HashMap<PathBuf, Arc<RenderImage>>,
    /// AVIF 입력은 gpui가 직접 디코딩하지 못해 FFmpeg로 만든 미리보기를 쓴다.
    source_frame: Option<(PathBuf, Arc<RenderImage>)>,
    icon: Option<Arc<RenderImage>>,
    /// (경로, 동영상 여부)
    merge_inputs: Vec<PathBuf>,
    history: Vec<(PathBuf, HistoryKind)>,
    history_scroll: ScrollHandle,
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
    source_brush_opacity: f32,
    result_brush_opacity: f32,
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
    active_output: Option<OutputKind>,
    queue: VecDeque<Queued>,
    count: u32,
    warm: bool,
    error: bool,
    stats: sysmon::Status,
    mp: Field,
    /// 편집 툴바 리사이즈 크기(MP) 입력.
    resize_mp: Field,
    // Separate from the image preset's upscale_scale, even while switching preview tabs.
    video_upscale_scale: Field,
    ratio: Field,
    aspect: (f32, f32),
    /// Preset-list orientation. Non-square output sets it; a square leaves it editable.
    landscape: bool,
    /// 펼쳐 둔 선택지 항목(비율·샘플러·스케줄러). 한 번에 하나만 연다.
    open_choice: Option<&'static str>,
    mp_synced: String,
    ratio_synced: String,
    resolution_mode: bool,
    /// 동영상 길이(초) 필드. 프레임·FPS와 서로 맞춘다.
    duration: Field,
    duration_synced: String,
    frames_synced: String,
    fps_synced: String,
    title_dark: bool,
    video_installs: [video_install::Install; video_install::Package::ALL.len()],
    model_editor: Option<model_files::Editor>,
    mcp_open: bool,
    settings_open: bool,
    about_open: bool,
    enhance: bool,
    enhancing: Option<Enhancing>,
    enhance_seq: u64,
    /// (원문, 확장 결과). 입력창이 결과와 같을 때만 자동 확장에 원문을 재사용한다.
    prompt_undo: Option<(String, String)>,
    started: Option<Instant>,
    video_baseline: Option<(u32, Instant)>,
    generation: Option<progress::Generation>,
    previous_generation: Option<progress::Generation>,
    progress: Option<(&'static str, u32, u32)>,
    loading: String,
    diffusion_upscale: bool,
    commands: mpsc::Sender<Command>,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
}

fn open_external(path: impl AsRef<std::ffi::OsStr>) {
    use std::os::windows::process::CommandExt;
    use windows_sys::Win32::System::Threading::CREATE_BREAKAWAY_FROM_JOB;
    let _ = std::process::Command::new("explorer.exe")
        .creation_flags(CREATE_BREAKAWAY_FROM_JOB)
        .arg(path)
        .spawn();
}

impl Studio {
    pub(super) fn taskbar_progress(&self) -> crate::taskbar::Progress {
        crate::taskbar::Progress::new(self.busy, self.percent())
    }

    #[cfg(all(test, feature = "render-tests"))]
    pub(super) fn new(cx: &mut Context<Self>) -> Self {
        Self::with_config(Config::read(), cx)
    }

    pub(super) fn with_config(config: Result<Config>, cx: &mut Context<Self>) -> Self {
        let (tx, rx) = mpsc::channel();
        let (events, inbox) = async_channel::unbounded();
        let cancel = Arc::new(AtomicBool::new(false));
        spawn_worker(rx, events.clone(), cancel.clone());
        cx.spawn(async move |this, cx| {
            while let Ok(event) = inbox.recv().await {
                if this.update(cx, |s, cx| s.event(event, cx)).is_err() {
                    break;
                }
            }
        })
        .detach();
        let (cfg, read_error) = match config {
            Ok(cfg) => (cfg, None),
            Err(e) => (Config::default(), Some(e)),
        };
        let mut settings = Model {
            id: String::new(),
            family: Family::ZImageTurbo,
            missing: vec![],
            preset_lora: None,
            files: BTreeMap::new(),
        }
        .defaults();
        if matches!(cfg.image_format.as_str(), "png" | "jpeg" | "webp") {
            settings.format.clone_from(&cfg.image_format);
        }
        let search = field("", cx);
        cx.observe(&search, |_, _, cx| cx.notify()).detach();
        let mp = field("1", cx);
        cx.on_release(|s, _| s.flush_settings()).detach();
        cx.on_app_quit(|s, _| {
            s.flush_settings();
            async {}
        }).detach();
        let saved_mp = cfg.resize_mp.filter(|v| v.is_finite() && *v > 0.);
        let resize_mp = field(fmt_num(saved_mp.unwrap_or(1.)), cx);
        cx.observe(&resize_mp, |s, ev, cx| {
            if !s.cfg_ready {
                return;
            }
            let Some(mp) = parse_mp(&ev.read(cx).text()) else {
                return;
            };
            if s.cfg.resize_mp.is_some_and(|v| (v - mp).abs() < 0.005) {
                return;
            }
            s.cfg.resize_mp = Some(mp);
            s.schedule_save(cx);
        })
        .detach();
        let video_upscale_scale = field(cfg.video_upscale_scale.unwrap_or(0.), cx);
        cx.observe(&video_upscale_scale, |s, ev, cx| {
            if let Some(scale) = jobs::parse_video_scale(&ev.read(cx).text())
                && s.cfg.video_upscale_scale.unwrap_or(0.) != scale
            {
                s.cfg.video_upscale_scale = (scale != 0.).then_some(scale);
                s.schedule_save(cx);
            }
        }).detach();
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
            s.ratio_synced = text;
            match parse_size_input(&s.ratio_synced) {
                Some(SizeInput::Resolution(w, h)) => {
                    s.resolution_mode = true;
                    s.preview_resolution(w, h, cx);
                }
                Some(SizeInput::Ratio(rw, rh)) => {
                    s.resolution_mode = false;
                    s.aspect = (rw, rh);
                    let value = parse_mp(&s.mp.read(cx).text()).unwrap_or(1.);
                    s.sync_size(value.max(0.05), cx);
                    cx.notify();
                }
                None if s.ratio_synced.is_empty() => s.resolution_mode = false,
                None => {}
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
        spawn_monitor(events.clone());
        let mut s = Self {
            search,
            mp,
            resize_mp,
            video_upscale_scale,
            ratio,
            duration,
            cfg,
            cfg_ready: read_error.is_none(),
            pending_save: Default::default(),
            recent_open: false,
            recent_load: None,
            recent_thumbs: HashMap::new(),
            prompt_list: None,
            window_focus: cx.focus_handle(),
            overlay_scroll: ListScroll::default(),
            picker_scroll: ListScroll::default(),
            scan_seq: 0,
            source_seq: 0,
            avif_size: None,
            diagnostics: None,
            diagnostic_seq: 0,
            cat: Catalog::default(),
            current: 0,
            page: Page::Controls,
            workflow_form_mode: workflows::FormMode::Save,
            workflow_name: field("", cx),
            deleting_workflow: None,
            settings: settings.clone(),
            fields: BTreeMap::new(),
            prompt: cx.new(|cx| {
                let mut editor = BlockEditor::prompt(String::new(), font(FONT), cx);
                editor.set_rows(3, cx);
                editor
            }),
            prompt_expanded: false,
            negative: cx.new(|cx| {
                BlockEditor::prompt(DEFAULT_NEGATIVE.to_string(), font(FONT), cx)
                    .min_height(px(34.))
                    .max_height(px(34.))
            }),
            input: None,
            refs: Vec::new(),
            mask: None,
            result: None,
            result_status: String::new(),
            result_input: None,
            source_video: None,
            video_result: false,
            cut_marks: HashMap::new(),
            video_info: None,
            video_frames: None,
            poster: None,
            player: None,
            gallery: HashMap::new(),
            preview_group: Vec::new(),
            player_seq: 0,
            tick_seq: 0,
            loop_play: false,
            animation_loop: true,
            seek_track: Default::default(),
            seek_drag: None,
            saving_frame: false,
            thumbs: HashMap::new(),
            source_frame: None,
            icon: app_icon(),
            merge_inputs: vec![],
            history: vec![],
            history_scroll: ScrollHandle::default(),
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
            source_brush_opacity: 1.,
            result_brush_opacity: 0.3,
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
            active_output: None,
            queue: VecDeque::new(),
            count: 1,
            warm: false,
            error: false,
            stats: sysmon::Status::default(),
            aspect: (1., 1.),
            landscape: false,
            open_choice: None,
            mp_synced: String::new(),
            ratio_synced: String::new(),
            resolution_mode: false,
            duration_synced: String::new(),
            frames_synced: String::new(),
            fps_synced: String::new(),
            title_dark: false,
            video_installs: Default::default(),
            model_editor: None,
            mcp_open: false,
            settings_open: false,
            about_open: false,
            enhance: false,
            enhancing: None,
            enhance_seq: 0,
            prompt_undo: None,
            started: None,
            video_baseline: None,
            generation: None,
            previous_generation: None,
            progress: None,
            loading: String::new(),
            diffusion_upscale: false,
            commands: tx,
            events,
            cancel,
        };
        s.load(settings, cx);
        if let Some(e) = read_error {
            s.fail(e);
        } else {
            let _ = s.commands.send(Command::Cuda(s.cfg.cuda.clone()));
            s.scan(None);
        }
        s
    }
}
#[cfg(all(test, feature = "render-tests"))]
#[path = "render_tests.rs"]
mod render_tests;
