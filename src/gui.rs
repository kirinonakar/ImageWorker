#![windows_subsystem = "windows"]
mod editor;
use anyhow::{Context as _, Result, ensure};
use async_channel::Sender;
use editor::BlockEditor;
use gpui::{Context, prelude::*, *};
use imageworker::{session::Session, *};
use serde_json::{Value, json};
use std::{
    cell::Cell,
    collections::BTreeMap,
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
};
const BG: u32 = 0x10141b;
const PANEL: u32 = 0x1a202a;
const BORDER: u32 = 0x303847;
const TEXT: u32 = 0xe9eef7;
const SOFT: u32 = 0x9eacbf;
const MINT: u32 = 0x69e1be;
const FONT: &str = "Malgun Gothic";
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
    row()
        .id(id)
        .justify_center()
        .cursor_pointer()
        .rounded(px(7.))
        .px(px(11.))
        .h(px(34.))
        .flex_none()
        .text_size(px(13.))
        .bg(rgb(if active { MINT } else { 0x293240 }))
        .text_color(rgb(if active { 0x102722 } else { TEXT }))
        .hover(move |s| s.bg(rgb(if active { 0x94f4d7 } else { 0x3b475a })))
        .child(text.into())
}
enum Command {
    Render(Vec<Job>),
    Clear,
}
enum Event {
    Loaded(Result<(Config, Catalog)>),
    Progress(String),
    Poster(PathBuf, image::RgbaImage),
    Done(Result<(Value, bool)>, bool),
    Cleared,
}
#[derive(Clone, Copy, PartialEq)]
enum Page {
    Controls,
    Models,
    Loras,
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
    mask: Option<PathBuf>,
    result: Option<PathBuf>,
    video_result: bool,
    poster: Option<Arc<RenderImage>>,
    history: Vec<PathBuf>,
    source: bool,
    bounds: Rc<Cell<Bounds<Pixels>>>,
    start: Option<(f32, f32)>,
    region: Option<[f32; 4]>,
    status: String,
    busy: bool,
    count: u32,
    warm: bool,
    error: bool,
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
                    match rx.recv_timeout(std::time::Duration::from_secs(60)) {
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
                            let result = session.run(&job, |s| {
                                send.send_blocking(Event::Progress(s.into())).is_ok()
                                    && !stop.load(Ordering::Relaxed)
                            });
                            let last = index + 1 == total
                                || result.is_err()
                                || stop.load(Ordering::Relaxed);
                            if send
                                .send_blocking(Event::Done(
                                    result.map(|v| (v, job.model.video())),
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
            files: BTreeMap::new(),
        }
        .defaults();
        let search = field("", cx);
        cx.observe(&search, |_, _, cx| cx.notify()).detach();
        let mut s = Self {
            search,
            cfg,
            cat: Catalog::default(),
            current: 0,
            page: Page::Controls,
            settings: settings.clone(),
            fields: BTreeMap::new(),
            prompt: field("", cx),
            negative: field("", cx),
            input: None,
            mask: None,
            result: None,
            video_result: false,
            poster: None,
            history: vec![],
            source: false,
            bounds: Default::default(),
            start: None,
            region: None,
            status: "모델 목록을 읽는 중…".into(),
            busy: false,
            count: 1,
            warm: false,
            error: false,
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
                ensure!(!cat.models.is_empty(), "지원하는 모델이 없습니다");
                Ok((cfg, cat))
            })()));
        });
    }
    fn event(&mut self, event: Event, cx: &mut Context<Self>) {
        if !matches!(event, Event::Poster(..) | Event::Cleared) {
            self.error = false;
        }
        match event {
            Event::Poster(path, mut image) => {
                if self.result.as_ref() == Some(&path) {
                    for pixel in image.pixels_mut() {
                        pixel.0.swap(0, 2);
                    }
                    self.poster = Some(Arc::new(RenderImage::new(vec![image::Frame::new(image)])));
                }
            }
            Event::Loaded(Ok((cfg, cat))) => {
                self.current = cat
                    .models
                    .iter()
                    .position(|m| m.id == cfg.last)
                    .unwrap_or_default();
                self.cfg = cfg;
                self.cat = cat;
                self.select(self.current, cx);
                self.status = format!(
                    "모델 {}개   ·   LoRA {}개",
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
                let phase = match words.next() {
                    Some("sampling") => "샘플링",
                    Some("loading") => "모델 불러오는 중",
                    Some("vae_decode") => "이미지 디코딩",
                    Some("executing") => "실행 중",
                    _ => "준비 중",
                };
                self.status = match (words.next(), words.next()) {
                    (Some(current), Some(total)) if total != "0" => {
                        format!("{phase}   {current} / {total}")
                    }
                    _ => phase.to_owned(),
                };
            }
            Event::Done(result, last) => {
                self.busy = !last;
                self.warm = result.is_ok();
                match result {
                    Ok((v, video)) => {
                        let path = PathBuf::from(v["path"].as_str().unwrap_or_default());
                        self.status = format!(
                            "완료   ·   {:.2}초   ·   Seed {}   ·   {}",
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
                        self.video_result = video;
                        self.poster = None;
                        self.source = false;
                        if video {
                            let send = self.events.clone();
                            thread::spawn(move || {
                                if let Ok(frame) = media::video_poster(&path) {
                                    let _ = send.send_blocking(Event::Poster(path, frame));
                                }
                            });
                        } else {
                            self.history.insert(0, path);
                            self.history.truncate(12)
                        }
                    }
                    Err(e) => self.fail(e),
                }
            }
            Event::Cleared => {
                self.warm = false;
                if !self.busy && !self.error {
                    self.status = "GPU 작업 메모리를 정리했습니다".into()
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
        }
        self.page = Page::Controls;
        let m = &self.cat.models[i];
        self.cfg.last = m.id.clone();
        self.status = if m.missing.is_empty() {
            m.id.clone()
        } else {
            format!("누락 {:?}", m.missing)
        };
        self.error = !m.missing.is_empty();
        self.load(self.cfg.settings(m), cx);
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
        self.settings = s;
    }
    fn read(&self, cx: &App) -> Result<Settings> {
        let mut v = json!(&self.settings);
        for (k, input) in &self.fields {
            let text = input.read(cx).text();
            let text = text.trim();
            if let Some(i) = k.strip_prefix('l') {
                v["loras"][i.parse::<usize>()?]["weight"] =
                    json!(text.parse::<f32>().context("LoRA 강도")?);
            } else if v[k].is_number() {
                v[k] = serde_json::from_str(text).context(k.clone())?
            } else {
                v[k] = json!(text)
            }
        }
        Ok(serde_json::from_value(v)?)
    }
    fn run(&mut self, cx: &mut Context<Self>) -> Result<()> {
        ensure!(!self.busy, "이미 생성 중입니다");
        let s = self.read(cx)?;
        let model = self
            .cat
            .models
            .get(self.current)
            .context("모델을 선택하세요")?;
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
        let req = Request {
            model: model.id.clone(),
            prompt: self.prompt.read(cx).text(),
            negative: self.negative.read(cx).text(),
            input: self.input.clone(),
            mask: self.mask.clone(),
            region,
            settings: serde_json::from_value(json!(s))?,
            output: None,
        };
        let job = req.job(&self.cat, &self.cfg)?;
        self.cancel.store(false, Ordering::Relaxed);
        let mut jobs = vec![];
        for i in 0..self.count {
            let mut next = job.clone();
            if self.count > 1 {
                next.settings.seed = job
                    .settings
                    .seed
                    .checked_add(i as i64)
                    .context("시드 범위 초과")?;
                next.output =
                    job.output
                        .with_extension(format!("{}.{}", i + 1, next.settings.format));
            }
            jobs.push(next);
        }
        self.commands.send(Command::Render(jobs))?;
        self.busy = true;
        self.error = false;
        self.status = "CUDA 준비 중…".into();
        Ok(())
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
    fn input(&mut self, path: Option<PathBuf>) {
        self.input = path;
        self.source = self.input.is_some();
        self.region = None;
        self.mask = None;
        self.start = None;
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
            })
            .w(px(322.))
            .flex_none()
            .h_full()
            .p(px(16.))
            .gap(px(13.))
            .overflow_y_scroll()
            .bg(rgb(PANEL));
        if self.page != Page::Controls {
            let models = self.page == Page::Models;
            col = col.child(
                row()
                    .justify_between()
                    .child(if models {
                        "모델 선택"
                    } else {
                        "LoRA 추가"
                    })
                    .child(button("back", "돌아가기", false).on_click(cx.listener(
                        |s, _, _, cx| {
                            s.page = Page::Controls;
                            cx.notify()
                        },
                    ))),
            );
            let query = self.search.read(cx).text().trim().to_lowercase();
            col = col.child(label("이름 검색")).child(self.search.clone());
            if models {
                for (i, m) in self.cat.models.iter().enumerate() {
                    if !format!("{:?} {}", m.family, m.id)
                        .to_lowercase()
                        .contains(&query)
                    {
                        continue;
                    }
                    col = col.child(
                        column()
                            .id(("model", i))
                            .flex_none()
                            .cursor_pointer()
                            .rounded(px(8.))
                            .p(px(9.))
                            .bg(rgb(if i == self.current {
                                0x244942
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
                                        "· 누락"
                                    }
                                ))
                                .text_color(rgb(MINT)),
                            )
                            .child(div().text_size(px(12.)).child(m.id.clone()))
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.select(i, cx);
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
                    col = col.child(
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
            return col;
        }
        let desc = model
            .map(|m| format!("{:?}", m.family))
            .unwrap_or_else(|| "폴더 선택".into());
        col = col
            .child(
                row()
                    .justify_between()
                    .child(label("모델"))
                    .child(label(desc).text_color(rgb(MINT))),
            )
            .child(
                row()
                    .id("models")
                    .cursor_pointer()
                    .rounded(px(8.))
                    .p(px(10.))
                    .bg(rgb(0x2b3544))
                    .hover(|d| d.bg(rgb(0x364457)))
                    .child(
                        div().flex_1().truncate().child(
                            model
                                .map(|m| m.id.rsplit('/').next().unwrap().to_string())
                                .unwrap_or_else(|| "모델 없음".into()),
                        ),
                    )
                    .child("⌄")
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.page = Page::Models;
                        s.search.update(cx, |field, cx| field.clear(cx));
                        cx.notify()
                    })),
            )
            .child(self.pair(("width", "너비"), ("height", "높이")))
            .when(self.input.is_some() && !video, |d| {
                d.child(
                    button("match", "입력 크기에 맞추기", false).on_click(cx.listener(
                        |s, _, _, cx| {
                            if let Some(path) = &s.input {
                                match image::image_dimensions(path) {
                                    Ok((w, h)) => {
                                        let scale = (4096. / (w.max(h) as f32)).min(1.);
                                        let align = if s
                                            .cat
                                            .models
                                            .get(s.current)
                                            .is_some_and(|m| m.family == Family::QwenImage21)
                                        {
                                            32
                                        } else {
                                            16
                                        };
                                        for (k, n) in [("width", w), ("height", h)] {
                                            let dim = (((n as f32 * scale).round() as u32
                                                + align / 2)
                                                / align
                                                * align)
                                                .clamp(64, 4096);
                                            s.fields.insert(k.into(), field(dim, cx));
                                        }
                                    }
                                    Err(e) => s.fail(e.into()),
                                }
                                cx.notify()
                            }
                        },
                    )),
                )
            })
            .child(self.pair(("steps", "스텝"), ("cfg", "CFG")))
            .child(self.pair(("sampler", "샘플러"), ("scheduler", "스케줄러")))
            .child(self.pair(("seed", "시드  ·  -1 무작위"), ("strength", "변경 강도")))
            .when(video, |c| {
                c.child(self.pair(("frames", "프레임"), ("fps", "FPS")))
            })
            .child(
                row().justify_between().child(label("출력 형식")).children(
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
            )
            .child(div().h(px(1.)).bg(rgb(BORDER)))
            .child(row().justify_between().child(label("LoRA")).child(
                button("lora", "+ 추가", false).on_click(cx.listener(|s, _, _, cx| {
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
                        .child(button(("remove", i), "삭제", false).on_click(cx.listener(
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
        col.child(label("VRAM (GiB)  ·  음수는 여유 공간, 0은 자동"))
            .child(
                row()
                    .child(button("sage", "Sage 3 · FP4", self.settings.sage).on_click(
                        cx.listener(|s, _, _, cx| {
                            s.settings.sage ^= true;
                            cx.notify()
                        }),
                    ))
                    .child(
                        button("batched", "CFG 병렬", self.settings.batched_cfg).on_click(
                            cx.listener(|s, _, _, cx| {
                                s.settings.batched_cfg ^= true;
                                cx.notify()
                            }),
                        ),
                    ),
            )
            .child(
                row()
                    .child(div().flex_1().child(self.fields["vram"].clone()))
                    .child(
                        button("tile", "VAE 타일링", self.settings.tile).on_click(cx.listener(
                            |s, _, _, cx| {
                                s.settings.tile ^= true;
                                cx.notify()
                            },
                        )),
                    ),
            )
            .child(
                row()
                    .child(
                        button("save", "모델 설정 저장", false).on_click(cx.listener(
                            |s, _, _, cx| {
                                match s.read(cx).and_then(|settings| {
                                    let model = s.cat.models.get(s.current).context("모델 없음")?;
                                    settings.validate(model)?;
                                    let mut updated = s.cfg.clone();
                                    updated.presets.insert(model.id.clone(), settings);
                                    updated.save()?;
                                    s.cfg = updated;
                                    Ok(())
                                }) {
                                    Ok(()) => {
                                        s.error = false;
                                        s.status = "설정을 저장했습니다".into()
                                    }
                                    Err(e) => s.fail(e),
                                }
                                cx.notify()
                            },
                        )),
                    )
                    .child(button("reset", "기본값 복원", false).on_click(cx.listener(
                        |s, _, _, cx| {
                            if let Some(m) = s.cat.models.get(s.current) {
                                let mut updated = s.cfg.clone();
                                updated.presets.remove(&m.id);
                                match updated.save() {
                                    Ok(()) => {
                                        s.cfg = updated;
                                        s.load(m.defaults(), cx);
                                        s.error = false;
                                        s.status = "기본값을 복원했습니다".into();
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
    fn preview(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let mut panel = column()
            .flex_1()
            .min_h_0()
            .items_center()
            .justify_center()
            .overflow_hidden();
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
                                    .border_color(rgb(MINT))
                                    .text_color(rgb(MINT))
                                    .text_size(px(30.))
                                    .bg(rgb(0x1a3232))
                                    .child("✦"),
                            ),
                    )
                    .child(div().text_size(px(19.)).child("새 이미지 만들기"))
                    .child(label(
                        "아래에 프롬프트를 입력하거나 편집할 이미지를 열어 주세요.",
                    ))
                    .child(
                        button("open-center", "이미지 열기", false)
                            .on_click(cx.listener(|s, _, _, cx| s.open(false, cx))),
                    ),
            );
        };
        if !self.source && self.video_result {
            let open_path = path.clone();
            return panel
                .when_some(self.poster.clone(), |d, p| {
                    d.child(
                        img(p)
                            .w_full()
                            .flex_1()
                            .min_h_0()
                            .object_fit(ObjectFit::Contain),
                    )
                })
                .child(
                    button("play", "▶  동영상 열기", false).on_click(move |_, _, _| {
                        let _ = std::process::Command::new("explorer.exe")
                            .arg(&open_path)
                            .spawn();
                    }),
                )
                .child(label(path.display().to_string()).truncate());
        }
        let viewport = window.viewport_size();
        let w = (f32::from(viewport.width) - 406.).max(100.);
        let h = (f32::from(viewport.height) - if self.history.is_empty() { 365. } else { 425. })
            .max(80.);
        let ratio = if self.source {
            let dim = |k: &str| {
                self.fields[k]
                    .read(cx)
                    .text()
                    .parse::<u32>()
                    .unwrap_or(1024)
                    .clamp(64, 4096) as f32
            };
            dim("width") / dim("height")
        } else {
            image::image_dimensions(path)
                .map(|(x, y)| x as f32 / y as f32)
                .unwrap_or(1.)
        };
        let (pw, ph) = (w.min(h * ratio), h.min(w / ratio));
        let bounds = self.bounds.clone();
        let mut surface = div()
            .id("surface")
            .relative()
            .flex_none()
            .w(px(pw))
            .h(px(ph))
            .child(img(path.clone()).size_full().object_fit(ObjectFit::Fill))
            .child(
                canvas(move |b, _, _| bounds.set(b), |_, _, _, _| {})
                    .absolute()
                    .inset_0()
                    .size_full(),
            );
        if self.source && !self.cat.models.get(self.current).is_some_and(Model::video) {
            surface = surface.cursor(CursorStyle::Crosshair).on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                    s.start = Some(s.point(e.position));
                    s.region = None;
                    s.mask = None;
                    cx.notify()
                }),
            );
            if let Some([x, y, a, b]) = self.region {
                surface = surface.child(
                    div()
                        .absolute()
                        .left(px(pw * x))
                        .top(px(ph * y))
                        .w(px(a * pw))
                        .h(px(b * ph))
                        .border_2()
                        .border_color(rgb(MINT))
                        .bg(rgba(0x69e1be33)),
                )
            }
        }
        panel = panel.child(surface);
        panel
    }
    fn open(&mut self, mask: bool, cx: &mut Context<Self>) {
        if let Some(p) = rfd::FileDialog::new()
            .add_filter("Image", &["png", "jpg", "jpeg", "webp"])
            .pick_file()
        {
            if mask {
                self.mask = Some(p);
                self.region = None;
                self.source = true;
            } else {
                self.input(Some(p))
            }
            cx.notify()
        }
    }
}

impl Render for Studio {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let video = self.cat.models.get(self.current).is_some_and(Model::video);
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
                    .gap(px(11.))
                    .child(
                        div()
                            .bg(rgb(MINT))
                            .text_color(rgb(BG))
                            .rounded(px(8.))
                            .px(px(8.))
                            .py(px(5.))
                            .font_weight(FontWeight::BOLD)
                            .child("IW"),
                    )
                    .child(
                        div()
                            .text_size(px(17.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("ImageWorker"),
                    ),
            )
            .child(
                row()
                    .child(
                        label(if self.busy {
                            "●  생성 중"
                        } else if self.warm {
                            "●  모델 유지 중"
                        } else {
                            "○  대기 중"
                        })
                        .text_color(rgb(MINT)),
                    )
                    .child(button("clear", "메모리 정리", false).on_click(cx.listener(
                        |s, _, _, cx| {
                            if s.busy {
                                s.status = "현재 작업이 끝나면 메모리를 정리합니다".into()
                            }
                            let _ = s.commands.send(Command::Clear);
                            cx.notify()
                        },
                    )))
                    .child(button("root", "모델 폴더", false).on_click(cx.listener(
                        |s, _, _, cx| {
                            if let Some(root) = rfd::FileDialog::new()
                                .set_directory(&s.cfg.root)
                                .pick_folder()
                            {
                                s.scan(Some(root));
                                s.status = "모델 목록을 읽는 중…".into();
                                cx.notify()
                            }
                        },
                    )))
                    .child(button("out", "출력 폴더 ↗", false).on_click(cx.listener(
                        |_, _, _, _| {
                            let path = home().join("output");
                            let _ = std::fs::create_dir_all(&path);
                            let _ = std::process::Command::new("explorer.exe").arg(path).spawn();
                        },
                    ))),
            );
        let toolbar = row()
            .flex_none()
            .child(
                button("open", "＋ 이미지 열기", false)
                    .on_click(cx.listener(|s, _, _, cx| s.open(false, cx))),
            )
            .when(self.input.is_some(), |r| {
                r.child(
                    button("src", "원본", self.source).on_click(cx.listener(|s, _, _, cx| {
                        s.source = true;
                        cx.notify()
                    })),
                )
                .child(
                    button("close", "입력 제거", false).on_click(cx.listener(|s, _, _, cx| {
                        s.input(None);
                        cx.notify()
                    })),
                )
            })
            .when(self.result.is_some(), |r| {
                r.child(button("result", "결과", !self.source).on_click(cx.listener(
                    |s, _, _, cx| {
                        s.source = false;
                        cx.notify()
                    },
                )))
            })
            .when(self.source && !video, |r| {
                r.child(
                    button("mask", "마스크 열기", self.mask.is_some())
                        .on_click(cx.listener(|s, _, _, cx| s.open(true, cx))),
                )
                .when(self.region.is_some() || self.mask.is_some(), |r| {
                    r.child(
                        button("reset-mask", "선택 해제", false).on_click(cx.listener(
                            |s, _, _, cx| {
                                s.mask = None;
                                s.region = None;
                                cx.notify()
                            },
                        )),
                    )
                })
            });
        let note = if let Some(m) = &self.mask {
            format!("마스크  ·  {}", m.display())
        } else if self.region.is_some() {
            "선택한 영역만 편집합니다".into()
        } else if let Some(p) = &self.input {
            format!(
                "{}    {}",
                p.file_name().unwrap().to_string_lossy(),
                if video {
                    ""
                } else {
                    "·   원본에서 드래그해 영역 선택"
                }
            )
        } else {
            String::new()
        };
        let history = row()
            .flex_none()
            .overflow_hidden()
            .children(self.history.iter().enumerate().map(|(i, p)| {
                let path = p.clone();
                div()
                    .id(("history", i))
                    .size(px(46.))
                    .rounded(px(6.))
                    .cursor_pointer()
                    .overflow_hidden()
                    .border_1()
                    .border_color(rgb(BORDER))
                    .hover(|d| d.border_color(rgb(MINT)))
                    .child(img(p.clone()).size_full().object_fit(ObjectFit::Cover))
                    .on_click(cx.listener(move |s, _, _, cx| {
                        s.input(Some(path.clone()));
                        cx.notify()
                    }))
            }))
            .child(label("클릭해서 편집"));
        let footer = column()
            .flex_none()
            .p(px(14.))
            .rounded(px(12.))
            .bg(rgb(PANEL))
            .child(
                row()
                    .justify_between()
                    .child(label("프롬프트   ·   Ctrl + Enter"))
                    .child(row().child(label("연속 생성")).children(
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
                            "동영상"
                        } else if self.input.is_some() {
                            "이미지 편집"
                        } else {
                            "이미지 생성"
                        })
                        .text_color(rgb(MINT)),
                    ),
            )
            .child(
                row()
                    .items_end()
                    .child(
                        column()
                            .id("prompts")
                            .max_h(px(138.))
                            .overflow_y_scroll()
                            .flex_1()
                            .min_w_0()
                            .child(self.prompt.clone())
                            .child(label("제외할 내용"))
                            .child(self.negative.clone()),
                    )
                    .child(
                        button(
                            "generate",
                            if self.busy {
                                "중지"
                            } else if video {
                                "동영상 생성"
                            } else if self.input.is_some() {
                                "편집 실행"
                            } else {
                                "✦   생성"
                            },
                            true,
                        )
                        .w(px(124.))
                        .h(px(88.))
                        .font_weight(FontWeight::BOLD)
                        .on_click(cx.listener(|s, _, _, cx| {
                            if s.busy {
                                s.cancel.store(true, Ordering::Relaxed);
                                s.status = "취소 요청 중…".into()
                            } else if let Err(e) = s.run(cx) {
                                s.fail(e)
                            }
                            cx.notify()
                        })),
                    ),
            );
        column()
            .gap_0()
            .size_full()
            .font_family(FONT)
            .text_size(px(14.))
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .on_drop(cx.listener(|s, paths: &ExternalPaths, _, cx| {
                if let Some(path) = paths.paths().iter().find(|p| {
                    p.extension().and_then(|x| x.to_str()).is_some_and(|x| {
                        matches!(
                            x.to_ascii_lowercase().as_str(),
                            "jpg" | "jpeg" | "png" | "webp"
                        )
                    })
                }) {
                    s.input(Some(path.to_owned()));
                    cx.notify()
                }
            }))
            .capture_key_down(cx.listener(|s, event: &KeyDownEvent, _, cx| {
                if event.keystroke.key == "enter" && event.keystroke.modifiers.control && !s.busy {
                    cx.stop_propagation();
                    if let Err(e) = s.run(cx) {
                        s.fail(e)
                    }
                    cx.notify();
                }
            }))
            .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                if s.start.is_some() {
                    s.drag(e.position);
                    cx.notify()
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|s, e: &MouseUpEvent, _, cx| {
                    if s.start.is_some() {
                        s.drag(e.position);
                        s.start = None;
                        if s.region.is_some_and(|r| r[2] < 0.002 || r[3] < 0.002) {
                            s.region = None
                        }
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
                            .child(
                                label(self.status.clone())
                                    .text_color(rgb(if self.error { 0xff927e } else { SOFT }))
                                    .max_h(px(48.))
                                    .overflow_hidden(),
                            ),
                    ),
            )
    }
}
fn main() {
    gpui_platform::application().run(|cx: &mut App| {
        let display = cx.primary_display().map(|d| d.bounds().size);
        let width = display.map_or(1280., |s| (f32::from(s.width) * 0.88).clamp(980., 1460.));
        let height = display.map_or(860., |s| (f32::from(s.height) * 0.88).clamp(650., 1020.));
        let bounds = Bounds::centered(None, size(px(width), px(height)), cx);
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
