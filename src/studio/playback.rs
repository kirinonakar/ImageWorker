use super::*;
pub(super) mod animation;
mod capture;
mod gallery;
pub(super) use gallery::GalleryItem;

pub(super) struct SeekDrag {
    path: PathBuf,
    info: media::VideoInfo,
    bounds: Bounds<Pixels>,
    time: f32,
    resume: bool,
    requests: Sender<f32>,
    pub(super) preview: Option<(f32, Arc<RenderImage>)>,
}

fn playback_pixels(stream: &media::VideoStream, buf: &[u8]) -> image::RgbaImage {
    let mut image = image::RgbaImage::new(stream.width, stream.height);
    for (dst, src) in image.pixels_mut().zip(buf.chunks_exact(3)) {
        dst.0 = [src[2], src[1], src[0], 255];
    }
    image
}

struct PlaybackFrame {
    pixels: image::RgbaImage,
    delay: f32,
    end: f32,
    restart: bool,
}

/// 앱 안 재생 시 프레임의 최대 변 길이.
const PLAY_MAX: u32 = 720;
/// 재생 컨트롤 줄(34px)과 위쪽 간격(8px).
const PLAYER_CONTROLS: f32 = 42.;
/// 영역을 넘지 않으면서 비율을 유지하는 영상 표시 크기.
fn fit_video(image: &RenderImage, width: f32, height: f32) -> (f32, f32) {
    let size = image.size(0);
    let (iw, ih) = (size.width.0.max(1) as f32, size.height.0.max(1) as f32);
    let ratio = iw / ih;
    (width.min(height * ratio), height.min(width / ratio))
}
/// FFmpeg 디코더가 준비되면 GUI로 넘기는 값.
pub(super) struct VideoData {
    width: u32,
    height: u32,
    fps: f32,
    duration: f32,
    animation_frames: Option<usize>,
    frames: async_channel::Receiver<PlaybackFrame>,
    /// WAV(PCM)로 뽑은 오디오 파일. 오디오가 없는 영상이면 None.
    audio: Option<tempfile::TempPath>,
}
/// 앱 안에서 동영상을 재생하는 상태.
pub(super) struct Player {
    path: PathBuf,
    /// 재생 세션 번호. 타이머가 자기 세션인지 확인한다.
    seq: u64,
    /// 디코더가 준비되기 전에는 None.
    frames: Option<async_channel::Receiver<PlaybackFrame>>,
    frame: Option<Arc<RenderImage>>,
    width: u32,
    height: u32,
    fps: f32,
    duration: f32,
    position: f32,
    stream_start: f32,
    pending_seek: Option<u64>,
    displayed_frames: u64,
    clock: Option<(Instant, f32)>,
    pending_frame: Option<PlaybackFrame>,
    frame_end: f32,
    animation: bool,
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
    // Start both clocks only once the first decoded image can be displayed.
    fn start_clock(&mut self, end: Option<f32>) {
        if let Some(audio) = &self.audio {
            audio.play(self.position, end);
        } else if let Some(file) = &self.audio_file {
            self.audio = Audio::open(self.seq, file, self.position, end);
        }
        self.clock = Some((Instant::now(), self.position));
    }

    fn clock_position(&mut self) -> f32 {
        let Some((at, from)) = self.clock else {
            return self.position;
        };
        // A device can report the same millisecond on consecutive polls.
        // Keep its clock authoritative, but let video continue after a shorter
        // audio track ends or a device stops reporting progress.
        if let Some(t) = self.audio.as_ref().and_then(Audio::position) {
            if t > self.position {
                self.clock = Some((Instant::now(), t));
                return t;
            }
            if at.elapsed() < Duration::from_millis(150) {
                return self.position;
            }
        }
        (from + at.elapsed().as_secs_f32()).max(self.position)
    }

    fn pause(&mut self) {
        self.position = self.clock_position();
        self.clock = None;
        self.playing = false;
        if let Some(audio) = &self.audio {
            audio.pause();
        }
    }

    fn capture_position(&self) -> Option<(f32, u64)> {
        Some((self.stream_start, self.displayed_frames.checked_sub(1)?))
    }

    /// 현재 재생 위치(초).
    fn position(&self) -> f32 {
        let pos = self.position;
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
    fn open(id: u64, file: &std::path::Path, from: f32, end: Option<f32>) -> Option<Self> {
        let alias = format!("iw{id}");
        mci(&format!(
            "open \"{}\" type waveaudio alias {alias}",
            file.display()
        ))
        .ok()?;
        let audio = Self { alias };
        mci(&format!("set {} time format milliseconds", audio.alias)).ok()?;
        audio.play(from, end);
        Some(audio)
    }
    fn play(&self, from: f32, end: Option<f32>) {
        let until = end.map_or_else(String::new, |b| format!(" to {}", (b * 1000.) as u32));
        let _ = mci(&format!("play {} from {}{until}", self.alias, (from.max(0.) * 1000.) as u32));
    }
    fn pause(&self) {
        let _ = mci(&format!("pause {}", self.alias));
    }
    fn position(&self) -> Option<f32> {
        let mut buf = [0u16; 32];
        mci_query(&format!("status {} position", self.alias), &mut buf).ok()?;
        let len = buf.iter().position(|&c| c == 0)?;
        let ms = String::from_utf16_lossy(&buf[..len])
            .trim()
            .parse::<u32>()
            .ok()?;
        Some(ms as f32 / 1000.)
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
    mci_query(command, &mut [])
}
fn mci_query(command: &str, result: &mut [u16]) -> Result<()> {
    #[link(name = "winmm")]
    unsafe extern "system" {
        fn mciSendStringW(command: *const u16, ret: *mut u16, len: u32, callback: isize) -> u32;
    }
    let wide: Vec<u16> = command.encode_utf16().chain([0]).collect();
    let ptr = if result.is_empty() {
        std::ptr::null_mut()
    } else {
        result.as_mut_ptr()
    };
    let code = unsafe { mciSendStringW(wide.as_ptr(), ptr, result.len() as u32, 0) };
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
    animated: bool,
    cached_audio: Option<tempfile::TempPath>,
) {
    if film::is_audio(&path) {
        let result = (|| -> Result<VideoData> {
            let audio = cached_audio.or_else(|| media::video_audio(&path)).context("Cannot decode audio")?;
            let duration = info.context("Missing audio duration")?.duration;
            Ok(VideoData {
                width: 0, height: 0, fps: 1000., duration, animation_frames: None,
                frames: async_channel::bounded(1).1, audio: Some(audio),
            })
        })();
        let _ = send.send_blocking(Event::Video(seq, path, result));
        return;
    }
    if animated {
        let result = (|| -> Result<()> {
            let animation = media::animation::Animation::open(&path, PLAY_MAX)?;
            let info = animation.info;
            let (tx, frames) = async_channel::bounded(6);
            let data = VideoData {
                width: info.width,
                height: info.height,
                fps: info.fps,
                duration: info.duration,
                animation_frames: Some(animation.count),
                frames,
                audio: None,
            };
            if send
                .send_blocking(Event::Video(seq, path.clone(), Ok(data)))
                .is_ok()
            {
                animation::stream(animation, start, &tx)?;
            }
            Ok(())
        })();
        if let Err(e) = result {
            let _ = send.send_blocking(Event::Video(seq, path, Err(e)));
        }
        return;
    }
    let info = match info.map_or_else(|| media::video_info(&path), Ok) {
        Ok(info) => info,
        Err(e) => {
            let _ = send.send_blocking(Event::Video(seq, path, Err(e)));
            return;
        }
    };
    let mut stream = match media::VideoStream::open_timed(&path, &info, PLAY_MAX, start) {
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
        animation_frames: None,
        frames: rx,
        audio: cached_audio.or_else(|| media::video_audio(&path)),
    };
    if send
        .send_blocking(Event::Video(seq, path, Ok(data)))
        .is_err()
    {
        return;
    }
    let mut buf = vec![0u8; stream.width as usize * stream.height as usize * 3];
    let delay = 1. / info.fps.max(1.);
    let mut index = 0u64;
    while stream.read_frame(&mut buf).unwrap_or(false) {
        // GPUI가 그리는 BGRA 순서로 바꿔 보낸다.
        let image = playback_pixels(&stream, &buf);
        let pts = start + stream.frame_time().unwrap_or(index as f32 * delay);
        index += 1;
        if tx
            .send_blocking(PlaybackFrame {
                pixels: image,
                end: pts + delay,
                delay,
                restart: false,
            })
            .is_err()
        {
            break;
        }
    }
}

impl Studio {
    pub(super) fn video_ready(
        &mut self,
        seq: u64,
        path: PathBuf,
        result: Result<VideoData>,
        cx: &mut Context<Self>,
    ) {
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
                    if !self.source || self.source_video.as_ref() == Some(&path) {
                        if let Some(count) = data.animation_frames {
                            self.video_info = Some(player.info());
                            self.video_frames = Some(count as u64);
                        } else {
                            self.video_info.get_or_insert_with(|| player.info());
                        }
                    }
                    player.audio_file = data.audio;
                    if player.playing {
                        start = Some(player.seq);
                    } else if !film::is_audio(&path) {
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

    fn playback_range(&self, path: &PathBuf) -> Option<std::ops::Range<f32>> {
        let [Some(a), Some(b)] = *self.cut_marks.get(path)? else { return None };
        (a < b).then_some(a..b)
    }

    /// 동영상을 앱 안에서 재생한다. 이미 열린 영상이면 재생/일시정지를 전환한다.
    fn toggle_play(&mut self, path: &PathBuf, cx: &mut Context<Self>) {
        // 아직 열지 않았거나 끝까지 본 영상은 처음부터 다시 연다.
        let restart = match self.player.as_ref().filter(|p| &p.path == path) {
            Some(p) => p.ended || (!p.playing && self.playback_range(path)
                .is_some_and(|range| !range.contains(&p.position()))),
            None => true,
        };
        if restart {
            let item = self.gallery.get(path).filter(|_| self.showing_references() || film::is_audio(path));
            let start = if self.player.as_ref().is_some_and(|p| p.path == *path) {
                0.
            } else {
                item.map_or(0., |g| g.position)
            };
            let info = item.and_then(|g| g.info).or(self.video_info);
            self.start_stream(path.clone(), info, start, true);
            cx.notify();
            return;
        }
        let Some(player) = self.player.as_mut() else {
            return;
        };
        let seq = player.seq;
        let mut resume = false;
        if player.playing {
            player.pause();
        } else {
            player.playing = true;
            // 디코더가 아직 준비 전이면 Event::Video에서 타이머를 시작한다.
            resume = player.frames.is_some();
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
        let start = if playing {
            self.playback_range(&path).filter(|r| !r.contains(&start)).map_or(start, |r| r.start)
        } else {
            start
        };
        self.leave_other_player(&path);
        self.seek_drag = None;
        self.player_seq += 1;
        let seq = self.player_seq;
        let animation = media::animation::animated(&path);
        // Reuse the extracted soundtrack when seeking within the same clip.
        let cached_audio = self
            .player
            .as_mut()
            .filter(|p| p.path == path)
            .and_then(|p| p.audio_file.take());
        self.player = Some(Player {
            path: path.clone(),
            seq,
            frames: None,
            frame: None,
            width: info.map_or(0, |i| i.width),
            height: info.map_or(0, |i| i.height),
            fps: info.map_or(24., |i| i.fps),
            duration: info.map_or(0., |i| i.duration),
            position: start,
            stream_start: start,
            pending_seek: None,
            displayed_frames: 0,
            clock: None,
            pending_frame: None,
            frame_end: start,
            animation,
            playing,
            ended: false,
            audio: None,
            audio_file: None,
        });
        let send = self.events.clone();
        thread::spawn(move || stream_video(seq, path, info, start, send, animation, cached_audio));
    }
    /// 프레임 간격마다 `tick`을 부르는 타이머를 시작한다.
    fn spawn_ticker(&mut self, seq: u64, cx: &mut Context<Self>) {
        // 새 타이머가 이전 타이머를 밀어낸다.
        self.tick_seq += 1;
        let tick = self.tick_seq;
        cx.spawn(async move |this, cx| {
            loop {
                let before = Instant::now();
                match this.update(cx, |s, cx| s.tick(seq, tick, cx)) {
                    Ok(Some(interval)) => {
                        cx.background_executor()
                            .timer(interval.saturating_sub(before.elapsed()))
                            .await
                    }
                    _ => break,
                }
            }
        })
        .detach();
    }
    /// 타이머 한 번. 다음 프레임을 꺼내 화면에 올린다. 계속 재생할지 돌려준다.
    fn tick(&mut self, seq: u64, tick: u64, cx: &mut Context<Self>) -> Option<Duration> {
        enum Next {
            Continue(f32),
            Stop,
            Loop(PathBuf, media::VideoInfo),
        }
        let range = self.playback_range(&self.player.as_ref()?.path);
        let end = range.as_ref().map(|r| r.end);
        let next = {
            let Some(player) = self
                .player
                .as_mut()
                .filter(|p| p.seq == seq && p.playing && self.tick_seq == tick)
            else {
                return None;
            };
            let info = player.info();
            if player.frames.is_none() {
                return None;
            }
            if film::is_audio(&player.path) {
                if player.clock.is_none() {
                    player.start_clock(None);
                    if player.audio.is_none() {
                        player.playing = false;
                        self.fail(anyhow::anyhow!(t("오디오를 재생할 수 없습니다", "Cannot play audio")));
                        cx.notify();
                        return None;
                    }
                }
                player.position = player.clock_position().min(player.duration);
                cx.notify();
                if player.position >= player.duration {
                    player.pause();
                    player.ended = true;
                    return None;
                }
                return Some(Duration::from_millis(33));
            }
            if !player.animation {
                if player.clock.is_none() && player.displayed_frames > 0 {
                    player.start_clock(end);
                }
                player.position = player.clock_position();
                // MCI stops at whole milliseconds. Do not wait for a fractional remainder.
                if let Some(b) = end && b - player.position < 0.001 {
                    player.position = b;
                }
            }
            let mut changed = false;
            // Bound catch-up work by the decoder queue size.
            let mut remaining = player.frames.as_ref()?.len() + 1;
            loop {
                if let Some(b) = end && player.position >= b {
                    player.position = b;
                    let repeat = if player.animation { self.animation_loop } else { self.loop_play };
                    if repeat {
                        break Next::Loop(player.path.clone(), info);
                    }
                    player.playing = false;
                    player.ended = true;
                    player.frames = None;
                    break Next::Stop;
                }
                let received = match player.pending_frame.take() {
                    Some(frame) => Ok(frame),
                    None => player.frames.as_ref()?.try_recv(),
                };
                match received {
                    Ok(frame) if frame.restart && range.is_some() && self.animation_loop => {
                        break Next::Loop(player.path.clone(), info);
                    }
                    Ok(frame) if frame.restart && !self.animation_loop => {
                        player.playing = false;
                        player.ended = true;
                        player.frames = None;
                        break Next::Stop;
                    }
                    Ok(frame) => {
                        if frame.restart {
                            player.stream_start = 0.;
                            player.displayed_frames = 0;
                        }
                        if !player.animation {
                            let pts = frame.end - frame.delay;
                            if player.clock.is_none() {
                                player.position = pts.max(player.stream_start);
                                player.start_clock(end);
                            }
                            if end.is_some_and(|b| pts >= b) {
                                player.pending_frame = Some(frame);
                                break Next::Continue(0.05);
                            }
                            if pts > player.position + 0.001 {
                                player.pending_frame = Some(frame);
                                break Next::Continue((pts - player.position).min(0.05));
                            }
                            player.frame_end = frame.end;
                        }
                        let image =
                            Arc::new(RenderImage::new(vec![image::Frame::new(frame.pixels)]));
                        if self.source && player.animation && player.frame.is_none() {
                            self.thumbs.insert(player.path.clone(), image.clone());
                        }
                        player.frame = Some(image);
                        player.displayed_frames += 1;
                        if player.animation {
                            let until = end.map_or(frame.end, |b| b.min(frame.end));
                            player.position = until;
                            break Next::Continue(frame.delay - (frame.end - until));
                        }
                        changed = true;
                        remaining -= 1;
                        if remaining == 0 {
                            break Next::Continue(0.001);
                        }
                    }
                    Err(async_channel::TryRecvError::Closed) => {
                        if !player.animation && player.frame_end > player.position {
                            break Next::Continue((player.frame_end - player.position).min(0.05));
                        }
                        if changed {
                            break Next::Continue(0.001);
                        }
                        if self.loop_play && !player.animation {
                            break Next::Loop(player.path.clone(), info);
                        }
                        player.playing = false;
                        player.ended = true;
                        break Next::Stop;
                    }
                    Err(async_channel::TryRecvError::Empty) if changed => {
                        break Next::Continue(0.005);
                    }
                    Err(_) => return Some(Duration::from_millis(5)),
                }
            }
        };
        match next {
            Next::Continue(delay) => {
                cx.notify();
                let delay = match (&self.player, end) {
                    (Some(p), Some(b)) if !p.animation => delay.min(b - p.position),
                    _ => delay,
                };
                Some(Duration::from_secs_f32(delay.clamp(0.001, 86400.)))
            }
            Next::Stop => {
                if let Some(player) = &self.player
                    && let Some(audio) = &player.audio
                {
                    audio.pause();
                }
                cx.notify();
                None
            }
            Next::Loop(path, info) => {
                self.start_stream(path, Some(info), range.map_or(0., |r| r.start), true);
                None
            }
        }
    }
    /// 일시정지 상태에서 탐색했을 때 그 위치의 첫 프레임을 받아 온다.
    fn spawn_still(&mut self, seq: u64, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            for _ in 0..40 {
                cx.background_executor()
                    .timer(Duration::from_millis(25))
                    .await;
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
                    frame.pixels,
                )])));
                player.displayed_frames += 1;
                player.frame_end = frame.end;
                player.position = if player.animation {
                    frame.end
                } else {
                    (frame.end - frame.delay).max(player.stream_start)
                };
                cx.notify();
                false
            }
            Err(async_channel::TryRecvError::Closed) => false,
            Err(_) => true,
        }
    }
    pub(super) fn seek_preview(&mut self, seq: u64, time: f32, pixels: image::RgbaImage) -> bool {
        let image = || Arc::new(RenderImage::new(vec![image::Frame::new(pixels)]));
        if let Some(drag) = &mut self.seek_drag {
            if seq != self.player_seq {
                return false;
            }
            drag.preview = Some((time, image()));
            return true;
        }
        // A quick click can finish before its preview arrives. Never overwrite
        // a newer seek or a frame already delivered by the playback decoder.
        if let Some(player) = &mut self.player
            && player.pending_seek == Some(seq)
            && player.stream_start == time
            && player.displayed_frames == 0
        {
            player.pending_seek = None;
            player.frame = Some(image());
            return true;
        }
        false
    }

    fn begin_seek(&mut self, position: Point<Pixels>, cx: &mut Context<Self>) {
        let Some(info) = self.video_info.filter(|info| info.duration > 0.) else { return };
        let Some(path) = self.active_video().cloned() else { return };
        self.seek_media(path, info, self.seek_track.get(), position, cx);
    }

    fn seek_media(&mut self, path: PathBuf, info: media::VideoInfo, bounds: Bounds<Pixels>,
                  position: Point<Pixels>, cx: &mut Context<Self>) {
        self.leave_other_player(&path);
        let bounded = self.playback_range(&path).is_some();
        let mut resume = false;
        if let Some(player) = self.player.as_mut() {
            resume = player.playing || (player.ended && !bounded);
            player.pause();
        }
        // One decoder at a time, with only the latest pointer position queued.
        self.player_seq += 1;
        let seq = self.player_seq;
        let send = self.events.clone();
        let (requests, rx) = async_channel::bounded(1);
        let target = path.clone();
        thread::spawn(move || {
            if film::is_audio(&path) { return; }
            while let Ok(time) = rx.recv_blocking() {
                if media::animation::animated(&path) {
                    if let Ok(mut pixels) = media::animation::Animation::open(&path, PLAY_MAX)
                        .and_then(|a| a.frame_at(time, 0)) {
                        for pixel in pixels.pixels_mut() { pixel.0.swap(0, 2); }
                        if send.send_blocking(Event::SeekPreview(seq, time, pixels)).is_err() { break; }
                    }
                    continue;
                }
                let Ok(mut stream) = media::VideoStream::open(&path, &info, PLAY_MAX, time) else {
                    continue;
                };
                let mut buf = vec![0; stream.width as usize * stream.height as usize * 3];
                if stream.read_frame(&mut buf).unwrap_or(false) {
                    let pixels = playback_pixels(&stream, &buf);
                    if send.send_blocking(Event::SeekPreview(seq, time, pixels)).is_err() {
                        break;
                    }
                }
            }
        });
        self.seek_drag = Some(SeekDrag { path: target, info, bounds, time: -1., resume, requests, preview: None });
        self.drag_seek(position, false, cx);
    }

    // Keep full playback and audio stopped until the pointer is released.
    pub(super) fn drag_seek(&mut self, position: Point<Pixels>, finish: bool, cx: &mut Context<Self>) {
        let Some(mut drag) = self.seek_drag.take() else { return };
        let (info, path, bounds) = (drag.info, &drag.path, drag.bounds);
        let width = f32::from(bounds.size.width).max(1.);
        let fraction = (f32::from(position.x - bounds.origin.x) / width).clamp(0., 1.);
        let mut time = fraction * info.duration;
        // Paused scrubbing remains unrestricted so either marker can be moved.
        if drag.resume && let Some(range) = self.playback_range(path) {
            time = time.clamp(range.start, (range.end - 1. / info.fps.max(1.)).max(range.start));
        }
        let last = (info.duration - 1. / info.fps.max(1.)).max(0.);
        let start = time.min(last);
        if finish {
            // Hold the visible frame instead of falling back to the poster.
            let visible = drag.preview.map(|(_, frame)| frame)
                .or_else(|| self.player.as_ref()?.frame.clone());
            let seek_seq = self.player_seq;
            self.start_stream(path.clone(), Some(info), start, drag.resume);
            if let Some(player) = &mut self.player {
                player.frame = visible;
                player.pending_seek = Some(seek_seq);
            }
        } else {
            if time != drag.time {
                let _ = drag.requests.force_send(start);
                drag.time = time;
            }
            self.seek_drag = Some(drag);
        }
        cx.notify();
    }
    pub(super) fn mark_cut(&mut self, index: usize) {
        let Some(path) = self.active_video().cloned() else { return };
        let Some(info) = self.video_info else { return };
        let mut time = self.player.as_ref().filter(|p| p.path == path).map_or(0., Player::position);
        if index == 1 && info.duration > 0. && time >= info.duration - 1. / info.fps.max(1.) {
            time = info.duration;
        }
        let mark = &mut self.cut_marks.entry(path.clone()).or_default()[index];
        *mark = (*mark != Some(time)).then_some(time);
        let end = self.playback_range(&path).map(|r| r.end);
        if let Some(p) = self.player.as_mut().filter(|p| p.playing && p.clock.is_some()) {
            if end.is_some_and(|b| time >= b) {
                if let Some(audio) = &p.audio { audio.pause(); }
            } else {
                p.start_clock(end);
            }
        }
        self.error = false;
    }

    pub(super) fn active_video(&self) -> Option<&PathBuf> {
        if self.source {
            self.source_video.as_ref()
        } else {
            self.result.as_ref().filter(|_| self.video_result)
        }
    }

    pub(super) fn autoplay(&mut self) {
        self.remember_player();
        self.seek_drag = None;
        self.player = None;
        let path = if self.source {
            &self.source_video
        } else {
            &self.result
        };
        if let Some(path) = path.as_ref().filter(|p| media::animation::animated(p)) {
            self.animation_loop = true;
            self.start_stream(path.clone(), None, 0., true);
        }
        if let Some(path) = self.active_video().cloned() {
            self.load_video_preview(path);
        }
    }

    pub(super) fn loading_animation(&self, path: &PathBuf) -> bool {
        self.player
            .as_ref()
            .is_some_and(|p| p.animation && &p.path == path && p.frame.is_none())
    }

    pub(super) fn animation_frame(&self, path: &PathBuf) -> Option<Arc<RenderImage>> {
        self.player
            .as_ref()
            .filter(|p| p.animation && &p.path == path)?
            .frame
            .clone()
    }

    /// 동영상을 열고 작업 완료 문구가 있으면 파일명 앞에 표시한다.
    pub(super) fn show_video(&mut self, path: PathBuf, prefix: &str) {
        self.error = false;
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        self.result_status = format!("{prefix}{name}");
        self.status.clone_from(&self.result_status);
        self.result = Some(path.clone());
        self.video_result = true;
        if self.source {
            self.switch_view(false);
        } else {
            self.autoplay();
        }
        self.brush = None;
        self.reset_view();
    }

    fn load_video_preview(&mut self, path: PathBuf) {
        self.video_info = None;
        self.video_frames = None;
        self.poster = self.thumbs.get(&path).cloned();
        let need_poster = self.poster.is_none();
        let animation = self.player.is_some();
        let send = self.events.clone();
        thread::spawn(move || {
            // 썸네일은 축소된 이미지이므로 원본 해상도와 FPS는 별도로 읽는다.
            let metadata = if animation { None } else { media::video_metadata(&path).ok() };
            if let Some((info, frames)) = metadata {
                let _ = send.send_blocking(Event::VideoInfo(path.clone(), info, frames));
            }
            if need_poster && let Ok(frame) = media::video_poster(&path) {
                let _ = send.send_blocking(Event::Poster(path.clone(), frame));
            }
            // Missing nb_frames is common in MKV/WebM. Show the poster before
            // the bounded counting pass and keep estimates visibly marked.
            if let Some((mut info, None)) = metadata
                && let Some(count) = film::count_frames(&path, &AtomicBool::new(false))
            {
                if info.duration <= 0. { info.duration = count as f32 / info.fps; }
                let _ = send.send_blocking(Event::VideoInfo(path, info, Some(count)));
            }
        });
    }

    /// 단일 재생 화면과 분할 화면이 같은 탐색 막대를 사용한다.
    fn seek_bar(id: impl Into<ElementId>, track: Rc<Cell<Bounds<Pixels>>>,
                fraction: f32, marks: [Option<f32>; 2]) -> Stateful<Div> {
        div()
            .id(id)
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
            .children(marks.iter().flatten().map(|&time| {
                div().absolute().left(relative(time.clamp(0., 1.)))
                    .top(px(2.)).h(px(20.)).w(px(2.)).bg(rgb(GREEN))
            }))
    }

    pub(super) fn player_view(
        &self,
        path: &PathBuf,
        w: f32,
        h: f32,
        cx: &mut Context<Self>,
    ) -> Div {
        let player = self.player.as_ref().filter(|p| &p.path == path);
        let animation = player.is_some_and(|p| p.animation);
        let playing = player.is_some_and(|p| p.playing);
        let duration = self.video_info.map_or(0., |info| info.duration);
        let position = self.seek_drag.as_ref()
            .map_or_else(|| player.map_or(0., Player::position), |d| d.time);
        let capture = player
            .and_then(Player::capture_position)
            .or_else(|| (player.is_none() && self.poster.is_some()).then_some((0., 0)));
        let frame = self.seek_drag.as_ref()
            .and_then(|d| d.preview.as_ref().map(|(_, image)| image.clone()))
            .or_else(|| player.and_then(|p| p.frame.clone()));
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
                if let Some(path) = s.active_video().cloned() {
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
        let marks = self.cut_marks.get(path).copied().unwrap_or_default();
        let seek = Self::seek_bar("seek", track, fraction, marks.map(|m| m.filter(|_| duration > 0.).map(|v| v / duration)))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, e: &MouseDownEvent, _, cx| s.begin_seek(e.position, cx)),
            );
        column().w_full().h_full().gap(px(8.)).child(area).child(
            row()
                .flex_none()
                .w_full()
                .child(
                    button("play", if playing { "⏸" } else { "▶" }, false)
                        .w(px(42.))
                        .px(px(0.))
                        .font_family(ICON_FONT)
                        .on_click(cx.listener(|s, _, _, cx| {
                            if let Some(path) = s.active_video().cloned() {
                                s.toggle_play(&path, cx);
                            }
                        })),
                )
                .child(
                    icon_button("capture-current-frame", "\u{E722}", t("현재 프레임 저장", "Save current frame"))
                        .when(self.saving_frame || capture.is_none(), |b| b.opacity(0.45))
                        .on_click(cx.listener(move |s, _, _, cx| {
                            if let Some((start, index)) = capture {
                                s.capture_current_frame(start, index, cx);
                            }
                        })),
                )
                .child(label(format!("{:.1} / {:.1} s", position, duration)).whitespace_nowrap())
                .child(seek)
                .child(
                    button(
                        "loop",
                        "↻",
                        if animation {
                            self.animation_loop
                        } else {
                            self.loop_play
                        },
                    )
                    .on_click(cx.listener(|s, _, _, cx| {
                        if s.player.as_ref().is_some_and(|p| p.animation) {
                            s.animation_loop ^= true;
                        } else {
                            s.loop_play ^= true;
                        }
                        cx.notify()
                    })),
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
    }
}

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn video_source_and_result_tabs() -> Result<()> {
    use std::os::windows::process::CommandExt;
    let dir = tempfile::tempdir()?;
    let still = dir.path().join("still.png");
    let clip = dir.path().join("source.mp4");
    let output = dir.path().join("filtered.mp4");
    image::RgbImage::new(96, 64).save(&still)?;
    assert!(std::process::Command::new("ffmpeg")
        .creation_flags(0x08000000)
        .args(["-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=8:duration=1"])
        .arg(&clip)
        .status()?
        .success());
    std::fs::copy(&clip, &output)?;
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    handle.update(&mut app, |s, _, cx| -> Result<()> {
        for ext in ["gif", "webp", "avif"] {
            // Each format exercises the single-clip player independently.
            s.input(None, cx);
            let animation = dir.path().join(format!("source.{ext}"));
            assert!(std::process::Command::new("ffmpeg")
                .creation_flags(0x08000000)
                .args(["-v", "error", "-i"]).arg(&clip).arg(&animation).status()?.success());
            let (events, inbox) = async_channel::unbounded();
            let original = std::mem::replace(&mut s.events, events);
            s.open_media(std::slice::from_ref(&animation), false, cx)?;
            s.events = original;
            while let Ok(event) = inbox.recv_blocking() {
                if matches!(event, Event::Video(..)) {
                    s.event(event, cx);
                    break;
                }
            }
            let seconds = media::video_info(&animation)?.duration;
            let timing = tr!("{}프레임   ·   {:.3}초", "{} frames   ·   {:.3}s", 8, seconds);
            assert!(s.status_text().contains(&timing), "{}", s.status_text());
            assert_eq!(s.active_video(), Some(&animation));
            assert!(s.input.is_none() && s.history[0].1 == HistoryKind::Video);
            assert!(s.player.as_ref().is_some_and(|p| p.animation));
        }
        let (events, inbox) = async_channel::unbounded();
        let original = std::mem::replace(&mut s.events, events);
        s.set_image(clip.clone(), false, cx)?;
        s.events = original;
        assert!(s.video_frames.is_none());
        s.event(inbox.recv_blocking()?, cx);
        let timing = tr!("{}프레임   ·   {:.3}초", "{} frames   ·   {:.3}s", 8, 1.);
        assert!(s.status_text().contains(&timing), "{}", s.status_text());
        assert!(s.source && s.result.is_none() && !s.video_result);
        assert_eq!(s.active_video(), Some(&clip));
        s.mark_cut(0);
        assert_eq!(s.cut_marks[&clip], [Some(0.), None]);
        assert!(s.playback_range(&clip).is_none());
        s.cut_marks.insert(clip.clone(), [Some(0.25), Some(0.75)]);
        s.toggle_play(&clip, cx);
        for repeat in [false, true] {
            s.loop_play = repeat;
            let p = s.player.as_mut().unwrap();
            assert_eq!(p.stream_start, 0.25);
            let seq = p.seq;
            p.frames = Some(async_channel::bounded(1).1);
            p.position = 0.75;
            assert!(s.tick(seq, s.tick_seq, cx).is_none());
            let p = s.player.as_ref().unwrap();
            if repeat {
                assert!(p.playing && p.seq != seq);
                assert_eq!(p.position, 0.25);
            } else {
                assert!(p.ended && !p.playing);
                assert_eq!(p.position, 0.75);
                s.toggle_play(&clip, cx);
            }
        }
        s.loop_play = false;
        s.cut_marks.remove(&clip);
        s.open_media(std::slice::from_ref(&clip), false, cx)?;
        s.open_media(std::slice::from_ref(&output), false, cx)?;
        assert_eq!(s.merge_inputs, [output.clone()]);
        assert_eq!(s.selected_media(), [output.clone()]);
        assert!(!s.showing_references());
        s.open_media(&[clip.clone(), output.clone()], false, cx)?;
        assert_eq!(s.merge_inputs, [clip.clone(), output.clone()]);
        assert_eq!(s.preview_group, s.merge_inputs);
        assert!(s.showing_references());
        s.sort_inputs(&output, &clip, cx);
        assert_eq!(s.merge_inputs, [output.clone(), clip.clone()]);
        assert_eq!(s.preview_group, s.merge_inputs);
        s.select_merge_input(&output, cx);
        assert_eq!(s.merge_inputs, [clip.clone()]);
        assert!(!s.showing_references());
        s.select_merge_input(&output, cx);
        assert!(s.showing_references());
        assert_eq!(s.preview_group, s.merge_inputs);
        assert_eq!(s.merge_inputs, [clip.clone(), output.clone()]);
        assert_eq!(s.history[0].0, clip);
        assert_eq!(s.history[1].0, output);
        assert_eq!(s.active_video(), Some(&clip));
        s.open_media(&[still.clone(), clip.clone()], false, cx)?;
        assert_eq!(s.selected_media(), [still.clone(), clip.clone()]);
        assert_eq!(s.merge_inputs, [clip.clone()]);
        assert!(s.source && s.result.is_none() && s.active_video().is_none());
        assert_eq!(s.input.as_ref(), Some(&still));
        assert!(s.history[1].1 == HistoryKind::Video);
        s.input(None, cx);
        s.open_media(&[clip.clone(), still.clone()], false, cx)?;
        assert!(s.source && s.result.is_none() && s.input.is_none());
        assert_eq!(s.active_video(), Some(&clip));
        s.event(Event::VideoExported(Ok(output.clone())), cx);
        assert!(!s.source && s.history[0].1 == HistoryKind::VideoResult);
        assert_eq!(s.active_video(), Some(&output));
        let (info, count) = media::video_metadata(&output)?;
        s.event(Event::VideoInfo(output.clone(), info, count), cx);
        assert!(s.status_text().contains(&timing));
        s.select_preview_tab(true);
        assert_eq!(s.active_video(), Some(&clip));
        assert_eq!(s.status_text(), tr!("파일 {}개", "{} files", 2));
        s.select_preview_tab(false);
        assert_eq!(s.active_video(), Some(&output));
        s.toggle_merge_input(&clip);
        assert_eq!(s.merge_inputs, [output.clone(), clip.clone()]);
        s.select_source_video(clip.clone(), cx);
        assert_eq!(s.active_video(), Some(&clip));
        assert_eq!(s.history[0].0, output);
        assert_eq!(s.history[1].0, clip);
        let next = dir.path().join("interpolated.mp4");
        std::fs::copy(&clip, &next)?;
        s.event(Event::VideoExported(Ok(next.clone())), cx);
        assert_eq!(s.history[0].0, next);
        assert_eq!(s.history[1].0, output);
        assert_eq!(s.history[2].0, clip);

        // MKV omits nb_frames. This clip contains eight frames despite
        // reporting 10 fps over one second.
        let vfr = dir.path().join("variable.mkv");
        assert!(std::process::Command::new("ffmpeg")
            .creation_flags(0x08000000)
            .args(["-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=10:duration=1",
                "-vf", "select='not(eq(n,3)+eq(n,5))'", "-fps_mode", "vfr"])
            .arg(&vfr).status()?.success());
        let (events, inbox) = async_channel::unbounded();
        let original = std::mem::replace(&mut s.events, events);
        s.set_image(vfr, false, cx)?;
        s.events = original;
        while let Ok(event) = inbox.recv_blocking() {
            s.event(event, cx);
        }
        assert_eq!(s.video_frames, Some(8));
        assert!(s.status_text().contains(&timing), "{}", s.status_text());
        s.input(None, cx);
        assert!(s.source_video.is_none() && s.result.is_none());
        let second = dir.path().join("second.png");
        std::fs::copy(&still, &second)?;
        s.cat.models.clear();
        s.open_media(&[still.clone(), second.clone()], false, cx)?;
        s.sort_inputs(&second, &still, cx);
        assert_eq!(s.history[0].0, second);
        assert!(s.merge_inputs.is_empty());
        s.cat.models.push(Model {
            id: "ltx".into(), family: Family::Ltx25, files: Default::default(),
            missing: vec![], preset_lora: None,
        });
        s.current = 0;
        s.input(None, cx);
        s.open_media(&[still.clone(), second.clone()], false, cx)?;
        s.sort_inputs(&second, &still, cx);
        assert_eq!(s.input.as_ref(), Some(&second));
        assert_eq!(s.refs, [still.clone()]);
        assert_eq!(s.status_text(), tr!("참조 파일 {}개", "{} references", 2));
        s.input(None, cx);
        s.cat.models[0].id = "pika_h3_flex_ref2va".into();
        s.cat.models[0].family = Family::MiniMaxH3;
        s.open_media(std::slice::from_ref(&clip), false, cx)?;
        s.open_media(std::slice::from_ref(&output), false, cx)?;
        assert!(!s.showing_references());
        assert_eq!(s.source_video.as_ref(), Some(&output));
        assert!(s.refs.is_empty());
        assert_eq!(s.merge_inputs, [output.clone()]);
        let wav = dir.path().join("test.wav");
        assert!(std::process::Command::new("ffmpeg").creation_flags(0x08000000)
            .args(["-v", "error", "-f", "lavfi", "-i", "anullsrc=d=1"])
            .arg(&wav).status()?.success());
        assert!((media::audio_duration(&wav)? - 1.).abs() < 0.01);
        let other = dir.path().join("second.wav");
        std::fs::copy(&wav, &other)?;
        s.open_files(&[clip.clone(), wav.clone(), output.clone(), still.clone(), other.clone()], false, cx);
        assert!(s.showing_references());
        assert_eq!(s.refs, [wav.clone(), output.clone(), still.clone(), other.clone()]);
        assert_eq!(s.status_text(), tr!("참조 파일 {}개", "{} references", 5));
        let selected = s.selected_media();
        let extra: Vec<_> = (0..13).map(|i| dir.path().join(format!("extra-{i}.png"))).collect();
        assert!(s.open_media(&extra[..8], true, cx).is_err());
        assert_eq!(s.selected_media(), selected);
        assert!(s.open_media(&extra, false, cx).is_err());
        assert_eq!(s.selected_media(), selected);
        assert_eq!(s.merge_inputs, [clip.clone(), output.clone()]);
        s.sort_inputs(&wav, &clip, cx);
        assert_eq!(s.input.as_ref(), Some(&wav));
        assert_eq!(s.refs[0], clip);
        s.toggle_reference(wav.clone(), cx);
        assert_eq!(s.source_video.as_ref(), Some(&clip));
        assert_eq!(s.merge_inputs, [clip.clone(), output.clone()]);
        s.toggle_reference(output.clone(), cx);
        assert_eq!(s.merge_inputs, [clip.clone()]);
        s.toggle_reference(output.clone(), cx);
        assert_eq!(s.merge_inputs, [clip.clone(), output.clone()]);
        s.toggle_reference(other.clone(), cx);
        assert_eq!(s.refs, [still.clone(), output.clone()]);
        s.open_files(&[wav.clone(), other.clone()], false, cx);
        assert_eq!(s.selected_media(), [wav.clone(), other.clone()]);
        assert!(s.merge_inputs.is_empty());
        assert!(s.showing_references());
        assert_eq!(s.input.as_ref(), Some(&wav));
        assert_eq!(s.refs, [other.clone()]);
        s.open_files(std::slice::from_ref(&still), false, cx);
        assert_eq!(s.selected_media(), [still.clone()]);
        s.open_files(std::slice::from_ref(&clip), false, cx);
        assert_eq!(s.selected_media(), [clip.clone()]);
        s.open_files(&[wav.clone(), other.clone()], false, cx);
        s.open_files(std::slice::from_ref(&still), true, cx);
        s.open_files(&[clip.clone(), still.clone()], true, cx);
        assert_eq!(s.selected_media(), [wav.clone(), other.clone(), still.clone(), clip.clone()]);
        s.deselect_panel(&wav, cx);
        assert_eq!(s.status_text(), tr!("참조 파일 {}개", "{} references", 3));
        assert_eq!(s.input.as_ref(), Some(&other));
        assert_eq!(s.refs, [still.clone(), clip.clone()]);
        s.deselect_panel(&clip, cx);
        assert!(s.merge_inputs.is_empty());
        assert_eq!(s.refs, [still.clone()]);
        Ok(())
    })??;
    Ok(())
}
