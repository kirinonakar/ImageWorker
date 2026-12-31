use super::{jobs::ResizeJob, playback::VideoData};
use anyhow::Result;
use async_channel::Sender;
use imageworker::{Catalog, Job, TextJob, UpscaleJob, media, session::Session, sysmon};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
};

pub(super) enum Command {
    Prefetch(Vec<PathBuf>),
    Render(Vec<Job>),
    Enhance(u64, TextJob),
    /// 업스케일 작업과, 업스케일 대상이 현재 결과였는지 여부.
    Upscale(UpscaleJob, bool),
    Resize(ResizeJob),
    RemoveBackground(super::background::Job),
    CutVideo(PathBuf, f32, f32, PathBuf),
    MergeVideos(Vec<PathBuf>, PathBuf),
    CaptureLastFrame { input: PathBuf, output: PathBuf },
    VideoFilter {
        filter: imageworker::film::VideoFilter,
        root: PathBuf,
        cuda: PathBuf,
        input: PathBuf,
        output: PathBuf,
    },
    Cuda(PathBuf),
    Clear,
    Reset,
}
pub(super) enum Event {
    Loaded(u64, Result<(PathBuf, Catalog)>),
    Progress(String),
    VideoInfo(PathBuf, media::VideoInfo, Option<u64>),
    Poster(PathBuf, image::RgbaImage),
    Source(u64, PathBuf, Result<((u32, u32), image::RgbaImage)>),
    Diagnostics(u64, String),
    Done(Result<(Value, bool)>, Option<PathBuf>, bool),
    Enhanced(u64, Result<String>),
    Upscaled(Result<Value>, PathBuf, bool),
    Resized(Result<Value>, ResizeJob),
    BackgroundRemoved(Result<()>, super::background::Job),
    VideoExported(Result<PathBuf>),
    FrameSaved(Result<PathBuf>),
    SeekPreview(u64, f32, image::RgbaImage),
    /// 동영상 디코더 준비 결과. 세션 번호와, Ok면 프레임 수신자가 들어 있다.
    Video(u64, PathBuf, Result<VideoData>),
    Cleared,
    Status(sysmon::Status),
}

pub(super) fn spawn_worker(
    rx: mpsc::Receiver<Command>,
    send: Sender<Event>,
    stop: Arc<AtomicBool>,
) {
    thread::spawn(move || {
        let mut session = Session::default();
        let mut prefetch = None;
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
            // Every new command supersedes any outstanding file hints.
            drop(prefetch.take());
            match cmd {
                Command::Prefetch(paths) => prefetch = imageworker::prefetch::start(paths),
                Command::Render(jobs) => {
                    let total = jobs.len();
                    for (index, job) in jobs.into_iter().enumerate() {
                        let input = job.input.clone();
                        let result = session.run(&job, &stop, |s| {
                            stop.load(Ordering::Relaxed)
                                || send.send_blocking(Event::Progress(s.into())).is_ok()
                        });
                        let last =
                            index + 1 == total || result.is_err() || stop.load(Ordering::Relaxed);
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
                Command::Enhance(id, job) => {
                    let result = session.generate_text(&job, &stop);
                    let _ = send.send_blocking(Event::Enhanced(id, result));
                }
                Command::Upscale(job, from_result) => {
                    let input = job.input.clone();
                    let result = session.upscale(&job, &stop, |s| {
                        send.send_blocking(Event::Progress(s.into())).is_ok()
                    });
                    let _ = send.send_blocking(Event::Upscaled(result, input, from_result));
                }
                Command::CutVideo(input, a, b, output) => {
                    let result = imageworker::film::cut_video(&input, a.into(), b.into(), &output, &stop);
                    let _ = send.send_blocking(Event::VideoExported(result.map(|_| output)));
                }
                Command::MergeVideos(inputs, output) => {
                    let result = imageworker::film::merge_videos(&inputs, &output, &stop);
                    let _ = send.send_blocking(Event::VideoExported(result.map(|_| output)));
                }
                Command::CaptureLastFrame { input, output } => {
                    let result = imageworker::film::capture_last_frame(&input, &output, &stop);
                    let _ = send.send_blocking(Event::VideoExported(result.map(|_| output)));
                }
                Command::VideoFilter { root, cuda, input, output, filter } => {
                    session.clear();
                    let result = filter.run(&root, &cuda, &input, &output, &stop, |s| {
                        send.send_blocking(Event::Progress(s)).is_ok()
                    });
                    let _ = send.send_blocking(Event::VideoExported(result.map(|_| output)));
                }
                Command::RemoveBackground(job) => {
                    let result = session.remove_background(&job, &stop).map(|_| ());
                    let _ = send.send_blocking(Event::BackgroundRemoved(result, job));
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
}
pub(super) fn spawn_monitor(monitor: Sender<Event>) {
    thread::spawn(move || {
        let mut sampler = sysmon::Monitor::new();
        loop {
            if monitor
                .send_blocking(Event::Status(sampler.sample()))
                .is_err()
            {
                break;
            }
            thread::sleep(std::time::Duration::from_millis(1500));
        }
    });
}
