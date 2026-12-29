use crate::{Job, TextJob, UpscaleJob, engine, media};
use anyhow::{Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Write},
    os::windows::process::CommandExt,
    path::PathBuf,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};
pub const IDLE: Duration = Duration::from_secs(600);
pub const DEFAULT_CUDA: &str =
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64";
/// Read requests independently so cancellation can interrupt an active job.
pub fn worker_input() -> (Arc<AtomicBool>, mpsc::Receiver<String>) {
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let stop = cancel.clone();
    thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            // 취소 요청은 작업 실행 중에 도착하므로 입력 스레드에서 바로 처리한다.
            if let Ok(value) = serde_json::from_str::<Value>(&line)
                && value.get("cancel").is_some()
            {
                stop.store(true, Ordering::SeqCst);
                continue;
            }
            // 이전 작업에 대한 늦은 취소 요청이 새 작업으로 이어지지 않게 지운다.
            stop.store(false, Ordering::SeqCst);
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    (cancel, rx)
}

pub fn worker() -> Result<()> {
    let (cancel, rx) = worker_input();
    let mut engine = engine::Engine::new()?;
    let handle = engine.cancel_handle();
    let watch = cancel.clone();
    thread::spawn(move || {
        loop {
            if watch.load(Ordering::SeqCst) {
                handle.request();
            }
            thread::sleep(Duration::from_millis(20));
        }
    });
    while let Ok(line) = rx.recv_timeout(IDLE) {
        let value: Value = serde_json::from_str(&line)?;
        if let Some(text_job) = value.get("text_generation") {
            let job: TextJob = serde_json::from_value(text_job.clone())?;
            let start = Instant::now();
            let outcome = engine.generate_text(&job);
            let stopped = cancel.swap(false, Ordering::SeqCst);
            let result = match outcome {
                Ok(_) if stopped => json!({"error":"Cancelled", "cancelled":true}),
                Ok(text) => json!({"text": text, "seconds": start.elapsed().as_secs_f64()}),
                Err(e) if stopped => json!({"error": format!("{e:#}"), "cancelled": true}),
                Err(e) => json!({"error": format!("{e:#}")}),
            };
            println!("@text {result}");
            std::io::stdout().flush()?;
            continue;
        }
        if let Some(job) = value.get("upscale_job") {
            let job: UpscaleJob = serde_json::from_value(job.clone())?;
            let start = Instant::now();
            let result = match engine.upscale(&job, &cancel) {
                Ok(mut info) => {
                    info["path"] = json!(job.output);
                    info["seconds"] = start.elapsed().as_secs_f64().into();
                    info["pid"] = std::process::id().into();
                    info
                }
                Err(e) => json!({"error": format!("{e:#}")}),
            };
            println!("@result {result}");
            std::io::stdout().flush()?;
            cancel.store(false, Ordering::SeqCst);
            if result.get("error").is_some() {
                break;
            }
            continue;
        }
        let j: Job = serde_json::from_value(value)?;
        let start = Instant::now();
        let outcome = engine.run(&j, &cancel);
        let stopped = cancel.swap(false, Ordering::SeqCst);
        let result = match outcome {
            Ok(mut info) => {
                info["path"] = json!(j.output);
                info["seed"] = j.settings.seed.into();
                info["seconds"] = start.elapsed().as_secs_f64().into();
                info["pid"] = std::process::id().into();
                info
            }
            Err(e) if stopped => json!({"error": format!("{e:#}"), "cancelled": true}),
            Err(e) => json!({"error":format!("{e:#}")}),
        };
        println!("@result {result}");
        std::io::stdout().flush()?;
        // 취소는 워커를 유지해 다음 생성이 모델을 다시 읽지 않게 한다.
        if result.get("error").is_some() && result.get("cancelled").is_none() {
            break;
        }
    }
    Ok(())
}
struct Process {
    child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    stdout: BufReader<ChildStdout>,
    last: Instant,
}
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
/// Signals the cancellation watcher when a job finishes.
struct Finish<'a>(&'a AtomicBool);
impl Drop for Finish<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}
/// Forwards a cancel request to the worker while `finished` is unset.
fn forward_cancel(stdin: Arc<Mutex<ChildStdin>>, cancel: &AtomicBool, finished: &AtomicBool) {
    while !finished.load(Ordering::Relaxed) {
        if cancel.load(Ordering::Relaxed) {
            let mut out = stdin.lock().unwrap_or_else(|e| e.into_inner());
            let _ = out.write_all(b"{\"cancel\":true}\n");
            let _ = out.flush();
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
}
#[derive(Default)]
pub struct Session {
    process: Option<Process>,
    cuda: PathBuf,
    background: bool,
}
impl Session {
    pub fn clear(&mut self) {
        self.process = None
    }
    pub fn set_cuda(&mut self, cuda: PathBuf) {
        if self.cuda != cuda {
            self.cuda = cuda;
            self.clear();
        }
    }
    pub fn active(&mut self) -> bool {
        if self
            .process
            .as_mut()
            .is_some_and(|p| p.last.elapsed() >= IDLE || !matches!(p.child.try_wait(), Ok(None)))
        {
            self.clear()
        }
        self.process.is_some()
    }
    pub(crate) fn worker_command(&self) -> Result<Command> {
        let exe = std::env::current_exe()?;
        let cuda = if self.cuda.as_os_str().is_empty() {
            PathBuf::from(DEFAULT_CUDA)
        } else {
            self.cuda.clone()
        };
        let mut paths = vec![cuda];
        if self.background {
            // NVIDIA installs cuDNN for multiple CUDA majors under identical DLL names.
            // Keep the user's CUDA folder first, ahead of the system PATH.
            if let Some(programs) = std::env::var_os("ProgramFiles") {
                let root = PathBuf::from(programs).join("NVIDIA/CUDNN");
                let installed = walkdir::WalkDir::new(root).max_depth(5)
                    .into_iter().filter_map(Result::ok)
                    .filter(|e| e.file_name() == "cudnn64_9.dll")
                    .filter_map(|e| e.path().parent().map(|d| d.to_owned()))
                    .filter(|d| d.parent().and_then(|v| v.file_name())
                        .is_some_and(|v| v.to_string_lossy().starts_with("13.")))
                    .max_by_key(|d| d.join("cudnn64_9.dll").metadata().and_then(|m| m.modified()).ok());
                paths.extend(installed);
            }
        }
        paths.extend(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        ));
        let mut command = if self.background {
            #[cfg(test)]
            let exe = std::path::absolute("target/release/ImageWorker.exe")?;
            let mut cmd = Command::new(exe);
            cmd.arg("--background-worker");
            cmd
        } else {
            let mut cmd = Command::new(exe.with_file_name("iw.exe"));
            cmd.arg("worker");
            cmd
        };
        command
            .env("PATH", std::env::join_paths(paths)?)
            .env(
                "IMAGEWORKER_LANG",
                if crate::english() { "en" } else { "ko" },
            )
            .creation_flags(0x08000000);
        Ok(command)
    }
    fn spawn(&mut self) -> Result<()> {
        let mut child = self.worker_command()?
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        self.process = Some(Process {
            child,
            stdin: Arc::new(Mutex::new(stdin)),
            stdout,
            last: Instant::now(),
        });
        Ok(())
    }
    pub fn run(
        &mut self,
        job: &Job,
        cancel: &AtomicBool,
        update: impl FnMut(&str) -> bool,
    ) -> Result<Value> {
        self.use_generation_worker();
        job.validate()?;
        ensure!(
            !job.model.video() || media::ffmpeg_available(),
            "{}",
            crate::tr!(
                "FFmpeg가 PATH에 필요합니다. 영상 생성을 시작하기 전에 설치를 확인하세요",
                "FFmpeg must be on PATH. Install it before starting video generation"
            )
        );
        self.image_request(job, false, cancel, update)
    }

    pub fn upscale(
        &mut self,
        job: &UpscaleJob,
        cancel: &AtomicBool,
        update: impl FnMut(&str) -> bool,
    ) -> Result<Value> {
        self.use_generation_worker();
        job.validate()?;
        self.image_request(&json!({ "upscale_job": job }), true, cancel, update)
    }

    /// The GUI executable also hosts a dedicated ONNX worker. Its DLL search
    /// path and lifetime follow the same CUDA setting as generation.
    pub fn remove_background(&mut self, job: &impl serde::Serialize, cancel: &AtomicBool) -> Result<()> {
        if !self.background {
            self.clear();
            self.background = true;
        }
        self.image_request(job, true, cancel, |_| true).map(|_| ())
    }

    fn image_request(
        &mut self,
        job: &impl serde::Serialize,
        standalone_upscale: bool,
        cancel: &AtomicBool,
        mut update: impl FnMut(&str) -> bool,
    ) -> Result<Value> {
        ensure!(!cancel.load(Ordering::Relaxed), "{}", crate::tr!("취소됨", "Cancelled"));
        let upscaling = AtomicBool::new(standalone_upscale);
        if !self.active() {
            self.spawn()?;
        }
        let mut p = self.process.take().unwrap();
        {
            let mut stdin = p.stdin.lock().unwrap_or_else(|e| e.into_inner());
            serde_json::to_writer(&mut *stdin, job)?;
            stdin.write_all(b"\n")?;
            stdin.flush()?;
        }
        // 진행 이벤트를 기다리지 않고 취소를 워커에 전달해 협조적으로 멈춘다.
        let finished = AtomicBool::new(false);
        let mut keep = false;
        let outcome = thread::scope(|scope| -> Result<Value> {
            let stdin = p.stdin.clone();
            let finished = &finished;
            let child = &mut p.child;
            let stage = &upscaling;
            scope.spawn(move || {
                forward_cancel(stdin, cancel, finished);
                // ESRGAN has no cooperative stop. Allow DGL to return cleanly
                // before terminating a worker blocked inside native upscale.
                let deadline = Instant::now() + Duration::from_millis(300);
                while !finished.load(Ordering::Relaxed) {
                    if stage.load(Ordering::Relaxed) && Instant::now() >= deadline {
                        let _ = child.kill();
                        break;
                    }
                    thread::sleep(Duration::from_millis(10));
                }
            });
            let _done = Finish(finished);
            let mut line = String::new();
            loop {
                line.clear();
                if p.stdout.read_line(&mut line)? == 0 {
                    ensure!(!cancel.load(Ordering::Relaxed), "{}", crate::tr!("취소됨", "Cancelled"));
                    bail!(
                        "{}",
                        crate::tr!(
                            "CUDA 작업 프로세스 종료. DLL과 CUDA 설치를 확인하세요",
                            "CUDA worker process exited. Check the DLL and CUDA installation"
                        )
                    )
                }
                if let Some((_, body)) = line.split_once("@result ") {
                    let result: Value = serde_json::from_str(body)?;
                    if let Some(error) = result.get("error") {
                        if result.get("cancelled").and_then(Value::as_bool) == Some(true) {
                            // 취소된 워커는 계속 재사용한다.
                            keep = true;
                            bail!("{}", crate::tr!("취소됨", "Cancelled"))
                        }
                        bail!("{}", error.as_str().unwrap_or("generation failed"))
                    }
                    return Ok(result);
                }
                if let Some((_, s)) = line.split_once("@progress ") {
                    let s = s.trim();
                    if s.split_whitespace().next() == Some("upscale") {
                        upscaling.store(true, Ordering::Relaxed);
                    }
                    ensure!(update(s), "{}", crate::tr!("취소됨", "Cancelled"))
                }
            }
        });
        if outcome.is_ok() || keep {
            p.last = Instant::now();
            self.process = Some(p);
        }
        if outcome.is_err() && cancel.load(Ordering::Relaxed) {
            bail!("{}", crate::tr!("취소됨", "Cancelled"));
        }
        outcome
    }
    fn use_generation_worker(&mut self) {
        if self.background {
            self.clear();
            self.background = false;
        }
    }
    pub fn generate_text(&mut self, job: &TextJob, cancel: &AtomicBool) -> Result<String> {
        self.use_generation_worker();
        if !self.active() {
            self.spawn()?;
        }
        let mut p = self.process.take().unwrap();
        {
            let mut stdin = p.stdin.lock().unwrap_or_else(|e| e.into_inner());
            serde_json::to_writer(&mut *stdin, &json!({ "text_generation": job }))?;
            stdin.write_all(b"\n")?;
            stdin.flush()?;
        }
        // 진행 이벤트가 없어도 취소를 워커에 전달한다.
        let finished = AtomicBool::new(false);
        let mut keep = false;
        let outcome = thread::scope(|scope| -> Result<String> {
            let stdin = p.stdin.clone();
            let finished = &finished;
            scope.spawn(move || forward_cancel(stdin, cancel, finished));
            let _done = Finish(finished);
            let mut line = String::new();
            loop {
                line.clear();
                if p.stdout.read_line(&mut line)? == 0 {
                    let status = p.child.wait()?;
                    bail!(
                        "{}",
                        crate::tr!(
                            "CUDA 작업 프로세스 종료 {}. DLL과 CUDA 설치를 확인하세요",
                            "CUDA worker process exited {}. Check the DLL and CUDA installation",
                            status
                        )
                    )
                }
                if let Some((_, body)) = line.split_once("@text ") {
                    let result: Value = serde_json::from_str(body)?;
                    if let Some(error) = result.get("error") {
                        if result.get("cancelled").and_then(Value::as_bool) == Some(true) {
                            // 취소된 워커는 계속 재사용한다.
                            keep = true;
                            bail!("{}", crate::tr!("취소됨", "Cancelled"))
                        }
                        bail!("{}", error.as_str().unwrap_or("prompt enhance failed"))
                    }
                    return Ok(result["text"].as_str().unwrap_or_default().to_string());
                }
            }
        });
        if outcome.is_ok() || keep {
            p.last = Instant::now();
            self.process = Some(p);
        }
        outcome
    }
}

#[test]
fn cancel_upscale_without_progress() -> Result<()> {
    const CHILD: &str = "IW_SILENT_UPSCALE_TEST";
    if std::env::var_os(CHILD).is_some() {
        thread::sleep(Duration::from_secs(5));
        return Ok(());
    }
    let mut child = Command::new(std::env::current_exe()?)
        .arg("session::cancel_upscale_without_progress")
        .env(CHILD, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut session = Session {
        process: Some(Process {
            stdin: Arc::new(Mutex::new(child.stdin.take().unwrap())),
            stdout: BufReader::new(child.stdout.take().unwrap()),
            child,
            last: Instant::now(),
        }),
        ..Default::default()
    };
    let cancel = AtomicBool::new(false);
    let start = Instant::now();
    let error = thread::scope(|scope| {
        scope.spawn(|| {
            thread::sleep(Duration::from_millis(100));
            cancel.store(true, Ordering::Relaxed);
        });
        session.image_request(&json!({}), true, &cancel, |_| true).unwrap_err()
    });
    assert_eq!(error.to_string(), crate::tr!("취소됨", "Cancelled"));
    assert!(start.elapsed() < Duration::from_secs(3));
    assert!(!session.active());
    Ok(())
}

#[test]
fn background_worker_uses_selected_cuda_first() -> Result<()> {
    let mut session = Session { background: true, ..Default::default() };
    for cuda in [PathBuf::new(), PathBuf::from(r"D:\Custom CUDA\bin")] {
        session.set_cuda(cuda.clone());
        let command = session.worker_command()?;
        let paths = command.get_envs().find(|(k, _)| *k == "PATH").unwrap().1.unwrap();
        let expected = if cuda.as_os_str().is_empty() { PathBuf::from(DEFAULT_CUDA) } else { cuda };
        assert_eq!(std::env::split_paths(paths).next(), Some(expected));
    }
    Ok(())
}

#[test]
#[ignore = "requires release GUI, CUDA 13 and RMBG_DIR"]
fn background_worker_switches_cuda() -> Result<()> {
    let mut session = Session::default();
    let dir = PathBuf::from(std::env::var_os("RMBG_DIR").unwrap());
    let tmp = tempfile::tempdir()?;
    let stop = AtomicBool::new(false);
    for (cuda, model, name) in [
        (PathBuf::new(), "Rmbg", "1RMBG2_model.onnx"),
        (PathBuf::from(std::env::var_os("IW_TEST_CUDA").unwrap()), "BiRefNet", "BiRefNet_model.onnx"),
    ] {
        session.set_cuda(cuda);
        assert!(!session.active());
        for i in 0..2 {
            let output = tmp.path().join(format!("{model}-{i}.png"));
            let job = json!({"input": std::path::absolute("app.png")?, "output":output,
                "model":model,"path":dir.join(name),"from_result":false,"replace_input":false});
            let start = Instant::now();
            session.remove_background(&job, &stop)?;
            eprintln!("{model} worker {} {:?}", session.process.as_ref().unwrap().child.id(), start.elapsed());
            assert!(image::open(output)?.color().has_alpha());
        }
    }
    Ok(())
}
