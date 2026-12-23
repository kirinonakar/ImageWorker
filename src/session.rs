use crate::*;
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Write},
    os::windows::process::CommandExt,
    process::{Child, ChildStdout, Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
pub const IDLE: Duration = Duration::from_secs(600);
pub const DEFAULT_CUDA: &str =
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64";
pub fn worker() -> Result<()> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let mut engine = engine::Engine::new()?;
    while let Ok(line) = rx.recv_timeout(IDLE) {
        let value: Value = serde_json::from_str(&line)?;
        if let Some(text_job) = value.get("text_generation") {
            let job: TextJob = serde_json::from_value(text_job.clone())?;
            let start = Instant::now();
            let result = match engine.generate_text(&job) {
                Ok(text) => json!({"text": text, "seconds": start.elapsed().as_secs_f64()}),
                Err(e) => json!({"error": format!("{e:#}")}),
            };
            println!("@text {result}");
            std::io::stdout().flush()?;
            continue;
        }
        if let Some(job) = value.get("upscale_job") {
            let job: UpscaleJob = serde_json::from_value(job.clone())?;
            let start = Instant::now();
            let result = match engine.upscale(&job) {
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
            if result.get("error").is_some() {
                break;
            }
            continue;
        }
        let j: Job = serde_json::from_value(value)?;
        let start = Instant::now();
        let result = match engine.run(&j) {
            Ok(mut info) => {
                info["path"] = json!(j.output);
                info["seed"] = j.settings.seed.into();
                info["seconds"] = start.elapsed().as_secs_f64().into();
                info["pid"] = std::process::id().into();
                info
            }
            Err(e) => json!({"error":format!("{e:#}")}),
        };
        println!("@result {result}");
        std::io::stdout().flush()?;
        if result.get("error").is_some() {
            break;
        }
    }
    Ok(())
}
struct Process {
    child: Child,
    stdout: BufReader<ChildStdout>,
    last: Instant,
}
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
#[derive(Default)]
pub struct Session {
    process: Option<Process>,
    cuda: PathBuf,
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
    fn spawn(&mut self) -> Result<()> {
        let exe = std::env::current_exe()?.with_file_name("iw.exe");
        let cuda = if self.cuda.as_os_str().is_empty() {
            PathBuf::from(DEFAULT_CUDA)
        } else {
            self.cuda.clone()
        };
        let mut paths = vec![cuda];
        paths.extend(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        ));
        let mut child = Command::new(exe)
            .arg("worker")
            .env("PATH", std::env::join_paths(paths)?)
            .creation_flags(0x08000000)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let stdout = BufReader::new(child.stdout.take().unwrap());
        self.process = Some(Process {
            child,
            stdout,
            last: Instant::now(),
        });
        Ok(())
    }
    pub fn run(&mut self, job: &Job, mut update: impl FnMut(&str) -> bool) -> Result<Value> {
        job.validate()?;
        ensure!(
            !job.model.video() || media::ffmpeg_available(),
            "FFmpeg가 PATH에 필요합니다. 영상 생성을 시작하기 전에 설치를 확인하세요"
        );
        if !self.active() {
            self.spawn()?;
        }
        let mut p = self.process.take().unwrap();
        let stdin = p.child.stdin.as_mut().unwrap();
        serde_json::to_writer(&mut *stdin, job)?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;
        let mut line = String::new();
        loop {
            line.clear();
            if p.stdout.read_line(&mut line)? == 0 {
                let status = p.child.wait()?;
                bail!("CUDA 작업 프로세스 종료 {status}. DLL과 CUDA 설치를 확인하세요")
            }
            if let Some((_, body)) = line.split_once("@result ") {
                let result: Value = serde_json::from_str(body)?;
                if let Some(error) = result.get("error") {
                    bail!("{}", error.as_str().unwrap_or("generation failed"))
                }
                p.last = Instant::now();
                self.process = Some(p);
                return Ok(result);
            }
            if let Some((_, s)) = line.split_once("@progress ") {
                ensure!(update(s.trim()), "취소됨")
            }
        }
    }
    pub fn upscale(&mut self, job: &UpscaleJob, mut update: impl FnMut(&str) -> bool) -> Result<Value> {
        job.validate()?;
        if !self.active() {
            self.spawn()?;
        }
        let mut p = self.process.take().unwrap();
        let stdin = p.child.stdin.as_mut().unwrap();
        serde_json::to_writer(&mut *stdin, &json!({ "upscale_job": job }))?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;
        let mut line = String::new();
        loop {
            line.clear();
            if p.stdout.read_line(&mut line)? == 0 {
                let status = p.child.wait()?;
                bail!("CUDA 작업 프로세스 종료 {status}. DLL과 CUDA 설치를 확인하세요")
            }
            if let Some((_, body)) = line.split_once("@result ") {
                let result: Value = serde_json::from_str(body)?;
                if let Some(error) = result.get("error") {
                    bail!("{}", error.as_str().unwrap_or("upscale failed"))
                }
                p.last = Instant::now();
                self.process = Some(p);
                return Ok(result);
            }
            if let Some((_, s)) = line.split_once("@progress ") {
                ensure!(update(s.trim()), "취소됨")
            }
        }
    }
    pub fn generate_text(&mut self, job: &TextJob) -> Result<String> {
        if !self.active() {
            self.spawn()?;
        }
        let mut p = self.process.take().unwrap();
        let stdin = p.child.stdin.as_mut().unwrap();
        serde_json::to_writer(&mut *stdin, &json!({ "text_generation": job }))?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;
        let mut line = String::new();
        loop {
            line.clear();
            if p.stdout.read_line(&mut line)? == 0 {
                let status = p.child.wait()?;
                bail!("CUDA 작업 프로세스 종료 {status}. DLL과 CUDA 설치를 확인하세요")
            }
            if let Some((_, body)) = line.split_once("@text ") {
                let result: Value = serde_json::from_str(body)?;
                if let Some(error) = result.get("error") {
                    bail!("{}", error.as_str().unwrap_or("prompt enhance failed"))
                }
                p.last = Instant::now();
                self.process = Some(p);
                return Ok(result["text"].as_str().unwrap_or_default().to_string());
            }
        }
    }
}
