use crate::{Config, session, t};
use anyhow::{Result, bail, ensure};
use std::{
    os::windows::process::CommandExt,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

fn probe(command: &mut Command) -> Result<()> {
    let mut child = command
        .creation_flags(0x08000000)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            ensure!(status.success(), "{status}");
            return Ok(());
        }
        if start.elapsed() > Duration::from_secs(10) {
            let _ = child.kill();
            let _ = child.wait();
            bail!("timeout");
        }
        std::thread::sleep(Duration::from_millis(30));
    }
}

pub fn report(cfg: &Config) -> String {
    report_with_config(cfg, None)
}

pub fn report_with_config(cfg: &Config, error: Option<&anyhow::Error>) -> String {
    let mut lines = Vec::new();
    let mut check = |ok: bool, detail: String| {
        lines.push(format!(
            "[{}]  {detail}",
            if ok {
                "OK"
            } else {
                t("확인 필요", "CHECK")
            }
        ));
    };
    if let Some(error) = error {
        check(false, format!("{} · {error:#} ({})", crate::home().join("settings.json").display(),
            t("기본 설정으로 진단", "diagnosing with defaults")));
    }
    if let Ok(exe) = std::env::current_exe() {
        for file in ["iw.exe", "stable-diffusion.dll", "tokenizer_qwen3.5.json"] {
            let path = exe.with_file_name(file);
            check(path.is_file(), path.display().to_string());
        }
    }
    let output = cfg.output_dir();
    check(
        output.is_dir(),
        format!("{} · {}", t("출력 폴더", "Output folder"), output.display()),
    );
    let dirs = crate::cuda::runtime_dirs(&cfg.cuda);
    let cuda = &dirs[0];
    match crate::sysmon::available_vram() {
        Some(bytes) => check(
            true,
            format!(
                "GPU 0 · {:.2} GiB {}",
                bytes as f64 / 1073741824.,
                t("VRAM 사용 가능", "VRAM free")
            ),
        ),
        None => check(
            false,
            t(
                "NVIDIA GPU 정보 없음 · 드라이버와 NVML 확인",
                "GPU unavailable · check NVIDIA driver and NVML",
            )
            .into(),
        ),
    }
    let mut worker = session::Session::default();
    worker.set_cuda(cfg.cuda.clone());
    // EOF on stdin makes the real worker exit immediately after resolving the DLL symbols.
    let result = worker.worker_command().and_then(|mut cmd| probe(&mut cmd));
    let detail = match &result {
        Ok(()) => t("워커 DLL 로드 성공", "Worker DLL loaded").to_owned(),
        Err(e) => format!(
            "{} ({e})",
            t(
                "CUDA 13 / MSVC 런타임과 DLL 버전 확인",
                "Check CUDA 13 / MSVC runtime and DLL version"
            )
        ),
    };
    check(
        result.is_ok(),
        format!("{detail} · {} + PATH", cuda.display()),
    );
    let cudnn = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.to_owned()))
        .into_iter()
        .chain(dirs)
        .map(|dir| dir.join("cudnn64_9.dll"))
        .find(|path| path.is_file());
    match cudnn {
        Some(path) => check(true, format!("cuDNN · {}", path.display())),
        None => check(false, format!("cuDNN · cudnn64_9.dll {}", t("찾을 수 없음", "not found"))),
    }
    for tool in ["ffmpeg", "ffprobe"] {
        let result = probe(Command::new(tool).arg("-version"));
        let note = result
            .err()
            .map(|e| format!(" · {} ({e})", t("PATH 확인", "Check PATH")))
            .unwrap_or_default();
        check(note.is_empty(), format!("{tool}{note}"));
    }
    match cfg.catalog() {
        Err(e) => check(false, format!("{} · {e:#}", cfg.root.display())),
        Ok(cat) => {
            let missing: Vec<_> = cat
                .models
                .iter()
                .filter_map(|m| {
                    let n = cfg.missing_count(&cat, &m.id);
                    (n > 0).then(|| format!("{} ({n})", m.id))
                })
                .collect();
            let ready = cat.models.len() - missing.len();
            check(
                ready > 0,
                format!(
                    "{} · {ready}/{} {}",
                    cfg.root.display(),
                    cat.models.len(),
                    t("모델 준비됨", "models ready")
                ),
            );
            if cat.models.is_empty() {
                check(
                    false,
                    t(
                        "모델 폴더와 하위 폴더 구성을 확인하세요",
                        "Check Model Folder and its subfolders",
                    )
                    .into(),
                );
            }
            if !missing.is_empty() {
                check(
                    false,
                    format!(
                        "{} · {}",
                        t(
                            "모델 설정에서 누락 파일 확인",
                            "Missing files in Model settings"
                        ),
                        missing.join(", ")
                    ),
                );
            }
        }
    }
    lines.join("\n")
}
