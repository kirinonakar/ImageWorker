use super::*;
use anyhow::bail;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    os::windows::process::CommandExt,
    path::Path,
    process::{Command as Process, Stdio},
};

const BASE: &str = "https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF/resolve/5932d05392420b67c1dac144d74212c442f0079e";
const SOURCES: [(&str, &str, &str); 3] = [
    (
        "GGUF Q8_0",
        film::VSR_MODEL,
        "c89c35dfcf858cd72c494adad7561a456b1641681b628f7c85ebf1e9f180ea75",
    ),
    (
        "VAE",
        "vae/diffusion_pytorch_model.safetensors",
        "76460024619d6be1618bea3d676b0164f597106f0a518cae306f71b66433266e",
    ),
    (
        "Latent upscaler",
        "latent_upscaler/diffusion_pytorch_model.safetensors",
        "ee43faf02cda418cf368a9c391e27f90045b440d16088ad0c3d1a04b763dcd91",
    ),
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Package {
    Vsr,
    Vfi,
    Background,
    Upscalers,
}

#[derive(Clone)]
pub(super) struct Weight {
    pub(super) key: String,
    variant: bool,
    title: &'static str,
    path: PathBuf,
    size: u64,
    url: Option<String>,
    hash: &'static str,
}

impl Weight {
    fn inactive(&self, (model, flow): (film::Vfi, film::FlowFormer)) -> bool {
        match self.key.as_str() {
            film::FILM_FILE => model != film::Vfi::Film,
            film::GIMM_FILE => model != film::Vfi::Gimm,
            film::SINTEL_FILE => model != film::Vfi::Gimm || flow != film::FlowFormer::Sintel,
            _ => false,
        }
    }
}

impl Package {
    pub(super) const ALL: [Self; 4] = [Self::Vsr, Self::Vfi, Self::Background, Self::Upscalers];

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Vsr => "Kandinsky VSR 2×",
            Self::Vfi => "VFI",
            Self::Background => "Background Removal",
            Self::Upscalers => t("업스케일 모델", "Upscale models"),
        }
    }

    pub(super) fn files(self, cfg: &Config) -> Vec<Weight> {
        const FILM_URL: &str = "https://github.com/dajes/frame-interpolation-pytorch/releases/download/v1.0.0/film_net_fp32.pt";
        let mut files: Vec<Weight> = match self {
            Self::Upscalers => Vec::new(),
            Self::Vsr => film::VSR_FILES
                .into_iter()
                .zip(SOURCES)
                .map(|((folder, name, size), (title, remote, hash))| Weight {
                    variant: false,
                    title,
                    key: film::vsr_key(folder, name),
                    path: cfg.package_path(&film::vsr_key(folder, name)),
                    size,
                    url: Some(format!("{BASE}/{remote}")),
                    hash,
                })
                .collect(),
            Self::Background => background::ModelKind::ALL.into_iter().map(|(kind, title)| {
                use background::ModelKind;
                let (size, hash) = match kind {
                    ModelKind::Fp8 => (8_131_690_763, "f0e2fbe70aa0438683d2d8ac02a49d482de53a90bea1df6cbc2102db08eb55fd"),
                    ModelKind::Nvfp4 => (5_832_788_658, "1af852b7f96f3bbe19b3a2e5655275a4fdadf837352e734b0662bec168115094"),
                    ModelKind::Int8 => (8_408_562_474, "bc29b9a87ed378596c5ca5bc0c5bdfaa8aabc8415d33f3c767f9a3cbd9fd566d"),
                    ModelKind::Rmbg => (884_878_856, "566ed80c3d95f87ada6864d4cbe2290a1c5eb1c7bb0b123e984f60f76b02c3a7"),
                    ModelKind::BiRefNet => (885_082_437, "11341a6a1c12646627e8d28da025bfec8aad027929d377cbe8fd4759636cc77c"),
                };
                Weight { variant: kind.diffusion(), title, key: kind.key(), path: cfg.package_path(&kind.key()), size, hash, url: None }
            }).chain([
                Weight { variant: false, title: "RMBG 3.0 · Qwen3-VL 4B", key: background::ENCODER.into(), path: cfg.package_path(background::ENCODER),
                    size: 4_858_559_240, hash: "32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c", url: None },
                Weight { variant: false, title: "RMBG 3.0 · FLUX.2 VAE", key: background::VAE.into(), path: cfg.package_path(background::VAE),
                    size: 336_213_556, hash: "d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5", url: None },
            ]).collect(),
            Self::Vfi => vec![Weight {
                variant: false,
                title: "FILM",
                key: film::FILM_FILE.into(),
                path: cfg.package_path(film::FILM_FILE),
                size: film::FILM_BYTES,
                url: Some(FILM_URL.into()),
                hash: film::FILM_SHA256,
            }, Weight {
                variant: false,
                title: "GIMM-F FP32",
                key: film::GIMM_FILE.into(),
                path: cfg.package_path(film::GIMM_FILE),
                size: film::GIMM_BYTES,
                url: None,
                hash: film::GIMM_SHA256,
            }, Weight {
                variant: false,
                title: "GIMM · FlowFormer Sintel FP32",
                key: film::SINTEL_FILE.into(),
                path: cfg.package_path(film::SINTEL_FILE),
                size: film::SINTEL_BYTES,
                url: None,
                hash: film::SINTEL_SHA256,
            }],
        };
        for file in &mut files {
            if cfg.package_files.contains_key(&file.key) {
                file.url = None;
            }
        }
        files
    }
}

#[derive(Default)]
pub(super) struct Install {
    root: PathBuf,
    stop: Option<Arc<AtomicBool>>,
    message: String,
    bad: Vec<bool>,
}

fn transfer(
    mut input: impl Read,
    mut output: impl Write,
    size: u64,
    hash: &str,
    stop: &AtomicBool,
    mut progress: impl FnMut(u64),
) -> Result<bool> {
    let mut buf = vec![0; 1024 * 1024];
    let mut digest = Sha256::new();
    let mut count = 0;
    let mut last = Instant::now();
    loop {
        ensure!(
            !stop.load(Ordering::Relaxed),
            "{}",
            t("취소됨", "Cancelled")
        );
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        count += n as u64;
        if count > size {
            return Ok(false);
        }
        digest.update(&buf[..n]);
        output.write_all(&buf[..n])?;
        if last.elapsed() >= Duration::from_millis(150) {
            progress(count);
            last = Instant::now();
        }
    }
    Ok(count == size
        && digest
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
            == hash)
}

fn download(
    path: &Path,
    url: &str,
    size: u64,
    hash: &str,
    stop: &AtomicBool,
    mut progress: impl FnMut(bool, u64),
) -> Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    let mut name = path.as_os_str().to_owned();
    name.push(".part");
    let part = PathBuf::from(name);
    let mut offset = match fs::metadata(&part) {
        Ok(meta) => meta.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
        Err(e) => return Err(e.into()),
    };
    if offset > size {
        fs::remove_file(&part)?;
        offset = 0;
    }
    while offset < size {
        ensure!(!stop.load(Ordering::Relaxed), "{}", t("취소됨", "Cancelled"));
        progress(false, offset);
        let mut child = Process::new("curl.exe")
            .creation_flags(0x08000000)
            .args([
                "-q", "-fsSL", "--proto", "=https", "--connect-timeout", "20",
                "--speed-limit", "1", "--speed-time", "30", "--max-filesize",
            ])
            .arg(size.to_string())
            .args(["-C", "-", "-o"])
            .arg(&part)
            .arg(url)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .context("curl.exe")?;
        while child.try_wait()?.is_none() {
            if stop.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                bail!("{}", t("취소됨", "Cancelled"));
            }
            if let Ok(meta) = part.metadata() {
                progress(false, meta.len().min(size));
            }
            thread::sleep(Duration::from_millis(150));
        }
        let out = child.wait_with_output()?;
        // A server without range support needs one fresh request.
        if offset > 0 && out.status.code() == Some(33) {
            fs::remove_file(&part)?;
            offset = 0;
            continue;
        }
        ensure!(out.status.success(), "curl {} {}", out.status, String::from_utf8_lossy(&out.stderr));
        break;
    }

    progress(true, 0);
    let file = File::options().read(true).write(true).open(&part)?;
    if !transfer(&file, std::io::sink(), size, hash, stop, |n| progress(true, n))? {
        let incomplete = file.metadata()?.len() < size;
        drop(file);
        if !incomplete {
            fs::remove_file(&part)?;
        }
        bail!("{}", t("크기 또는 SHA-256 불일치", "Size or SHA-256 mismatch"));
    }
    file.sync_all()?;
    drop(file);
    ensure!(!stop.load(Ordering::Relaxed), "{}", t("취소됨", "Cancelled"));
    fs::rename(part, path)?;
    Ok(())
}

fn missing_count(files: &[Weight], model: (film::Vfi, film::FlowFormer), mut missing: impl FnMut(usize, &Weight) -> bool) -> usize {
    let mut count = 0;
    let mut needs_variant = None;
    for (i, file) in files.iter().enumerate() {
        let absent = !file.inactive(model) && missing(i, file);
        if file.variant {
            *needs_variant.get_or_insert(true) &= absent;
        } else {
            count += usize::from(absent);
        }
    }
    count + usize::from(needs_variant.unwrap_or(false))
}

fn run(
    root: &Path,
    files: &[Weight],
    install: bool,
    model: (film::Vfi, film::FlowFormer),
    stop: &AtomicBool,
    mut report: impl FnMut(String, &[bool]),
) -> Result<String> {
    ensure!(
        root.is_dir(),
        "{}",
        t("모델 폴더를 확인하세요", "Check the model folder")
    );
    let mut bad = vec![false; files.len()];
    for (i, file) in files.iter().enumerate() {
        let path = &file.path;
        let (title, size, hash) = (file.title, file.size, file.hash);
        let status = |action: &str, n: u64| {
            format!(
                "{}/{} · {title} · {action} {}%",
                i + 1,
                files.len(),
                n * 100 / size
            )
        };
        ensure!(
            !stop.load(Ordering::Relaxed),
            "{}",
            t("취소됨", "Cancelled")
        );
        if path
            .metadata()
            .is_ok_and(|m| m.is_file() && m.len() == size)
        {
            let check = t("검증 중", "Verifying");
            report(status(check, 0), &bad);
            if transfer(File::open(path)?, std::io::sink(), size, hash, stop, |n| {
                report(status(check, n), &bad)
            })? {
                continue;
            }
        }
        bad[i] = true;
        report(status(t("확인 필요", "Needs attention"), 0), &bad);
        if let Some(url) = file.url.as_deref().filter(|_| install) {
            let action = t("다운로드 중", "Downloading");
            report(status(action, 0), &bad);
            download(path, url, size, hash, stop, |verifying, n| {
                let label = if verifying { t("검증 중", "Verifying") } else { action };
                report(status(label, n), &bad)
            })
            .context(title)?;
            bad[i] = false;
            report(status(action, size), &bad);
        }
    }
    Ok(if missing_count(files, model, |i, _| bad[i]) > 0 {
        t(
            "누락되거나 손상된 파일이 있습니다",
            "Missing or damaged files",
        )
    } else {
        t(
            "설치 완료 · SHA-256 검증 통과",
            "Installed · SHA-256 verified",
        )
    }
    .into())
}

impl Install {
    fn state(&self, root: &Path, i: usize, path: &Path, size: u64) -> Option<&'static str> {
        match path.metadata() {
            Ok(m)
                if m.is_file()
                    && m.len() == size
                    && !(self.root == root && self.bad.get(i) == Some(&true)) =>
            {
                None
            }
            Ok(_) => Some(t("손상", "Damaged")),
            Err(_) => Some(t("누락", "Missing")),
        }
    }

    pub(super) fn missing(&self, cfg: &Config, files: &[Weight]) -> usize {
        missing_count(files, (cfg.vfi_model, cfg.gimm_flowformer), |i, f| self.state(&cfg.root, i, &f.path, f.size).is_some())
    }
}

impl Studio {
    pub(super) fn vsr_ready(&self) -> bool {
        let root = &self.cfg.root;
        film::VSR_FILES
            .iter()
            .enumerate()
            .all(|(i, (folder, name, size))| {
                self.video_installs[Package::Vsr as usize]
                    .state(root, i, &self.cfg.package_path(&film::vsr_key(folder, name)), *size)
                    .is_none()
            })
    }

    fn start_install(&mut self, package: Package, install: bool, cx: &mut Context<Self>) {
        let index = package as usize;
        if self.video_installs[index].stop.is_some() {
            return;
        }
        let root = self.cfg.root.clone();
        let stop = Arc::new(AtomicBool::new(false));
        self.video_installs[index] = Install {
            root: root.clone(),
            stop: Some(stop.clone()),
            ..Default::default()
        };
        let (tx, rx) = async_channel::unbounded();
        let files = package.files(&self.cfg);
        let model = (self.cfg.vfi_model, self.cfg.gimm_flowformer);
        thread::spawn(move || {
            let mut bad = Vec::new();
            let result = run(&root, &files, install, model, &stop, |msg, flags| {
                bad = flags.to_vec();
                if tx.send_blocking((msg, bad.clone())).is_err() {
                    stop.store(true, Ordering::Relaxed);
                }
            });
            let _ = tx.send_blocking((result.unwrap_or_else(|e| format!("{e:#}")), bad));
        });
        cx.spawn(async move |this, cx| {
            while let Ok((msg, bad)) = rx.recv().await {
                if this
                    .update(cx, |s, cx| {
                        s.video_installs[index].message = msg;
                        s.video_installs[index].bad = bad;
                        cx.notify();
                    })
                    .is_err()
                {
                    return;
                }
            }
            let _ = this.update(cx, |s, cx| {
                s.video_installs[index].stop = None;
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    pub(super) fn video_form(
        &self,
        package: Package,
        files: &[Weight],
        overrides: &BTreeMap<String, String>,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let job = &self.video_installs[package as usize];
        let root = &self.cfg.root;
        let pending = files.iter().any(|f| overrides.get(&f.key) != self.cfg.package_files.get(&f.key));
        let same = !pending && job.root == *root;
        let mut panel = column()
            .id("video-form")
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_y_scroll()
            .child(
                div()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(package.name()),
            );
        panel = panel.child(label(t(
            "파일명을 눌러 모델 폴더에서 선택하세요. 자동을 누르면 기본 경로로 돌아갑니다.",
            "Click a filename to choose a file in the model folder. Auto restores default lookup.",
        )));
        if package == Package::Vfi {
            use film::{FlowFormer, Vfi};
            let ready = |model, flow| {
                !pending && job.stop.is_none() && files.iter().enumerate().all(|(i, f)| {
                    f.inactive((model, flow)) || job.state(root, i, &f.path, f.size).is_none()
                })
            };
            let mut choices = row().flex_none();
            for model in [Vfi::Film, Vfi::Gimm] {
                let choice = button(model.key(), model.name(), self.cfg.vfi_model == model).w(px(150.));
                let flow = if model == Vfi::Gimm && !ready(model, self.cfg.gimm_flowformer) {
                    FlowFormer::Embedded
                } else {
                    self.cfg.gimm_flowformer
                };
                choices = if ready(model, flow) {
                    choices.child(choice.on_click(cx.listener(move |s, _, _, cx| {
                        s.cfg.vfi_model = model;
                        s.cfg.gimm_flowformer = flow;
                        s.video_installs[Package::Vfi as usize].message.clear();
                        s.schedule_save(cx);
                        cx.notify();
                    })))
                } else {
                    choices.child(choice.opacity(0.5).cursor_default())
                };
            }
            panel = panel
                .child(label(t("프레임 보간에 사용할 모델 · 자동 저장", "Interpolation model · Saved automatically")))
                .child(choices);
            if self.cfg.vfi_model == Vfi::Gimm {
                let mut sources = row().flex_none().flex_wrap();
                for (id, flow, title) in [
                    ("flow-embedded", FlowFormer::Embedded, t("내장", "Embedded")),
                    ("flow-sintel", FlowFormer::Sintel, t("외장 (Sintel)", "External (Sintel)")),
                ] {
                    let choice = button(id, title, self.cfg.gimm_flowformer == flow).w(px(150.));
                    sources = if ready(Vfi::Gimm, flow) {
                        sources.child(choice.on_click(cx.listener(move |s, _, _, cx| {
                            s.cfg.gimm_flowformer = flow;
                            s.video_installs[Package::Vfi as usize].message.clear();
                            s.schedule_save(cx);
                            cx.notify();
                        })))
                    } else {
                        sources.child(choice.opacity(0.5).cursor_default())
                    };
                }
                panel = panel.child(label("FlowFormer")).child(sources);
                let mut rates = row().flex_none();
                for rate in [film::GimmRate::Double, film::GimmRate::Fps60] {
                    rates = rates.child(
                        button(rate.label(), rate.label(), self.cfg.gimm_rate == rate)
                            .w(px(150.))
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.cfg.gimm_rate = rate;
                                s.schedule_save(cx);
                                cx.notify();
                            })),
                    );
                }
                panel = panel.child(label(t("출력 프레임 레이트", "Output frame rate"))).child(rates);
            }
        }
        if package == Package::Background {
            use background::ModelKind;
            let selected = ModelKind::selected(&self.cfg);
            let mut choices = row().flex_none().flex_wrap();
            for (kind, name) in ModelKind::ALL {
                let choice = button(kind.file(), name, selected == Some(kind)).w(px(if kind == ModelKind::Int8 { 195. } else { 150. }));
                choices = if self.cfg.package_path(&kind.key()).is_file() {
                    choices.child(choice.on_click(cx.listener(move |s, _, _, cx| {
                        s.cfg.background_model = kind.file().into();
                        s.schedule_save(cx);
                        cx.notify();
                    })))
                } else {
                    choices.child(choice.opacity(0.5).cursor_default())
                };
            }
            panel = panel
                .child(label(t("배경 제거에 사용할 모델 · 자동 저장", "Active model · Saved automatically")))
                .child(choices);
        }
        let has_variant = files.iter().enumerate().any(|(i, f)| {
            f.variant && job.state(root, i, &f.path, f.size).is_none()
        });
        let mut needed = 0;
        for (i, file) in files.iter().enumerate() {
            let state = job.state(root, i, &file.path, file.size);
            let optional = (file.inactive((self.cfg.vfi_model, self.cfg.gimm_flowformer)) || (file.variant && has_variant)) && !file.path.exists();
            if state.is_some() && file.url.is_some() {
                needed += file.size;
            }
            let key = file.key.clone();
            let reset = key.clone();
            let custom = overrides.contains_key(&key);
            let relative = file.path.strip_prefix(root).unwrap_or(&file.path);
            panel = panel.child(
                column()
                    .flex_none()
                    .gap(px(3.))
                    .child(
                        label(format!(
                            "{} · {:.2} GB · {}",
                            file.title,
                            file.size as f64 / 1e9,
                            if optional { t("선택", "Optional") } else { state.unwrap_or(t("설치됨", "Installed")) }
                        ))
                        .when(!optional && state.is_some(), |l| l.text_color(rgb(0xffb66b))),
                    )
                    .child(
                        row().child(row()
                            .id(("package-file", i))
                            .flex_1()
                            .min_w_0()
                            .when(job.stop.is_none(), |d| d.cursor_pointer()
                                .hover(|d| d.bg(rgb(0x354455)))
                                .on_click(cx.listener(move |s, _, _, cx| s.pick_component(key.clone(), cx))))
                            .rounded(px(7.))
                            .p(px(8.))
                            .bg(rgb(0x293240))
                            .when(!optional, |r| r.child(model_files::availability(state.is_none())))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .text_size(px(13.))
                                    .child(relative.display().to_string()),
                            )
                            .child(label("…").text_color(rgb(ACCENT))))
                        .child(button(("package-auto", i), t("자동", "Auto"), custom)
                            .when(job.stop.is_none(), |d| d.on_click(cx.listener(move |s, _, _, cx| {
                                s.set_package_file(package, &reset, None, cx);
                            })))),
                    ),
            );
        }
        if same || job.stop.is_some() {
            panel = panel.child(label(job.message.clone()).text_color(rgb(ACCENT)));
        }
        if let Some(stop) = job.stop.clone() {
            return panel.child(
                row().child(
                    button("video-stop", t("취소", "Cancel"), false)
                        .on_click(move |_, _, _| stop.store(true, Ordering::Relaxed)),
                ),
            );
        }
        if pending {
            return panel.child(label(t("파일 변경됨 · 저장 후 검증할 수 있습니다", "Files changed · Save before verifying")).text_color(rgb(ACCENT)));
        }
        let can_download = needed > 0;
        panel
            .when(package == Package::Vfi, |p| {
                p.child(label(t("외장 모드에서만 FlowFormer Sintel 파일이 필요합니다.",
                    "Only external mode requires the FlowFormer Sintel file.")))
            })
            .when(package == Package::Background, |p| {
                p.child(label(t("RMBG 3.0은 한 가지 버전과 Qwen3-VL 4B, FLUX.2 VAE가 필요합니다.",
                    "RMBG 3.0 requires one variant, Qwen3-VL 4B and FLUX.2 VAE.")))
            })
            .child(
                row()
                    .flex_wrap()
                    .flex_none()
                    .child(
                        button(
                            "video-check",
                            t("설치 확인 (SHA-256)", "Verify (SHA-256)"),
                            false,
                        )
                        .on_click(
                            cx.listener(move |s, _, _, cx| s.start_install(package, false, cx)),
                        ),
                    )
                    .when(can_download, |r| {
                        r.child(
                            button(
                                "video-download",
                                format!(
                                    "{} · {:.2} GB",
                                    t("다운로드 및 복구", "Download and repair"),
                                    needed as f64 / 1e9
                                ),
                                true,
                            )
                            .on_click(
                                cx.listener(move |s, _, _, cx| s.start_install(package, true, cx)),
                            ),
                        )
                    }),
            )
            .when(can_download, |p| {
                p.child(label(t(
                    "정상 파일은 유지하며 손상된 파일은 새 파일로 교체합니다.",
                    "Valid files are kept. Damaged files will be replaced.",
                )))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::{AtomicBool, Package, Result, download, fs, missing_count, run, transfer};

    #[test]
    fn explicit_weights_and_automatic_discovery() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut cfg = super::Config { root: dir.path().into(), ..Default::default() };
        let film = dir.path().join("film_net_fp32.pt");
        std::fs::write(&film, [])?;
        assert_eq!(Package::Vfi.files(&cfg)[0].path, film);
        for package in [Package::Vsr, Package::Vfi, Package::Background] {
            let defaults = package.files(&cfg);
            for (i, file) in defaults.iter().enumerate() {
                let value = format!("custom/{i}");
                cfg.package_files.insert(file.key.clone(), value.clone());
                let files = package.files(&cfg);
                assert_eq!(files[i].path, dir.path().join(value));
                assert!(files[i].url.is_none());
                cfg.package_files.remove(&file.key);
                assert_eq!(package.files(&cfg)[i].path, file.path);
            }
        }
        Ok(())
    }

    #[test]
    fn vfi_checks_weights_for_the_selected_flow_source() {
        use super::film::{FlowFormer, Vfi, FILM_FILE, GIMM_FILE, SINTEL_FILE};
        let files = Package::Vfi.files(&super::Config::default());
        assert_eq!(files.len(), 3);
        let missing = |model, available: &[&str]| {
            missing_count(&files, (model, FlowFormer::Sintel), |_, f| !available.contains(&f.key.as_str()))
        };
        assert_eq!(missing(Vfi::Film, &[FILM_FILE]), 0);
        assert_eq!(missing(Vfi::Film, &[GIMM_FILE, SINTEL_FILE]), 1);
        assert_eq!(missing(Vfi::Gimm, &[FILM_FILE]), 2);
        assert_eq!(missing(Vfi::Gimm, &[FILM_FILE, GIMM_FILE]), 1);
        assert_eq!(missing(Vfi::Gimm, &[SINTEL_FILE]), 1);
        assert_eq!(missing(Vfi::Gimm, &[GIMM_FILE, SINTEL_FILE]), 0);
        let embedded = (Vfi::Gimm, FlowFormer::Embedded);
        assert_eq!(missing_count(&files, embedded, |_, f| f.key != GIMM_FILE), 0);
        assert_eq!(missing_count(&files, embedded, |_, f| f.key == GIMM_FILE), 1);
    }

    #[test]
    fn one_rmbg3_variant_satisfies_the_group() {
        let files = Package::Background.files(&super::Config::default());
        let variants: Vec<_> = files.iter().filter(|f| f.variant).collect();
        assert_eq!(variants.len(), 3);
        assert_eq!(missing_count(&files, Default::default(), |_, f| f.variant), 1);
        for installed in variants {
            assert_eq!(missing_count(&files, Default::default(), |_, f| {
                f.variant && f.path != installed.path
            }), 0);
        }
        assert_eq!(missing_count(&files, Default::default(), |_, f| !f.variant), 4);
    }

    #[test]
    fn verify_completed_part_before_replacing_weights() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.gguf");
        let part = dir.path().join("model.gguf.part");
        let hash = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let install = |stop| download(&path, "", 3, hash, &AtomicBool::new(stop), |_, _| {});
        fs::write(&path, "old")?;
        fs::write(&part, "ab")?;
        assert!(install(true).is_err());
        assert_eq!(fs::read(&part)?, b"ab");
        fs::write(&part, "xyz")?;
        assert!(install(false).is_err());
        assert_eq!(fs::read(&path)?, b"old");
        assert!(!part.exists());
        fs::write(&part, "abc")?;
        install(false)?;
        assert_eq!(fs::read(&path)?, b"abc");
        assert!(!part.exists());
        Ok(())
    }

    #[test]
    fn missing_files_and_corruption() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut bad = Vec::new();
        run(
            dir.path(),
            &Package::Vsr.files(&super::Config { root: dir.path().into(), ..Default::default() }),
            false,
            Default::default(),
            &AtomicBool::new(false),
            |_, flags| bad = flags.to_vec(),
        )?;
        assert_eq!(bad, [true; 3]);
        let hash = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        for (data, expected) in [
            ("abc", true),
            ("xyz", false),
            ("ab", false),
            ("abcd", false),
        ] {
            assert_eq!(
                transfer(
                    data.as_bytes(),
                    std::io::sink(),
                    3,
                    hash,
                    &AtomicBool::new(false),
                    |_| {}
                )?,
                expected
            );
        }
        assert!(
            transfer(
                "abc".as_bytes(),
                std::io::sink(),
                3,
                hash,
                &AtomicBool::new(true),
                |_| {}
            )
            .is_err()
        );
        Ok(())
    }
}
