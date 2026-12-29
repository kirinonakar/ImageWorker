use super::*;
use image::{
    GrayImage,
    imageops::{self, FilterType},
};
use ort::{environment::Environment, session::Session, value::Tensor};
use std::{path::Path, sync::OnceLock};

#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub(super) enum ModelKind {
    Rmbg,
    BiRefNet,
}

impl ModelKind {
    pub(super) const ALL: [(Self, &'static str); 2] =
        [(Self::Rmbg, "RMBG 2.0"), (Self::BiRefNet, "BiRefNet")];

    pub(super) fn file(self) -> &'static str {
        match self {
            Self::Rmbg => "1RMBG2_model.onnx",
            Self::BiRefNet => "BiRefNet_model.onnx",
        }
    }

    pub(super) fn selected(cfg: &Config) -> Option<Self> {
        Self::ALL.into_iter().map(|(kind, _)| kind).find(|kind| {
            if cfg.background_model.is_empty() {
                cfg.root.join("RMBG").join(kind.file()).is_file()
            } else {
                cfg.background_model == kind.file()
            }
        })
    }

    fn alpha(self, x: f32) -> u8 {
        // RMBG exports Sigmoid as part of its graph. BiRefNet ends with Conv.
        let probability = match self {
            Self::Rmbg => x,
            Self::BiRefNet => 1. / (1. + (-x).exp()),
        };
        (probability * 255.).round() as u8
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Job {
    pub input: PathBuf,
    pub output: PathBuf,
    pub from_result: bool,
    pub replace_input: bool,
    pub(super) model: ModelKind,
    path: PathBuf,
}

pub(super) struct CachedSession {
    path: PathBuf,
    modified: std::time::SystemTime,
    session: Session,
}

impl Job {
    pub(super) fn run(&self, stop: &AtomicBool, cache: &mut Option<CachedSession>) -> Result<()> {
        const SIDE: usize = 1024;
        let check = || -> Result<()> {
            ensure!(!stop.load(Ordering::Relaxed), t("취소됨", "Cancelled"));
            Ok(())
        };
        check()?;
        let source = media::load_image(&self.input)?;
        let thumb = source
            .resize_exact(SIDE as u32, SIDE as u32, FilterType::CatmullRom)
            .into_rgb8();
        let mut data = vec![0f32; 3 * SIDE * SIDE];
        for (i, p) in thumb.pixels().enumerate() {
            for c in 0..3 {
                data[c * SIDE * SIDE + i] =
                    (p[c] as f32 / 255. - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c];
            }
        }
        let modified = self.path.metadata()?.modified()?;
        if !cache
            .as_ref()
            .is_some_and(|c| c.path == self.path && c.modified == modified)
        {
            *cache = None;
            *cache = Some(CachedSession {
                path: self.path.clone(),
                modified,
                session: session(&self.path)?,
            });
        }
        let session = &mut cache.as_mut().unwrap().session;
        check()?;
        let input = Tensor::from_array(([1, 3, SIDE, SIDE], data))?;
        let outputs = session.run(ort::inputs![input])?;
        check()?;
        let (shape, values) = outputs[0].try_extract_tensor::<f32>()?;
        ensure!(
            &shape[..] == [1, 1, SIDE as i64, SIDE as i64],
            "Unexpected mask shape: {shape:?}"
        );
        let mut mask = GrayImage::new(SIDE as u32, SIDE as u32);
        for (a, &v) in mask.as_mut().iter_mut().zip(values) {
            ensure!(v.is_finite(), "Invalid mask");
            *a = self.model.alpha(v);
        }
        drop(outputs);
        let mut pixels = source.into_rgba8();
        let mask = imageops::resize(
            &mask,
            pixels.width(),
            pixels.height(),
            FilterType::CatmullRom,
        );
        for (pixel, &alpha) in pixels.pixels_mut().zip(mask.as_raw()) {
            pixel[3] = ((pixel[3] as u16 * alpha as u16 + 127) / 255) as u8;
        }
        check()?;
        media::save_image(&self.output, "png", pixels)
    }
}

pub(crate) fn worker() -> Result<()> {
    use std::io::Write;
    let mut cache = None;
    let (stop, input) = imageworker::session::worker_input();
    while let Ok(line) = input.recv_timeout(imageworker::session::IDLE) {
        let job: Job = serde_json::from_str(&line)?;
        let result = match job.run(&stop, &mut cache) {
            Ok(()) => json!({"path": job.output}),
            Err(e) => json!({"error": format!("{e:#}")}),
        };
        println!("@result {result}");
        std::io::stdout().flush()?;
    }
    Ok(())
}

fn session(path: &Path) -> Result<Session> {
    // cuDNN 9 has the same file name for CUDA 12 and 13.
    let cudnn = unsafe { libloading::Library::new("cudnn64_9.dll") }
        .context("CUDA 13 / cuDNN 9: cudnn64_9.dll")?;
    let version =
        unsafe { cudnn.get::<unsafe extern "C" fn() -> usize>(b"cudnnGetCudartVersion\0")?() };
    ensure!(
        version / 1000 == 13,
        "cuDNN 9 for CUDA 13 required (found {version})"
    );
    #[cfg(test)]
    eprintln!("cuDNN CUDA {version}");
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    #[cfg(test)]
    let dll = std::path::absolute("target/release/onnxruntime.dll")?;
    #[cfg(not(test))]
    let dll = std::env::current_exe()?.with_file_name("onnxruntime.dll");
    let env = ENV
        .get_or_init(|| {
            ort::init_from(&dll)
                .map_err(|e| e.to_string())?
                .with_telemetry(false)
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| anyhow::anyhow!("{}: {e}", dll.display()))?;
    let cuda = ort::ep::CUDA::default()
        .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
        .build()
        .error_on_failure();
    let builder = Session::builder(env)?
        .with_execution_providers([cuda])
        .map_err(|e| anyhow::anyhow!("CUDA 13 / cuDNN 9: {e}"))?
        .with_intra_threads(1)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    #[cfg(test)]
    let builder = builder
        .with_profiling("target/rmbg-profile")
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut builder = builder;
    Ok(builder.commit_from_file(path)?)
}

impl Studio {
    pub(super) fn remove_background(&mut self) -> Result<()> {
        ensure!(!self.busy, t("이미 작업 중입니다", "Already working"));
        ensure!(
            self.active_video().is_none()
                && self.input.is_some()
                && (self.source || !self.video_result),
            t("이미지를 열어주세요", "Open an image")
        );
        let model = ModelKind::selected(&self.cfg).context(t(
            "모델 설정의 Background Removal에서 모델을 확인하세요.",
            "Check Background Removal in Model settings.",
        ))?;
        let path = self.cfg.root.join("RMBG").join(model.file());
        ensure!(
            path.is_file(),
            "{} {}",
            t("모델 파일 없음", "Missing model"),
            path.display()
        );
        let input = self
            .displayed_file()?
            .context(t("이미지를 열어주세요", "Open an image"))?;
        let dir = std::path::absolute(self.cfg.output_dir())?;
        std::fs::create_dir_all(&dir)?;
        let output = unique_path(dir.join(format!("iw_{}-rmbg.png", file_stamp())));
        self.cancel.store(false, Ordering::Relaxed);
        self.commands.send(Command::RemoveBackground(Job {
            input,
            output,
            model,
            path,
            from_result: !self.source && self.result.is_some(),
            replace_input: self.is_video() && self.source,
        }))?;
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.status = t("배경 제거 중… (CUDA)", "Removing background… (CUDA)").into();
        Ok(())
    }
}

#[core::prelude::v1::test]
fn model_outputs() {
    assert_eq!(ModelKind::Rmbg.alpha(0.), 0);
    assert_eq!(ModelKind::Rmbg.alpha(1.), 255);
    assert_eq!(ModelKind::BiRefNet.alpha(0.), 128);
    assert_eq!(ModelKind::BiRefNet.alpha(-10.), 0);
    assert_eq!(ModelKind::BiRefNet.alpha(10.), 255);
}

#[core::prelude::v1::test]
#[ignore = "requires RMBG_DIR and ONNX Runtime in target/release"]
fn local_models() -> Result<()> {
    let dir = PathBuf::from(std::env::var_os("RMBG_DIR").unwrap());
    let tmp = tempfile::tempdir()?;
    for model in [ModelKind::Rmbg, ModelKind::BiRefNet] {
        let job = Job {
            input: "app.png".into(),
            output: tmp.path().join(model.file()).with_extension("png"),
            from_result: false,
            replace_input: false,
            model,
            path: dir.join(model.file()),
        };
        let started = Instant::now();
        let mut cache = None;
        job.run(&AtomicBool::new(false), &mut cache)?;
        eprintln!("{} (cold): {:?}", model.file(), started.elapsed());
        let started = Instant::now();
        let mut job = job;
        job.output.set_extension("warm.png");
        job.run(&AtomicBool::new(false), &mut cache)?;
        eprintln!("{}: {:?}", model.file(), started.elapsed());
        {
            let file = cache.as_mut().unwrap().session.end_profiling()?;
            let events: Vec<serde_json::Value> =
                serde_json::from_reader(std::fs::File::open(&file)?)?;
            let count = events
                .iter()
                .filter(|e| {
                    e["args"]["provider"] == "CUDAExecutionProvider"
                        && e["args"]["op_name"] == "Conv"
                })
                .count();
            eprintln!("CUDA Conv nodes: {count}");
            assert!(count > 0);
            std::fs::remove_file(file)?;
        }
        let result = image::open(job.output)?.into_rgba8();
        let source = image::open(job.input)?.into_rgba8();
        assert_eq!(result.dimensions(), source.dimensions());
        assert!(
            result
                .pixels()
                .zip(source.pixels())
                .all(|(a, b)| a[3] <= b[3] && a.0[..3] == b.0[..3])
        );
        assert!(result.pixels().any(|p| p[3] > 200));
        assert!(result.pixels().any(|p| p[3] < 20));
    }
    Ok(())
}
