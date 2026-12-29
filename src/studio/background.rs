use super::*;
use image::{
    GrayImage,
    imageops::{self, FilterType},
};
use std::{ffi::c_void, path::Path};

#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub(super) enum ModelKind {
    Rmbg,
    BiRefNet,
    Fp8,
    Nvfp4,
    Int8,
}

impl ModelKind {
    pub(super) const ALL: [(Self, &'static str); 5] = [
        (Self::Rmbg, "RMBG 2.0"),
        (Self::BiRefNet, "BiRefNet"),
        (Self::Fp8, "RMBG 3.0 FP8"),
        (Self::Nvfp4, "RMBG 3.0 NVFP4"),
        (Self::Int8, "RMBG 3.0 INT8 ConvRot"),
    ];

    fn diffusion(self) -> bool {
        matches!(self, Self::Fp8 | Self::Nvfp4 | Self::Int8)
    }

    pub(super) fn file(self) -> &'static str {
        match self {
            Self::Fp8 => "RMBG-3.0-fp8.safetensors",
            Self::Nvfp4 => "RMBG-3.0-nvfp4.safetensors",
            Self::Int8 => "rmbg3_int8_convrot.safetensors",
            Self::Rmbg => "RMBG2.safetensors",
            Self::BiRefNet => "BiRefNet-general-epoch_244.pth",
        }
    }

    pub(super) fn selected(cfg: &Config) -> Option<Self> {
        Self::ALL.into_iter().map(|(kind, _)| kind).find(|kind| {
            if cfg.background_model.is_empty() {
                cfg.root.join("RMBG").join(kind.file()).is_file()
            } else {
                cfg.background_model == kind.file()
                    || matches!(
                        (kind, cfg.background_model.as_str()),
                        (Self::Rmbg, "1RMBG2_model.onnx") | (Self::BiRefNet, "BiRefNet_model.onnx")
                    )
            }
        })
    }

    fn alpha(self, x: f32) -> u8 {
        let probability = 1. / (1. + (-x).exp());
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
    session: Backend,
}

enum Backend {
    Native(Session),
    Diffusion(Diffusion),
}

pub(super) const ENCODER: &str = "text_encoders/qwen3vl_4b_int8_convrot.safetensors";
pub(super) const VAE: &str = "vae/flux2-vae.safetensors";

struct Diffusion(imageworker::engine::Engine);

impl Diffusion {
    fn start(job: &Job) -> Result<Self> {
        let root = job
            .path
            .parent()
            .and_then(Path::parent)
            .context("Invalid RMBG folder")?;
        for file in [ENCODER, VAE] {
            ensure!(
                root.join(file).is_file(),
                "RMBG 3.0: {} {}",
                t("모델 파일 없음", "Missing model"),
                root.join(file).display()
            );
        }
        let mut engine = imageworker::engine::Engine::new()?;
        engine.load_rmbg(&job.path, &root.join(ENCODER), &root.join(VAE))?;
        Ok(Self(engine))
    }

    fn mask(&mut self, source: &image::DynamicImage, stop: &AtomicBool) -> Result<GrayImage> {
        ensure!(!stop.load(Ordering::Relaxed), t("취소됨", "Cancelled"));
        let (w, h) = trained_size(source.width(), source.height());
        let input = source.resize_exact(w, h, FilterType::Lanczos3).into_rgb8();
        let mask = self.0.rmbg_mask(&input)?;
        Ok(imageops::resize(
            &mask,
            source.width(),
            source.height(),
            FilterType::Lanczos3,
        ))
    }
}

// Closest aspect ratio on the FLUX.2 latent grid within 10% of the training area.
fn trained_size(width: u32, height: u32) -> (u32, u32) {
    let area: u32 = 1024 * 1024;
    let aspect = width as f64 / height as f64;
    (64..=area * 11 / 10 / 64)
        .step_by(16)
        .flat_map(|w| {
            let first = ((area * 9 / 10 / w / 16 + 1) * 16).max(64);
            (first..=area * 11 / 10 / w)
                .step_by(16)
                .map(move |h| (w, h))
        })
        .min_by_key(|&(w, h)| {
            let ratio = w as f64 / h as f64 / aspect;
            (
                ((1. - ratio.min(1. / ratio)) * 1e9).round() as u64,
                (w * h).abs_diff(area),
                std::cmp::Reverse(w),
            )
        })
        .unwrap()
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
        let modified = self.path.metadata()?.modified()?;
        if !cache
            .as_ref()
            .is_some_and(|c| c.path == self.path && c.modified == modified)
        {
            *cache = None;
            *cache = Some(CachedSession {
                path: self.path.clone(),
                modified,
                session: if self.model.diffusion() {
                    Backend::Diffusion(Diffusion::start(self)?)
                } else {
                    Backend::Native(session(&self.path)?)
                },
            });
        }
        let mask = match &mut cache.as_mut().unwrap().session {
            Backend::Diffusion(engine) => match engine.mask(&source, stop) {
                Ok(mask) => mask,
                Err(err) => {
                    *cache = None;
                    return Err(err);
                }
            },
            Backend::Native(session) => {
                let thumb = source
                    .resize_exact(SIDE as u32, SIDE as u32, FilterType::CatmullRom)
                    .into_rgb8();
                let mut data = vec![0f32; 3 * SIDE * SIDE];
                for (i, p) in thumb.pixels().enumerate() {
                    for c in 0..3 {
                        data[c * SIDE * SIDE + i] = (p[c] as f32 / 255. - [0.485, 0.456, 0.406][c])
                            / [0.229, 0.224, 0.225][c];
                    }
                }
                check()?;
                let mut values = vec![0f32; SIDE * SIDE];
                session.run(&data, &mut values)?;
                check()?;
                let mut mask = GrayImage::new(SIDE as u32, SIDE as u32);
                for (a, &v) in mask.as_mut().iter_mut().zip(&values) {
                    ensure!(v.is_finite(), "Invalid mask");
                    *a = self.model.alpha(v);
                }
                imageops::resize(
                    &mask,
                    source.width(),
                    source.height(),
                    FilterType::CatmullRom,
                )
            }
        };
        check()?;
        let mut pixels = source.into_rgba8();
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

type Run = unsafe extern "C" fn(*mut c_void, *const f32, *mut f32, *mut u8) -> i32;
type Free = unsafe extern "C" fn(*mut c_void);
struct Session {
    handle: *mut c_void,
    run: Run,
    free: Free,
    _library: libloading::Library,
}
impl Drop for Session {
    fn drop(&mut self) {
        unsafe { (self.free)(self.handle) }
    }
}
fn native_error(buffer: &[u8]) -> String {
    String::from_utf8_lossy(buffer.split(|&b| b == 0).next().unwrap()).into_owned()
}
impl Session {
    fn run(&mut self, input: &[f32], mask: &mut [f32]) -> Result<()> {
        ensure!(
            input.len() == 3 * 1024 * 1024 && mask.len() == 1024 * 1024,
            "Invalid mask buffers"
        );
        let mut error = [0u8; 512];
        let ok = unsafe {
            (self.run)(
                self.handle,
                input.as_ptr(),
                mask.as_mut_ptr(),
                error.as_mut_ptr(),
            )
        };
        ensure!(ok != 0, "{}", native_error(&error));
        Ok(())
    }
}
fn session(path: &Path) -> Result<Session> {
    type Create = unsafe extern "C" fn(*const u8, usize, *mut u8) -> *mut c_void;
    let library = imageworker::sr_library()?;
    ensure!(
        path.metadata()?.len() <= 1 << 30,
        "Background checkpoint exceeds 1 GiB"
    );
    let bytes = std::fs::read(path)?;
    let mut error = [0u8; 512];
    unsafe {
        let create = library.get::<Create>(b"bg_create")?;
        let run = *library.get::<Run>(b"bg_run")?;
        let free = *library.get::<Free>(b"bg_free")?;
        let handle = create(bytes.as_ptr(), bytes.len(), error.as_mut_ptr());
        ensure!(!handle.is_null(), "{}", native_error(&error));
        Ok(Session {
            handle,
            run,
            free,
            _library: library,
        })
    }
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

#[cfg(test)]
mod tests {
    use super::{Config, ModelKind, Result, trained_size};

    #[test]
    fn rmbg_grid_preserves_aspect() {
        assert_eq!(trained_size(768, 768), (1024, 1024));
        for (width, height) in [(1920, 1080), (600, 800), (301, 499)] {
            let (w, h) = trained_size(width, height);
            assert_eq!((w % 16, h % 16), (0, 0));
            assert!((943719..=1153433).contains(&(w * h)));
            assert!((w as f64 / h as f64 - width as f64 / height as f64).abs() < 0.01);
        }
    }

    #[test]
    fn background_selection() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut cfg = Config::default();
        cfg.root = dir.path().to_owned();
        let folder = cfg.root.join("RMBG");
        std::fs::create_dir(&folder)?;
        for (kind, _) in ModelKind::ALL.into_iter().rev() {
            std::fs::write(folder.join(kind.file()), [])?;
            assert!(ModelKind::selected(&cfg) == Some(kind));
        }
        for (kind, _) in ModelKind::ALL {
            cfg.background_model = kind.file().into();
            assert!(ModelKind::selected(&cfg) == Some(kind));
        }
        cfg.background_model = "1RMBG2_model.onnx".into();
        assert!(ModelKind::selected(&cfg) == Some(ModelKind::Rmbg));
        Ok(())
    }
}
