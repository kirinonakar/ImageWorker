use crate::{Config, file_stamp, media, t, unique_path};
use anyhow::{Context, Result, ensure};
use image::{
    GrayImage,
    imageops::{self, FilterType},
};
use serde_json::json;
use std::{ffi::c_void, path::Path};
use std::{
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
};

#[derive(Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ModelKind {
    Rmbg,
    BiRefNet,
    Fp8,
    Nvfp4,
    Int8,
}

impl ModelKind {
    pub const ALL: [(Self, &'static str); 5] = [
        (Self::Rmbg, "RMBG 2.0"),
        (Self::BiRefNet, "BiRefNet"),
        (Self::Fp8, "RMBG 3.0 FP8"),
        (Self::Nvfp4, "RMBG 3.0 NVFP4"),
        (Self::Int8, "RMBG 3.0 INT8 ConvRot"),
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Rmbg => "rmbg2",
            Self::BiRefNet => "birefnet",
            Self::Fp8 => "rmbg3-fp8",
            Self::Nvfp4 => "rmbg3-nvfp4",
            Self::Int8 => "rmbg3-int8",
        }
    }

    pub fn key(self) -> String {
        format!("RMBG/{}", self.file())
    }

    fn missing(self, cfg: &Config) -> Vec<PathBuf> {
        let mut files = vec![cfg.package_path(&self.key())];
        if self.diffusion() {
            files.extend([cfg.package_path(ENCODER), cfg.package_path(VAE)]);
        }
        files.retain(|file| !file.is_file());
        files
    }

    pub fn list(cfg: &Config) -> serde_json::Value {
        let selected = Self::selected(cfg);
        json!(Self::ALL.map(|(kind, title)| {
            let missing = kind.missing(cfg);
            json!({"id":kind.id(),"name":title,"file":cfg.package_files.get(&kind.key()).map_or(kind.file(), String::as_str),"selected":selected==Some(kind),
                   "available":missing.is_empty(),"missing":missing})
        }))
    }

    pub fn diffusion(self) -> bool {
        matches!(self, Self::Fp8 | Self::Nvfp4 | Self::Int8)
    }

    pub fn file(self) -> &'static str {
        match self {
            Self::Fp8 => "RMBG-3.0-fp8.safetensors",
            Self::Nvfp4 => "RMBG-3.0-nvfp4.safetensors",
            Self::Int8 => "rmbg3_int8_convrot.safetensors",
            Self::Rmbg => "RMBG2.safetensors",
            Self::BiRefNet => "BiRefNet-general-epoch_244.pth",
        }
    }

    pub fn selected(cfg: &Config) -> Option<Self> {
        Self::ALL.into_iter().map(|(kind, _)| kind).find(|kind| {
            if cfg.background_model.is_empty() {
                cfg.package_path(&kind.key()).is_file()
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
pub struct Job {
    pub input: PathBuf,
    pub output: PathBuf,
    pub from_result: bool,
    pub replace_input: bool,
    model: ModelKind,
    path: PathBuf,
    components: Option<[PathBuf; 2]>,
}

struct CachedSession {
    path: PathBuf,
    components: Option<[PathBuf; 2]>,
    modified: std::time::SystemTime,
    session: Backend,
}

enum Backend {
    Native(Session),
    Diffusion(Diffusion),
}

pub const ENCODER: &str = "text_encoders/qwen3vl_4b_int8_convrot.safetensors";
pub const VAE: &str = "vae/flux2-vae.safetensors";

struct Diffusion(crate::engine::Engine);

impl Diffusion {
    fn start(job: &Job) -> Result<Self> {
        let components = job.components.as_ref().context("Missing RMBG components")?;
        for file in components {
            ensure!(
                file.is_file(),
                "RMBG 3.0: {} {}",
                t("모델 파일 없음", "Missing model"),
                file.display()
            );
        }
        let mut engine = crate::engine::Engine::new()?;
        engine.load_rmbg(&job.path, &components[0], &components[1])?;
        Ok(Self(engine))
    }

    fn mask(&mut self, source: &image::DynamicImage, stop: &AtomicBool) -> Result<GrayImage> {
        ensure!(!stop.load(Ordering::Relaxed), t("취소됨", "Cancelled"));
        let (w, h) = trained_size(source.width(), source.height());
        let input = source.resize(w, h, FilterType::Lanczos3).into_rgb8();
        let mask = self.0.rmbg_mask(&media::pad_rgb(&input, (w, h)))?;
        let mask = media::unpad(mask.into(), input.dimensions())?.into_luma8();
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
    pub fn new(
        cfg: &Config,
        input: PathBuf,
        model: Option<&str>,
        output: Option<PathBuf>,
        output_dir: Option<PathBuf>,
    ) -> Result<Self> {
        ensure!(
            output.is_none() || output_dir.is_none(),
            "Specify either output or output_dir"
        );
        let input = std::path::absolute(input)?;
        ensure!(
            input.is_file(),
            "{} {}",
            t("입력 파일 없음", "Missing input"),
            input.display()
        );
        let model = match model {
            Some(id) => ModelKind::ALL
                .into_iter()
                .map(|(k, _)| k)
                .find(|k| k.id().eq_ignore_ascii_case(id) || k.file().eq_ignore_ascii_case(id))
                .with_context(|| format!("Unknown background model: {id}"))?,
            None => ModelKind::selected(cfg).context(t(
                "모델 설정의 Background Removal에서 모델을 확인하세요.",
                "No background model selected. Check background_models or specify a model.",
            ))?,
        };
        if let Some(file) = model.missing(cfg).first() {
            anyhow::bail!(
                "{} {}",
                t("모델 파일 없음", "Missing model"),
                file.display()
            );
        }
        let path = std::path::absolute(cfg.package_path(&model.key()))?;
        let output = output.unwrap_or_else(|| {
            output_dir
                .unwrap_or_else(|| cfg.output_dir())
                .join(format!("iw_{}-rmbg.png", file_stamp()))
        });
        ensure!(
            output
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png")),
            "Background removal requires .png output"
        );
        let output = unique_path(std::path::absolute(output)?);
        Ok(Self {
            input,
            output,
            model,
            path,
            components: if model.diffusion() {
                Some([std::path::absolute(cfg.package_path(ENCODER))?, std::path::absolute(cfg.package_path(VAE))?])
            } else { None },
            from_result: false,
            replace_input: false,
        })
    }

    fn run(
        &self,
        stop: &AtomicBool,
        cache: &mut Option<CachedSession>,
    ) -> Result<serde_json::Value> {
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
            .is_some_and(|c| c.path == self.path && c.components == self.components && c.modified == modified)
        {
            *cache = None;
            *cache = Some(CachedSession {
                path: self.path.clone(),
                components: self.components.clone(),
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
                    .resize(SIDE as u32, SIDE as u32, FilterType::CatmullRom)
                    .into_rgb8();
                let content = thumb.dimensions();
                let thumb = media::pad_rgb(&thumb, (SIDE as u32, SIDE as u32));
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
                let mask = media::unpad(mask.into(), content)?.into_luma8();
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
        let (width, height) = pixels.dimensions();
        std::fs::create_dir_all(self.output.parent().context("Invalid output path")?)?;
        media::save_image(&self.output, "png", pixels)?;
        Ok(
            json!({"path":self.output,"model":self.model.id(),"width":width,"height":height,"format":"png"}),
        )
    }
}

pub fn worker() -> Result<()> {
    use std::io::Write;
    let mut cache = None;
    let (stop, input) = crate::session::worker_input();
    while let Ok(line) = input.recv_timeout(crate::session::IDLE) {
        let job: Job = serde_json::from_str(&line)?;
        let result = match job.run(&stop, &mut cache) {
            Ok(value) => value,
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
    let library = crate::sr_library()?;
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
    fn custom_background_components_follow_job() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut cfg = Config { root: dir.path().into(), ..Default::default() };
        let input = cfg.root.join("input.png");
        std::fs::write(&input, [])?;
        for (key, file) in [
            (ModelKind::Int8.key(), "model.safetensors"),
            (super::ENCODER.into(), "encoder.safetensors"),
            (super::VAE.into(), "vae.safetensors"),
        ] {
            std::fs::write(cfg.root.join(file), [])?;
            cfg.package_files.insert(key, file.into());
        }
        let job = super::Job::new(&cfg, input.clone(), None, None, None)?;
        assert_eq!(job.path, cfg.root.join("model.safetensors"));
        assert_eq!(job.components, Some([cfg.root.join("encoder.safetensors"), cfg.root.join("vae.safetensors")]));
        cfg.package_files.remove(super::VAE);
        assert!(super::Job::new(&cfg, input, None, None, None).is_err());
        Ok(())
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
