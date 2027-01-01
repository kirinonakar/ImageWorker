//! Private ABI for stable-diffusion.cpp 400a530. Only loaded by the child process.
use crate::{
    Family, Job, Model, Settings, TextJob, Upscale, UpscaleJob, ltx, media, prefetch, sysmon,
    upscale::kandinsky_short_schedule,
};
use anyhow::{Context, Result, bail, ensure};
use libloading::Library;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{SystemTime, UNIX_EPOCH},
    ffi::{CStr, CString, c_char, c_void},
    ptr::null_mut,
    slice,
    sync::{Arc, Mutex},
};
type Ptr = *mut c_void;
type Str = *const c_char;
/// sd_dgl_input_t from the pinned ABI. The union's largest member is
/// {const void *data; size_t size}; a tensor input uses only its first slot.
#[repr(C)]
struct DglInput {
    name: Str,
    kind: i32,
    value: [usize; 2],
}
#[repr(C)]
struct Adapter {
    high: bool,
    weight: f32,
    path: Str,
}
#[repr(C)]
struct Audio {
    rate: u32,
    data: Ptr,
}
#[repr(C)]
struct Video {
    data: Ptr,
    fps: i32,
    audio: Audio,
}
#[repr(C)]
struct Progress {
    stage: Str,
    detail: Str,
    unit: Str,
    done: i64,
    total: i64,
    data: Ptr,
}
extern "C" fn progress(p: *const Progress, _: Ptr) {
    let p = unsafe { &*p };
    if p.stage.is_null() {
        return;
    }
    let stage = unsafe { CStr::from_ptr(p.stage) }.to_string_lossy();
    if stage == "sampling" && let Some((done, total)) = UPSCALE_TILES.with(|c| c.get()) {
        // The diffusion upscale script samples one step per tile, so replace
        // those passes with a single tile counter the status bar can show.
        if p.total > 0 && p.done == p.total {
            let done = (done + 1).min(total);
            UPSCALE_TILES.with(|c| c.set(Some((done, total))));
            if done == total || done % (total / 50).max(1) == 0 {
                report("tiling", done, total);
            }
        }
        return;
    }
    if stage == "sampling"
        || p.total == 0
        || p.done == 0
        || p.done == p.total
        || (matches!(stage.as_ref(), "loading" | "tiling") && p.done % (p.total / 50).max(1) == 0)
    {
        report(&stage, p.done, p.total);
    }
}
fn report(stage: &str, done: i64, total: i64) {
    let _ = std::io::Write::write_fmt(
        &mut std::io::stdout(),
        format_args!("@progress {stage} {done} {total}\n"),
    );
}
thread_local! {
    /// Finished tiles and total tiles of the running diffusion upscale script.
    static UPSCALE_TILES: std::cell::Cell<Option<(i64, i64)>> = const { std::cell::Cell::new(None) };
}
/// Clears the tile counter when the diffusion upscale run ends or fails.
struct TileGuard;
impl Drop for TileGuard {
    fn drop(&mut self) {
        UPSCALE_TILES.with(|c| c.set(None));
    }
}
extern "C" fn log(level: i32, message: Str, _: Ptr) {
    if level >= 2 && !message.is_null() {
        let _ = std::io::Write::write_fmt(
            &mut std::io::stderr(),
            format_args!(
                "{}\n",
                unsafe { CStr::from_ptr(message) }
                    .to_string_lossy()
                    .trim_end()
            ),
        );
    }
}
macro_rules! api {
    ($($name:ident($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        struct Api {
            $($name:unsafe extern "C" fn($($arg),*)$(->$ret)?,)*
            _lib:Library
        }
        impl Api {
            fn load()->Result<Self>{
                let dll=std::env::current_exe()?.with_file_name("stable-diffusion.dll");
                let lib=unsafe{Library::new(&dll)}.context(crate::tr!("{} / CUDA 13 DLL 로드 실패","{} / CUDA 13 DLL load failed",dll.display()))?;
                // The pinned library must outlive every handle and callback.
                Ok(Self{
                    $($name:unsafe{*lib.get(concat!(stringify!($name),"\0").as_bytes())?},)*
                    _lib:lib
                })
            }
        }
    }
}
api! {
 sd_get_last_error()->Str;
 sd_ctx_opt_create()->Ptr;
 sd_img_gen_opt_create()->Ptr;
 sd_vid_gen_opt_create()->Ptr;
 sd_opt_free(Ptr);
 sd_opt_set_string(Ptr,Str,Str)->i32;
 sd_opt_set_bool(Ptr,Str,bool)->i32;
 sd_opt_set_int(Ptr,Str,i64)->i32;
 sd_opt_set_float(Ptr,Str,f64)->i32;
 sd_opt_set_floats(Ptr,Str,*const f32,usize)->i32;
 sd_opt_set_tensor(Ptr,Str,Ptr)->i32;
 sd_opt_set_tensors(Ptr,Str,*const Ptr,usize)->i32;
 sd_opt_set_audios(Ptr,Str,*const Audio,usize)->i32;
 sd_opt_set_videos(Ptr,Str,*const Video,usize)->i32;
 sd_opt_set_loras(Ptr,Str,*const Adapter,usize)->i32;
 sd_tensor_create(i32,usize,*const i64,*const u8,usize)->Ptr;
 sd_tensor_free(Ptr);
 sd_tensor_dim(Ptr,usize)->i64;
 sd_tensor_data(Ptr)->*const u8;
 sd_tensor_byte_size(Ptr)->usize;
 sd_ctx_create(Ptr,*mut Ptr)->i32;
 sd_ctx_free(Ptr);
 sd_generate_image(Ptr,Ptr,*mut Ptr)->i32;
 sd_generate_video(Ptr,Ptr,*mut Ptr)->i32;
 sd_result_get_image(Ptr,usize)->Ptr;
 sd_result_get_video(Ptr)->*const Video;
 sd_result_free(Ptr);
 sd_ctx_get_dgl_ctx(Ptr)->Ptr;
 sd_dgl_ctx_create()->Ptr;
 sd_dgl_ctx_free(Ptr);
 sd_dgl_ctx_set(Ptr,Str,Str)->bool;
 sd_dgl_run(Ptr,Str,*const DglInput,usize,*mut Ptr)->i32;
 sd_dgl_result_free(Ptr);
 sd_dgl_result_root(Ptr)->Ptr;
 sd_dgl_value_get_string(Ptr,*mut Str,*mut usize)->i32;
 sd_dgl_error()->Str;
 sd_ctx_set_progress_callback(Ptr,extern "C" fn(*const Progress,Ptr),Ptr,Ptr)->i32;
 sd_upscaler_opt_create()->Ptr;
 sd_upscale_opt_create()->Ptr;
 sd_upscaler_create(Ptr,*mut Ptr)->i32;
 sd_upscaler_free(Ptr);
 sd_upscaler_set_progress_callback(Ptr,extern "C" fn(*const Progress,Ptr),Ptr,Ptr)->i32;
 sd_upscaler_get_scale(Ptr)->i32;
 sd_upscale(Ptr,Ptr,*mut Ptr)->i32;
 sd_set_log_callback(extern "C" fn(i32,Str,Ptr),Ptr,bool);
 sd_cancel_generation(Ptr,i32);
 sd_dgl_ctx_cancel(Ptr)->i32;
}
struct Owned(Ptr, unsafe extern "C" fn(Ptr));
impl Drop for Owned {
    fn drop(&mut self) {
        unsafe { (self.1)(self.0) }
    }
}
impl Api {
    fn check(&self, status: i32) -> Result<()> {
        if status != 0 {
            let err = unsafe { (self.sd_get_last_error)() };
            let msg = if err.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(err) }
                    .to_string_lossy()
                    .into_owned()
            };
            bail!("CUDA engine ({status}) {msg}")
        }
        Ok(())
    }
    fn options(&self, ptr: Ptr) -> Result<Opts<'_>> {
        ensure!(
            !ptr.is_null(),
            "{}",
            crate::tr!("옵션 생성 실패", "Failed to create options")
        );
        Ok(Opts(self, Owned(ptr, self.sd_opt_free)))
    }
    // All tensor views are consumed before the owning result is freed.
    unsafe fn bytes<'r>(&self, t: Ptr, _result: &'r Owned) -> Result<&'r [u8]> {
        ensure!(
            !t.is_null(),
            "{}",
            crate::tr!("결과 텐서 없음", "Missing result tensor")
        );
        let p = unsafe { (self.sd_tensor_data)(t) };
        let n = unsafe { (self.sd_tensor_byte_size)(t) };
        ensure!(
            !p.is_null() && n > 0 && n <= isize::MAX as usize,
            "{}",
            crate::tr!("빈 텐서", "Empty tensor")
        );
        Ok(unsafe { slice::from_raw_parts(p, n) })
    }
}
struct Opts<'a>(&'a Api, Owned);
impl Opts<'_> {
    fn set(&self, key: &str, v: impl Into<serde_json::Value>) -> Result<()> {
        use serde_json::Value::*;
        let k = CString::new(key)?;
        let p = self.1.0;
        self.0
            .check(unsafe {
                match v.into() {
                    String(s) => {
                        (self.0.sd_opt_set_string)(p, k.as_ptr(), CString::new(s)?.as_ptr())
                    }
                    Bool(b) => (self.0.sd_opt_set_bool)(p, k.as_ptr(), b),
                    Number(n) if n.is_i64() => {
                        (self.0.sd_opt_set_int)(p, k.as_ptr(), n.as_i64().unwrap())
                    }
                    Number(n) => (self.0.sd_opt_set_float)(p, k.as_ptr(), n.as_f64().unwrap()),
                    _ => bail!("invalid {key}"),
                }
            })
            .context(key.to_owned())
    }
    fn tensor(&self, key: &str, channels: i64, w: u32, h: u32, bytes: &[u8]) -> Result<()> {
        let k = CString::new(key)?;
        let a = self.0;
        unsafe {
            let t = Owned(
                (a.sd_tensor_create)(
                    1,
                    3,
                    [channels, w as i64, h as i64].as_ptr(),
                    bytes.as_ptr(),
                    bytes.len(),
                ),
                a.sd_tensor_free,
            );
            ensure!(!t.0.is_null(), "input tensor");
            a.check((a.sd_opt_set_tensor)(self.1.0, k.as_ptr(), t.0))
        }
    }
    fn reference_media(&self, job: &Job, cancel: &AtomicBool) -> Result<()> {
        let a = self.0;
        let mut tensors = Vec::new();
        let mut videos = Vec::new();
        let mut audios = Vec::new();
        // Keep every tensor alive until the native setters copy the arrays.
        let mut tensor = |kind, shape: &[i64], bytes: &[u8]| -> Result<Ptr> {
            let ptr = unsafe {
                (a.sd_tensor_create)(kind, shape.len() as _, shape.as_ptr(), bytes.as_ptr(), bytes.len())
            };
            ensure!(!ptr.is_null(), "reference media tensor");
            tensors.push(Owned(ptr, a.sd_tensor_free));
            Ok(ptr)
        };
        for path in job.input.iter().chain(&job.refs) {
            let clip = if crate::film::is_video(path) {
                Some(media::ReferenceVideo::decode(path, job.settings.frames, cancel)
                    .with_context(|| path.display().to_string())?)
            } else if crate::film::is_audio(path) {
                None
            } else {
                continue;
            };
            let standalone;
            let samples = match &clip {
                Some(video) => video.audio.as_deref(),
                None => {
                    standalone = media::ReferenceVideo::decode_audio(path, cancel)
                        .with_context(|| path.display().to_string())?;
                    Some(standalone.as_slice())
                }
            };
            let audio = match samples {
                Some(bytes) => Audio {
                    rate: media::ReferenceVideo::RATE,
                    data: tensor(4, &[2, (bytes.len() / 8) as i64], bytes)?,
                },
                None => Audio { rate: 0, data: null_mut() },
            };
            if let Some(clip) = clip {
                let (w, h) = (clip.width as i64, clip.height as i64);
                let frames = clip.pixels.len() as i64 / (3 * w * h);
                videos.push(Video {
                    data: tensor(1, &[3, w, h, frames], &clip.pixels)?,
                    fps: 24,
                    audio,
                });
            } else {
                audios.push(audio);
            }
        }
        unsafe {
            if !videos.is_empty() {
                a.check((a.sd_opt_set_videos)(self.1.0, c"ref_videos".as_ptr(), videos.as_ptr(), videos.len()))?;
            }
            if !audios.is_empty() {
                a.check((a.sd_opt_set_audios)(self.1.0, c"ref_audios".as_ptr(), audios.as_ptr(), audios.len()))?;
            }
        }
        Ok(())
    }
    fn tensors(
        &self,
        key: &str,
        channels: i64,
        images: &[&image::RgbImage],
    ) -> Result<()> {
        ensure!(
            !images.is_empty(),
            "{}",
            crate::tr!("레퍼런스 이미지가 없습니다", "No reference images")
        );
        let k = CString::new(key)?;
        let a = self.0;
        unsafe {
            let mut tensors = Vec::with_capacity(images.len());
            for image in images {
                let bytes = image.as_raw();
                let (w, h) = image.dimensions();
                let t = (a.sd_tensor_create)(
                    1,
                    3,
                    [channels, w as i64, h as i64].as_ptr(),
                    bytes.as_ptr(),
                    bytes.len(),
                );
                ensure!(!t.is_null(), "input tensor");
                tensors.push(Owned(t, a.sd_tensor_free));
            }
            let ptrs: Vec<_> = tensors.iter().map(|t| t.0).collect();
            a.check((a.sd_opt_set_tensors)(
                self.1.0,
                k.as_ptr(),
                ptrs.as_ptr(),
                ptrs.len(),
            ))
        }
    }
}
/// Runs cooperative cancellation from the worker's control thread.
pub struct Cancel {
    ctx: Mutex<Option<usize>>,
    dgl: Mutex<Option<usize>>,
    cancel: unsafe extern "C" fn(Ptr, i32),
    dgl_cancel: unsafe extern "C" fn(Ptr) -> i32,
}
impl Cancel {
    /// Requests SD_CANCEL_ALL on the active context; ignored while idle.
    pub fn request(&self) {
        let slot = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ctx) = *slot {
            unsafe { (self.cancel)(ctx as Ptr, 0) };
        }
        drop(slot);
        let slot = self.dgl.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(dgl) = *slot {
            unsafe { (self.dgl_cancel)(dgl as Ptr) };
        }
    }
}
// LTX latents are 32 pixels apart. Cover each axis with as few tiles as
// possible, keeping four latent cells of overlap and avoiding short edge tiles.
fn ltx_tile(pixels: u32) -> u32 {
    if pixels <= 512 {
        return pixels.max(128);
    }
    let count = (pixels - 128).div_ceil(512 - 128);
    (pixels - 128).div_ceil(count * 32) * 32 + 128
}

// FP4 remains available for long sequences where FP8 scratch space is too large.
pub fn sage_fp4() -> bool {
    std::env::var_os("IMAGEWORKER_SAGE_FP4").is_some_and(|v| v == "1")
}

// With numeric zero the native planner places weights automatically but does not
// enforce a hard runtime budget. A large video graph can then page through WDDM
// instead of using the engine's bounded layer-prefetch path.
fn generation_vram(video: bool, requested: f64) -> String {
    if video && requested == 0.0 {
        "auto".into()
    } else {
        requested.to_string()
    }
}

// Large mappings need headroom for active tensors and CUDA staging.
fn mapping_fits(weights: u64, physical: u64, commit: u64) -> bool {
    const GIB: u64 = 1024 * 1024 * 1024;
    weights > 0
        && physical >= weights.saturating_add((weights / 2).max(8 * GIB))
        && commit >= weights
}

fn map_generation_weights(model: &Model, adapters: &[(PathBuf, f32, bool)]) -> bool {
    if let Some(setting) = std::env::var_os("IW_MMAP") {
        return setting != "0";
    }
    // The LTX transformer and Gemma together can exhaust Windows commit
    // even on a 32 GiB GPU. Keep their original weights file-backed.
    if model.family == Family::Ltx25 {
        return true;
    }
    let files = model
        .files
        .values()
        .chain(adapters.iter().map(|(p, _, _)| p))
        .collect::<std::collections::BTreeSet<_>>();
    let Some(bytes) = files.iter().try_fold(0u64, |total, p| {
        total.checked_add(fs::metadata(p).ok()?.len())
    }) else {
        return false;
    };
    let Some((physical, commit)) = sysmon::available_host_memory() else {
        return false;
    };
    let mapped = mapping_fits(bytes, physical, commit);
    eprintln!(
        "{:?} weight I/O: {} (available RAM {:.1} GiB, commit {:.1} GiB)",
        model.family,
        if mapped {
            "read-only mapping"
        } else {
            "buffered reads"
        },
        physical as f64 / 1073741824.0,
        commit as f64 / 1073741824.0
    );
    mapped
}

// Only skip asynchronous layer staging when the entire working set has room.
// GGUF can expand during execution, so keep streaming for those models.
fn direct_load(model: &Model, settings: &Settings, free: u64) -> bool {
    if settings.vram != 0. || model.video() || free < 12 << 30 {
        return false;
    }
    let bytes = model.files.values().try_fold(0u64, |sum, path| {
        if path.extension()?.eq_ignore_ascii_case("gguf") {
            return None;
        }
        sum.checked_add(fs::metadata(path).ok()?.len())
    });
    bytes.is_some_and(|n| n > 0 && n <= free.saturating_sub(6 << 30))
}

// Avoid asynchronous staging competing with mapped reads on large GPUs.
// Leave the native auto-fit budget and eviction policy enabled. Count the
// larger Wan expert, since only one is evaluated at a time.
fn direct_video_load(model: &Model, s: &Settings, adapters: &[(PathBuf, f32, bool)], free: u64) -> bool {
    if s.vram != 0. || free < 28 << 30 || !matches!(model.family, Family::Wan22 | Family::MiniMaxH3) {
        return false;
    }
    let mut largest = 0;
    for key in ["diffusion_model_path", "high_noise_diffusion_model_path"] {
        let Some(path) = model.files.get(key) else { continue };
        let Ok(meta) = fs::metadata(path) else { return false };
        largest = largest.max(meta.len());
    }
    let bytes = adapters.iter().try_fold(largest, |size, (path, _, _)| {
        size.checked_add(fs::metadata(path).ok()?.len())
    });
    largest > 0 && bytes.is_some_and(|n| n <= 22 << 30)
}

fn context_key(model: &Model, s: &Settings, adapters: &[(PathBuf, f32, bool)]) -> Result<String> {
    // Wan GGUF uses forward LoRAs bound on each generation request. DGL
    // keys the variants by adapter revision, so changing a strength or
    // switching between Turbo and its base can reuse both loaded experts.
    let wan_pair = model.family == Family::Wan22
        && ["high_noise_diffusion_model_path", "diffusion_model_path"]
            .iter()
            .all(|key| {
                model.files.get(*key)
                    .and_then(|p| p.extension())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            });
    Ok(serde_json::to_string(&(
        model.family,
        (!wan_pair).then_some(&model.id),
        &model.files,
        s.vram,
        (!wan_pair).then_some(adapters),
        s.sage,
        s.batched_cfg,
    ))?)
}

pub struct Engine {
    ctx: Option<(Owned, f64)>,
    resident_ltx: bool,
    large_wan_tiles: bool,
    // Standalone Enhance before the first generation. Drop both contexts before Api.
    embedded_tokenizer: Option<(PathBuf, tempfile::NamedTempFile)>,
    text_ctx: Option<((PathBuf, PathBuf, u64), Owned)>,
    key: String,
    api: Api,
    cancel: Arc<Cancel>,
}
mod rmbg;
impl Engine {
    pub fn new() -> Result<Self> {
        let api = Api::load()?;
        unsafe { (api.sd_set_log_callback)(log, null_mut(), false) };
        let cancel = Arc::new(Cancel {
            ctx: Mutex::new(None),
            dgl: Mutex::new(None),
            cancel: api.sd_cancel_generation,
            dgl_cancel: api.sd_dgl_ctx_cancel,
        });
        Ok(Self {
            ctx: None,
            resident_ltx: false,
            large_wan_tiles: false,
            embedded_tokenizer: None,
            text_ctx: None,
            key: String::new(),
            api,
            cancel,
        })
    }
    pub fn cancel_handle(&self) -> Arc<Cancel> {
        self.cancel.clone()
    }
    /// Frees the context after detaching it from the cancellation handle.
    fn release(&mut self) {
        *self.cancel.ctx.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.ctx = None;
    }
    pub fn run(&mut self, j: &Job, cancel: &AtomicBool) -> Result<serde_json::Value> {
        j.validate()?;
        self.text_ctx = None;
        fs::create_dir_all(j.output.parent().unwrap())?;
        let inputs = media::Inputs::prepare(j, cancel)?;
        let s = &j.settings;
        let video = j.model.video();
        let warm = self.context(&j.model, s, &j.adapters)?;
        let _read_ahead = if !warm && matches!(j.model.family, Family::Wan22 | Family::MiniMaxH3) {
            prefetch::start_video(j)
        } else {
            None
        };
        let a = &self.api;
        let ctx = self.ctx.as_ref().unwrap().0.0;
        let opts = a.options(unsafe {
            if video {
                (a.sd_vid_gen_opt_create)()
            } else {
                (a.sd_img_gen_opt_create)()
            }
        })?;
        let prompt = media::edit_prompt(j, &inputs);
        opts.set("prompt", prompt.as_ref())?;
        opts.set("negative_prompt", j.negative.as_str())?;
        opts.set("seed", s.seed)?;
        // 레퍼런스(에디트) 모델은 출력 크기를 설정값으로 정하고
        // 레퍼런스 이미지 해상도와 분리한다. 크롭 편집은 크롭 크기로 그린다.
        let (width, height) = if j.model.reference() && !inputs.cropped() {
            inputs.mask.as_ref().map_or((s.width, s.height), image::GrayImage::dimensions)
        } else {
            inputs
                .rgb
                .as_ref()
                .map_or((s.width, s.height), |img| img.dimensions())
        };
        let content = (width, height);
        let target = if inputs.cropped() { content } else { (s.width, s.height) };
        let spatial = ltx::plan(&j.model, target, s.frames)?;
        let canvas = if s.hires_fix {
            media::hires_canvas(target)
        } else {
            spatial.map_or_else(|| j.model.canvas(target), |pass| pass.canvas)
        };
        let (width, height) = canvas;
        let (draft_w, draft_h) = spatial.map_or(canvas, |p| p.draft());
        opts.set("width", draft_w)?;
        opts.set("height", draft_h)?;
        if let Some(pass) = spatial {
            // Pass full, padded endpoints once. The native video_ltx/video_hires
            // graphs fit and VAE-encode each at its own resolution, including
            // a last-frame guide at frames - 1 in *both* sampling passes.
            opts.set("hires.enabled", true)?;
            opts.set("hires.upscaler", "model")?;
            opts.set("hires.model_path", pass.model.to_string_lossy().as_ref())?;
            opts.set("hires.scale", 2.0)?;
            opts.set("hires.steps", 3)?;
            let sigmas = [0.85_f32, 0.725, 0.4219, 0.];
            a.check(unsafe {
                (a.sd_opt_set_floats)(
                    opts.1.0,
                    c"hires.sigmas".as_ptr(),
                    sigmas.as_ptr(),
                    sigmas.len(),
                )
            })?;
        }
        if j.model.family == Family::Sdxl {
            opts.set("clip_skip", 2)?;
        }
        if s.hires_fix {
            opts.set("hires.enabled", true)?;
            opts.set("hires.upscaler", "latent_nearest_exact")?;
            opts.set("hires.target_width", media::hires_size(width))?;
            opts.set("hires.target_height", media::hires_size(height))?;
            let (steps, cfg) = j.model.hires_fix_params();
            opts.set("hires.steps", steps)?;
            opts.set("hires.cfg_scale", cfg)?;
            opts.set("hires.denoising_strength", j.model.hires_fix_denoise())?;
        }
        // The native video API adds high-noise steps to the low-noise count.
        let high_steps = if j.model.wan_turbo() {
            opts.set("sample.flow_shift", 8.0_f64)?;
            opts.set("high_noise_sample.steps", s.steps / 2)?;
            s.steps / 2
        } else {
            0
        };
        opts.set("sample.steps", s.steps - high_steps)?;
        opts.set("sample.guidance.txt_cfg", s.cfg)?;
        opts.set("sample.method", s.sampler.as_str())?;
        opts.set("sample.scheduler", s.scheduler.as_str())?;
        if let Some(sigmas) = j.model.sigmas(s) {
            a.check(unsafe {
                (a.sd_opt_set_floats)(
                    opts.1.0,
                    c"sample.sigmas".as_ptr(),
                    sigmas.as_ptr(),
                    sigmas.len(),
                )
            })?;
        }
        opts.set("vae_tiling.enabled", s.tile)?;
        if self.large_wan_tiles && s.tile && s.frames <= 81 {
            opts.set("vae_tiling.tile_size_w", 480)?;
            opts.set("vae_tiling.tile_size_h", 480)?;
            opts.set("vae_tiling.target_overlap", 0.25)?;
        }
        if self.resident_ltx && s.tile && s.frames <= 121 {
            let (cw, ch) = spatial.map_or((width, height), |p| p.canvas);
            opts.set("vae_tiling.tile_size_w", ltx_tile(cw))?;
            opts.set("vae_tiling.tile_size_h", ltx_tile(ch))?;
            opts.set("vae_tiling.target_overlap", 0.25)?;
        }
        if video {
            opts.set("video_frames", s.frames)?;
            opts.set("fps", s.fps)?
        }
        if j.model.capabilities().accepts_reference_audio {
            opts.reference_media(j, cancel)?;
        }
        if let Some(rgb) = &inputs.rgb {
            if j.model.reference() {
                // Align the primary Qwen reference with the unpadded output. Other
                // references use the model's own area budget and original aspect.
                if j.model.family == Family::QwenImage21
                    && media::fit_size(rgb.dimensions(), content, false) == content
                {
                    opts.set("ref_content_width", content.0)?;
                    opts.set("ref_content_height", content.1)?;
                }
                let refs: Vec<_> = std::iter::once(rgb).chain(&inputs.refs).collect();
                opts.tensors("ref_images", 3, &refs)?
            } else {
                opts.tensor("init_image", 3, width, height, &media::pad_rgb(rgb, canvas))?;
                if !video || j.model.family == Family::Ltx25 {
                    opts.set("strength", s.strength)?;
                }
                if j.model.accepts_end_frame() && let Some(last) = inputs.refs.first() {
                    opts.tensor("end_image", 3, width, height, &media::pad_rgb(last, canvas))?;
                    if j.model.family == Family::Ltx25 {
                        opts.set("sample.eta", 0.0)?;
                    }
                }
                if let Some(mask) = &inputs.mask {
                    let mut padded = image::GrayImage::new(width, height);
                    image::imageops::replace(&mut padded, mask,
                        ((width - mask.width()) / 2).into(), ((height - mask.height()) / 2).into());
                    opts.tensor("mask_image", 1, width, height, &padded)?
                }
            }
        }
        if !j.adapters.is_empty() {
            let paths = j
                .adapters
                .iter()
                .map(|(p, _, _)| CString::new(p.to_string_lossy().as_bytes()))
                .collect::<Result<Vec<_>, _>>()?;
            let adapters: Vec<_> = j
                .adapters
                .iter()
                .zip(&paths)
                .map(|((_, weight, high), p)| Adapter {
                    high: *high,
                    weight: *weight,
                    path: p.as_ptr(),
                })
                .collect();
            a.check(unsafe {
                (a.sd_opt_set_loras)(
                    opts.1.0,
                    c"loras".as_ptr(),
                    adapters.as_ptr(),
                    adapters.len(),
                )
            })?;
        }
        let mut result = null_mut();
        let mut metadata = serde_json::json!({"warm":warm});
        let mut still: Option<image::DynamicImage> = None;
        unsafe {
            let generate = if video {
                a.sd_generate_video
            } else {
                a.sd_generate_image
            };
            report("conditioning", 0, 0);
            a.check(generate(ctx, opts.1.0, &mut result))?;
            ensure!(
                !result.is_null(),
                "{}",
                crate::tr!("결과 없음", "No result")
            );
            let owned = Owned(result, a.sd_result_free);
            if video {
                let v = (a.sd_result_get_video)(result)
                    .as_ref()
                    .context(crate::tr!("비디오 출력 없음", "No video output"))?;
                let pixels = a.bytes(v.data, &owned)?;
                let sound = if v.audio.data.is_null() {
                    None
                } else {
                    Some(media::Sound {
                        rate: v.audio.rate,
                        channels: (a.sd_tensor_dim)(v.audio.data, 0) as usize,
                        samples: a.bytes(v.audio.data, &owned)?,
                    })
                };
                let canvas = (
                    (a.sd_tensor_dim)(v.data, 1) as u32,
                    (a.sd_tensor_dim)(v.data, 2) as u32,
                );
                if let Some(pass) = spatial {
                    ensure!(
                        canvas == pass.canvas,
                        "Unexpected LTX spatial output: {canvas:?}, expected {:?}",
                        pass.canvas
                    );
                    metadata["ltx_spatial"] = serde_json::json!({
                        "draft": pass.draft(), "canvas": canvas, "refine_steps": 3
                    });
                }
                let output = if !j.model.reference() {
                    let even = |n: u32| (n + 1) & !1;
                    (even(content.0), even(content.1))
                } else {
                    content
                };
                metadata["frames"] = (a.sd_tensor_dim)(v.data, 3).into();
                metadata["fps"] = v.fps.into();
                metadata["width"] = output.0.into();
                metadata["height"] = output.1.into();
                metadata["audio"] = (sound.is_some() && s.format == "mp4").into();
                report("saving", 0, 0);
                media::save_video_centered(
                    &j.output,
                    &s.format,
                    canvas,
                    output,
                    v.fps as u32,
                    pixels,
                    sound,
                )?;
            } else {
                let t = (a.sd_result_get_image)(result, 0);
                let bytes = a.bytes(t, &owned)?;
                still = Some(media::decode_image(
                    (a.sd_tensor_dim)(t, 1) as u32,
                    (a.sd_tensor_dim)(t, 2) as u32,
                    (a.sd_tensor_dim)(t, 0),
                    bytes,
                )?);
            }
        }
        if let Some(pixels) = still {
            let pixels = if s.hires_fix {
                let size = (media::hires_size(content.0), media::hires_size(content.1));
                inputs.finish_hires(media::unpad(pixels, size)?, content.0, content.1)?
            } else {
                media::flatten_image(&inputs, media::unpad(pixels, content)?)?
            };
            let upscaled = j.upscale.is_some();
            if upscaled {
                // Save the generated image first so a failed upscale does not lose it.
                media::save_image(&j.output, &s.format, pixels.clone())?;
            }
            let pixels: image::DynamicImage = match &j.upscale {
                Some(ups) => {
                    // Upscaling has no cooperative cancellation, so mark the stage
                    // for the caller to stop the worker as before.
                    report("upscale", 0, 0);
                    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
                    let (rgb, _) = self
                        .upscale_image(ups, pixels.to_rgb8(), s.vram)
                        .with_context(|| {
                            crate::tr!(
                                "업스케일 실패, 원본은 {}에 저장했습니다",
                                "Upscale failed; kept the generated image at {}",
                                j.output.display()
                            )
                        })?;
                    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
                    rgb.into()
                }
                None => pixels,
            };
            metadata["width"] = pixels.width().into();
            metadata["height"] = pixels.height().into();
            report("saving", 0, 0);
            if upscaled {
                media::replace_image(&j.output, &s.format, pixels)?;
            } else {
                media::save_image(&j.output, &s.format, pixels)?;
            }
        }
        Ok(metadata)
    }

    /// Upscales one image with an upscaler model chosen from the catalog.
    pub fn upscale(&mut self, j: &UpscaleJob, cancel: &AtomicBool) -> Result<serde_json::Value> {
        j.validate()?;
        self.text_ctx = None;
        fs::create_dir_all(j.output.parent().unwrap())?;
        let image = media::load_image(&j.input)?.to_rgb8();
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        let (pixels, scale) = self.upscale_image(&j.upscale, image, j.vram)?;
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        let metadata = serde_json::json!({
            "width": pixels.width(),
            "height": pixels.height(),
            "scale": scale,
        });
        media::save_image(&j.output, &j.format, pixels)?;
        Ok(metadata)
    }

    fn upscale_image(
        &mut self,
        ups: &Upscale,
        image: image::RgbImage,
        vram: f64,
    ) -> Result<(image::RgbImage, f32)> {
        if ups.diffusion {
            let vae = ups
                .vae
                .as_ref()
                .context(crate::tr!(
                    "Kandinsky ImageSR에는 FLUX VAE(ae.safetensors)가 필요합니다",
                    "Kandinsky ImageSR requires a FLUX VAE (ae.safetensors)"
                ))?;
            let factor = match ups.scale.round() as u32 {
                1 => 1,
                4 => 4,
                _ => 2,
            };
            let pixels = self.upscale_diffusion(&ups.path, vae, image, factor, vram)?;
            return Ok((pixels, factor as f32));
        }
        if matches!(crate::upscaler_architecture(&ups.path), Some(("dat" | "hat", _))) {
            let scale = if ups.scale == 0. { 4. } else { ups.scale };
            let mut model = video_cudnn::TiledModel::new(
                &ups.path, image.width(), image.height(), scale, sysmon::available_vram().unwrap_or_default(), true,
            )?;
            return Ok((model.frame(&image, true)?, scale));
        }
        if (0.0..=4.0).contains(&ups.scale)
            && std::env::var("IW_ESRGAN_CUDNN").as_deref() != Ok("0")
            && std::env::var("IW_ESRGAN_LEGACY").as_deref() != Ok("1")
            && let Some(free) = sysmon::available_vram()
        {
            let scale = if ups.scale == 0. { 4. } else { ups.scale };
            match video_cudnn::upscale_image(&ups.path, &image, scale, free) {
                Ok(output) => return Ok((output, scale)),
                Err(err) => eprintln!("Using standard image upscaler: {err:#}"),
            }
        }
        let upscaler = RgbUpscaler::new(&self.api, &ups.path, ups.scale, true, VideoTile::LEGACY)?;
        let pixels = upscaler.frame(&image, None)?;
        Ok((pixels, upscaler.target))
    }

    /// Runs a Kandinsky ImageSR diffusion upscaler through the bundled DGL template.
    fn upscale_diffusion(
        &mut self,
        dit: &Path,
        vae: &Path,
        image: image::RgbImage,
        factor: u32,
        vram: f64,
    ) -> Result<image::RgbImage> {
        let (w, h) = image.dimensions();
        let (tw, th) = scaled_dimensions(w, h, factor as f32)?;
        // Mirror the script tiling (side = ceil(1024 / factor), stride = 3/4 of
        // it, input padded up to one tile) so the status bar can count tiles.
        let side = 1024u32.div_ceil(factor.max(1));
        let stride = (3 * side / 4).max(1);
        let cols = 1 + (w.max(side) - side).div_ceil(stride);
        let rows = 1 + (h.max(side) - side).div_ceil(stride);
        UPSCALE_TILES.with(|c| c.set(Some((0, i64::from(cols * rows)))));
        let _tiles = TileGuard;
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("input.png");
        let output = dir.path().join("output.png");
        image.save(&input)?;
        // Both loaders in the script specify their own model paths. Reuse the
        // worker's native resource manager, including for an inline upscale.
        if self.shared_dgl(vram).is_none() {
            let files = BTreeMap::from([
                ("diffusion_model_path".to_string(), dit.to_path_buf()),
                ("vae_path".to_string(), vae.to_path_buf()),
            ]);
            let model = Model {
                id: "kandinsky_imagesr".into(),
                family: Family::Flux1,
                files,
                missing: vec![],
                preset_lora: None,
            };
            let mut settings = model.defaults();
            settings.vram = vram;
            self.context(&model, &settings, &[])?;
        }
        let source = CString::new(kandinsky_upscale_script(dit, vae, &input, &output, factor))?;
        let a = &self.api;
        let dgl = self.shared_dgl(vram).unwrap_or(null_mut());
        ensure!(
            !dgl.is_null(),
            "{}",
            crate::tr!(
                "업스케일 컨텍스트를 만들지 못했습니다",
                "Could not create upscale context"
            )
        );
        let mut result = null_mut();
        let status = unsafe { (a.sd_dgl_run)(dgl, source.as_ptr(), null_mut(), 0, &mut result) };
        if status != 0 {
            let error = unsafe { (a.sd_dgl_error)() };
            let message = if error.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(error) }
                    .to_string_lossy()
                    .into_owned()
            };
            bail!(
                "{}",
                crate::tr!(
                    "Kandinsky ImageSR 업스케일 실패 ({}) {}",
                    "Kandinsky ImageSR upscale failed ({}) {}",
                    status,
                    message
                )
            );
        }
        let _owned = Owned(result, a.sd_dgl_result_free);
        let pixels = image::open(&output)
            .with_context(|| {
                crate::tr!(
                    "업스케일 출력을 찾지 못했습니다 {}",
                    "Upscale output not found {}",
                    output.display()
                )
            })?
            .into_rgb8();
        ensure!(
            pixels.dimensions() == (tw, th),
            "{}",
            crate::tr!(
                "업스케일 출력 크기가 다릅니다 {:?} (기대 {}×{})",
                "Upscale output size mismatch {:?} (expected {}×{})",
                pixels.dimensions(),
                tw,
                th
            )
        );
        Ok(pixels)
    }

    fn context(
        &mut self,
        model: &Model,
        s: &Settings,
        adapters: &[(PathBuf, f32, bool)],
    ) -> Result<bool> {
        let key = context_key(model, s, adapters)?;
        if self.ctx.is_some() && key == self.key {
            return Ok(true);
        }
        self.release();
        let a = &self.api;
        let opts = a.options(unsafe { (a.sd_ctx_opt_create)() })?;
        for (k, p) in &model.files {
            if k == "ltx_spatial" {
                continue;
            }
            opts.set(k, p.to_string_lossy().as_ref())?
        }
        opts.set("backend", "cuda0")?;
        opts.set("auto_fit", true)?;
        // When the 22B INT8 transformer fits, staging the next component on
        // the host competes with mapped reads. Keep layer streaming on smaller GPUs.
        let free = sysmon::available_vram().unwrap_or_default();
        self.large_wan_tiles = model.family == Family::Wan22 && s.vram == 0. && free >= 28 << 30;
        self.resident_ltx = model.family == Family::Ltx25
            && s.vram == 0.
            && adapters.is_empty()
            && model.files.get("diffusion_model_path")
                .and_then(|p| fs::metadata(p).ok())
                .is_some_and(|m| m.len() <= 21 << 30)
            && free >= 28 << 30;
        // At 1280x704x121 the larger second pass can page under WDDM with
        // the native ~28 GiB budget. Keep direct loads but allow layer eviction.
        let budget = if self.resident_ltx
            && model.files.contains_key("ltx_spatial")
            && free < 32 << 30
        {
            "26".to_owned()
        } else {
            generation_vram(model.video(), s.vram)
        };
        opts.set("max_vram", budget)?;
        if self.resident_ltx
            || (adapters.is_empty() && direct_load(model, s, free))
            || direct_video_load(model, s, adapters, free)
        {
            opts.set("disable_prefetch", true)?;
        }
        // Standalone SDXL VAEs do not inherit the scale used by embedded VAEs.
        if model.family == Family::Sdxl && model.files.contains_key("vae_path") {
            opts.set("force_sdxl_vae_conv_scale", true)?;
        }
        if s.sage {
            // Qwen's automatic prefix cache uses FP32 outside Flash. At 1.5 MP
            // the two CFG branches hold ~12 GiB per reference, forcing layer
            // reloads between steps. Keep the prefix in FP16 for Sage too.
            if model.family == Family::QwenImage21 {
                opts.set("model_args", "qwen_image_2_1_prefix_cache_type=f16")?;
            }
            opts.set("attn_type", if sage_fp4() { "sage3" } else { "sage2++" })?
        } else {
            opts.set("flash_attn", true)?
        }
        opts.set("batched_cfg", s.batched_cfg)?;
        if model.family == Family::Sdxl {
            opts.set("conv_direct_mode", "auto,diffusion=off")?;
        }
        opts.set("enable_mmap", map_generation_weights(model, adapters))?;
        opts.set("conditioning_cache_size", 2)?;
        opts.set("n_threads", 8)?;
        let mut ctx = null_mut();
        a.check(unsafe { (a.sd_ctx_create)(opts.1.0, &mut ctx) })?;
        let owned = Owned(ctx, a.sd_ctx_free);
        a.check(unsafe {
            (a.sd_ctx_set_progress_callback)(ctx, progress, null_mut(), null_mut())
        })?;
        *self.cancel.ctx.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctx as usize);
        self.ctx = Some((owned, s.vram));
        self.key = key;
        Ok(false)
    }

    // sd_ctx owns this pointer. DGL keys components by loader arguments and
    // file revision, evicting idle components under memory pressure. Mutating
    // placement options on a live context would invalidate those resources.
    fn shared_dgl(&self, vram: f64) -> Option<Ptr> {
        let (ctx, budget) = self.ctx.as_ref()?;
        if *budget != vram {
            return None;
        }
        let dgl = unsafe { (self.api.sd_ctx_get_dgl_ctx)(ctx.0) };
        (!dgl.is_null()).then_some(dgl)
    }

    fn enhance_context(&mut self, j: &TextJob) -> Result<Ptr> {
        if let Some(dgl) = self.shared_dgl(j.vram) {
            return Ok(dgl);
        }
        let key = (j.llm_path.clone(), j.tokenizer.clone(), j.vram.to_bits());
        if let Some((previous, ctx)) = &self.text_ctx && *previous == key {
            return Ok(ctx.0);
        }
        self.text_ctx = None;
        self.release();
        let a = &self.api;
        let dgl = unsafe { (a.sd_dgl_ctx_create)() };
        ensure!(
            !dgl.is_null(),
            "{}",
            crate::tr!(
                "텍스트 인코더 컨텍스트를 만들지 못했습니다",
                "Could not create text encoder context"
            )
        );
        let ctx = Owned(dgl, a.sd_dgl_ctx_free);
        let mapped = if let Some(setting) = std::env::var_os("IW_MMAP") {
            setting != "0"
        } else {
            fs::metadata(&j.llm_path).ok().zip(sysmon::available_host_memory())
                .is_some_and(|(f, (physical, commit))| mapping_fits(f.len(), physical, commit))
        };
        let vram = CString::new(j.vram.to_string())?;
        for (key, value) in [
            (c"auto_fit", c"true"),
            (c"max_vram", vram.as_c_str()),
            (c"enable_mmap", if mapped { c"true" } else { c"false" }),
            (c"n_threads", c"8"),
        ] {
            ensure!(
                unsafe { (a.sd_dgl_ctx_set)(dgl, key.as_ptr(), value.as_ptr()) },
                "{}",
                crate::tr!(
                    "MOSS Image 설정 실패 {:?}",
                    "MOSS Image configuration failed {:?}",
                    key
                )
            );
        }
        self.text_ctx = Some((key,ctx));
        Ok(dgl)
    }

    pub fn generate_text(&mut self, j: &TextJob) -> Result<String> {
        let pictures = media::enhance_pixels(j)?;
        if j.tokenizer.as_os_str().is_empty()
            && self.embedded_tokenizer.as_ref().is_none_or(|(path, _)| path != &j.llm_path)
        {
            let file = gemma_tokenizer(&j.llm_path).context("Cannot load embedded Gemma 4 tokenizer")?;
            self.embedded_tokenizer = Some((j.llm_path.clone(), file));
        }
        let dgl = self.enhance_context(j)?;
        let a = &self.api;
        let names = (0..pictures.len()).map(|i| CString::new(format!("image{i}")))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut tensors = Vec::with_capacity(names.len());
        for image in pictures {
            let shape = [3, image.width() as i64, image.height() as i64];
            let handle = unsafe { (a.sd_tensor_create)(1, 3, shape.as_ptr(),
                image.as_raw().as_ptr(), image.as_raw().len()) };
            ensure!(!handle.is_null(), "{}", crate::tr!("확장용 이미지 텐서 생성 실패", "Cannot create Enhance image tensor"));
            tensors.push(Owned(handle, a.sd_tensor_free));
        }
        let inputs: Vec<DglInput> = names.iter().zip(&tensors).map(|(name,tensor)| DglInput {
            name: name.as_ptr(), kind: 0, value: [tensor.0 as usize, 0],
        }).collect();
        let tokenizer = if j.tokenizer.as_os_str().is_empty() {
            self.embedded_tokenizer.as_ref().unwrap().1.path()
        } else {
            &j.tokenizer
        };
        let source = CString::new(text_gen_script(j, tokenizer))?;
        let mut result = null_mut();
        *self.cancel.dgl.lock().unwrap_or_else(|e| e.into_inner()) = Some(dgl as usize);
        let status = unsafe { (a.sd_dgl_run)(dgl, source.as_ptr(),
            if inputs.is_empty() { std::ptr::null() } else { inputs.as_ptr() }, inputs.len(), &mut result) };
        *self.cancel.dgl.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if status != 0 {
            let error = unsafe { (a.sd_dgl_error)() };
            let message = if error.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(error) }
                    .to_string_lossy()
                    .into_owned()
            };
            self.text_ctx = None;
            bail!(
                "{}",
                crate::tr!(
                    "프롬프트 확장 실패 ({}) {}",
                    "Prompt enhancement failed ({}) {}",
                    status,
                    message
                )
            );
        }
        let owned = Owned(result, a.sd_dgl_result_free);
        let root = unsafe { (a.sd_dgl_result_root)(owned.0) };
        let mut text: Str = std::ptr::null();
        let mut size = 0usize;
        let status = unsafe { (a.sd_dgl_value_get_string)(root, &mut text, &mut size) };
        ensure!(
            status == 0 && !text.is_null(),
            "{}",
            crate::tr!(
                "프롬프트 확장 결과를 읽지 못했습니다",
                "Could not read prompt enhancement result"
            )
        );
        let bytes = unsafe { slice::from_raw_parts(text as *const u8, size) };
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn dgl_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn dgl_path(path: &std::path::Path) -> String {
    dgl_string(&path.to_string_lossy().replace('\\', "/"))
}

fn gemma_tokenizer(path: &Path) -> Result<tempfile::NamedTempFile> {
    use std::io::{Read, Seek, SeekFrom};
    let mut model = fs::File::open(path)?;
    let mut size = [0; 8];
    model.read_exact(&mut size)?;
    let len = u64::from_le_bytes(size);
    ensure!(len <= 16 << 20, "Invalid safetensors header length");
    let mut header = vec![0; len as usize];
    model.read_exact(&mut header)?;
    let json: serde_json::Value = serde_json::from_slice(&header)?;
    let tensor = &json["tokenizer_json"];
    let [start, end]: [u64; 2] = serde_json::from_value(tensor["data_offsets"].clone())?;
    ensure!(tensor["dtype"] == "U8" && start < end && end - start <= 64 << 20
        && end <= model.metadata()?.len() - len - 8, "Invalid embedded tokenizer");
    model.seek(SeekFrom::Start(8 + len + start))?;
    let mut file = tempfile::Builder::new().suffix(".json").tempfile()?;
    ensure!(std::io::copy(&mut model.take(end - start), &mut file)? == end - start,
        "Truncated embedded tokenizer");
    Ok(file)
}

fn text_gen_script(j: &TextJob, tokenizer: &Path) -> String {
    let loader = format!(
        "path = {}, family = \"moss_image\", tokenizer = {}, backend = \"cuda0\"",
        dgl_path(&j.llm_path),
        dgl_path(tokenizer)
    );
    let seed = if j.seed < 0 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| (d.as_nanos() % 2147483647) as i64)
            .unwrap_or(0)
    } else {
        j.seed
    };
    let args = (0..j.image_count()).map(|i| format!("image{i}")).collect::<Vec<_>>().join(", ");
    let pictures = if args.is_empty() { String::new() } else { format!(", images = [{args}]") };
    format!(
        "fn main({args}) {{\n    encoder = load_text_encoder({loader})\n    return generate_text(encoder = encoder, prompt = {}, system = {}, max_length = {}, temperature = {}, top_k = {}, top_p = {}, min_p = {}, repetition_penalty = {}, seed = {}{pictures})\n}}\n",
        dgl_string(&j.prompt),
        dgl_string(&j.system),
        j.max_tokens,
        j.temperature,
        j.top_k,
        j.top_p,
        j.min_p,
        j.repetition_penalty,
        seed,
    )
}

extern "C" fn silent_progress(_: *const Progress, _: Ptr) {}

#[derive(Debug)]
struct RetryUpscaleTile;
impl std::fmt::Display for RetryUpscaleTile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("native upscale failed") }
}
impl std::error::Error for RetryUpscaleTile {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VideoTile { size: u32, direct: bool }
impl VideoTile {
    const LEGACY: Self = Self { size: 256, direct: false };
    const SMALL_DIRECT: Self = Self { size: 256, direct: true };
    fn fallback(self) -> Option<Self> {
        if self == Self::LEGACY { None }
        else if self.direct && self.size > 256 { Some(Self::SMALL_DIRECT) }
        else { Some(Self::LEGACY) }
    }
}

/// Same noncircular 25% overlap plan as sd_tiling_plan_axis; predict the
/// amount of redundant convolution work, not just the number of tiles.
fn video_tile_axis(dimension: u32, tile: u32) -> (u64, u32) {
    if tile >= dimension { return (1, u32::MAX); }
    let extent = dimension - tile;
    let target = extent as f32 / (0.75 * tile as f32);
    let min = extent.div_ceil(tile - 1);
    let max = (2 * extent / tile).max(1).max(min);
    let lo = (target.floor() as u32).clamp(min, max);
    let hi = (target.ceil() as u32).clamp(min, max);
    let loss = |n: u32| (1.0 / n as f32 - 1.0 / target).abs();
    let intervals = if loss(hi) < loss(lo) { hi } else { lo };
    (u64::from(intervals + 1), tile.saturating_sub(extent.div_ceil(intervals)))
}

fn video_tile_plan(w: u32, h: u32, scale: f32, free_vram: Option<u64>, esrgan: bool) -> VideoTile {
    const GIB: u64 = 1 << 30;
    if !esrgan { return VideoTile::LEGACY; }
    let Some(free) = free_vram else { return VideoTile::LEGACY; };
    // Direct convolution skips the huge im2col buffer. Reserve at least 2 GiB
    // for the desktop, driver, weights, allocator and transient graph buffers;
    // the 24 KiB/input-pixel budget is deliberately above measured workspace.
    let budget = free.saturating_sub((free / 5).max(2 * GIB));
    let area = budget.saturating_sub(GIB) / (24 * 1024);
    let mut best = VideoTile::LEGACY;
    let mut score = u64::MAX;
    let mut sizes: Vec<u32> = (8..=24).map(|i| 32 * i).collect();
    for dimension in [w, h] {
        if (256..=768).contains(&dimension) { sizes.push(dimension); }
    }
    for tile in sizes {
        let pixels = u64::from(w.min(tile)) * u64::from(h.min(tile));
        // Scale >2 may use a second native pass on a larger frame. Budget a
        // whole square tile rather than only the first frame's shorter axis.
        let memory_pixels = if scale > 2.0 { u64::from(tile).pow(2) } else { pixels };
        if memory_pixels > area { continue; }
        let (nx, ox) = video_tile_axis(w, tile);
        let (ny, oy) = video_tile_axis(h, tile);
        // Keep real overlap for model-border context, avoiding an apparently
        // cheap layout which leaves just one or two shared input pixels.
        if tile > 256 && (ox < 48 || oy < 48) { continue; }
        let candidate = nx * ny * (pixels + 16 * 1024);
        if candidate < score { score = candidate; best = VideoTile { size: tile, direct: true }; }
    }
    best
}

#[cfg(test)]
#[test]
fn video_tile_plans_are_bounded_and_keep_overlap() {
    const GIB: u64 = 1 << 30;
    assert_eq!(VideoTile { size: 720, direct: true }.fallback(), Some(VideoTile::SMALL_DIRECT));
    assert_eq!(VideoTile::SMALL_DIRECT.fallback(), Some(VideoTile::LEGACY));
    assert_eq!(VideoTile::LEGACY.fallback(), None);
    assert_eq!(video_tile_plan(1280, 720, 2., Some(28 * GIB), true), VideoTile { size: 720, direct: true });
    assert_eq!(video_tile_plan(768, 432, 2., Some(28 * GIB), true), VideoTile { size: 768, direct: true });
    assert_eq!(video_tile_plan(1280, 720, 2., Some(4 * GIB), true), VideoTile::LEGACY);
    assert_eq!(video_tile_plan(1280, 720, 2., None, true), VideoTile::LEGACY);
    assert_eq!(video_tile_plan(1280, 720, 2., Some(28 * GIB), false), VideoTile::LEGACY);
    for (w, h) in [(1920, 1080), (1080, 1920), (1280, 720), (1366, 768), (768, 432), (480, 272), (1000, 1000)] {
        for free in [8 * GIB, 16 * GIB, 28 * GIB] {
            let tile = video_tile_plan(w, h, 2., Some(free), true);
            if tile.size > 256 {
                assert!(video_tile_axis(w, tile.size).1 >= 48);
                assert!(video_tile_axis(h, tile.size).1 >= 48);
                let pixels = u64::from(w.min(tile.size)) * u64::from(h.min(tile.size));
                assert!(pixels * 24 * 1024 + GIB <= free - (free / 5).max(2 * GIB));
            }
        }
    }
}

/// One loaded native image upscaler shared by every frame of a video.
struct RgbUpscaler<'a> {
    api: &'a Api,
    handle: Owned,
    repeats: usize,
    total: f32,
    target: f32,
    optimized: bool,
}
impl<'a> RgbUpscaler<'a> {
    fn new(a: &'a Api, path: &Path, scale: f32, image_progress: bool, tile: VideoTile) -> Result<Self> {
        ensure!((0.0..=8.0).contains(&scale), "Upscale scale must be between 0 and 8");
        let opts = a.options(unsafe { (a.sd_upscaler_opt_create)() })?;
        opts.set("model_path", path.to_string_lossy().as_ref())?;
        opts.set("backend", "cuda0")?;
        opts.set("n_threads", 8)?;
        opts.set("tile_size", i64::from(tile.size))?;
        if tile.direct { opts.set("conv_direct", true)?; }
        let mut handle = null_mut();
        a.check(unsafe { (a.sd_upscaler_create)(opts.1.0, &mut handle) })
            .context(path.display().to_string())?;
        let handle = Owned(handle, a.sd_upscaler_free);
        // No callback means native console progress writes to stdout, corrupting
        // the raw RGB24 media stream. Only image jobs use the textual callback.
        a.check(unsafe {
            (a.sd_upscaler_set_progress_callback)(handle.0, if image_progress { progress } else { silent_progress }, null_mut(), null_mut())
        })?;
        let native = unsafe { (a.sd_upscaler_get_scale)(handle.0) };
        ensure!(native > 0, "Could not read upscale factor");
        let unit = f64::from(native);
        let mut repeats = 1usize;
        while scale > 0.0 && unit.powi(repeats as i32) < f64::from(scale) && repeats < 3 {
            repeats += 1;
        }
        let total = unit.powi(repeats as i32) as f32;
        let target = if scale > 0. { scale } else { total };
        Ok(Self { api: a, handle, repeats, total, target, optimized: tile != VideoTile::LEGACY })
    }
    fn dimensions(&self, w: u32, h: u32) -> Result<(u32, u32)> {
        scaled_dimensions(w, h, self.total)?;
        scaled_dimensions(w, h, self.target)
    }
    fn frame(&self, image: &image::RgbImage, video_resize: Option<&mut crate::video_resize::VideoResize>) -> Result<image::RgbImage> {
        let a = self.api;
        let (w, h) = image.dimensions();
        let (tw, th) = self.dimensions(w, h)?;
        let opt = a.options(unsafe { (a.sd_upscale_opt_create)() })?;
        opt.tensor("image", 3, w, h, image.as_raw())?;
        opt.set("repeats", self.repeats as i64)?;
        let mut result = null_mut();
        let status = unsafe { (a.sd_upscale)(self.handle.0, opt.1.0, &mut result) };
        if let Err(err) = a.check(status) {
            // Out-of-memory is typed; native DGL can wrap an allocation error
            // as generation failure ('upscale failed'). Reattempt only these
            // statuses with the original conservative tile implementation.
            return Err(if self.optimized && matches!(status, 6 | 8) { err.context(RetryUpscaleTile) } else { err });
        }
        ensure!(!result.is_null(), "{}", crate::tr!("업스케일 결과 없음", "No upscale result"));
        let owned = Owned(result, a.sd_result_free);
        let t = unsafe { (a.sd_result_get_image)(owned.0, 0) };
        ensure!(!t.is_null(), "{}", crate::tr!("업스케일 결과 없음", "No upscale result"));
        let bytes = unsafe { a.bytes(t, &owned) }?;
        let nw = unsafe { (a.sd_tensor_dim)(t, 1) as u32 };
        let nh = unsafe { (a.sd_tensor_dim)(t, 2) as u32 };
        let channels = unsafe { (a.sd_tensor_dim)(t, 0) };
        let output = if let Some(plan) = video_resize {
            ensure!(channels == 3 && (nw, nh) == scaled_dimensions(w, h, self.total)?, "Invalid native RGB frame shape");
            plan.resize(bytes)?
        } else {
            let pixels = media::decode_image(nw, nh, channels, bytes)?.into_rgb8();
            if pixels.dimensions() == (tw, th) { pixels } else {
                image::imageops::resize(&pixels, tw, th, image::imageops::FilterType::Lanczos3)
            }
        };
        Ok(output)
    }
}

#[path = "video_cudnn.rs"]
mod video_cudnn;

/// Raw RGB24 worker with bounded buffering. Progress and size use stderr.
/// The parent can terminate this dedicated process even during native inference.
pub fn video_esrgan_worker(path: &Path, scale: f32, w: u32, h: u32) -> Result<()> {
    use std::io::{Read, Write};
    ensure!((1..=8192).contains(&w) && (1..=8192).contains(&h), "Unsupported video dimensions");
    eprintln!("phase loading");
    ensure!((0.0..=8.0).contains(&scale), "Invalid upscale scale");
    let architecture = crate::upscaler_architecture(path);
    let esrgan = matches!(architecture, Some(("esrgan" | "srvgg", _)));
    let legacy = std::env::var("IW_ESRGAN_LEGACY").as_deref() == Ok("1");
    let free = sysmon::available_vram();
    let mut stdin = std::io::stdin().lock();
    let mut count = 0;
    let mut replay = Vec::new();
    if matches!(architecture, Some(("dat" | "hat", _))) {
        let scale = if scale == 0. { 4. } else { scale };
        let (tw, th) = scaled_dimensions(w, h, scale)?;
        ensure!(tw <= 8192 && th <= 8192, "Video output too large: {tw}x{th}");
        let mut model = video_cudnn::TiledModel::new(path, w, h, scale, free.unwrap_or_default(), true)?;
        eprintln!("size {tw} {th}");
        eprintln!("phase first_window");
        let mut output = std::io::stdout().lock();
        let mut frame = image::RgbImage::new(w, h);
        loop {
            let raw = frame.as_mut();
            if stdin.read(&mut raw[..1])? == 0 { break; }
            stdin.read_exact(&mut raw[1..]).context("Incomplete RGB video frame")?;
            output.write_all(model.frame(&frame, false)?.as_raw())?;
            output.flush()?;
            count += 1;
            eprintln!("frame {count}");
        }
        ensure!(count > 0, "No video frames");
        return Ok(());
    }
    if esrgan && !legacy && scale <= 4.
        && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("safetensors") || e.eq_ignore_ascii_case("pth"))
        && std::env::var("IW_ESRGAN_CUDNN").as_deref() != Ok("0")
    {
        match video_cudnn::Model::load(path, w, h, free.unwrap_or_default()) {
            Ok(fast) => {
                let (nw, nh) = scaled_dimensions(w, h, 4.)?;
                let (tw, th) = if scale == 0. { (nw, nh) } else { scaled_dimensions(w, h, scale)? };
                ensure!(tw <= 8192 && th <= 8192, "Video output too large: {tw}x{th}");
                let resize = if (nw, nh) != (tw, th) {
                    Some(crate::video_resize::VideoResize::new(nw, nh, tw, th)?)
                } else { None };
                eprintln!("size {tw} {th}");
                eprintln!("phase first_window");
                (count, replay) = fast.stream(&mut stdin, resize)?;
                if replay.is_empty() {
                    ensure!(count > 0, "No video frames");
                    return Ok(());
                }
                eprintln!("Retrying unfinished batch on the tiled backend");
            }
            Err(err) => eprintln!("Using tiled backend: {err:#}"),
        }
    }
    let api = Api::load()?;
    unsafe { (api.sd_set_log_callback)(log, null_mut(), false) };
    let mut tile = if legacy { VideoTile::LEGACY } else { video_tile_plan(w, h, scale, free, esrgan) };
    let mut model = RgbUpscaler::new(&api, path, scale, false, tile)?;
    let (tw, th) = model.dimensions(w, h)?;
    let (nw, nh) = scaled_dimensions(w, h, model.total)?;
    let mut resize = if (nw, nh) != (tw, th) {
        Some(crate::video_resize::VideoResize::new(nw, nh, tw, th)?)
    } else { None };
    eprintln!("video tile {} direct {}", tile.size, tile.direct);
    ensure!(tw <= 8192 && th <= 8192, "Video output too large: {tw}x{th}");
    if replay.is_empty() {
        eprintln!("size {tw} {th}");
        eprintln!("phase first_window");
    }
    let mut input = replay.as_slice().chain(stdin);
    let mut output = std::io::stdout().lock();
    let mut frame = image::RgbImage::new(w, h);
    loop {
        let raw = frame.as_mut();
        if input.read(&mut raw[..1])? == 0 { break; }
        input.read_exact(&mut raw[1..]).context("Incomplete RGB video frame")?;
        let mut first_error = None;
        let result = loop {
            match model.frame(&frame, resize.as_mut()) {
                Ok(result) => break result,
                Err(err) if err.is::<RetryUpscaleTile>() && tile.fallback().is_some() => {
                    let next = tile.fallback().unwrap();
                    eprintln!("Retrying video upscale with tile {} direct {}: {err:#}", next.size, next.direct);
                    first_error.get_or_insert_with(|| format!("{err:#}"));
                    drop(model); // Release the failed graph before retrying the exact same frame.
                    tile = next;
                    model = RgbUpscaler::new(&api, path, scale, false, tile)
                        .with_context(|| format!("Optimized tile failed: {}", first_error.as_deref().unwrap()))?;
                }
                Err(err) => return Err(if let Some(first) = first_error { err.context(format!("Optimized tile failed: {first}")) } else { err }),
            }
        };
        ensure!(result.dimensions() == (tw, th), "Video output frame has incorrect dimensions");
        output.write_all(result.as_raw())?;
        output.flush()?;
        count += 1;
        eprintln!("frame {count}");
    }
    ensure!(count > 0, "No video frames");
    Ok(())
}

/// Target size for a scale factor, keeping the stable-diffusion.cpp limits.
fn scaled_dimensions(w: u32, h: u32, scale: f32) -> Result<(u32, u32)> {
    let tw = (w as f32 * scale).round().max(1.) as u32;
    let th = (h as f32 * scale).round().max(1.) as u32;
    ensure!(
        tw <= 16384 && th <= 16384 && u64::from(tw) * u64::from(th) <= 64 * 1024 * 1024,
        "{}",
        crate::tr!(
            "업스케일 출력이 너무 큽니다 ({}×{})",
            "Upscale output is too large ({}×{})",
            tw,
            th
        )
    );
    Ok((tw, th))
}

/// Kandinsky ImageSR 2.0 script adapted from dgl-templates/kandinsky_imagesr/upscale.dgl.
const KANDINSKY_UPSCALE: &str = r#"# version: 0.0.0

var {
    dit_path = @DIT@
    vae_path = @VAE@
    input_path = @INPUT@
    output_path = @OUTPUT@
    upscale_factor = @FACTOR@
    creativity = @LEVEL@
}

fn calibrated_timestep(factor, level) {
    x1 = tensor::vector([0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118])
    x2 = tensor::vector([0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30])
    x4 = tensor::vector([0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38])
    levels = [x1, x2, tensor::vector([]), x4][factor - 1]
    # index_select rejects negative levels instead of counting from the end.
    return tensor::index_select(levels, axis = 0, indices = [level])[0]
}

fn double_angle(weight, step) {
    return tensor::mul(weight, tensor::affine(weight, scale = -4, offset = 4))
}

fn hann_window() {
    # Hann(i) = sin(pi*i/1024)^2. Start at 1/32 of the angle and double it five times.
    angle = tensor::mul(tensor::cast(tensor::arange(0, 1024), "f32"), 3.141592653589793 / 32768)
    squared = tensor::mul(angle, angle)
    sine = tensor::mul(angle, tensor::add(1, tensor::mul(squared, tensor::affine(squared, scale = 1 / 120, offset = -1 / 6))))
    return fold([0, 1, 2, 3, 4], tensor::mul(sine, sine), process = double_angle)
}

fn boundary_window(window, index, count) {
    left = tensor::full([512], 1 - math::min(1, index))
    right = tensor::full([512], 1 - math::min(1, count - index - 1))
    return tensor::maximum(window, tensor::concat([left, right], axis = 0))
}

fn pad_indices(length, tile) {
    padded = length + tile - math::min(length, tile)
    indices = tensor::cast(tensor::arange(0, padded), "f64")
    return tensor::cast(tensor::clamp(indices, 0, length - 1), "i64")
}

fn upscale_tile(state, index, pixels, geometry, predict, vae, rng, sigmas, window) {
    cols = geometry.cols
    row = math::floor(index / cols)
    col = index - row * cols
    side = geometry.side
    left = math::min(col * geometry.stride, geometry.width - side)
    top = math::min(row * geometry.stride, geometry.height - side)
    tile = tensor::crop(pixels, axes = [0, 1], start = [left, top], size = [side, side])
    enlarged = tensor::clamp(tensor::interpolate(tile, [1024, 1024], mode = "bicubic"), 0, 1)
    encoded = vae_encode(vae, enlarged, rng = rng, posterior = "mode")
    # ImageSR uses the FLUX VAE scale without its latent shift.
    latent = tensor::mul(encoded, 0.3611)
    restored = sample(latent, sigmas, predict = predict, method = "euler", rng = rng)
    decoded = vae_decode(vae, tensor::div(restored, 0.3611), dtype = "f32")

    wx = boundary_window(window, col, cols)
    wy = boundary_window(window, row, geometry.rows)
    weight = tensor::mul(wx, tensor::reshape(wy, [1, 1024]))
    x = left * geometry.factor
    y = top * geometry.factor
    pad = [x, geometry.width * geometry.factor - x - 1024, y, geometry.height * geometry.factor - y - 1024]
    return {
        pixels = tensor::add(state.pixels, tensor::pad(tensor::mul(decoded, weight), pad)),
        weights = tensor::add(state.weights, tensor::pad(weight, pad))
    }
}

fn main() {
    factor = upscale_factor
    side = math::ceil_div(1024, factor)
    timestep = calibrated_timestep(factor, creativity)
    dit = load_dit(dit_path, family = "kandinsky_imagesr", attn_type = "flash")
    vae = load_vae(vae_path, family = "flux")
    input = image::to_f32(image::load(input_path), channels = 3)
    shape = tensor::shape(input)
    stride = math::floor(3 * side / 4)
    padded_x = tensor::index_select(input, axis = 0, indices = pad_indices(shape[0], side))
    pixels = tensor::index_select(padded_x, axis = 1, indices = pad_indices(shape[1], side))
    padded = tensor::shape(pixels)
    width = padded[0]
    height = padded[1]
    cols = 1 + math::ceil_div(width - side, stride)
    rows = 1 + math::ceil_div(height - side, stride)
    geometry = {width = width, height = height, cols = cols, rows = rows, side = side, stride = stride, factor = factor}
    initial = {pixels = tensor::zeros([width * factor, height * factor, 3, 1]), weights = tensor::zeros([width * factor, height * factor])}
    tiles = tensor::to_list(tensor::arange(0, cols * rows))
    sum = fold(tiles, initial, process = upscale_tile, pixels = pixels, geometry = geometry, predict = predictor(dit, {}),
               vae = vae, rng = make_rng("cuda", seed = 42), sigmas = tensor::vector([timestep, 0.0]), window = hann_window())
    cropped = tensor::crop(tensor::div(sum.pixels, sum.weights), axes = [0, 1], start = [0, 0], size = [shape[0] * factor, shape[1] * factor])
    output = image::to_u8(cropped)
    saved_path = image::save(output_path, output)
    return {output_path = saved_path}
}
"#;

fn kandinsky_upscale_script(
    dit: &Path,
    vae: &Path,
    input: &Path,
    output: &Path,
    factor: u32,
) -> String {
    // At 1x, level 5 (sigma 0.07) is the first available row in 19-step exports.
    let level = if factor == 1 && kandinsky_short_schedule(dit) {
        "5"
    } else {
        "4"
    };
    KANDINSKY_UPSCALE
        .replace("@LEVEL@", level)
        .replace("@DIT@", &dgl_path(dit))
        .replace("@VAE@", &dgl_path(vae))
        .replace("@INPUT@", &dgl_path(input))
        .replace("@OUTPUT@", &dgl_path(output))
        .replace("@FACTOR@", &factor.to_string())
}

#[cfg(test)]
mod engine_tests {
    use super::*;

    #[test]
    fn wan_context_only_reuses_the_same_gguf_pair() -> Result<()> {
        let mut model = Model {
            id: "wan2.2_t2v_turbo".into(),
            family: Family::Wan22,
            files: BTreeMap::from([
                ("diffusion_model_path".into(), "low.gguf".into()),
                ("high_noise_diffusion_model_path".into(), "high.GGUF".into()),
            ]),
            missing: vec![],
            preset_lora: None,
        };
        let mut settings = model.defaults();
        let lora = [("light.safetensors".into(), 1.5, false)];
        let key = context_key(&model, &settings, &lora)?;
        model.id = "wan2.2_t2v".into();
        assert_eq!(key, context_key(&model, &settings, &[])?);
        settings.sage = true;
        assert_ne!(key, context_key(&model, &settings, &lora)?);
        settings.sage = false;
        model.files.insert("diffusion_model_path".into(), "new.gguf".into());
        assert_ne!(key, context_key(&model, &settings, &lora)?);
        model.files.insert("diffusion_model_path".into(), "low.safetensors".into());
        assert_ne!(context_key(&model, &settings, &lora)?, context_key(&model, &settings, &[])?);
        Ok(())
    }

    #[test]
    fn direct_loading_requires_room_and_preserves_streaming() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("weights.safetensors");
        fs::write(&file, [1])?;
        let mut model = Model {
            id: "test".into(),
            family: Family::Sdxl,
            files: BTreeMap::from([("model_path".into(), file)]),
            missing: vec![],
            preset_lora: None,
        };
        let mut settings = model.defaults();
        assert!(direct_load(&model, &settings, 28 << 30));
        assert!(!direct_load(&model, &settings, 8 << 30));
        settings.vram = 12.;
        assert!(!direct_load(&model, &settings, 28 << 30));
        settings.vram = 0.;
        model.family = Family::Wan22;
        assert!(!direct_load(&model, &settings, 28 << 30));
        assert!(!direct_video_load(&model, &settings, &[], 28 << 30));
        model.files.insert("diffusion_model_path".into(), dir.path().join("weights.safetensors"));
        for family in [Family::Wan22, Family::MiniMaxH3] {
            model.family = family;
            assert!(direct_video_load(&model, &settings, &[], 28 << 30));
            assert!(!direct_video_load(&model, &settings, &[], 24 << 30));
            settings.vram = 16.;
            assert!(!direct_video_load(&model, &settings, &[], 32 << 30));
            settings.vram = 0.;
        }
        model.family = Family::Flux1;
        let packed = dir.path().join("weights.GGUF");
        fs::write(&packed, [1])?;
        model.files.insert("model_path".into(), packed);
        assert!(!direct_load(&model, &settings, 28 << 30));
        Ok(())
    }
}
