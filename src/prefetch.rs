//! Warm reclaimable Windows file pages during selection and video generation.
//! No CUDA allocations or persistent model copies.
use crate::{Catalog, Family, Job, Model, Settings, sysmon};
use std::{
    fs::File,
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    path::PathBuf,
    ptr::null,
    sync::Arc,
    thread,
    time::Duration,
};
use windows_sys::Win32::System::{Memory::*, Threading::GetCurrentProcess};

pub fn paths(model: &Model, settings: &Settings, cat: &Catalog) -> Vec<PathBuf> {
    ordered_paths(
        model,
        settings
            .loras
            .iter()
            .filter_map(|a| cat.loras.get(&a.name).map(|p| (p, a.high))),
    )
}

fn ordered_paths<'a>(
    model: &Model,
    adapters: impl Iterator<Item = (&'a PathBuf, bool)>,
) -> Vec<PathBuf> {
    if !model.missing.is_empty() {
        return Vec::new();
    }
    // Read small conditioning components first. A unified checkpoint can
    // supply more than one component, including through manual overrides.
    let mut paths = Vec::new();
    for key in [
        "model_path",
        "clip_l_path",
        "clip_g_path",
        "t5xxl_path",
        "llm_path",
        "high_noise_diffusion_model_path",
        "diffusion_model_path",
        "ltx_spatial",
        "vae_path",
        "audio_vae_path",
    ] {
        if let Some(path) = model.files.get(key)
            && !paths.contains(path)
        {
            paths.push(path.clone());
        }
    }
    // I2V encodes the source before the prompt. Keep the VAE ahead of the DiT.
    if ((model.family == Family::Wan22 && model.auto_aspect()) || model.family == Family::MiniMaxH3)
        && let Some(vae) = model.files.get("vae_path")
        && let Some(i) = paths.iter().position(|p| p == vae)
    {
        paths[..=i].rotate_right(1);
    }
    // Wan runs the high-noise expert first. Its adapters must be ready
    // before streaming the much larger low-noise file.
    let mut high_end = model
        .files
        .get("diffusion_model_path")
        .and_then(|low| paths.iter().position(|p| p == low))
        .unwrap_or(paths.len());
    for (path, high) in adapters {
        if high && model.family == Family::Wan22 {
            if let Some(i) = paths.iter().position(|p| p == path) {
                if i < high_end {
                    continue;
                }
                paths.remove(i);
            }
            paths.insert(high_end, path.clone());
            high_end += 1;
        } else if !paths.contains(path) {
            paths.push(path.clone());
        }
    }
    paths
}

// Selection hints give way to the actual job (including queued jobs and
// CLI requests). Windows skips pages already present in the file cache.
pub fn start(paths: Vec<PathBuf>) -> Option<Arc<()>> {
    schedule(paths, Duration::from_millis(800))
}

pub(crate) fn start_video(job: &Job) -> Option<Arc<()>> {
    let paths = ordered_paths(
        &job.model,
        job.adapters.iter().map(|(p, _, high)| (p, *high)),
    );
    schedule(paths, Duration::ZERO)
}

fn schedule(paths: Vec<PathBuf>, delay: Duration) -> Option<Arc<()>> {
    if paths.is_empty() || std::env::var_os("IW_READ_AHEAD").is_some_and(|v| v == "0") {
        return None;
    }
    let token = Arc::new(());
    let weak = Arc::downgrade(&token);
    thread::Builder::new()
        .name("model-read-ahead".into())
        .spawn(move || {
            thread::sleep(delay);
            let mut budget =
                sysmon::available_host_memory().map_or(0, |(ram, _)| ram.saturating_sub(6 << 30));
            for path in paths {
                if weak.strong_count() == 0 || budget == 0 {
                    break;
                }
                let Ok(file) = File::open(path) else { continue };
                let Ok(meta) = file.metadata() else { continue };
                if !meta.is_file() || meta.len() == 0 {
                    continue;
                }
                // Large video checkpoints may exceed the remaining cache budget.
                // Warm their leading pages instead of skipping the entire expert.
                let bytes = budget.min(meta.len());
                budget -= bytes;
                hint(&file, bytes as usize, || {
                    weak.strong_count() > 0
                        && sysmon::available_host_memory().is_some_and(|(ram, _)| ram >= 6 << 30)
                });
            }
        })
        .ok()?;
    Some(token)
}

fn hint(file: &File, len: usize, active: impl Fn() -> bool) -> usize {
    const CHUNK: usize = 32 << 20;
    // The file stays open through unmap. Never dereference model data here.
    let raw =
        unsafe { CreateFileMappingW(file.as_raw_handle(), null(), PAGE_READONLY, 0, 0, null()) };
    if raw.is_null() {
        return 0;
    }
    let mapping = unsafe { OwnedHandle::from_raw_handle(raw) };
    let view = unsafe { MapViewOfFile(mapping.as_raw_handle(), FILE_MAP_READ, 0, 0, len) };
    if view.Value.is_null() {
        return 0;
    }
    let mut offset = 0;
    while offset < len && active() {
        let range = WIN32_MEMORY_RANGE_ENTRY {
            VirtualAddress: view.Value.wrapping_byte_add(offset),
            NumberOfBytes: (len - offset).min(CHUNK),
        };
        if unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0) } == 0 {
            break;
        }
        offset += range.NumberOfBytes;
    }
    unsafe { UnmapViewOfFile(view) };
    offset
}

#[cfg(test)]
#[test]
fn selected_components_and_adapters_are_unique_and_ordered() {
    let mut cat = Catalog::default();
    cat.loras.insert("turbo".into(), "adapter".into());
    let mut model = Model {
        id: "test".into(),
        family: Family::Wan22,
        files: [
            ("high_noise_diffusion_model_path", "high"),
            ("diffusion_model_path", "low"),
            ("t5xxl_path", "text"),
            ("vae_path", "vae"),
            ("clip_l_path", "text"),
        ]
        .into_iter()
        .map(|(k, p)| (k.into(), p.into()))
        .collect(),
        missing: vec![],
        preset_lora: None,
    };
    let mut settings = model.defaults();
    for high in [false, true] {
        settings.loras.push(crate::Lora {
            name: "turbo".into(),
            weight: 1.,
            high,
        });
    }
    assert_eq!(
        paths(&model, &settings, &cat),
        ["text", "high", "adapter", "low", "vae"].map(PathBuf::from)
    );
    model.id = "wan2.2_i2v_turbo".into();
    assert_eq!(
        paths(&model, &settings, &cat),
        ["vae", "text", "high", "adapter", "low"].map(PathBuf::from)
    );
    model.missing.push("missing".into());
    assert!(paths(&model, &settings, &cat).is_empty());
}

#[cfg(test)]
#[test]
fn pika_warms_input_and_conditioning_before_diffusion() {
    let model = Model {
        id: crate::model::PIKA_FL.into(),
        family: Family::MiniMaxH3,
        files: [
            ("diffusion_model_path", "dit"),
            ("llm_path", "text"),
            ("vae_path", "video"),
            ("audio_vae_path", "audio"),
        ]
        .into_iter()
        .map(|(k, p)| (k.into(), p.into()))
        .collect(),
        missing: vec![],
        preset_lora: None,
    };
    assert_eq!(
        ordered_paths(&model, std::iter::empty()),
        ["video", "text", "dit", "audio"].map(PathBuf::from)
    );
}
