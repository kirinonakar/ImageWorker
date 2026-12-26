//! Ask Windows to bring the selected model into reclaimable file pages while
//! the user edits the prompt. No CUDA allocations or persistent model copies.
use imageworker::{Catalog, Model, Settings, sysmon};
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

pub(super) fn paths(model: &Model, settings: &Settings, cat: &Catalog) -> Vec<PathBuf> {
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
    for adapter in &settings.loras {
        if let Some(path) = cat.loras.get(&adapter.name)
            && !paths.contains(path)
        {
            paths.push(path.clone());
        }
    }
    paths
}

// The worker owns the only strong reference. Starting a job or changing
// selection cancels hints without waiting on a disk read.
pub(super) fn start(paths: Vec<PathBuf>) -> Option<Arc<()>> {
    if paths.is_empty() || std::env::var_os("IW_READ_AHEAD").is_some_and(|v| v == "0") {
        return None;
    }
    let token = Arc::new(());
    let weak = Arc::downgrade(&token);
    thread::Builder::new()
        .name("model-read-ahead".into())
        .spawn(move || {
            thread::sleep(Duration::from_millis(800));
            let mut budget =
                sysmon::available_host_memory().map_or(0, |(ram, _)| ram.saturating_sub(6 << 30));
            for path in paths {
                if weak.strong_count() == 0 || budget == 0 {
                    break;
                }
                let Ok(file) = File::open(path) else { continue };
                let Ok(meta) = file.metadata() else { continue };
                if !meta.is_file() || meta.len() == 0 || meta.len() > budget {
                    continue;
                }
                budget -= meta.len();
                hint(&file, meta.len() as usize, || {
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
        family: imageworker::Family::Wan22,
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
        settings.loras.push(imageworker::Lora {
            name: "turbo".into(),
            weight: 1.,
            high,
        });
    }
    assert_eq!(
        paths(&model, &settings, &cat),
        ["text", "high", "low", "vae", "adapter"].map(PathBuf::from)
    );
    model.missing.push("missing".into());
    assert!(paths(&model, &settings, &cat).is_empty());
}

#[cfg(test)]
#[test]
fn read_ahead_is_cancellable_and_read_only() {
    use std::io::Write;
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"model").unwrap();
    assert_eq!(hint(&file, 5, || false), 0);
    assert_eq!(hint(&file, 5, || true), 5);
    assert_eq!(file.metadata().unwrap().len(), 5);
}
