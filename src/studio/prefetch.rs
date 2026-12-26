//! Ask Windows to bring the selected model into reclaimable file pages while
//! the user edits the prompt. No CUDA allocations or persistent model copies.
use imageworker::{Family, Model, sysmon};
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

pub(super) fn paths(model: &Model) -> Vec<PathBuf> {
    if model.family != Family::Ltx25 || !model.missing.is_empty() {
        return Vec::new();
    }
    [
        "llm_path",
        "diffusion_model_path",
        "ltx_spatial",
        "vae_path",
        "audio_vae_path",
    ]
    .into_iter()
    .filter_map(|key| model.files.get(key).cloned())
    .collect()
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
                hint(&file, meta.len() as usize, || weak.strong_count() > 0);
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
fn read_ahead_is_cancellable_and_read_only() {
    use std::io::Write;
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"model").unwrap();
    assert_eq!(hint(&file, 5, || false), 0);
    assert_eq!(hint(&file, 5, || true), 5);
    assert_eq!(file.metadata().unwrap().len(), 5);
}
