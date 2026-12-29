use anyhow::{Context, Result, ensure};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

pub const DEFAULT_CUDA: &str = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64";

pub(crate) fn runtime_dir(configured: &Path) -> &Path {
    if configured.as_os_str().is_empty() {
        Path::new(DEFAULT_CUDA)
    } else {
        configured
    }
}

// Standalone NVIDIA installers keep CUDA 12 and 13 builds with identical DLL names.
fn installed_cudnn(root: &Path) -> Option<PathBuf> {
    walkdir::WalkDir::new(root)
        .max_depth(5)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file() && e.file_name() == "cudnn64_9.dll")
        .filter_map(|e| e.path().parent().map(Path::to_owned))
        .filter(|d| {
            d.ends_with("x64")
                && d.parent()
                    .and_then(Path::file_name)
                    .is_some_and(|v| v.to_string_lossy().starts_with("13."))
        })
        .max_by_key(|d| {
            d.join("cudnn64_9.dll")
                .metadata()
                .and_then(|m| m.modified())
                .ok()
        })
}

pub(crate) fn runtime_dirs(configured: &Path) -> Vec<PathBuf> {
    let mut paths = vec![runtime_dir(configured).to_owned()];
    if let Some(programs) = std::env::var_os("ProgramFiles") {
        paths.extend(installed_cudnn(
            &PathBuf::from(programs).join("NVIDIA/CUDNN"),
        ));
    }
    paths.extend(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    ));
    paths
}

/// Give each worker the selected CUDA folder and CUDA 13 cuDNN before inherited PATH.
/// Never change the parent process environment or an already loaded runtime.
pub fn command(exe: &Path, configured: &Path) -> Result<Command> {
    let paths = runtime_dirs(configured);
    let mut cmd = Command::new(exe);
    cmd.env("PATH", std::env::join_paths(paths)?);
    Ok(cmd)
}

/// Check the build version before running kernels, even if PATH only contains CUDA 12 cuDNN.
pub fn cudnn() -> Result<libloading::Library> {
    let lib = unsafe { libloading::Library::new("cudnn64_9.dll") }
        .context("CUDA 13 / cuDNN 9: cudnn64_9.dll")?;
    let version =
        unsafe { lib.get::<unsafe extern "C" fn() -> usize>(b"cudnnGetCudartVersion\0")?() };
    ensure!(
        version / 1000 == 13,
        "cuDNN 9 for CUDA 13 required (found {version})"
    );
    Ok(lib)
}

#[test]
fn standalone_cudnn_excludes_other_cuda_majors() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    for v in ["12.9", "13.1"] {
        let bin = root.join("v9.18/bin").join(v).join("x64");
        std::fs::create_dir_all(&bin)?;
        std::fs::write(bin.join("cudnn64_9.dll"), [])?;
        assert_eq!(installed_cudnn(root), (v == "13.1").then_some(bin));
    }
    Ok(())
}
