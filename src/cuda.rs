use anyhow::{Context, Result, ensure};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

pub const DEFAULT_CUDA: &str = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64";

fn version(dir: &Path, prefix: &str) -> Option<Vec<u32>> {
    let suffix = dir.file_name()?.to_str()?.strip_prefix(prefix)?;
    suffix.split('.').map(|part| part.parse().ok()).collect()
}

fn has_blas(bin: &Path) -> bool {
    bin.join("cublas64_13.dll").is_file() && bin.join("cublasLt64_13.dll").is_file()
}

fn toolkit_bin(root: &Path) -> Option<PathBuf> {
    let bin = root.join("bin/x64");
    has_blas(&bin).then_some(bin)
}

// ComfyUI portable intentionally spells its Python directory "python_embeded".
fn portable_bin(root: &Path) -> Option<PathBuf> {
    ["python_embeded", "python_embedded"]
        .into_iter()
        .map(|dir| {
            root.join(dir)
                .join("Lib")
                .join("site-packages")
                .join("torch")
                .join("lib")
        })
        .find(|bin| has_blas(bin) && bin.join("cudnn64_9.dll").is_file())
}

fn installed_cuda(root: &Path) -> Option<PathBuf> {
    std::fs::read_dir(root)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let dir = entry.path();
            Some((version(&dir, "v13.")?, toolkit_bin(&dir)?))
        })
        .max()
        .map(|(_, bin)| bin)
}

pub fn runtime_dir(configured: &Path) -> PathBuf {
    if !configured.as_os_str().is_empty() {
        return portable_bin(configured)
            .or_else(|| toolkit_bin(configured))
            .unwrap_or_else(|| configured.to_owned());
    }
    std::env::var_os("CUDA_PATH")
        .and_then(|root| toolkit_bin(Path::new(&root)))
        .or_else(|| {
            installed_cuda(
                &PathBuf::from(std::env::var_os("ProgramFiles")?)
                    .join("NVIDIA GPU Computing Toolkit")
                    .join("CUDA"),
            )
        })
        .unwrap_or_else(|| DEFAULT_CUDA.into())
}

// File timestamps can change during installation or repair. Compare the SDK
// and CUDA versions numerically (v9.29/bin/13.5/x64).
fn installed_cudnn(root: &Path) -> Option<PathBuf> {
    walkdir::WalkDir::new(root)
        .min_depth(5)
        .max_depth(5)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file() && e.file_name() == "cudnn64_9.dll")
        .filter_map(|e| {
            let bin = e.path().parent()?;
            let cuda = bin.parent()?;
            let sdk = cuda.parent()?.parent()?;
            if !bin.ends_with("x64") || !cuda.parent()?.ends_with("bin") {
                return None;
            }
            Some((version(sdk, "v9.")?, version(cuda, "13.")?, bin.to_owned()))
        })
        .max()
        .map(|(_, _, bin)| bin)
}

pub(crate) fn runtime_dirs(configured: &Path) -> Vec<PathBuf> {
    let mut paths = vec![runtime_dir(configured)];
    if !paths[0].join("cudnn64_9.dll").is_file()
        && let Some(programs) = std::env::var_os("ProgramFiles")
    {
        paths.extend(installed_cudnn(
            &PathBuf::from(programs).join("NVIDIA").join("CUDNN"),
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
fn portable_root_selects_its_own_cuda_and_cudnn() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("ComfyUI portable");
    let lib = root.join("python_embeded/Lib/site-packages/torch/lib");
    std::fs::create_dir_all(&lib)?;
    for name in ["cublas64_13.dll", "cublasLt64_13.dll", "cudnn64_9.dll"] {
        std::fs::write(lib.join(name), [])?;
    }
    assert_eq!(runtime_dir(&root), lib);
    assert_eq!(runtime_dir(&lib), lib);
    assert_eq!(runtime_dirs(&root)[0], lib);
    std::fs::remove_file(lib.join("cublasLt64_13.dll"))?;
    assert_eq!(runtime_dir(&root), root);
    Ok(())
}

#[test]
fn resolves_cuda_13_and_cudnn_by_version_and_honors_overrides() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    for name in ["v13.5", "v12.8", "v13.0"] {
        let bin = root.join(name).join("bin/x64");
        std::fs::create_dir_all(&bin)?;
        for dll in ["cublas64_13.dll", "cublasLt64_13.dll"] {
            std::fs::write(bin.join(dll), [])?;
        }
    }
    assert_eq!(installed_cuda(root), Some(root.join("v13.5/bin/x64")));
    assert_eq!(runtime_dir(&root.join("v13.0")), root.join("v13.0/bin/x64"));
    assert_eq!(runtime_dir(&root.join("custom")), root.join("custom"));
    for name in [
        "v9.29/bin/13.5",
        "v9.29/bin/12.9",
        "v9.9/bin/13.1",
        "v9.18/bin/13.1",
    ] {
        let bin = root.join(name).join("x64");
        std::fs::create_dir_all(&bin)?;
        std::fs::write(bin.join("cudnn64_9.dll"), [])?;
    }
    assert_eq!(installed_cudnn(root), Some(root.join("v9.29/bin/13.5/x64")));
    Ok(())
}
