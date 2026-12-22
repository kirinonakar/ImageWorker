//! Embeds app.ico as resource 1 so the executable, taskbar and title bar use app.png.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=app.rc");
    println!("cargo:rerun-if-changed=app.ico");
    println!("cargo:rerun-if-changed=app.png");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let Some(rc) = compiler() else {
        println!("cargo:warning=rc.exe not found; application icon was not embedded");
        return;
    };
    let res = out.join("app.res");
    let status = Command::new(&rc)
        .current_dir(&root)
        .arg("/nologo")
        .arg(format!("/fo{}", res.display()))
        .arg(format!("/I{}", root.display()))
        .arg(root.join("app.rc"))
        .status();
    match status {
        Ok(s) if s.success() => println!("cargo:rustc-link-arg-bins={}", res.display()),
        Ok(s) => println!("cargo:warning=rc.exe failed ({s}); application icon was not embedded"),
        Err(e) => println!("cargo:warning=rc.exe could not run ({e}); application icon was not embedded"),
    }
}

fn compiler() -> Option<PathBuf> {
    if let Some(path) = env::var_os("RC") {
        return Some(PathBuf::from(path));
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let exe = dir.join("rc.exe");
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    let kits = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(&kits)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with("10."))
        })
        .collect();
    versions.sort();
    versions.reverse();
    for version in versions.into_iter().chain(std::iter::once(kits)) {
        for arch in ["x64", "x86"] {
            let exe = version.join(arch).join("rc.exe");
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}
