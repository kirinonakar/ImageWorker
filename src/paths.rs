use std::path::{Path, PathBuf};

pub fn home() -> PathBuf {
    std::env::var_os("IMAGEWORKER_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::current_exe()
                .unwrap()
                .parent()
                .unwrap()
                .to_owned()
        })
}
/// 파일명에 넣을 현재 로컬 시각을 `yyyyMMdd_HHmmss` 형식으로 만든다.
pub fn file_stamp() -> String {
    #[repr(C)]
    #[derive(Default)]
    struct WinTime {
        year: u16,
        month: u16,
        day_of_week: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        milliseconds: u16,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLocalTime(time: *mut WinTime);
    }
    let mut t = WinTime::default();
    unsafe { GetLocalTime(&mut t) };
    format!(
        "{:04}{:02}{:02}_{:02}{:02}{:02}",
        t.year, t.month, t.day, t.hour, t.minute, t.second
    )
}
/// 같은 이름의 파일이 이미 있으면 뒤에 `_01`, `_02` … 를 붙여 빈 경로를 찾는다.
pub fn unique_path(path: PathBuf) -> PathBuf {
    unique_path_avoiding(path, &[])
}
/// 아직 파일이 없어도 다른 작업이 쓰기로 한 `taken` 경로까지 피해 빈 경로를 찾는다.
pub fn unique_path_avoiding(path: PathBuf, taken: &[PathBuf]) -> PathBuf {
    let free = |p: &Path| !p.exists() && !taken.iter().any(|t| t == p);
    if free(&path) {
        return path;
    }
    let stem = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let ext = path
        .extension()
        .map(|x| format!(".{}", x.to_string_lossy()))
        .unwrap_or_default();
    let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    // 이미 붙은 `_01` 번호는 떼고 다시 매겨 `_01_01` 같은 이름이 생기지 않게 한다.
    let base = match stem.rsplit_once('_') {
        Some((head, tail))
            if !tail.is_empty() && tail.len() <= 3 && tail.bytes().all(|b| b.is_ascii_digit()) =>
        {
            head.to_string()
        }
        _ => stem,
    };
    (1u32..)
        .map(|i| dir.join(format!("{base}_{i:02}{ext}")))
        .find(|p| free(p))
        .unwrap()
}
