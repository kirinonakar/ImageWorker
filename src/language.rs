use std::sync::atomic::{AtomicBool, Ordering};

static ENGLISH: AtomicBool = AtomicBool::new(false);

/// Returns true when English messages are active.
pub fn english() -> bool {
    ENGLISH.load(Ordering::Relaxed)
}

/// Uses the saved language ("ko"/"en"); unset follows the Windows display language.
pub fn apply_language(saved: Option<&str>) {
    let en = match saved {
        Some("en") => true,
        Some("ko") => false,
        _ => !system_korean(),
    };
    ENGLISH.store(en, Ordering::Relaxed);
}

/// Windows 표시 언어가 한국어인지 확인한다(기본 LANGID 0x12).
fn system_korean() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserDefaultUILanguage() -> u16;
    }
    (unsafe { GetUserDefaultUILanguage() } & 0x3ff) == 0x12
}

/// Picks Korean or English text for the current language.
pub fn t(ko: &'static str, en: &'static str) -> &'static str {
    if english() { en } else { ko }
}

#[macro_export]
macro_rules! tr {
    ($ko:literal, $en:literal $(, $arg:expr)* $(,)?) => {
        if $crate::english() {
            format!($en $(, $arg)*)
        } else {
            format!($ko $(, $arg)*)
        }
    };
}
