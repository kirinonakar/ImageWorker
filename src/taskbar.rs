use crate::studio::Studio;
use gpui::{App, Entity, Window};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use windows::Win32::{
    Foundation::HWND,
    System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance},
    UI::Shell::{ITaskbarList3, TBPF_INDETERMINATE, TBPF_NOPROGRESS, TBPF_NORMAL, TaskbarList},
};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Progress {
    Idle,
    Waiting,
    Running(u64),
}

impl Progress {
    pub fn new(busy: bool, percent: Option<f32>) -> Self {
        if !busy {
            Self::Idle
        } else if let Some(p) = percent.filter(|p| *p > 0.) {
            Self::Running((p.min(100.) * 10.).round().max(1.) as u64)
        } else {
            Self::Waiting
        }
    }
}

pub fn install(window: &Window, studio: &Entity<Studio>, cx: &mut App) {
    let Ok(handle) = HasWindowHandle::window_handle(window) else {
        return;
    };
    let RawWindowHandle::Win32(raw) = handle.as_raw() else {
        return;
    };
    let hwnd = HWND(raw.hwnd.get() as _);
    // GPUI initializes OLE on this thread. Observe notifications even when
    // the minimized window isn't painting frames.
    let Ok(bar) =
        (unsafe { CoCreateInstance::<_, ITaskbarList3>(&TaskbarList, None, CLSCTX_INPROC_SERVER) })
    else {
        return;
    };
    if unsafe { bar.HrInit() }.is_err() {
        return;
    }
    let mut last = Progress::Idle;
    cx.observe(studio, move |studio, cx| {
        let next = studio.read(cx).taskbar_progress();
        if next == last {
            return;
        }
        let result = unsafe {
            match next {
                Progress::Idle => bar.SetProgressState(hwnd, TBPF_NOPROGRESS),
                Progress::Waiting => bar.SetProgressState(hwnd, TBPF_INDETERMINATE),
                Progress::Running(value) => {
                    if !matches!(last, Progress::Running(_))
                        && bar.SetProgressState(hwnd, TBPF_NORMAL).is_err()
                    {
                        return;
                    }
                    bar.SetProgressValue(hwnd, value, 1000)
                }
            }
        };
        if result.is_ok() {
            last = next;
        }
    })
    .detach();
}

#[test]
fn progress_states() {
    assert_eq!(Progress::new(true, None), Progress::Waiting);
    assert_eq!(Progress::new(true, Some(0.)), Progress::Waiting);
    assert_eq!(Progress::new(true, Some(23.4)), Progress::Running(234));
    assert_eq!(Progress::new(true, Some(101.)), Progress::Running(1000));
    assert_eq!(Progress::new(false, Some(100.)), Progress::Idle);
}
