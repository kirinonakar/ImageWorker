//! A shortcut on the Studio HWND, not on a particular GPUI focus path. The
//! window can receive keyboard messages before any editor/control has focus.
use gpui::Window;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use windows_sys::Win32::{
    Foundation::{HWND, LPARAM, LRESULT, WPARAM},
    UI::{
        Input::KeyboardAndMouse::{
            GetKeyState, VK_CONTROL, VK_F11, VK_LWIN, VK_MENU, VK_RWIN, VK_SHIFT,
        },
        Shell::{DefSubclassProc, RemoveWindowSubclass, SetWindowSubclass},
        WindowsAndMessaging::{
            IsZoomed, SC_MAXIMIZE, SC_RESTORE, SendMessageW, WM_KEYDOWN, WM_NCDESTROY,
            WM_SYSCOMMAND,
        },
    },
};

pub(super) fn install(window: &Window) {
    let Ok(handle) = HasWindowHandle::window_handle(window) else {
        return;
    };
    let RawWindowHandle::Win32(raw) = handle.as_raw() else {
        return;
    };
    let installed = install_on(raw.hwnd.get() as HWND);
    debug_assert!(installed, "failed to install Studio's F11 shortcut");
}

// Called on the owning thread. No mutable state or process-wide key hook.
fn install_on(hwnd: HWND) -> bool {
    unsafe { SetWindowSubclass(hwnd, Some(shortcut_proc), 1, 0) != 0 }
}

unsafe extern "system" fn shortcut_proc(
    hwnd: HWND,
    msg: u32,
    key: WPARAM,
    param: LPARAM,
    id: usize,
    _: usize,
) -> LRESULT {
    unsafe {
        if msg == WM_KEYDOWN
            && key == VK_F11 as WPARAM
            && [VK_SHIFT, VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN]
                .into_iter()
                .all(|vk| GetKeyState(vk as i32) >= 0)
        {
            // Bit 30 indicates an auto-repeat. Dispatch the same command as the
            // title-bar button; restore uses Windows' saved normal placement.
            if param & (1 << 30) == 0 {
                let command = if IsZoomed(hwnd) != 0 {
                    SC_RESTORE
                } else {
                    SC_MAXIMIZE
                };
                SendMessageW(hwnd, WM_SYSCOMMAND, command as WPARAM, 0);
            }
            return 0;
        }
        if msg == WM_NCDESTROY {
            RemoveWindowSubclass(hwnd, Some(shortcut_proc), id);
        }
        DefSubclassProc(hwnd, msg, key, param)
    }
}
