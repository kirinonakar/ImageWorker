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

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::UI::{
        Input::KeyboardAndMouse::{GetKeyboardState, SetKeyboardState},
        WindowsAndMessaging::{CreateWindowExW, DestroyWindow, HWND_MESSAGE, WS_OVERLAPPEDWINDOW},
    };

    #[test]
    fn f11_toggles_receiving_window_once_without_focus() {
        // A message-only window supports native window commands but is never
        // drawn on the user's desktop and cannot own keyboard focus.
        struct Fixture(HWND, [u8; 256]);
        impl Drop for Fixture {
            fn drop(&mut self) {
                unsafe {
                    DestroyWindow(self.0);
                    SetKeyboardState(self.1.as_ptr());
                }
            }
        }
        unsafe {
            let mut saved = [0; 256];
            assert_ne!(GetKeyboardState(saved.as_mut_ptr()), 0);
            let hwnd = CreateWindowExW(
                0,
                windows_sys::w!("STATIC"),
                null(),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                200,
                100,
                HWND_MESSAGE,
                null_mut(),
                null_mut(),
                null(),
            );
            assert!(!hwnd.is_null());
            let _fixture = Fixture(hwnd, saved);
            assert!(install_on(hwnd));
            let mut keys = [0; 256];
            // SetKeyboardState affects this test thread's input state only.
            let press = |repeat: LPARAM| {
                SendMessageW(hwnd, WM_KEYDOWN, VK_F11 as WPARAM, 1 | (repeat << 30))
            };
            for modifier in [VK_CONTROL, VK_SHIFT, VK_MENU, VK_LWIN, VK_RWIN] {
                keys[modifier as usize] = 0x80;
                assert_ne!(SetKeyboardState(keys.as_ptr()), 0);
                press(0);
                assert_eq!(IsZoomed(hwnd), 0, "modified F11 is not the shortcut");
                keys[modifier as usize] = 0;
            }
            assert_ne!(SetKeyboardState(keys.as_ptr()), 0);
            press(0);
            assert_ne!(IsZoomed(hwnd), 0);
            press(1);
            assert_ne!(IsZoomed(hwnd), 0, "holding F11 must not restore");
            press(0);
            assert_eq!(IsZoomed(hwnd), 0);
        }
    }
}
