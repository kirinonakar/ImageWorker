use super::*;
use crate::scrollbar::{drag_scroll, scrollbar_grab, scrollbar_thumb};

#[derive(Clone, Default)]
pub(super) struct ListScroll {
    pub(super) handle: ScrollHandle,
    pub(super) grab: Rc<Cell<Option<Pixels>>>,
}

impl ListScroll {
    pub(super) fn wrap(&self, list: Stateful<Div>) -> Div {
        let down = self.clone();
        let paint = self.clone();
        column()
            .relative()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .child(list.track_scroll(&self.handle).pr(px(13.)).on_mouse_down(
                MouseButton::Left,
                move |e, window, cx| {
                    if let Some(thumb) = scrollbar_grab(&down.handle)
                        && thumb.contains(&e.position)
                    {
                        cx.stop_propagation();
                        down.grab.set(Some(e.position.y - thumb.top()));
                        window.refresh();
                    }
                },
            ))
            .child(
                canvas(|_, _, _| (), move |_, _, window, _| paint.paint(window))
                    .absolute()
                    .inset_0()
                    .size_full(),
            )
    }

    fn paint(self, window: &mut Window) {
        let Some(thumb) = scrollbar_thumb(&self.handle) else {
            self.grab.set(None);
            return;
        };
        let color = if self.grab.get().is_some() {
            ACCENT
        } else {
            0x64768e
        };
        window.paint_quad(fill(thumb, rgb(color)).corner_radii(px(3.)));

        // Capture across the popup backdrop and outside the thumb during a drag.
        let drag = self.clone();
        window.on_mouse_event(move |e: &MouseMoveEvent, phase, w, _| {
            if phase == DispatchPhase::Capture
                && let Some(grab) = drag.grab.get()
            {
                if e.pressed_button == Some(MouseButton::Left) {
                    drag_scroll(&drag.handle, grab, e.position.y);
                } else {
                    drag.grab.set(None);
                }
                w.refresh();
            }
        });
        window.on_mouse_event(move |e: &MouseUpEvent, phase, w, _| {
            if phase == DispatchPhase::Capture
                && e.button == MouseButton::Left
                && let Some(grab) = self.grab.take()
            {
                drag_scroll(&self.handle, grab, e.position.y);
                w.refresh();
            }
        });
    }
}
