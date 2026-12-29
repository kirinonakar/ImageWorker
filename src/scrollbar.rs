use gpui::{Bounds, Pixels, ScrollHandle, point, px, size};

/// Height of the scrollbar thumb for a viewport of `track` pixels.
fn thumb_height(track: Pixels, content: Pixels) -> Pixels {
    (track * (track / content)).clamp(px(24.).min(track), track)
}

/// Bounds of the scrollbar thumb, or `None` when the content fits the viewport.
pub(crate) fn scrollbar_thumb(scroll: &ScrollHandle) -> Option<Bounds<Pixels>> {
    let viewport = scroll.bounds();
    let max = scroll.max_offset().y;
    let track = viewport.size.height;
    if max <= px(0.) || track <= px(0.) {
        return None;
    }
    let thumb = thumb_height(track, track + max);
    let travel = track - thumb;
    let progress = if travel <= px(0.) {
        0.
    } else {
        (-scroll.offset().y / max).clamp(0., 1.)
    };
    let top = viewport.top() + travel * progress;
    let width = px(6.);
    Some(Bounds::new(
        point(viewport.right() - width - px(2.), top),
        size(width, thumb),
    ))
}

/// Area that grabs the thumb, a little wider than the thumb itself.
pub(crate) fn scrollbar_grab(scroll: &ScrollHandle) -> Option<Bounds<Pixels>> {
    scrollbar_thumb(scroll).map(|thumb| {
        let pad = px(4.);
        Bounds::new(
            point(thumb.left() - pad, thumb.top()),
            size(thumb.size.width + pad * 2., thumb.size.height),
        )
    })
}

/// Scroll so the thumb's top edge follows the pointer.
pub(crate) fn drag_scroll(scroll: &ScrollHandle, grab: Pixels, pointer_y: Pixels) {
    let viewport = scroll.bounds();
    let max = scroll.max_offset().y;
    let track = viewport.size.height;
    if max <= px(0.) || track <= px(0.) {
        return;
    }
    let thumb = thumb_height(track, track + max);
    let travel = track - thumb;
    if travel <= px(0.) {
        return;
    }
    let progress = ((pointer_y - grab - viewport.top()) / travel).clamp(0., 1.);
    let mut offset = scroll.offset();
    offset.y = -(max * progress);
    scroll.set_offset(offset);
}
