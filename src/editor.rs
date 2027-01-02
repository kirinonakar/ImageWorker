//! Multiline IME editor adapted from ocr-rs under MIT (LICENSE-editor.txt).
use crate::scrollbar::{drag_scroll, scrollbar_grab, scrollbar_thumb};
use gpui::{
    App, AvailableSpace, Bounds, ClipboardItem, Context, CursorStyle, DispatchPhase, Element,
    ElementId, ElementInputHandler, Entity, EntityInputHandler, FocusHandle, GlobalElementId, Hsla,
    InspectorElementId, IntoElement, KeyDownEvent, LayoutId, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, PaintQuad, Pixels, Point, Render, ScrollHandle, SharedString,
    Style, TextAlign, TextRun, UTF16Selection, UnderlineStyle, Window, WrappedLine, div, fill,
    point, prelude::*, px, relative, rgb, size,
};
use std::{cell::RefCell, ops::Range, rc::Rc};
use unicode_segmentation::UnicodeSegmentation;

const FONT_SIZE: f32 = 14.;
const LINE_HEIGHT: f32 = 22.;
/// A multiline text field drawn by GPUI itself, so Korean and Japanese IME
/// composition works through the window's input handler.
pub struct BlockEditor {
    pub focus: FocusHandle,
    text: SharedString,
    selection: Range<usize>,
    reversed: bool,
    marked: Option<Range<usize>>,
    selecting: bool,
    word_on_double_click: bool,
    font: gpui::Font,
    ink: Hsla,
    caret: Hsla,
    highlight: Hsla,
    measured: Rc<RefCell<Option<Measured>>>,
    bounds: Option<Bounds<Pixels>>,
    scroll: ScrollHandle,
    /// Caret offset and width last scrolled into view, so wheel scrolling stays.
    revealed: Option<(usize, Pixels)>,
    /// Distance from the thumb's top edge to the pointer while it is dragged.
    drag: Option<Pixels>,
    min_height: Option<Pixels>,
    max_height: Option<Pixels>,
}

/// The shaped text of the last measurement.
#[derive(Default)]
struct Measured {
    text: SharedString,
    lines: Vec<WrappedLine>,
    line_height: Pixels,
}

impl Measured {
    fn height(&self) -> Pixels {
        if self.lines.is_empty() {
            return self.line_height;
        }
        self.lines
            .iter()
            .map(|line| line.size(self.line_height).height)
            .sum()
    }

    fn width(&self) -> Pixels {
        self.lines
            .iter()
            .map(|line| line.size(self.line_height).width)
            .fold(px(0.), |widest, width| widest.max(width))
    }

    /// Pixel position of a byte offset, relative to the top-left of the layout.
    fn position(&self, index: usize) -> Point<Pixels> {
        let mut start = 0;
        let mut y = px(0.);
        for (i, line) in self.lines.iter().enumerate() {
            let end = start + line.len();
            if index <= end || i + 1 == self.lines.len() {
                let offset = line
                    .position_for_index(
                        index.saturating_sub(start).min(line.len()),
                        self.line_height,
                    )
                    .unwrap_or(point(px(0.), px(0.)));
                return point(offset.x, y + offset.y);
            }
            y += line.size(self.line_height).height;
            start = end + 1;
        }
        point(px(0.), px(0.))
    }

    fn index(&self, position: Point<Pixels>, hit_glyph: bool) -> usize {
        let mut start = 0;
        let mut y = px(0.);
        for line in &self.lines {
            let height = line.size(self.line_height).height;
            if position.y < y + height {
                let local = point(position.x, (position.y - y).max(px(0.)));
                // The right half of the last glyph still belongs to its word.
                let index = if hit_glyph {
                    line.index_for_position(local, self.line_height)
                } else {
                    line.closest_index_for_position(local, self.line_height)
                }
                .unwrap_or_else(|index| index);
                return start + index;
            }
            y += height;
            start += line.len() + 1;
        }
        self.text.len()
    }
}

impl BlockEditor {
    pub fn prompt(text: String, font: gpui::Font, cx: &mut Context<Self>) -> Self {
        Self {
            word_on_double_click: true,
            ..Self::new(text, font, cx)
        }
    }

    pub fn clear(&mut self, cx: &mut Context<Self>) {
        self.text = "".into();
        self.selection = 0..0;
        self.marked = None;
        self.selecting = false;
        cx.notify();
    }
    pub fn new(text: String, font: gpui::Font, cx: &mut Context<Self>) -> Self {
        let mut highlight: Hsla = rgb(0x4da3ff).into();
        highlight.a = 0.28;
        let cursor = text.len();
        Self {
            focus: cx.focus_handle(),
            text: text.into(),
            selection: cursor..cursor,
            reversed: false,
            marked: None,
            selecting: false,
            word_on_double_click: false,
            font,
            ink: rgb(0xe8edf5).into(),
            caret: rgb(0x4da3ff).into(),
            highlight,
            measured: Rc::new(RefCell::new(None)),
            bounds: None,
            scroll: ScrollHandle::new(),
            revealed: None,
            drag: None,
            min_height: None,
            max_height: None,
        }
    }

    /// Keep the field at least this tall, so several lines stay visible.
    pub fn min_height(mut self, height: Pixels) -> Self {
        self.min_height = Some(height);
        self
    }

    /// Cap the visible height. Longer text scrolls inside the field and the
    /// caret is kept in view.
    pub fn max_height(mut self, height: Pixels) -> Self {
        self.max_height = Some(height);
        self
    }

    pub fn set_rows(&mut self, rows: u8, cx: &mut Context<Self>) {
        let height = px(LINE_HEIGHT * f32::from(rows));
        self.min_height = Some(height);
        self.max_height = Some(height);
        self.revealed = None;
        cx.notify();
    }

    pub fn text(&self) -> String {
        self.text.to_string()
    }

    pub fn set_text(&mut self, text: impl Into<SharedString>, cx: &mut Context<Self>) {
        self.text = text.into();
        self.selection = self.text.len()..self.text.len();
        self.reversed = false;
        self.marked = None;
        cx.notify();
    }

    fn cursor(&self) -> usize {
        if self.reversed {
            self.selection.start
        } else {
            self.selection.end
        }
    }

    fn move_to(&mut self, offset: usize, window: &Window, cx: &mut Context<Self>) {
        self.selection = offset..offset;
        self.reversed = false;
        window.notify_text_selection_changed(&self.focus);
        cx.notify();
    }

    fn select_to(&mut self, offset: usize, window: &Window, cx: &mut Context<Self>) {
        if self.reversed {
            self.selection.start = offset;
        } else {
            self.selection.end = offset;
        }
        if self.selection.end < self.selection.start {
            self.reversed = !self.reversed;
            self.selection = self.selection.end..self.selection.start;
        }
        window.notify_text_selection_changed(&self.focus);
        cx.notify();
    }

    fn select_all(&mut self, window: &Window, cx: &mut Context<Self>) {
        self.selection = 0..self.text.len();
        self.reversed = false;
        window.notify_text_selection_changed(&self.focus);
        cx.notify();
    }

    fn previous(&self, offset: usize) -> usize {
        let mut index = offset.min(self.text.len());
        if index == 0 {
            return 0;
        }
        index -= 1;
        while index > 0 && !self.text.is_char_boundary(index) {
            index -= 1;
        }
        index
    }

    fn next(&self, offset: usize) -> usize {
        let mut index = offset.min(self.text.len());
        if index >= self.text.len() {
            return self.text.len();
        }
        index += 1;
        while index < self.text.len() && !self.text.is_char_boundary(index) {
            index += 1;
        }
        index
    }

    fn line_start(&self, offset: usize) -> usize {
        self.text[..offset].rfind('\n').map_or(0, |i| i + 1)
    }

    fn line_end(&self, offset: usize) -> usize {
        self.text[offset..]
            .find('\n')
            .map_or(self.text.len(), |i| offset + i)
    }

    fn backspace(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.selection.is_empty() {
            let previous = self.previous(self.cursor());
            if previous == self.cursor() {
                return;
            }
            self.select_to(previous, window, cx);
        }
        self.replace_text_in_range(None, "", window, cx);
    }

    fn delete(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.selection.is_empty() {
            let next = self.next(self.cursor());
            if next == self.cursor() {
                return;
            }
            self.select_to(next, window, cx);
        }
        self.replace_text_in_range(None, "", window, cx);
    }

    /// Move the caret one visual row up or down, keeping the column.
    fn vertical(&mut self, rows: f32, shift: bool, window: &Window, cx: &mut Context<Self>) {
        let cursor = self.cursor();
        let offset = {
            let measured = self.measured.borrow();
            match measured.as_ref() {
                Some(measured) => {
                    let caret = measured.position(cursor);
                    let target = (caret.y + measured.line_height * rows).max(px(0.));
                    let mut index = measured
                        .index(point(caret.x, target), false)
                        .min(self.text.len());
                    while index > 0 && !self.text.is_char_boundary(index) {
                        index -= 1;
                    }
                    index
                }
                None => cursor,
            }
        };
        if shift {
            self.select_to(offset, window, cx);
        } else {
            self.move_to(offset, window, cx);
        }
    }

    fn index_at(&self, position: Point<Pixels>, hit_glyph: bool) -> usize {
        let Some(bounds) = self.bounds else {
            return self.cursor();
        };
        let local = point(position.x - bounds.left(), position.y - bounds.top());
        let mut index = self
            .measured
            .borrow()
            .as_ref()
            .map_or(self.text.len(), |measured| measured.index(local, hit_glyph))
            .min(self.text.len());
        while index > 0 && !self.text.is_char_boundary(index) {
            index -= 1;
        }
        index
    }

    fn copy(&mut self, cx: &mut Context<Self>) {
        if !self.selection.is_empty() {
            cx.write_to_clipboard(ClipboardItem::new_string(
                self.text[self.selection.clone()].to_owned(),
            ));
        }
    }

    fn cut(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.selection.is_empty() {
            self.copy(cx);
            self.replace_text_in_range(None, "", window, cx);
        }
    }

    pub(crate) fn paste(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(text) = cx.read_from_clipboard().and_then(|item| item.text()) {
            self.replace_text_in_range(None, &text.replace("\r\n", "\n"), window, cx);
        }
    }

    fn mouse_down(&mut self, event: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        self.selecting = true;
        window.focus(&self.focus, cx);
        if event.click_count >= 2 {
            self.selecting = false;
            if event.click_count == 2 && self.word_on_double_click {
                let index = self.index_at(event.position, true);
                self.selection = self
                    .text
                    .split_word_bound_indices()
                    .map(|(start, part)| start..start + part.len())
                    .find(|range| range.contains(&index))
                    .unwrap_or(index..index);
                self.reversed = false;
                window.notify_text_selection_changed(&self.focus);
                cx.notify();
            } else {
                self.select_all(window, cx);
            }
            return;
        }
        let index = self.index_at(event.position, false);
        if event.modifiers.shift {
            self.select_to(index, window, cx);
        } else {
            self.move_to(index, window, cx);
        }
    }

    fn mouse_up(&mut self, _: &MouseUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.selecting {
            self.selecting = false;
            cx.notify();
        }
    }

    fn mouse_move(&mut self, event: &MouseMoveEvent, window: &mut Window, cx: &mut Context<Self>) {
        if self.selecting {
            // 창 밖에서 버튼을 떼면 mouse_up이 오지 않을 수 있어 이동 이벤트로 확인한다.
            if event.pressed_button != Some(MouseButton::Left) {
                self.selecting = false;
                cx.notify();
                return;
            }
            let index = self.index_at(event.position, false);
            self.select_to(index, window, cx);
        }
    }

    fn key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let keystroke = &event.keystroke;
        let name = keystroke.key.as_str();
        let modifiers = keystroke.modifiers;
        let shift = modifiers.shift;
        let handled = if modifiers.control {
            match name {
                "a" => {
                    self.select_all(window, cx);
                    true
                }
                "c" => {
                    self.copy(cx);
                    true
                }
                "x" => {
                    self.cut(window, cx);
                    true
                }
                "v" => {
                    self.paste(window, cx);
                    true
                }
                "enter" => true,
                _ => false,
            }
        } else {
            match name {
                "escape" => true,
                "enter" => {
                    self.replace_text_in_range(None, "\n", window, cx);
                    true
                }
                "tab" => {
                    self.replace_text_in_range(None, "\t", window, cx);
                    true
                }
                "backspace" => {
                    self.backspace(window, cx);
                    true
                }
                "delete" => {
                    self.delete(window, cx);
                    true
                }
                "left" => {
                    let offset = self.previous(self.cursor());
                    if shift {
                        self.select_to(offset, window, cx);
                    } else {
                        self.move_to(offset, window, cx);
                    }
                    true
                }
                "right" => {
                    let offset = self.next(self.cursor());
                    if shift {
                        self.select_to(offset, window, cx);
                    } else {
                        self.move_to(offset, window, cx);
                    }
                    true
                }
                "up" => {
                    self.vertical(-1., shift, window, cx);
                    true
                }
                "down" => {
                    self.vertical(1., shift, window, cx);
                    true
                }
                "home" => {
                    let offset = self.line_start(self.cursor());
                    if shift {
                        self.select_to(offset, window, cx);
                    } else {
                        self.move_to(offset, window, cx);
                    }
                    true
                }
                "end" => {
                    let offset = self.line_end(self.cursor());
                    if shift {
                        self.select_to(offset, window, cx);
                    } else {
                        self.move_to(offset, window, cx);
                    }
                    true
                }
                _ => false,
            }
        };
        if handled {
            cx.stop_propagation();
        }
    }

    fn offset_from_utf16(&self, offset: usize) -> usize {
        let mut utf8_offset = 0;
        let mut utf16_count = 0;
        for ch in self.text.chars() {
            if utf16_count >= offset {
                break;
            }
            utf16_count += ch.len_utf16();
            utf8_offset += ch.len_utf8();
        }
        utf8_offset
    }

    fn offset_to_utf16(&self, offset: usize) -> usize {
        let mut utf16_offset = 0;
        let mut utf8_count = 0;
        for ch in self.text.chars() {
            if utf8_count >= offset {
                break;
            }
            utf8_count += ch.len_utf8();
            utf16_offset += ch.len_utf16();
        }
        utf16_offset
    }

    fn range_to_utf16(&self, range: &Range<usize>) -> Range<usize> {
        self.offset_to_utf16(range.start)..self.offset_to_utf16(range.end)
    }

    fn range_from_utf16(&self, range_utf16: &Range<usize>) -> Range<usize> {
        self.offset_from_utf16(range_utf16.start)..self.offset_from_utf16(range_utf16.end)
    }

    /// Text runs that carry the selection and IME underline decorations.
    fn runs(&self) -> Vec<TextRun> {
        let len = self.text.len();
        let mut cuts = vec![
            0,
            len,
            self.selection.start.min(len),
            self.selection.end.min(len),
        ];
        if let Some(marked) = &self.marked {
            cuts.push(marked.start.min(len));
            cuts.push(marked.end.min(len));
        }
        cuts.sort_unstable();
        cuts.dedup();
        cuts.retain(|cut| self.text.is_char_boundary(*cut));
        let underline = UnderlineStyle {
            color: Some(self.ink),
            thickness: px(1.),
            wavy: false,
        };
        let mut runs = Vec::new();
        for pair in cuts.windows(2) {
            let (start, end) = (pair[0], pair[1]);
            if end <= start {
                continue;
            }
            let selected = !self.selection.is_empty()
                && start >= self.selection.start
                && end <= self.selection.end;
            let marked = self
                .marked
                .as_ref()
                .is_some_and(|marked| start >= marked.start && end <= marked.end);
            runs.push(TextRun {
                len: end - start,
                font: self.font.clone(),
                color: self.ink,
                background_color: selected.then_some(self.highlight),
                underline: marked.then_some(underline),
                strikethrough: None,
            });
        }
        runs
    }

    fn shape(&self, width: Option<Pixels>, window: &mut Window) -> Measured {
        let runs = self.runs();
        let lines = window
            .text_system()
            .shape_text(self.text.clone(), px(FONT_SIZE), &runs, width, None)
            .map(|lines| lines.into_vec())
            .unwrap_or_default();
        Measured {
            text: self.text.clone(),
            lines,
            line_height: px(LINE_HEIGHT),
        }
    }
}

impl EntityInputHandler for BlockEditor {
    fn text_for_range(
        &mut self,
        range_utf16: Range<usize>,
        adjusted_range: &mut Option<Range<usize>>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<String> {
        let range = self.range_from_utf16(&range_utf16);
        adjusted_range.replace(self.range_to_utf16(&range));
        Some(self.text[range].to_owned())
    }

    fn selected_text_range(
        &mut self,
        _ignore_disabled_input: bool,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        Some(UTF16Selection {
            range: self.range_to_utf16(&self.selection),
            reversed: self.reversed,
        })
    }

    fn set_selected_text_range(
        &mut self,
        range_utf16: Range<usize>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.selection = self.range_from_utf16(&range_utf16);
        self.reversed = false;
        window.notify_text_selection_changed(&self.focus);
        cx.notify();
    }

    fn text_length_utf16(
        &mut self,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<usize> {
        Some(self.text.encode_utf16().count())
    }

    fn marked_text_range(
        &self,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Range<usize>> {
        self.marked.as_ref().map(|range| self.range_to_utf16(range))
    }

    fn unmark_text(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.marked = None;
        window.notify_text_input_changed(&self.focus);
        cx.notify();
    }

    fn replace_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let range = range_utf16
            .as_ref()
            .map(|range| self.range_from_utf16(range))
            .or(self.marked.clone())
            .unwrap_or(self.selection.clone());
        self.text = format!(
            "{}{}{}",
            &self.text[..range.start],
            new_text,
            &self.text[range.end..]
        )
        .into();
        let cursor = range.start + new_text.len();
        self.selection = cursor..cursor;
        self.reversed = false;
        self.marked = None;
        window.notify_text_input_changed(&self.focus);
        cx.notify();
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        new_selected_range_utf16: Option<Range<usize>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let range = range_utf16
            .as_ref()
            .map(|range| self.range_from_utf16(range))
            .or(self.marked.clone())
            .unwrap_or(self.selection.clone());
        self.text = format!(
            "{}{}{}",
            &self.text[..range.start],
            new_text,
            &self.text[range.end..]
        )
        .into();
        self.marked = (!new_text.is_empty()).then_some(range.start..range.start + new_text.len());
        let insertion_start = self.offset_to_utf16(range.start);
        let inserted = new_text.encode_utf16().count();
        self.selection = new_selected_range_utf16
            .map(|selected| {
                self.range_from_utf16(
                    &(insertion_start + selected.start.min(inserted)
                        ..insertion_start + selected.end.min(inserted)),
                )
            })
            .unwrap_or_else(|| range.start + new_text.len()..range.start + new_text.len());
        self.reversed = false;
        window.notify_text_input_changed(&self.focus);
        cx.notify();
    }

    fn bounds_for_range(
        &mut self,
        range_utf16: Range<usize>,
        bounds: Bounds<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        let range = self.range_from_utf16(&range_utf16);
        let measured = self.measured.borrow();
        let measured = measured.as_ref()?;
        let start = measured.position(range.start.min(measured.text.len()));
        let end = measured.position(range.end.min(measured.text.len()));
        Some(Bounds::from_corners(
            point(bounds.left() + start.x, bounds.top() + start.y),
            point(
                bounds.left() + end.x.max(start.x + px(2.)),
                bounds.top() + end.y + measured.line_height,
            ),
        ))
    }

    fn character_index_for_point(
        &mut self,
        position: Point<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<usize> {
        Some(self.offset_to_utf16(self.index_at(position, false)))
    }
}

struct EditorElement {
    input: Entity<BlockEditor>,
    measured: Rc<RefCell<Option<Measured>>>,
    scroll: ScrollHandle,
}

/// Scroll the field so the caret row stays within the visible area.
fn reveal_caret(
    scroll: &ScrollHandle,
    caret: Point<Pixels>,
    line_height: Pixels,
    content: Pixels,
    bounds: Bounds<Pixels>,
    cx: &mut App,
) {
    let viewport = scroll.bounds();
    if viewport.size.height <= px(0.) || content <= viewport.size.height {
        return;
    }
    let top = bounds.top() + caret.y;
    let bottom = top + line_height;
    let mut offset = scroll.offset();
    let y = if bottom > viewport.bottom() {
        offset.y - (bottom - viewport.bottom())
    } else if top < viewport.top() {
        offset.y + (viewport.top() - top)
    } else {
        return;
    };
    let y = y.clamp(viewport.size.height - content, px(0.));
    if y == offset.y {
        return;
    }
    offset.y = y;
    scroll.set_offset(offset);
    // The offset is applied during prepaint, so repaint once to show it.
    cx.refresh_windows();
}

#[derive(Default)]
struct PrepaintState {
    cursor: Option<PaintQuad>,
}

impl Element for EditorElement {
    type RequestLayoutState = ();
    type PrepaintState = PrepaintState;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        _cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut style = Style::default();
        style.size.width = relative(1.).into();
        // Scroll content must keep its natural height instead of shrinking.
        style.flex_shrink = 0.;
        let input = self.input.clone();
        let measured = self.measured.clone();
        let layout = window.request_measured_layout(style, move |known, available, window, cx| {
            let width = known.width.or(match available.width {
                AvailableSpace::Definite(width) => Some(width),
                _ => None,
            });
            let lines = {
                let editor = input.read(cx);
                editor.shape(width, window)
            };
            let height = lines.height();
            let natural = lines.width();
            *measured.borrow_mut() = Some(lines);
            size(
                width.unwrap_or(natural).max(px(1.)),
                height.max(px(LINE_HEIGHT)),
            )
        });
        (layout, ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        let (text, cursor, focused, caret) = {
            let editor = self.input.read(cx);
            (
                editor.text.clone(),
                editor.cursor(),
                editor.focus.is_focused(window),
                editor.caret,
            )
        };
        let stale = self
            .measured
            .borrow()
            .as_ref()
            .is_none_or(|measured| measured.text != text);
        if stale {
            let lines = self.input.read(cx).shape(Some(bounds.size.width), window);
            *self.measured.borrow_mut() = Some(lines);
        }
        let cursor = if focused {
            let measured = self.measured.borrow();
            measured.as_ref().map(|measured| {
                let caret_offset = measured.position(cursor);
                let key = (cursor, bounds.size.width);
                let moved = self.input.update(cx, |editor, _| {
                    if editor.revealed == Some(key) {
                        false
                    } else {
                        editor.revealed = Some(key);
                        true
                    }
                });
                if moved {
                    reveal_caret(
                        &self.scroll,
                        caret_offset,
                        measured.line_height,
                        measured.height(),
                        bounds,
                        cx,
                    );
                }
                fill(
                    Bounds::new(
                        point(
                            bounds.left() + caret_offset.x,
                            bounds.top() + caret_offset.y + px(1.),
                        ),
                        size(px(1.5), (measured.line_height - px(2.)).max(px(1.))),
                    ),
                    caret,
                )
            })
        } else {
            self.input.update(cx, |editor, _| editor.revealed = None);
            None
        };
        PrepaintState { cursor }
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let focus = self.input.read(cx).focus.clone();
        window.handle_input(
            &focus,
            ElementInputHandler::new(bounds, self.input.clone()),
            cx,
        );
        {
            let measured = self.measured.borrow();
            if let Some(measured) = measured.as_ref() {
                let mut origin = bounds.origin;
                for line in &measured.lines {
                    line.paint_background(
                        origin,
                        measured.line_height,
                        TextAlign::Left,
                        Some(bounds),
                        window,
                        cx,
                    )
                    .ok();
                    line.paint(
                        origin,
                        measured.line_height,
                        TextAlign::Left,
                        Some(bounds),
                        window,
                        cx,
                    )
                    .ok();
                    origin.y += line.size(measured.line_height).height;
                }
            }
        }
        if focus.is_focused(window)
            && let Some(cursor) = prepaint.cursor.take()
        {
            window.paint_quad(cursor);
        }
        let dragging = self.input.read(cx).drag.is_some();
        self.paint_scrollbar(window, dragging);

        let input = self.input.clone();
        let scroll = self.scroll.clone();
        window.on_mouse_event(move |event: &MouseDownEvent, phase, _window, cx| {
            if phase != DispatchPhase::Capture || event.button != MouseButton::Left {
                return;
            }
            let Some(grab) = scrollbar_grab(&scroll) else {
                return;
            };
            if !grab.contains(&event.position) {
                return;
            }
            cx.stop_propagation();
            let offset = event.position.y - grab.top();
            input.update(cx, |editor, cx| {
                editor.drag = Some(offset);
                cx.notify();
            });
        });
        let input = self.input.clone();
        let scroll = self.scroll.clone();
        window.on_mouse_event(move |event: &MouseMoveEvent, phase, _window, cx| {
            if phase != DispatchPhase::Bubble {
                return;
            }
            let Some(grab) = input.read(cx).drag else {
                return;
            };
            if event.pressed_button.is_none() {
                input.update(cx, |editor, cx| {
                    if editor.drag.take().is_some() {
                        cx.notify();
                    }
                });
                return;
            }
            drag_scroll(&scroll, grab, event.position.y);
            input.update(cx, |_, cx| cx.notify());
        });
        let input = self.input.clone();
        window.on_mouse_event(move |_: &MouseUpEvent, phase, _window, cx| {
            if phase != DispatchPhase::Bubble {
                return;
            }
            input.update(cx, |editor, cx| {
                let dragging = editor.drag.take().is_some();
                let selecting = std::mem::take(&mut editor.selecting);
                if dragging || selecting {
                    cx.notify();
                }
            });
        });
        self.input
            .update(cx, |editor, _| editor.bounds = Some(bounds));
    }
}

impl EditorElement {
    /// Draw a scrollbar thumb along the right edge of the viewport when the text
    /// is taller than the field.
    fn paint_scrollbar(&self, window: &mut Window, active: bool) {
        let Some(bounds) = scrollbar_thumb(&self.scroll) else {
            return;
        };
        let color: Hsla = rgb(if active { 0x6f89a8 } else { 0x4a586e }).into();
        window.paint_quad(fill(bounds, color).corner_radii(px(3.)));
    }
}

impl Render for BlockEditor {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("input")
            .track_focus(&self.focus)
            .cursor(CursorStyle::IBeam)
            .on_mouse_down(MouseButton::Left, cx.listener(Self::mouse_down))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::mouse_up))
            .on_mouse_move(cx.listener(Self::mouse_move))
            .on_key_down(cx.listener(Self::key_down))
            .w_full()
            .min_h(px(34.))
            .rounded(px(7.))
            .border_1()
            .border_color(rgb(if self.focus.is_focused(window) {
                0x4da3ff
            } else {
                0x343b48
            }))
            .bg(rgb(0x141920))
            .px(px(9.))
            .py(px(5.))
            .child(
                div()
                    .id("input-area")
                    .track_scroll(&self.scroll)
                    .overflow_y_scroll()
                    .when_some(self.min_height, |d, height| d.min_h(height))
                    .when_some(self.max_height, |d, height| d.max_h(height))
                    .child(EditorElement {
                        input: cx.entity(),
                        measured: self.measured.clone(),
                        scroll: self.scroll.clone(),
                    }),
            )
    }
}

#[cfg(all(test, feature = "render-tests"))]
#[test]
fn prompt_mouse_selection() -> anyhow::Result<()> {
    let mut app =
        gpui::HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let text = "red sky, 파란 하늘!";
    let win = app.open_window(size(px(500.), px(150.)), |_, cx| {
        cx.new(|cx| {
            BlockEditor::prompt(text.into(), gpui::font("Segoe UI"), cx).min_height(px(88.))
        })
    })?;
    app.run_until_parked();
    app.update_window(win.into(), |_, w, cx| w.draw(cx).clear(cx))?;
    win.update(&mut app, |editor, w, cx| {
        let origin = editor.bounds.unwrap().origin;
        let measured = editor.measured.clone();
        let mut click = |local: Point<Pixels>, click_count| {
            editor.mouse_down(
                &MouseDownEvent {
                    position: origin + local,
                    button: MouseButton::Left,
                    click_count,
                    ..Default::default()
                },
                w,
                cx,
            );
            editor.selection.clone()
        };
        for word in ["sky", "파란"] {
            let end = text.find(word).unwrap() + word.len();
            let edge = measured.borrow().as_ref().unwrap().position(end);
            assert_eq!(&text[click(point(edge.x - px(1.), px(8.)), 2)], word);
        }
        assert_eq!(click(point(px(2.), px(8.)), 3), 0..text.len());
        assert_eq!(click(point(px(2.), px(50.)), 1), text.len()..text.len());
    })?;
    Ok(())
}
