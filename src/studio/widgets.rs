use super::*;

pub(super) const BG: u32 = 0x10141b;
pub(super) const PANEL: u32 = 0x1a202a;
pub(super) const BORDER: u32 = 0x303847;
pub(super) const TEXT: u32 = 0xe9eef7;
pub(super) const SOFT: u32 = 0x9eacbf;
pub(super) const ACCENT: u32 = 0x4da3ff;
pub(super) const GREEN: u32 = 0x2eb872;
pub(super) const STOP_RED: u32 = 0xab303e;
pub(super) const STOP_HOVER: u32 = 0xbc3544;
pub(super) const FONT: &str = "Malgun Gothic";
pub(super) const ICON_FONT: &str = "Segoe UI Symbol";
pub(super) type Field = Entity<BlockEditor>;
pub(super) fn field(text: impl ToString, cx: &mut Context<Studio>) -> Field {
    cx.new(|cx| BlockEditor::new(text.to_string(), font(FONT), cx))
}
pub(super) fn row() -> Div {
    div().flex().items_center().gap(px(8.))
}
pub(super) fn column() -> Div {
    div().flex().flex_col().gap(px(8.))
}
pub(super) fn label(s: impl Into<SharedString>) -> Div {
    div()
        .text_color(rgb(SOFT))
        .text_size(px(12.))
        .child(s.into())
}
pub(super) fn button(
    id: impl Into<ElementId>,
    text: impl Into<SharedString>,
    active: bool,
) -> Stateful<Div> {
    button_style(id, active).child(text.into())
}
pub(super) const EDIT_ICON: &str = "\u{E70F}";
pub(super) const TRASH_ICON: &str = "\u{E74D}";
pub(super) const X_ICON: &str = "\u{E711}";

pub(super) fn close_button(id: &'static str) -> Stateful<Div> {
    icon_button(id, X_ICON, t("닫기", "Close"))
}

pub(super) fn icon_button(
    id: impl Into<SharedString>,
    glyph: &'static str,
    name: &'static str,
) -> Stateful<Div> {
    icon_button_style(id, name, false)
        .font_family("Segoe MDL2 Assets")
        .text_size(px(16.))
        .child(glyph)
}

pub(super) fn brush_button(active: bool) -> Stateful<Div> {
    icon_button_style("brush", t("브러시", "Brush"), active).child(
        svg()
            .data(include_bytes!("brush/icon.svg"))
            .size(px(16.))
            .text_color(rgb(button_foreground(active))),
    )
}

fn icon_button_style(
    id: impl Into<SharedString>,
    name: &'static str,
    active: bool,
) -> Stateful<Div> {
    let id = id.into();
    button_style(id.clone(), active)
        .role(Role::Button)
        .accessibility_id(id)
        .aria_label(name)
        .tooltip(tip(name))
        .w(px(34.))
        .px(px(0.))
}
/// 폭이 정해진 버튼. 긴 텍스트는 말줄임표로 줄인다.
pub(super) fn fit_button(
    id: impl Into<ElementId>,
    text: impl Into<SharedString>,
    active: bool,
    width: f32,
) -> Stateful<Div> {
    button_style(id, active)
        .w(px(width))
        .child(div().min_w(px(0.)).truncate().child(text.into()))
}
/// 잘린 이름 위에 마우스를 올리면 전체 이름을 보여 주는 툴팁.
struct Tip(SharedString);
impl Render for Tip {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .px(px(9.))
            .py(px(6.))
            .rounded(px(6.))
            .bg(rgb(PANEL))
            .border_1()
            .border_color(rgb(BORDER))
            .text_color(rgb(TEXT))
            .text_size(px(12.))
            .font_family(FONT)
            .child(self.0.clone())
    }
}
pub(super) fn tip(
    text: impl Into<SharedString>,
) -> impl Fn(&mut Window, &mut App) -> AnyView + 'static {
    let text = text.into();
    move |_, cx| cx.new(|_| Tip(text.clone())).into()
}
fn button_foreground(active: bool) -> u32 {
    if active { 0x0b1c30 } else { TEXT }
}

fn button_style(id: impl Into<ElementId>, active: bool) -> Stateful<Div> {
    button_colors(
        id,
        if active { ACCENT } else { 0x293240 },
        button_foreground(active),
        if active { 0x86c1ff } else { 0x3b475a },
    )
}
pub(super) fn generate_button(video: bool, editing: bool) -> Stateful<Div> {
    if editing {
        return button_colors("generate", GREEN, 0x0b1c30, 0x5fd19c)
            .child(t("편집 실행", "Apply edit"));
    }
    let text = if video {
        t("동영상 생성", "Generate video")
    } else {
        t("✦   생성", "✦   Generate")
    };
    button("generate", text, true)
}

pub(super) fn stop_button(
    id: impl Into<ElementId>,
    text: impl Into<SharedString>,
) -> Stateful<Div> {
    button_colors(id, STOP_RED, TEXT, STOP_HOVER).child(text.into())
}
fn button_colors(
    id: impl Into<ElementId>,
    background: u32,
    foreground: u32,
    hover: u32,
) -> Stateful<Div> {
    row()
        .id(id)
        .justify_center()
        .cursor_pointer()
        .rounded(px(7.))
        .px(px(11.))
        .h(px(34.))
        .flex_none()
        .text_size(px(13.))
        .bg(rgb(background))
        .text_color(rgb(foreground))
        .hover(move |s| s.bg(rgb(hover)))
}
/// 한 그룹으로 묶어 표시하는 분할 버튼의 조각. 바깥 그룹이 테두리와 모서리를 맡는다.
pub(super) fn segment(
    id: impl Into<ElementId>,
    text: impl Into<SharedString>,
    active: bool,
) -> Stateful<Div> {
    row()
        .id(id)
        .justify_center()
        .cursor_pointer()
        .px(px(12.))
        .h(px(32.))
        .flex_none()
        .text_size(px(13.))
        .bg(rgb(if active { ACCENT } else { 0x293240 }))
        .text_color(rgb(if active { 0x0b1c30 } else { TEXT }))
        .hover(move |s| s.bg(rgb(if active { 0x86c1ff } else { 0x3b475a })))
        .child(text.into())
}
/// 설정 하위 메뉴 항목. 왼쪽 정렬이고 호버 시 배경만 바뀐다.
pub(super) fn menu_item(
    id: impl Into<ElementId>,
    text: impl Into<SharedString>,
    active: bool,
) -> Stateful<Div> {
    row()
        .id(id)
        .w_full()
        .cursor_pointer()
        .rounded(px(7.))
        .px(px(10.))
        .h(px(32.))
        .text_size(px(13.))
        .bg(rgb(if active { ACCENT } else { PANEL }))
        .text_color(rgb(if active { 0x0b1c30 } else { TEXT }))
        .hover(move |s| s.bg(rgb(if active { 0x86c1ff } else { 0x293240 })))
        .child(text.into())
}
