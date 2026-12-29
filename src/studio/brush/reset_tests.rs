use super::*;

#[core::prelude::v1::test]
fn nested_resets_keep_only_the_current_group_visible() {
    let mut b = BrushState::paint(image::RgbaImage::from_pixel(16, 16, image::Rgba([210; 4])));
    let base = b.composite().to_rgba8();
    assert!(!b.reset());
    b.begin((2., 3.), 2., 1.);
    let first = b.composite().to_rgba8();
    assert!(b.reset(), "an in-flight stroke can also be cleared");
    assert!(!b.drawing() && !b.reset());
    b.begin((9., 8.), 2., 0.7);
    b.end();
    b.begin((6., 12.), 2., 0.5);
    b.end();
    let second_group = b.composite().to_rgba8();
    assert!(b.reset());
    assert_eq!(b.composite().to_rgba8(), base);
    assert!(b.undo());
    assert_eq!(b.composite().to_rgba8(), second_group);
    assert!(b.undo() && b.undo());
    assert_eq!(b.composite().to_rgba8(), base);
    assert_eq!(b.stroke_count(), 0);
    assert!(b.undo());
    assert_eq!(b.composite().to_rgba8(), first);
    assert!(b.undo());
    assert_eq!(b.composite().to_rgba8(), base);
    assert!(!b.undo() && !b.reset());
}
