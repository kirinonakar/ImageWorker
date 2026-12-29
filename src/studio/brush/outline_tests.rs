use super::*;
#[core::prelude::v1::test]
fn red_edges_are_hollow_ordered_and_undoable() {
    let base = image::RgbaImage::from_pixel(40, 32, image::Rgba([23, 42, 71, 0]));
    let mut b = BrushState::paint(base.clone());
    b.tool = BrushTool::RedBox;
    b.begin((9., 8.), 6., 1.);
    b.end();
    assert_eq!(b.stroke_count(), 0, "clicks do not add ink");
    b.begin((21., 18.), 100., 1.);
    b.extend((17., 14.));
    b.end();
    assert_eq!(
        b.stroke_count(),
        0,
        "too small for 3 px borders and a hollow center"
    );
    assert_eq!(b.composite().to_rgba8(), base);
    b.begin((21., 18.), 100., 1.);
    b.extend((15., 12.));
    b.end();
    let tiny = b.composite().to_rgba8();
    assert_eq!(
        tiny[(18, 15)],
        base[(18, 15)],
        "a 7 px box leaves its central pixel untouched"
    );
    assert_eq!(tiny[(17, 15)].0, [255, 0, 0, 255]);
    b.undo();
    b.begin((30., 25.), 2., 0.5);
    b.extend((2., 4.));
    b.extend((8., 9.));
    b.end();
    let boxed = b.composite().to_rgba8();
    for (x, y, p) in boxed.enumerate_pixels() {
        let edge = (8..=30).contains(&x)
            && (9..=25).contains(&y)
            && (!(11..=27).contains(&x) || !(12..=22).contains(&y));
        assert_eq!(
            *p,
            if edge {
                image::Rgba([255, 0, 0, 128])
            } else {
                base[(x, y)]
            }
        );
    }
    b.tool = BrushTool::Freehand;
    b.begin((18.5, 9.5), 2., 1.);
    b.end();
    assert_eq!(
        b.composite().to_rgba8()[(18, 9)].0,
        [0, 0, 0, 255],
        "black over red"
    );
    b.tool = BrushTool::RedBox;
    b.begin((-5., 9.), 1., 0.5);
    b.extend((39., 30.));
    b.end();
    let layered = b.composite().to_rgba8();
    assert_eq!(layered[(18, 9)].0, [128, 0, 0, 255], "red over black");
    assert_eq!(layered[(0, 9)].0, [255, 0, 0, 128], "clipped edge");
    assert!(b.reset());
    assert_eq!(b.composite().to_rgba8(), base);
    assert!(b.undo());
    assert_eq!(b.composite().to_rgba8(), layered);
    assert!(b.undo() && b.undo());
    assert_eq!(b.composite().to_rgba8(), boxed);
    assert!(b.undo());
    assert_eq!(b.composite().to_rgba8(), base);
}
