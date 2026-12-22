use super::*;
use gpui_renderer_wgpu::{CosmicTextSystem, WgpuHeadlessRenderer};
#[core::prelude::v1::test]
fn layout() -> Result<()> {
    let mut test = HeadlessAppContext::with_platform(
        Arc::new(CosmicTextSystem::new(FONT)),
        Arc::new(()),
        || Ok(Some(Box::new(WgpuHeadlessRenderer::new()?))),
    );
    let handle = test.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    let capture = |test: &mut HeadlessAppContext, name: &str| -> Result<()> {
        test.run_until_parked();
        test.update_window(handle.into(), |_, w, cx| w.draw(cx).clear(cx))?;
        let image = test.capture_screenshot(handle.into())?;
        image::imageops::thumbnail(&image, 1240, 850).save(format!("target/{name}.png"))?;
        assert!(image.pixels().any(|p| p[2] > 190 && p[0] < 150));
        Ok(())
    };
    capture(&mut test, "studio")?;
    handle.update(&mut test, |s, _, cx| {
        s.page = Page::Models;
        cx.notify()
    })?;
    capture(&mut test, "models")?;
    let temp = tempfile::tempdir()?;
    let file = temp.path().join("preview.png");
    image::RgbImage::from_fn(512, 512, |x, y| {
        image::Rgb([(x / 2) as u8, (y / 2) as u8, 147])
    })
    .save(&file)?;
    handle.update(&mut test, |s, w, cx| {
        s.page = Page::Controls;
        s.settings.format = "webp".into();
        assert_eq!(s.read(cx).unwrap().format, "webp");
        s.input(Some(file), cx);
        s.prompt.update(cx, |f, cx| {
            f.replace_text_in_range(None, "푸른 바다 · Red lighthouse", w, cx);
            assert_eq!(f.text(), "푸른 바다 · Red lighthouse");
        });
        cx.notify()
    })?;
    capture(&mut test, "input")?;
    let b = handle.update(&mut test, |s, _, _| s.bounds.get())?;
    assert!(b.size.width > px(100.));
    let from = b.origin + point(b.size.width * 0.25, b.size.height * 0.25);
    let to = b.origin + point(b.size.width * 0.75, b.size.height * 0.75);
    for e in [
        PlatformInput::MouseMove(MouseMoveEvent {
            position: from,
            ..Default::default()
        }),
        PlatformInput::MouseDown(MouseDownEvent {
            position: from,
            button: MouseButton::Left,
            click_count: 1,
            ..Default::default()
        }),
        PlatformInput::MouseMove(MouseMoveEvent {
            position: to,
            pressed_button: Some(MouseButton::Left),
            ..Default::default()
        }),
        PlatformInput::MouseUp(MouseUpEvent {
            position: to,
            button: MouseButton::Left,
            click_count: 1,
            ..Default::default()
        }),
    ] {
        test.update_window(handle.into(), |_, w, cx| {
            w.dispatch_event(e, cx);
        })?;
    }
    capture(&mut test, "selection")?;
    handle.update(&mut test, |s, _, _| {
        assert_eq!(s.region, Some([0.25, 0.25, 0.5, 0.5]));
    })?;
    Ok(())
}
