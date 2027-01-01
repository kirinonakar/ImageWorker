#![windows_subsystem = "windows"]
mod editor;
mod scrollbar;
mod studio;
mod taskbar;
mod window_shortcut;
use gpui::{prelude::*, *};
use imageworker::{Config, apply_language};
use studio::Studio;

fn main() {
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--background-worker")) {
        apply_language(std::env::var("IMAGEWORKER_LANG").ok().as_deref());
        if let Err(e) = imageworker::background::worker() {
            eprintln!("{e:#}");
            std::process::exit(1);
        }
        return;
    }
    if let Err(error) = imageworker::process_job::install() {
        rfd::MessageDialog::new()
            .set_title("ImageWorker")
            .set_description(format!("Failed to initialize worker process cleanup. {error}"))
            .show();
        std::process::exit(1);
    }
    gpui_platform::application().run(|cx: &mut App| {
        let display = cx.primary_display().map(|d| d.bounds().size);
        let width = display.map_or(1280., |s| (f32::from(s.width) * 0.88).clamp(980., 1460.));
        let height = display.map_or(860., |s| (f32::from(s.height) * 0.88).clamp(650., 1020.));
        let bounds = Bounds::centered(None, size(px(width), px(height)), cx);
        // 저장된 언어를 창 생성 전에 적용해 첫 프레임부터 올바른 언어로 그린다.
        let config = Config::read();
        apply_language(config.as_ref().ok().and_then(|c| c.lang.as_deref()));
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit()
            }
        })
        .detach();
        let opening = cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(980.), px(650.))),
                titlebar: Some(TitlebarOptions {
                    title: Some("ImageWorker".into()),
                    ..Default::default()
                }),
                ..Default::default()
            },
            move |window, cx| {
                window_shortcut::install(window);
                let studio = cx.new(|cx| Studio::with_config(config, cx));
                taskbar::install(window, &studio, cx);
                studio
            },
        );
        cx.spawn(async move |cx| {
            if let Err(e) = opening.await {
                rfd::MessageDialog::new()
                    .set_description(e.to_string())
                    .show();
                cx.update(|cx| cx.quit());
            }
        })
        .detach();
        cx.activate(true)
    });
}
