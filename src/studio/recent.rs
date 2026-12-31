use super::*;

pub(super) const LIMIT: usize = 30;

type Stamp = (Option<std::time::SystemTime>, u64);

pub(super) struct Thumbnail {
    stamp: Stamp,
    image: Arc<RenderImage>,
    video: bool,
}

fn thumbnail(path: &std::path::Path, stamp: Stamp) -> Result<Thumbnail> {
    let video = film::is_video(path);
    let frame = if video {
        image::DynamicImage::ImageRgba8(media::video_poster(path)?)
    } else {
        media::load_image(path)?
    };
    let mut pixels = frame.thumbnail(112, 112).into_rgba8();
    for pixel in pixels.pixels_mut() {
        pixel.0.swap(0, 2);
    }
    Ok(Thumbnail {
        stamp,
        image: Arc::new(RenderImage::new(vec![image::Frame::new(pixels)])),
        video,
    })
}

fn prepend_files(recent: &mut Vec<PathBuf>, paths: &[PathBuf]) {
    for path in paths.iter().rev() {
        recent.retain(|p| p != path);
        recent.insert(0, path.clone());
        recent.truncate(LIMIT);
    }
}

impl Studio {
    pub(super) fn open_recent(&mut self, cx: &mut Context<Self>) {
        self.recent_open = true;
        let files = self.cfg.recent_files.clone();
        // Check the whole list before decoding any large images or video frames.
        self.recent_load = Some(cx.spawn(async move |this, cx| {
            let (missing, mut pending) = cx.background_executor().spawn(async move {
                let mut missing = Vec::new();
                let mut pending = Vec::new();
                for path in files {
                    match path.metadata() {
                        Ok(m) if !m.is_file() => missing.push(path),
                        Ok(m) if !film::is_audio(&path) => {
                            pending.push((path, (m.modified().ok(), m.len())));
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => missing.push(path),
                        _ => {}
                    }
                }
                (missing, pending)
            }).await;
            if this.update(cx, |s, cx| {
                let files = &mut s.cfg.recent_files;
                let old_len = files.len();
                files.retain(|p| !missing.contains(p));
                files.truncate(LIMIT);
                s.recent_thumbs.retain(|p, thumb| {
                    files.contains(p) && pending.iter().any(|(path, stamp)| {
                        path == p && stamp.0.is_some() && *stamp == thumb.stamp
                    })
                });
                pending.retain(|(p, _)| files.contains(p) && !s.recent_thumbs.contains_key(p));
                if files.len() != old_len {
                    s.schedule_save(cx);
                }
                cx.notify();
                s.recent_open
            }).ok() != Some(true) {
                return;
            }
            for (path, stamp) in pending {
                let (path, result) = cx.background_executor().spawn(async move {
                    let result = thumbnail(&path, stamp);
                    (path, result)
                }).await;
                if this.update(cx, |s, cx| {
                    if let Ok(thumb) = result && s.cfg.recent_files.contains(&path) {
                        s.recent_thumbs.insert(path, thumb);
                        cx.notify();
                    }
                    s.recent_open
                }).ok() != Some(true) {
                    break;
                }
            }
        }));
    }

    pub(super) fn record_files(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) {
        prepend_files(&mut self.cfg.recent_files, paths);
        self.schedule_save(cx);
    }

    fn reopen(&mut self, path: &PathBuf, append: bool, cx: &mut Context<Self>) {
        self.recent_open = false;
        if matches!(path.try_exists(), Ok(false)) {
            self.cfg.recent_files.retain(|p| p != path);
            self.schedule_save(cx);
            self.fail(anyhow::anyhow!(tr!(
                "파일을 찾을 수 없습니다 {}",
                "File not found {}",
                path.display()
            )));
        } else if let Err(e) = self.open_media(std::slice::from_ref(path), append, cx) {
            self.fail(e);
        }
        cx.notify();
    }

    pub(super) fn recent_overlay(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let files = &self.cfg.recent_files;
        let close = cx.listener(|s, _: &ClickEvent, _, cx| {
            s.recent_open = false;
            cx.notify();
        });
        let content = column()
            .id("recent-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .when(files.is_empty(), |d| {
                d.child(label(t("최근에 연 파일이 없습니다", "No recent files")))
            })
            .children(files.iter().enumerate().map(|(i, path)| {
                let name = path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                let full = path.display().to_string();
                let path = path.clone();
                let thumb = self.recent_thumbs.get(&path);
                row()
                    .id(("recent-file", i))
                    .flex_none()
                    .p(px(8.))
                    .rounded(px(6.))
                    .cursor_pointer()
                    .hover(|d| d.bg(rgb(BORDER)))
                    .tooltip(tip(full.clone()))
                    .child(
                        row().relative().flex_none().size(px(56.)).rounded(px(6.))
                            .overflow_hidden().justify_center().bg(rgb(BG))
                            .when_some(thumb, |d, thumb| {
                                d.child(img(thumb.image.clone()).size_full().object_fit(ObjectFit::Contain))
                                    .when(thumb.video, |d| d.child(
                                        div().absolute().bottom_0().right_0().px_1()
                                            .bg(rgba(0x000000aa)).text_size(px(11.)).child("▶")
                                    ))
                            })
                            .when(thumb.is_none(), |d| d.text_color(rgb(SOFT))
                                .child(if film::is_audio(&path) { "♫" } else { "▧" }))
                    )
                    .child(column().flex_1().min_w_0().gap(px(2.))
                        .child(div().truncate().child(name))
                        .child(label(full).truncate()))
                    .on_click(cx.listener(move |s, e: &ClickEvent, _, cx| s.reopen(&path, e.modifiers().control, cx)))
            }));
        div()
            .id("recent-backdrop")
            .absolute()
            .inset_0()
            .size_full()
            .occlude()
            .flex()
            .items_center()
            .justify_center()
            .bg(rgba(0x00000099))
            .on_click(close)
            .child(
                column()
                    .id("recent-dialog")
                    .w(px(660.))
                    .h(px(460.))
                    .p(px(18.))
                    .bg(rgb(PANEL))
                    .rounded(px(12.))
                    .border_1()
                    .border_color(rgb(BORDER))
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .child(
                        row()
                            .child(
                                div()
                                    .flex_1()
                                    .text_size(px(17.))
                                    .child(t("최근에 연 파일", "Recent files")),
                            )
                            .when(!files.is_empty(), |r| {
                                r.child(
                                    icon_button("recent-clear", widgets::TRASH_ICON, t("목록 지우기", "Clear list"))
                                        .on_click(cx.listener(|s, _, _, cx| {
                                            s.cfg.recent_files.clear();
                                            s.recent_load = None;
                                            s.recent_thumbs.clear();
                                            s.schedule_save(cx);
                                            cx.notify();
                                        })),
                                )
                            })
                            .child(close_button("recent-close").on_click(
                                cx.listener(|s, _, _, cx| {
                                    s.recent_open = false;
                                    cx.notify();
                                }),
                            )),
                    )
                    .child(self.overlay_scroll.wrap(content)),
            )
    }
}

#[core::prelude::v1::test]
fn recent_order_and_limit() {
    let mut files = Vec::new();
    let paths: Vec<_> = (0..35).map(|i| PathBuf::from(format!("{i}.png"))).collect();
    prepend_files(&mut files, &paths);
    assert_eq!(files, paths[..LIMIT]);
    prepend_files(&mut files, &paths[8..10]);
    assert_eq!(&files[..2], &paths[8..10]);
    assert_eq!(files[2], paths[0]);
    assert_eq!(files.len(), LIMIT);
    assert_eq!(files[10], paths[10]);
}

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn recent_overlay_refreshes_thumbnails_and_prunes_missing_files() -> Result<()> {
    use std::os::windows::process::CommandExt;
    let dir = tempfile::tempdir()?;
    let still = dir.path().join("still.png");
    let video = dir.path().join("clip.mp4");
    let audio = dir.path().join("sound.wav");
    let broken = dir.path().join("broken.png");
    image::RgbImage::new(256, 128).save(&still)?;
    std::fs::write(&audio, [])?;
    std::fs::write(&broken, [])?;
    assert!(std::process::Command::new("ffmpeg")
        .creation_flags(0x08000000)
        .args(["-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=8:duration=1"])
        .arg(&video).status()?.success());
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1100.), px(760.)), |_, cx| cx.new(|cx| {
        let mut s = Studio::with_config(Ok(Config {
            root: dir.path().into(),
            output: dir.path().into(),
            recent_files: vec![still.clone(), broken.clone(), audio.clone(), video.clone()],
            ..Default::default()
        }), cx);
        s.events.close();
        s.cfg_ready = false;
        s.open_recent(cx);
        s
    }))?;
    app.run_until_parked();
    app.update_window(handle.into(), |_, w, cx| w.draw(cx).clear(cx))?;
    handle.update(&mut app, |s, _, _| {
        assert_eq!(s.recent_thumbs.len(), 2);
        assert!(!s.recent_thumbs[&still].video);
        assert!(s.recent_thumbs[&video].video);
    })?;
    std::fs::remove_file(&still)?;
    image::RgbImage::new(64, 64).save(&broken)?;
    handle.update(&mut app, |s, _, cx| s.open_recent(cx))?;
    app.run_until_parked();
    handle.update(&mut app, |s, _, _| {
        assert_eq!(s.cfg.recent_files, [broken.clone(), audio, video]);
        assert!(!s.recent_thumbs.contains_key(&still));
        assert!(s.recent_thumbs.contains_key(&broken));
    })?;
    Ok(())
}
