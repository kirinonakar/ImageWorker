use super::*;

#[derive(Default)]
pub(in crate::studio) struct GalleryItem {
    pub(in crate::studio) info: Option<media::VideoInfo>,
    pub(super) position: f32,
    frames: Option<u64>,
    frame: Option<Arc<RenderImage>>,
}

impl Studio {
    // Reordering a loaded gallery must not reopen the file or reset playback.
    pub(in crate::studio) fn promote_gallery_video(&mut self, path: PathBuf) {
        self.source_video = Some(path.clone());
        if self.source {
            let item = self.gallery.get(&path);
            self.video_info = item.and_then(|g| g.info);
            self.video_frames = item.and_then(|g| g.frames);
            self.poster = self.thumbs.get(&path).cloned();
        }
    }

    pub(in crate::studio) fn stop_unselected_player(&mut self) {
        if self.source
            && self
                .player
                .as_ref()
                .is_some_and(|p| self.source_video.as_ref() != Some(&p.path) && !self.preview_group.contains(&p.path) && !self.selected_input(&p.path))
        {
            self.remember_player();
            self.player = None;
            self.seek_drag = None;
        }
    }

    pub(in crate::studio) fn remember_player(&mut self) {
        if let Some(p) = &self.player
            && let Some(item) = self.gallery.get_mut(&p.path)
        {
            item.position = if p.ended { 0. } else { p.position() };
            item.frame = p.frame.clone();
        }
    }

    pub(super) fn leave_other_player(&mut self, path: &PathBuf) {
        if self.player.as_ref().is_some_and(|p| &p.path != path) {
            self.remember_player();
            self.player = None;
        }
    }

    pub(in crate::studio) fn gallery_frame(&self, path: &PathBuf) -> Option<Arc<RenderImage>> {
        self.seek_drag
            .as_ref()
            .filter(|d| &d.path == path)
            .and_then(|d| d.preview.as_ref().map(|(_, frame)| frame.clone()))
            .or_else(|| {
                self.player
                    .as_ref()
                    .filter(|p| &p.path == path)?
                    .frame
                    .clone()
            })
            .or_else(|| self.gallery.get(path)?.frame.clone())
    }

    pub(in crate::studio) fn gallery_controls(
        &mut self,
        path: &PathBuf,
        index: usize,
        width: f32,
        cx: &mut Context<Self>,
    ) -> Div {
        let item = self.gallery.entry(path.clone()).or_insert_with(|| {
            let file = path.clone();
            let probe = cx.background_executor().spawn(async move {
                if film::is_audio(&file) {
                    media::audio_duration(&file).map(|duration| media::VideoInfo {
                        width: 0,
                        height: 0,
                        fps: 1000.,
                        duration,
                    }).map(|info| (info, None))
                } else {
                    media::video_metadata(&file)
                }
            });
            let target = path.clone();
            cx.spawn(async move |this, cx| {
                let result = probe.await;
                let _ = this.update(cx, |s, cx| {
                    if let Some(item) = s.gallery.get_mut(&target) {
                        match result {
                            Ok((info, frames)) => {
                                item.info = Some(info);
                                item.frames = frames;
                                if s.source && s.source_video.as_ref() == Some(&target) && s.video_info.is_none() {
                                    s.video_info = Some(info);
                                    s.video_frames = frames;
                                }
                            }
                            Err(e) => s.fail(e.context(target.display().to_string())),
                        }
                        cx.notify();
                    }
                });
            })
            .detach();
            GalleryItem::default()
        });
        let info = item.info;
        let player = self.player.as_ref().filter(|p| p.path == *path);
        let playing = player.is_some_and(|p| p.playing);
        let duration = info.map_or(0., |i| i.duration);
        let time = self
            .seek_drag
            .as_ref()
            .filter(|d| d.path == *path)
            .map_or_else(
                || player.map_or(item.position, Player::position),
                |d| d.time,
            );
        let fraction = if duration > 0. {
            (time / duration).clamp(0., 1.)
        } else {
            0.
        };
        let track = Rc::new(Cell::default());
        let target = path.clone();
        let play = path.clone();
        let seek = Self::seek_bar(("gallery-seek", index), track.clone(), fraction, [None; 2])
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |s, e: &MouseDownEvent, _, cx| {
                    cx.stop_propagation();
                    if let Some(info) = info.filter(|i| i.duration > 0.) {
                        s.seek_media(target.clone(), info, track.get(), e.position, cx);
                    }
                }),
            );
        row()
            .w_full()
            .flex_none()
            .h(px(24.))
            .gap(px(8.))
            .pr(px(7.))
            .child(
                button(
                    ("gallery-play", index),
                    if playing { "⏸" } else { "▶" },
                    false,
                )
                .font_family(ICON_FONT)
                .w(px(28.))
                .h(px(24.))
                .px_0()
                .when(info.is_none(), |b| b.opacity(0.5))
                .on_click(cx.listener(move |s, _, _, cx| {
                    if info.is_some() {
                        s.toggle_play(&play, cx);
                    }
                })),
            )
            .child(seek)
            .when(width >= 180., |r| {
                r.child(
                    label(format!("{time:.1}/{duration:.1}s"))
                        .text_size(px(11.))
                        .whitespace_nowrap(),
                )
            })
    }
}

#[cfg(all(test, feature = "render-tests"))]
#[core::prelude::v1::test]
fn gallery_tracks_and_positions() -> Result<()> {
    let mut app = HeadlessAppContext::new(gpui_platform::current_platform(true).text_system());
    let handle = app.open_window(size(px(1240.), px(850.)), |_, cx| cx.new(Studio::new))?;
    let files: Vec<_> = (0..12)
        .map(|i| {
            PathBuf::from(format!(
                "item-{i}.{}",
                if i % 2 == 0 { "wav" } else { "mp4" }
            ))
        })
        .collect();
    let info = media::VideoInfo {
        width: 96,
        height: 64,
        fps: 24.,
        duration: 4.,
    };
    handle.update(&mut app, |s, _, cx| {
        s.source = true;
        s.source_video = Some(files[1].clone());
        s.preview_group = files.clone();
        for path in &files {
            s.gallery.insert(
                path.clone(),
                GalleryItem {
                    info: Some(info),
                    ..Default::default()
                },
            );
        }
        cx.notify();
    })?;
    app.run_until_parked();
    app.update_window(handle.into(), |_, w, cx| {
        w.draw(cx).clear(cx);
        let scale = w.scale_factor();
        let tracks = w
            .painted_quads()
            .into_iter()
            .filter(|q| {
                q.background == solid_background(rgb(0x293240))
                    && q.bounds.size.width.0 > 35. * scale
                    && (q.bounds.size.height.0 - 4. * scale).abs() < 1.
            })
            .map(|q| (q.bounds.origin.x.0.round() as i32, q.bounds.origin.y.0.round() as i32))
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(tracks.len(), 12, "{tracks:?}");
    })?;
    handle.update(&mut app, |s, _, cx| {
        let track = Bounds::new(point(px(50.), px(10.)), size(px(100.), px(24.)));
        for (i, x) in [(0, 75.), (2, 125.)] {
            let pos = point(px(x), px(12.));
            s.seek_media(files[i].clone(), info, track, pos, cx);
            s.drag_seek(pos, true, cx);
        }
        assert_eq!(s.gallery[&files[0]].position, 1.);
        assert_eq!(s.player.as_ref().unwrap().position(), 3.);
        assert!(!s.player.as_ref().unwrap().playing);
    })?;
    Ok(())
}
