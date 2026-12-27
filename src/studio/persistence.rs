use super::*;

#[derive(Default)]
pub(super) struct PendingSave(Option<Task<()>>);

impl PendingSave {
    // An explicit save includes the current edits, so it supersedes the timer.
    pub(super) fn save(&mut self, cfg: &Config) -> Result<()> {
        cfg.save()?;
        self.0 = None;
        Ok(())
    }
}

impl Studio {
    pub(super) fn schedule_save(&mut self, cx: &mut Context<Self>) {
        if !self.cfg_ready {
            return;
        }
        // Dropping the previous GPUI task cancels its timer. Read the latest
        // config on the UI thread so an older snapshot cannot win a race.
        self.pending_save.0 = Some(cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(400))
                .await;
            let _ = this.update(cx, |s, cx| {
                s.flush_settings();
                cx.notify();
            });
        }));
    }

    pub(super) fn flush_settings(&mut self) {
        if self.pending_save.0.is_some()
            && let Err(e) = self.pending_save.save(&self.cfg)
        {
            self.fail(e);
        }
    }
}
