use super::*;
pub(crate) use imageworker::background::{ENCODER, Job, ModelKind, VAE};

impl Studio {
    pub(super) fn remove_background(&mut self) -> Result<()> {
        ensure!(!self.busy, t("이미 작업 중입니다", "Already working"));
        ensure!(
            self.active_video().is_none()
                && self.input.is_some()
                && (self.source || !self.video_result),
            t("이미지를 열어주세요", "Open an image")
        );
        let input = self
            .displayed_file()?
            .context(t("이미지를 열어주세요", "Open an image"))?;
        let mut job = Job::new(&self.cfg, input, None, None, None)?;
        job.from_result = !self.source && self.result.is_some();
        job.replace_input = self.is_video() && self.source;
        self.cancel.store(false, Ordering::Relaxed);
        self.commands.send(Command::RemoveBackground(job))?;
        self.busy = true;
        self.error = false;
        self.started = Some(Instant::now());
        self.progress = None;
        self.status = t("배경 제거 중… (CUDA)", "Removing background… (CUDA)").into();
        Ok(())
    }
}
