use super::{Job, t, tr};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prepare,
    Encode,
    Sample,
    Refine,
    Decode,
    Upscale,
    Save,
}
use Phase::*;

struct Stage {
    phase: Phase,
    baseline: f64,
    weight: f64,
    seconds: f64,
}

/// Native loading, preparing and tile counters can restart many times inside
/// one pass. Only forward milestones advance the job clock.
pub(super) struct Generation {
    model: String,
    spatial: bool,
    cached: bool,
    stages: Vec<Stage>,
    index: usize,
    since: f64,
    fraction: f64,
    first_step: Option<f64>,
}

impl Generation {
    pub(super) fn new(job: &Job, warm: bool, previous: Option<&Self>) -> Self {
        let s = &job.settings;
        let video = job.model.video();
        let previous = previous.filter(|p| p.model == job.model.id);
        let cached = warm && previous.is_some();
        // First-run priors in seconds. Reuse measured durations on subsequent
        // runs, scaling compute costs by pixels, temporal blocks and steps.
        let frames = if video { s.frames.div_ceil(4) } else { 1 };
        let work = (s.width as f64 * s.height as f64 / 1e6 * frames as f64).max(0.1);
        let mut stages = Vec::new();
        let mut add = |phase, initial: f64| {
            let weight = previous
                .and_then(|p| {
                    let old = p.stages.iter().find(|x| x.phase == phase)?;
                    match phase {
                        Prepare | Encode if cached != p.cached => None,
                        _ => Some(old.seconds * initial / old.baseline),
                    }
                })
                .unwrap_or(initial)
                .max(0.1);
            stages.push(Stage {
                phase,
                baseline: initial.max(0.01),
                weight,
                seconds: weight,
            });
        };
        add(Prepare, if cached { 0.3 } else { 2. });
        add(
            Encode,
            if cached {
                1.
            } else if video {
                12.
            } else {
                5.
            },
        );
        let refine = job.refinement_steps();
        let step = if video { 0.9 } else { 0.5 };
        add(
            Sample,
            step * work * s.steps as f64 / if video && refine.is_some() { 4. } else { 1. },
        );
        if let Some(n) = refine {
            add(
                Refine,
                step * work * n as f64 * if video { 1. } else { 2.25 },
            );
        }
        add(Decode, work * if video { 1.5 } else { 1. });
        if job.upscale.is_some() {
            add(Upscale, work * 3.);
        }
        add(Save, work * if video { 0.4 } else { 0.3 });
        Self {
            model: job.model.id.clone(),
            spatial: video && refine.is_some(),
            cached,
            stages,
            index: 0,
            since: 0.,
            fraction: 0.,
            first_step: None,
        }
    }

    pub(super) fn finish(&mut self, now: f64) {
        self.stages[self.index].seconds = (now - self.since).max(0.01);
    }

    pub(super) fn update(&mut self, stage: &str, done: u32, total: u32, now: f64) {
        let current = self.stages[self.index].phase;
        let next = match stage {
            "sampling" if current == Sample && self.fraction >= 1. && done == 0 => Refine,
            "sampling" => Sample,
            "vae_decode" | "audio_decode" => Decode,
            "upscale" => Upscale,
            "saving" => Save,
            _ => Encode,
        };
        if let Some(i) = self.stages.iter().position(|x| x.phase == next)
            && i > self.index
        {
            self.finish(now);
            self.index = i;
            self.since = now;
            self.fraction = 0.;
            self.first_step = None;
        }
        let active = &mut self.stages[self.index];
        if stage == "sampling" && matches!(active.phase, Sample | Refine) && total > 0 && done > 0 {
            let elapsed = now - self.since;
            self.fraction = self.fraction.max(done as f64 / total as f64);
            // The first step can include lazy model loading. Charge it once.
            let rate = match self.first_step {
                Some(first) if done > 1 => (elapsed - first) / (done - 1) as f64,
                _ => {
                    if done == 1 {
                        self.first_step = Some(elapsed);
                    }
                    active.weight / total as f64
                }
            };
            active.seconds = elapsed + rate * total.saturating_sub(done) as f64;
        }
    }

    pub(super) fn remaining(&self, now: f64) -> f64 {
        let current = &self.stages[self.index];
        let left = current.seconds - (now - self.since);
        let future: f64 = self.stages[self.index + 1..]
            .iter()
            .map(|x| x.seconds)
            .sum();
        // Keep an allowance for stages that overrun the estimate.
        left.max((current.seconds * (1. - self.fraction) * 0.1).max(0.1)) + future
    }

    pub(super) fn percent(&self, now: f64) -> f32 {
        // Freeze the weights so ETA corrections cannot move the bar back.
        let completed: f64 = self.stages[..self.index].iter().map(|x| x.weight).sum();
        let total: f64 = self.stages.iter().map(|x| x.weight).sum();
        let stage = &self.stages[self.index];
        let part = if matches!(stage.phase, Sample | Refine) {
            self.fraction
        } else {
            ((now - self.since) / stage.weight).min(0.95)
        };
        ((completed + stage.weight * part) * 100. / total).min(99.) as f32
    }

    pub(super) fn stage_number(&self) -> String {
        tr!(
            "{} / {}단계",
            "Stage {} / {}",
            self.index + 1,
            self.stages.len()
        )
    }

    pub(super) fn caption(&self, stage: &str, done: u32, total: u32, model: &str) -> String {
        let label = match self.stages[self.index].phase {
            Prepare => t("준비 중", "Preparing"),
            Encode if stage == "loading" => {
                return tr!("모델 로딩 · {}", "Loading model · {}", model);
            }
            Encode if stage == "vae_encode" => t("이미지 인코딩", "Encoding image"),
            Encode => t("모델 준비 및 인코딩", "Preparing model and encoding"),
            // The native graph emits generic preparation and loading events
            // between the draft's last step and the high-resolution pass.
            Sample if self.spatial && self.fraction >= 1. && stage != "sampling" => {
                if matches!(stage, "vae_encode" | "tiling") {
                    t("고해상도 키프레임 인코딩", "Encoding high-resolution keyframes")
                } else {
                    t("잠재 공간 업스케일", "Latent upscaling")
                }
            }
            Sample => t("샘플링", "Sampling"),
            Refine => t("고해상도 샘플링", "High-resolution sampling"),
            Decode if stage == "audio_decode" => t("오디오 디코딩", "Decoding audio"),
            Decode => t("디코딩", "Decoding"),
            Upscale => t("업스케일 중", "Upscaling"),
            Save => t("저장 중", "Saving"),
        };
        if total > 0 && matches!(stage, "sampling" | "tiling") {
            format!("{label}   {done} / {total}")
        } else {
            label.into()
        }
    }
}

#[cfg(test)]
fn progress_fixture(family: imageworker::Family) -> Job {
    let model = imageworker::Model {
        id: "fixture".into(),
        family,
        files: Default::default(),
        missing: vec![],
        preset_lora: None,
    };
    Job {
        settings: model.defaults(),
        model,
        prompt: String::new(),
        negative: String::new(),
        input: None,
        refs: vec![],
        mask: None,
        region: None,
        output: Default::default(),
        adapters: vec![],
        upscale: None,
    }
}

#[test]
fn ltx_keeps_the_active_pass_during_native_preparation() {
    let mut job = progress_fixture(imageworker::Family::Ltx25);
    job.model.files.insert("ltx_spatial".into(), "x2".into());
    let mut progress = Generation::new(&job, false, None);
    progress.update("sampling", 8, 8, 10.);
    progress.update("preparing", 0, 0, 11.);
    assert_eq!(
        progress.caption("preparing", 0, 0, ""),
        t("잠재 공간 업스케일", "Latent upscaling")
    );
    progress.update("sampling", 0, 3, 12.);
    progress.update("preparing", 0, 0, 13.);
    assert_eq!(
        progress.caption("preparing", 0, 0, ""),
        t("고해상도 샘플링", "High-resolution sampling")
    );
}

#[test]
fn generation_estimates_include_following_stages_and_reuse_timings() {
    let mut job = progress_fixture(imageworker::Family::Sdxl);
    job.settings.hires_fix = true;
    let mut estimate = Generation::new(&job, false, None);
    let mut percent = 0.;
    for (stage, done, total, now, number) in [
        ("conditioning", 0, 0, 2., 2),
        ("loading", 10, 10, 20., 2),
        ("preparing", 0, 0, 21., 2),
        ("sampling", 0, 4, 22., 3),
        ("loading", 0, 8, 23., 3),
        ("sampling", 1, 4, 30., 3),
        ("sampling", 2, 4, 31., 3),
        ("sampling", 4, 4, 33., 3),
        ("sampling", 0, 20, 34., 4),
        ("sampling", 20, 20, 54., 4),
        ("vae_decode", 0, 0, 55., 5),
        ("tiling", 10, 10, 57., 5),
        ("saving", 0, 0, 58., 6),
    ] {
        estimate.update(stage, done, total, now);
        assert!(estimate.stage_number().contains(&format!("{number} / 6")));
        assert!(estimate.remaining(now) > 0.);
        assert!(estimate.percent(now) >= percent);
        percent = estimate.percent(now);
        assert!(percent < 100.);
        if now == 31. {
            // Two one-second steps left, plus refinement, decode and save.
            assert!((estimate.stages[estimate.index].seconds - 11.).abs() < 0.01);
        }
    }
    estimate.finish(59.);
    let next = Generation::new(&job, true, Some(&estimate));
    // 12s main pass + 21s refinement + 3s decode + 1s save, plus warm startup.
    assert!((next.remaining(0.) - 38.3).abs() < 0.01);
}
