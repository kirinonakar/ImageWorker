use super::{Job, t, tr};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prepare,
    Encode,
    Sample,
    LowNoise,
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
    sample_steps: Option<(u32, u32)>,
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
        if job.model.family == imageworker::Family::Wan22
            && job
                .model
                .files
                .contains_key("high_noise_diffusion_model_path")
            && s.steps > 1
        {
            // The native Wan graph starts a new step counter at the expert handoff.
            // Turbo splits evenly, other schedules choose the boundary at runtime.
            add(Sample, step * work * (s.steps / 2) as f64);
            add(LowNoise, step * work * s.steps.div_ceil(2) as f64);
        } else {
            add(
                Sample,
                step * work * s.steps as f64 / if video && refine.is_some() { 4. } else { 1. },
            );
        }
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
            sample_steps: None,
            first_step: None,
        }
    }

    pub(super) fn finish(&mut self, now: f64) {
        self.stages[self.index].seconds = (now - self.since).max(0.01);
    }

    pub(super) fn update(&mut self, stage: &str, done: u32, total: u32, now: f64) {
        let current = self.stages[self.index].phase;
        let next = match stage {
            "sampling" if current == Sample && self.fraction >= 1. && done == 0 => {
                if self.stages[self.index + 1].phase == LowNoise {
                    LowNoise
                } else {
                    Refine
                }
            }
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
            self.sample_steps = None;
            self.first_step = None;
        }
        let active = &mut self.stages[self.index];
        if stage == "sampling" && matches!(active.phase, Sample | LowNoise | Refine) && total > 0 {
            // Loading and preparation callbacks have their own counters.
            // Keep the sampler's count until the next pass or phase.
            if done as f64 / total as f64 >= self.fraction {
                self.sample_steps = Some((done, total));
            }
            if done == 0 {
                return;
            }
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
        let part = if matches!(stage.phase, Sample | LowNoise | Refine) {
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
        let phase = self.stages[self.index].phase;
        // Short loads can emit hundreds of start/end pairs during encoding
        // and sampling. Only show a load with visible intermediate progress.
        if stage == "loading" && total > 0 {
            let percent = 100 * u64::from(done) / u64::from(total);
            if (1..100).contains(&percent) {
                let label = t("모델 로딩", "Loading model");
                match phase {
                    Encode => return format!("{label} {percent}% · {model}"),
                    Sample | LowNoise | Refine if self.fraction == 0. => {
                        return format!("{} · {label} {percent}%", self.sample_caption(phase));
                    }
                    _ => {}
                }
            }
        }
        let label = match phase {
            Prepare => t("준비 중", "Preparing"),
            Encode if stage == "vae_encode" => t("이미지 인코딩", "Encoding image"),
            Encode => t("모델 준비 및 인코딩", "Preparing model and encoding"),
            phase @ (Sample | LowNoise | Refine) if self.fraction == 0. => {
                return tr!(
                    "{} · 첫 스텝 준비 및 계산 중",
                    "{} · Preparing and running first step",
                    self.sample_caption(phase)
                );
            }
            // The native graph emits generic preparation and loading events
            // between the draft's last step and the high-resolution pass.
            Sample if self.spatial && self.fraction >= 1. && stage != "sampling" => {
                if matches!(stage, "vae_encode" | "tiling") {
                    t(
                        "고해상도 키프레임 인코딩",
                        "Encoding high-resolution keyframes",
                    )
                } else {
                    t("잠재 공간 업스케일", "Latent upscaling")
                }
            }
            phase @ (Sample | LowNoise | Refine) => return self.sample_caption(phase),
            Decode if stage == "audio_decode" => t("오디오 디코딩", "Decoding audio"),
            Decode => t("디코딩", "Decoding"),
            Upscale => t("업스케일 중", "Upscaling"),
            Save => t("저장 중", "Saving"),
        };
        if total > 0 && stage == "tiling" {
            format!("{label}   {done} / {total}")
        } else {
            label.into()
        }
    }

    fn sample_caption(&self, phase: Phase) -> String {
        let label = match phase {
            LowNoise => t("저노이즈 샘플링", "Low-noise sampling"),
            Refine => t("고해상도 샘플링", "High-resolution sampling"),
            Sample if self.stages[self.index + 1].phase == LowNoise => {
                t("고노이즈 샘플링", "High-noise sampling")
            }
            _ => t("샘플링", "Sampling"),
        };
        match self.sample_steps {
            Some((done, total)) => format!("{label}   {done} / {total}"),
            None => label.into(),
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
fn wan_handoff_keeps_progress_and_restarts_first_step_timing() {
    let mut job = progress_fixture(imageworker::Family::Wan22);
    job.model
        .files
        .insert("high_noise_diffusion_model_path".into(), "high.gguf".into());
    job.settings.steps = 4;
    let mut g = Generation::new(&job, false, None);
    g.update("sampling", 0, 2, 1.);
    let high = g.caption("sampling", 0, 2, "");
    g.update("sampling", 1, 2, 11.);
    g.update("sampling", 2, 2, 12.);
    let before = g.percent(12.);
    g.update("sampling", 0, 2, 12.);
    assert_eq!(g.percent(12.), before);
    assert_ne!(g.caption("sampling", 0, 2, ""), high);
    g.update("loading", 50, 100, 15.);
    assert!(g.caption("loading", 50, 100, "").ends_with("50%"));
    assert_eq!(g.percent(15.), before);
    g.update("sampling", 1, 2, 21.);
    assert_eq!(g.first_step, Some(9.));
    assert!(g.percent(21.) > before);
    g.update("sampling", 2, 2, 22.);
    assert_eq!(g.stages[g.index].seconds, 10.);
}

#[test]
fn pika_ref_keeps_sampler_counts_across_model_events() {
    let mut job = progress_fixture(imageworker::Family::MiniMaxH3);
    job.model.id = "pika_h3_flex_ref2va".into();
    let mut g = Generation::new(&job, false, None);
    g.update("sampling", 0, 6, 1.);
    for (stage, done, total) in [
        ("preparing", 0, 0),
        ("loading", 0, 732),
        ("loading", 560, 732),
        ("loading", 732, 732),
    ] {
        g.update(stage, done, total, 2.);
        assert!(g.caption(stage, done, total, "").contains("0 / 6"));
    }
    for step in 1..=6 {
        g.update("sampling", step, 6, 3. + step as f64);
        let caption = g.caption("sampling", step, 6, "");
        assert!(caption.ends_with(&format!("{step} / 6")));
        for (stage, done, total) in [
            ("loading", 0, 732),
            ("loading", 560, 732),
            ("preparing", 0, 0),
        ] {
            g.update(stage, done, total, 3. + step as f64);
            assert_eq!(g.caption(stage, done, total, ""), caption);
        }
    }
    g.update("vae_decode", 0, 0, 10.);
    assert!(!g.caption("vae_decode", 0, 0, "").contains("/ 6"));
}

#[test]
fn encoding_caption_stays_stable_across_short_loads() {
    let job = progress_fixture(imageworker::Family::Sdxl);
    let mut g = Generation::new(&job, false, None);
    g.update("conditioning", 0, 0, 1.);
    let preparing = g.caption("conditioning", 0, 0, "fixture");
    for (done, total) in [(0, 0), (0, 1), (1, 1), (0, 1000), (1, 1000), (1000, 1000)] {
        g.update("loading", done, total, 2.);
        assert_eq!(g.caption("loading", done, total, "fixture"), preparing);
    }
    assert!(
        g.caption("loading", 1, 100, "fixture")
            .ends_with("1% · fixture")
    );
}

#[test]
fn first_step_shows_nested_loading_without_counting_tensors_as_steps() {
    let mut job = progress_fixture(imageworker::Family::Sdxl);
    job.settings.hires_fix = true;
    let mut g = Generation::new(&job, false, None);
    for (start, steps) in [(1., 4), (5., 20)] {
        g.update("sampling", 0, steps, start);
        let first = g.caption("sampling", 0, steps, "");
        assert!(first.contains(&format!("0 / {steps}")));
        let percent = g.percent(start);
        for (done, total) in [(0, 0), (0, 1), (1, 1), (0, 1000), (1, 1000)] {
            g.update("loading", done, total, start + 0.5);
            assert_eq!(g.caption("loading", done, total, ""), first);
        }
        g.update("loading", 25, 100, start + 1.);
        assert!(g.caption("loading", 25, 100, "").ends_with("25%"));
        assert_eq!(g.percent(start + 1.), percent);
        g.update("loading", 100, 100, start + 2.);
        assert_eq!(g.caption("loading", 100, 100, ""), first);
        g.update("sampling", 1, steps, start + 3.);
        assert!(
            g.caption("sampling", 1, steps, "")
                .ends_with(&format!("1 / {steps}"))
        );
        g.update("sampling", steps, steps, start + 4.);
    }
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
