use crate::{
    Catalog, Config, DEFAULT_NEGATIVE, Job, Settings, Upscale, file_stamp, t, tr, unique_path,
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

pub fn is_prompt_file(path: &Path) -> bool {
    path.extension().is_some_and(|ext| {
        ext.eq_ignore_ascii_case("txt") || ext.eq_ignore_ascii_case("md")
    })
}

// Only unwrap a single text block spanning the entire file.
fn unwrap_text_block(text: &str) -> Option<&str> {
    let (opening, rest) = text.trim().split_once('\n')?;
    if !opening.trim_end().eq_ignore_ascii_case("```text") {
        return None;
    }
    if rest.trim() == "```" {
        return Some("");
    }
    let (body, closing) = rest.rsplit_once('\n')?;
    if closing.trim() != "```" || body.lines().any(|line| line.trim() == "```") {
        return None;
    }
    Some(body)
}

pub fn read_prompt(path: &Path) -> Result<String> {
    use std::io::Read;
    const LIMIT: u64 = 1024 * 1024;
    ensure!(
        is_prompt_file(path),
        "{}",
        t("프롬프트 파일은 .txt 또는 .md여야 합니다", "Expected a .txt or .md prompt file")
    );
    let mut text = String::new();
    std::fs::File::open(path)
        .with_context(|| path.display().to_string())?
        .take(LIMIT + 1)
        .read_to_string(&mut text)
        .with_context(|| format!("{} (UTF-8)", path.display()))?;
    ensure!(
        text.len() as u64 <= LIMIT,
        "{}",
        t("프롬프트 파일은 1 MB까지 지원합니다", "Prompt files must be 1 MB or smaller")
    );
    let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    let text = unwrap_text_block(&text).map(str::to_owned).unwrap_or(text);
    ensure!(
        !text.trim().is_empty(),
        "{}",
        t("빈 프롬프트 파일입니다", "Empty prompt file")
    );
    Ok(text)
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Request {
    pub model: String,
    pub prompt: String,
    pub prompt_file: Option<PathBuf>,
    pub negative: String,
    pub input: Option<PathBuf>,
    pub refs: Vec<PathBuf>,
    pub mask: Option<PathBuf>,
    pub region: Option<[u32; 4]>,
    pub output: Option<PathBuf>,
    pub output_dir: Option<PathBuf>,
    pub settings: BTreeMap<String, serde_json::Value>,
}
impl Request {
    pub fn job(self, cat: &Catalog, cfg: &Config) -> Result<Job> {
        self.prepare(cat, cfg, false)
    }

    pub fn prepare(self, cat: &Catalog, cfg: &Config, pending_frame: bool) -> Result<Job> {
        ensure!(
            !(self.output.is_some() && self.output_dir.is_some()),
            "{}",
            tr!(
                "output과 output_dir 중 하나만 지정하세요",
                "Specify either output or output_dir"
            )
        );
        let prompt = if let Some(path) = self.prompt_file {
            ensure!(
                self.prompt.is_empty(),
                "{}",
                t("prompt와 prompt_file 중 하나만 지정하세요", "Specify either prompt or prompt_file")
            );
            read_prompt(&path)?
        } else {
            self.prompt
        };
        let m = cat.find(&self.model)?;
        let mut v = serde_json::to_value(cfg.settings(m))?;
        // CLI·MCP는 요청에서 업스케일을 명시한 경우에만 업스케일한다.
        v["upscale"] = "".into();
        if !self.settings.contains_key("format")
            && let Some(ext) = self
                .output
                .as_ref()
                .and_then(|p| p.extension())
                .and_then(|x| x.to_str())
        {
            let ext = ext.to_ascii_lowercase();
            v["format"] = if ext == "jpg" {
                "jpeg".into()
            } else {
                ext.into()
            };
        }
        if !cfg.presets.contains_key(&m.id)
            && !self.settings.contains_key("width")
            && !self.settings.contains_key("height")
            && let Some((w, h)) = self.input.as_deref().and_then(|p| m.input_size(p))
        {
            v["width"] = w.into();
            v["height"] = h.into();
        }
        v.as_object_mut().unwrap().extend(self.settings);
        let mut s: Settings = serde_json::from_value(v)?;
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        if s.seed == -1 {
            s.seed = (stamp % 2147483647) as i64
        }
        let dir = self.output_dir.unwrap_or_else(|| cfg.output_dir());
        let output = self
            .output
            .unwrap_or_else(|| unique_path(dir.join(format!("iw_{}.{}", file_stamp(), s.format))));
        let mut adapters = vec![];
        for l in &s.loras {
            adapters.push((
                cat.loras
                    .get(&l.name)
                    .context(tr!("LoRA 누락 {}", "Missing LoRA {}", l.name))?
                    .clone(),
                l.weight,
                l.high,
            ))
        }
        let upscale = if s.upscale.trim().is_empty() {
            None
        } else {
            let ups = cat.upscaler(&s.upscale)?;
            ensure!(
                !m.video(),
                "{}",
                tr!(
                    "동영상 모델은 업스케일할 수 없습니다",
                    "Video models cannot be upscaled"
                )
            );
            if ups.diffusion() {
                ensure!(
                    matches!(s.upscale_scale, 0. | 1. | 2. | 4.),
                    "{}",
                    tr!(
                        "Kandinsky ImageSR 배율은 0(기본 2), 1, 2, 4만 지원합니다",
                        "Kandinsky ImageSR supports only scales 0 (default 2), 1, 2, and 4"
                    )
                );
            }
            Some(Upscale {
                path: ups.path.clone(),
                diffusion: ups.diffusion(),
                vae: ups.vae.clone(),
                scale: s.upscale_scale,
            })
        };
        let job = Job {
            model: m.clone(),
            settings: s,
            prompt,
            negative: if self.negative.trim().is_empty() {
                DEFAULT_NEGATIVE.to_string()
            } else {
                self.negative
            },
            input: if pending_frame { None } else { self.input },
            refs: self.refs,
            mask: self.mask,
            region: self.region,
            output: std::path::absolute(output)?,
            adapters,
            upscale,
        };
        job.validate_input(pending_frame)?;
        Ok(job)
    }
}
