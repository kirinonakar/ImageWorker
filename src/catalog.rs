use crate::{EnhanceMode, Model, ModelFile, TextJob, Upscaler, tr};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

mod scan;
#[cfg(test)]
mod tests;

const MOSS_LLM: &str = "qwen3.5_9b_int8";
const MOSS_TOKENIZER: &str = "tokenizer_qwen3.5.json";

#[derive(Default, Serialize, Debug)]
pub struct Catalog {
    #[serde(skip)]
    pub combination_families: BTreeMap<String, crate::Family>,
    #[serde(skip)]
    pub combinations: BTreeMap<String, Vec<ModelFile>>,
    #[serde(skip)]
    pub upscale_files: Vec<ModelFile>,
    #[serde(skip)]
    pub enhance_models: Vec<ModelFile>,
    #[serde(skip)]
    enhance_llm: Option<PathBuf>,
    #[serde(skip)]
    pub moss_tokenizer: Option<PathBuf>,
    pub models: Vec<Model>,
    pub loras: BTreeMap<String, PathBuf>,
    pub upscalers: BTreeMap<String, Upscaler>,
}

impl Catalog {
    pub const UPSCALE_FILES: &str = "upscale_models";

    pub fn enhance_choice(&self, selected: &str) -> Option<&ModelFile> {
        self.enhance_models.iter().find(|row| {
            !row.missing && (selected.is_empty() || row.value == selected)
        })
    }

    pub fn enhance_job(&self, prompt: &str, vram: f64, mode: EnhanceMode) -> Result<TextJob> {
        Ok(TextJob {
            llm_path: self.enhance_llm.clone().with_context(|| {
                tr!(
                    "모델 설정에서 Prompt Enhance 모델을 확인하세요 (기본값: {})",
                    "Check Prompt Enhance in Model settings (default: {})",
                    MOSS_LLM
                )
            })?,
            tokenizer: self.moss_tokenizer.clone().with_context(|| {
                tr!(
                    "Prompt Enhance 토크나이저 누락: {}",
                    "Prompt Enhance tokenizer missing: {}",
                    MOSS_TOKENIZER
                )
            })?,
            vram,
            prompt: prompt.trim().to_owned(),
            images: Vec::new(),
            region: None,
            system: mode.system_prompt().to_string(),
            max_tokens: 320,
            temperature: match mode {
                EnhanceMode::Generate | EnhanceMode::Edit => 0.35,
                _ => 0.7,
            },
            top_k: 64,
            top_p: 0.95,
            min_p: 0.05,
            repetition_penalty: 1.0,
            seed: -1,
        })
    }
    /// Snapshot the same primary and ordered references that the GUI will generate with.
    pub fn enhance_with_input(
        &self,
        prompt: &str,
        vram: f64,
        model: &Model,
        input: Option<&Path>,
        refs: &[PathBuf],
        region: Option<[f32; 4]>,
    ) -> Result<TextJob> {
        let mode = model.enhance_mode(input.is_some());
        // Canvas models condition on the finished image. Only reference models
        // need explicit source labels and instructions about how to edit.
        let canvas_edit = mode == EnhanceMode::Edit && !model.reference();
        let prompt_mode = if canvas_edit { EnhanceMode::Generate } else { mode };
        let mut job = self.enhance_job(prompt, vram, prompt_mode)?;
        if prompt_mode == EnhanceMode::Generate {
            model.append_image_prompt_style(&mut job.system);
        }
        if let Some(primary) = input {
            job.images.extend(std::iter::once(primary)
                .chain(refs.iter().filter(|_| model.multiple_inputs()).map(PathBuf::as_path))
                .filter(|p| !crate::film::is_audio(p))
                .map(Path::to_owned));
        }
        if !job.images.is_empty() {
            if !model.video() {
                job.region = region;
            }
            if canvas_edit {
                job.system.push_str("\nDescribe the finished result of the requested edit using the supplied image for context. Focus on the changed subject, match the surrounding style and preserve unrelated details. Omit image labels and editing instructions.");
                if region.is_some() {
                    job.system.push_str(" The second picture is a close-up of the selected area. Describe the desired content there.");
                }
            } else {
                mode.append_image_guidance(&mut job);
            }
        }
        if model.capabilities().supports_audio {
            mode.append_audio_guidance(&mut job);
        } else if model.video() {
            job.system.push_str("\nThis model produces silent video. Show visible actions and lip movements without adding soundtrack cues or subtitles unless requested.");
        }
        job.validate_images()?;
        Ok(job)
    }
    pub fn find(&self, query: &str) -> Result<&Model> {
        ensure!(
            !query.trim().is_empty(),
            "{}",
            tr!("모델을 선택하세요", "Select a model")
        );
        let q = query.to_lowercase();
        // Preserve the existing CLI shortcuts for the original Wan weights.
        let base_wan = matches!(q.as_str(), "wan2.2_t2v" | "wan2.2_i2v");
        let mut hits = self.models.iter().filter(|m| {
            if base_wan && m.wan_turbo() {
                return false;
            }
            m.id.to_lowercase().contains(&q) || format!("{:?}", m.family).to_lowercase() == q
        });
        let m = hits
            .next()
            .context(tr!("모델을 찾을 수 없습니다", "Model not found"))?;
        if hits.next().is_some() {
            return self
                .models
                .iter()
                .find(|m| m.id.eq_ignore_ascii_case(query))
                .context(tr!(
                    "두 개 이상 일치합니다. models 목록의 id를 사용하세요",
                    "More than one match. Use an id from the models list"
                ));
        }
        Ok(m)
    }
    pub fn upscaler(&self, query: &str) -> Result<&Upscaler> {
        ensure!(
            !query.trim().is_empty(),
            "{}",
            tr!("업스케일 모델을 선택하세요", "Select an upscale model")
        );
        if let Some(found) = self.upscalers.get(query) {
            return Ok(found);
        }
        let q = query.to_lowercase();
        let hits: Vec<_> = self
            .upscalers
            .iter()
            .filter(|(id, _)| id.to_lowercase().contains(&q))
            .collect();
        ensure!(
            !hits.is_empty(),
            "{}",
            tr!(
                "업스케일 모델을 찾을 수 없습니다: {}",
                "Upscale model not found: {}",
                query
            )
        );
        ensure!(
            hits.len() == 1,
            "{}",
            tr!(
                "두 개 이상 일치합니다. upscalers 목록의 id를 사용하세요 {:?}",
                "More than one match. Use an id from the upscalers list {:?}",
                hits.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>()
            )
        );
        Ok(hits[0].1)
    }
}
