use crate::{Catalog, Model, Settings, home};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

pub const ROOT: &str = r"D:\ComfyUI_windows_portable\ComfyUI\models";

#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq)]
pub struct SizeChoice {
    pub mp: f32,
    pub ratio: [f32; 2],
    /// Preset-list orientation for a square output; otherwise determined by pixel dimensions.
    #[serde(default)]
    pub landscape: bool,
}
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Workflow {
    pub model: String,
    pub settings: Settings,
    pub prompt: String,
    pub negative: String,
    pub count: u32,
    pub enhance: bool,
    /// Preset-list orientation for a square workflow; ignored on non-square outputs.
    #[serde(default)]
    pub landscape: bool,
}
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Config {
    pub root: PathBuf,
    #[serde(default)]
    pub output: PathBuf,
    #[serde(default)]
    pub size: Option<SizeChoice>,
    #[serde(default)]
    pub sampling_collapsed: bool,
    #[serde(default)]
    pub formats_collapsed: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub image_format: String,
    #[serde(default)]
    pub presets: BTreeMap<String, Settings>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub workflows: BTreeMap<String, Workflow>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_files: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub added_models: BTreeMap<String, crate::Family>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub hidden_models: BTreeMap<String, crate::Family>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub package_files: BTreeMap<String, String>,
    #[serde(default)]
    pub last: String,
    #[serde(default, skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    pub favorites: std::collections::BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_files: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompt_history: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub favorite_prompts: Vec<String>,
    /// Last upscale model chosen in the editor toolbar.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub upscale: String,
    /// Video postprocessing is independent of the image workflow. Empty selects Kandinsky VSR.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub video_upscale: String,
    /// Last selected video output when no video generation model is active.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub video_format: String,
    /// 0 (or absent) uses the frame upscaler's native factor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_upscale_scale: Option<f32>,
    /// UI language ("ko" or "en"); unset follows the Windows display language.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
    /// CUDA runtime folder prepended to the worker PATH; empty keeps the default.
    #[serde(default, skip_serializing_if = "empty_path")]
    pub cuda: PathBuf,
    /// Last megapixel size entered in the editor toolbar resize field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resize_mp: Option<f32>,
    /// Relative encoder path. Empty prefers the original MOSS encoder.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub enhance_model: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub enhance_system_prompt: String,
    #[serde(default)]
    pub enhance_replace_system: bool,
    /// Relative paths explicitly added (true) or hidden (false) in Prompt Enhance.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub enhance_files: BTreeMap<String, bool>,
    #[serde(default)]
    pub vfi_model: crate::film::Vfi,
    #[serde(default)]
    pub gimm_flowformer: crate::film::FlowFormer,
    #[serde(default)]
    pub gimm_rate: crate::film::GimmRate,
    /// Background model file name under RMBG. Empty selects the first installed model.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub background_model: String,
}
fn empty_path(path: &PathBuf) -> bool {
    path.as_os_str().is_empty()
}
impl Default for Config {
    fn default() -> Self {
        Self {
            root: ROOT.into(),
            output: PathBuf::new(),
            size: None,
            sampling_collapsed: false,
            formats_collapsed: false,
            image_format: String::new(),
            presets: BTreeMap::new(),
            workflows: BTreeMap::new(),
            model_files: BTreeMap::new(),
            added_models: BTreeMap::new(),
            hidden_models: BTreeMap::new(),
            package_files: BTreeMap::new(),
            last: String::new(),
            favorites: Default::default(),
            recent_files: Vec::new(),
            prompt_history: Vec::new(),
            favorite_prompts: Vec::new(),
            upscale: String::new(),
            video_upscale: String::new(),
            video_format: String::new(),
            video_upscale_scale: None,
            lang: None,
            cuda: PathBuf::new(),
            resize_mp: None,
            enhance_model: String::new(),
            enhance_system_prompt: String::new(),
            enhance_replace_system: false,
            enhance_files: BTreeMap::new(),
            background_model: String::new(),
            vfi_model: Default::default(),
            gimm_flowformer: Default::default(),
            gimm_rate: Default::default(),
        }
    }
}
impl Config {
    pub fn interpolation_rate(&self) -> crate::film::GimmRate {
        match self.vfi_model {
            crate::film::Vfi::Film => crate::film::GimmRate::Double,
            crate::film::Vfi::Gimm => self.gimm_rate,
        }
    }

    pub fn video_config(&self) -> Box<Self> {
        Box::new(Self {
            root: self.root.clone(),
            cuda: self.cuda.clone(),
            vfi_model: self.vfi_model,
            gimm_flowformer: self.gimm_flowformer,
            gimm_rate: self.gimm_rate,
            package_files: self.package_files.clone(),
            ..Default::default()
        })
    }

    /// Keys are the default paths relative to the configured model directory.
    pub fn package_path(&self, key: &str) -> PathBuf {
        if let Some(value) = self.package_files.get(key) {
            if value.contains([':', '\\']) || value.split('/').any(|p| matches!(p, "" | "." | "..")) {
                return PathBuf::new();
            }
            return self.root.join(value);
        }
        if key == crate::film::FILM_FILE && let Ok(path) = crate::film::find_weights(&self.root) {
            return path;
        }
        self.root.join(key)
    }

    pub fn catalog(&self) -> Result<Catalog> {
        Catalog::scan_config(self)
    }
    pub fn output_dir(&self) -> PathBuf {
        if self.output.as_os_str().is_empty() {
            home().join("output")
        } else {
            self.output.clone()
        }
    }
    pub fn read() -> Result<Self> {
        Self::read_from(&home())
    }
    pub(crate) fn read_from(dir: &Path) -> Result<Self> {
        let p = dir.join("settings.json");
        match fs::read(&p) {
            Ok(data) => Ok(serde_json::from_slice(&data).context("settings.json")?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e.into()),
        }
    }
    pub fn save(&self) -> Result<()> {
        self.save_to(&home())
    }
    pub(crate) fn save_to(&self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)?;
        let mut f = tempfile::NamedTempFile::new_in(dir)?;
        serde_json::to_writer_pretty(&mut f, self)?;
        f.persist(dir.join("settings.json"))?;
        Ok(())
    }
    pub fn settings(&self, m: &Model) -> Settings {
        self.presets
            .get(&m.id)
            .cloned()
            .unwrap_or_else(|| m.defaults())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Family, Lora};
    #[test]
    fn preset_round_trip_and_reset() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut config = Config::read_from(dir.path())?;
        let m = Model {
            id: "example".into(),
            files: Default::default(),
            missing: vec![],
            preset_lora: None,
            family: Family::Sdxl,
        };
        let mut s = m.defaults();
        s.format = "jpeg".into();
        s.steps = 12;
        s.loras.push(Lora {
            name: "test".into(),
            weight: 0.75,
            high: false,
        });
        config.root = dir.path().to_owned();
        config.presets.insert(m.id.clone(), s.clone());
        config.save_to(dir.path())?;
        let mut loaded = Config::read_from(dir.path())?;
        assert_eq!(loaded.root, dir.path());
        assert_eq!(loaded.settings(&m), s);
        loaded.presets.remove(&m.id);
        loaded.save_to(dir.path())?;
        assert_eq!(Config::read_from(dir.path())?.settings(&m), m.defaults());
        Ok(())
    }
}
