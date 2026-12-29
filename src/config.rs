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
    pub presets: BTreeMap<String, Settings>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub workflows: BTreeMap<String, Workflow>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_files: BTreeMap<String, BTreeMap<String, String>>,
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
            presets: BTreeMap::new(),
            workflows: BTreeMap::new(),
            model_files: BTreeMap::new(),
            last: String::new(),
            favorites: Default::default(),
            recent_files: Vec::new(),
            prompt_history: Vec::new(),
            favorite_prompts: Vec::new(),
            upscale: String::new(),
            video_upscale: String::new(),
            video_upscale_scale: None,
            lang: None,
            cuda: PathBuf::new(),
            resize_mp: None,
            background_model: String::new(),
        }
    }
}
impl Config {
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
    fn sampling_section_defaults_open_and_remembers_toggles() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut cfg: Config = serde_json::from_str(r#"{"root":"models"}"#)?;
        assert!(!cfg.sampling_collapsed);
        for collapsed in [true, false] {
            cfg.sampling_collapsed = collapsed;
            cfg.save_to(dir.path())?;
            cfg = Config::read_from(dir.path())?;
            assert_eq!(cfg.sampling_collapsed, collapsed);
        }
        Ok(())
    }

    #[test]
    fn video_upscaler_preferences_are_optional_and_independent() -> Result<()> {
        let legacy: Config = serde_json::from_value(serde_json::json!({"root":"models","upscale":"still"}))?;
        assert!(legacy.video_upscale.is_empty());
        assert_eq!(legacy.video_upscale_scale, None);
        assert_eq!(legacy.upscale, "still");
        let dir = tempfile::tempdir()?;
        let cfg = Config { video_upscale: "clips/ESRGAN".into(), video_upscale_scale: Some(1.5), ..legacy };
        cfg.save_to(dir.path())?;
        let cfg = Config::read_from(dir.path())?;
        assert_eq!(cfg.upscale, "still");
        assert_eq!(cfg.video_upscale, "clips/ESRGAN");
        assert_eq!(cfg.video_upscale_scale, Some(1.5));
        Ok(())
    }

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
