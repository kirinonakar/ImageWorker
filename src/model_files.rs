use crate::{Catalog, Config, Model, Settings, tr};
use anyhow::{Result, ensure};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Debug)]
pub struct ModelFile {
    pub key: String,
    pub value: String,
    pub expected: String,
    pub missing: bool,
    pub custom: bool,
}

impl ModelFile {
    pub fn selection(root: &Path, file: &Path, key: &str) -> String {
        // LoRA names are indexed relative to loras/, or by full path elsewhere.
        let lora = key == "lora" || key.starts_with("preset/");
        let root = std::path::absolute(root).unwrap_or_else(|_| root.to_owned());
        file.strip_prefix(root)
            .ok()
            .filter(|p| !lora || p.starts_with("loras"))
            .unwrap_or(file)
            .to_string_lossy()
            .replace('\\', "/")
    }
}

pub(crate) fn selected_path(root: &Path, value: &str) -> Option<PathBuf> {
    let path = Path::new(value);
    if path.is_absolute() {
        #[cfg(windows)]
        {
            use std::path::{Component, Prefix};
            match path.components().next()? {
                Component::Prefix(p) if matches!(p.kind(), Prefix::Disk(_) | Prefix::UNC(..)) => {}
                _ => return None,
            }
            if value[2..].contains(':') {
                return None;
            }
        }
        return Some(path.to_owned());
    }
    if value.contains(':')
        || value
            .split(['/', '\\'])
            .any(|part| matches!(part, "" | "." | ".."))
    {
        return None;
    }
    Some(root.join(path))
}

fn lora_name(value: &str) -> Option<&str> {
    value
        .strip_prefix("loras/")
        .or_else(|| Path::new(value).is_absolute().then_some(value))
}

fn lora_value(name: &str) -> String {
    if Path::new(name).is_absolute() {
        name.into()
    } else {
        format!("loras/{name}")
    }
}

pub(super) struct Resolver<'a> {
    cfg: &'a Config,
    root: &'a Path,
    loras: &'a BTreeMap<String, PathBuf>,
}

impl<'a> Resolver<'a> {
    pub fn new(cfg: &'a Config, root: &'a Path, loras: &'a BTreeMap<String, PathBuf>) -> Self {
        Self { cfg, root, loras }
    }

    pub(super) fn lookup(&self, key: &str, value: &str) -> Option<PathBuf> {
        // A picker selection is exact. Never substitute another file with the same name.
        let name = value.replace('\\', "/");
        let path = selected_path(self.root, &name)?;
        if key == "lora" && !Path::new(&name).is_absolute() {
            return self.loras.get(name.strip_prefix("loras/")?).cloned();
        }
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        let supported = if key == "tokenizer" {
            ext == "json"
        } else {
            matches!(ext.as_str(), "safetensors" | "gguf" | "pth")
        };
        (supported && path.is_file()).then_some(path)
    }

    pub fn bind(
        &self,
        model: &mut Model,
        rows: &mut Vec<ModelFile>,
        key: &str,
        expected: &str,
        default: Option<&PathBuf>,
    ) {
        let custom = self
            .cfg
            .model_files
            .get(&model.id)
            .and_then(|map| map.get(key));
        let path = match custom {
            Some(value) => self.lookup(key, value),
            None => default.cloned(),
        };
        let value = path
            .as_ref()
            .map(|p| ModelFile::selection(self.root, p, key))
            .or_else(|| custom.cloned())
            .unwrap_or_default();
        // LTX can run in one pass unless the user explicitly pinned an upscaler.
        let missing = path.is_none() && (key != "ltx_spatial" || custom.is_some());
        rows.push(ModelFile {
            key: key.into(),
            value: value.clone(),
            expected: expected.into(),
            missing,
            custom: custom.is_some(),
        });
        match path {
            Some(_) if key == "lora" => model.preset_lora = lora_name(&value).map(str::to_owned),
            Some(p) => {
                model.files.insert(key.into(), p);
            }
            None if missing => model
                .missing
                .push(custom.cloned().unwrap_or_else(|| expected.into())),
            None => {}
        }
    }
}

impl Config {
    /// Only the upscaler group changes. None restores the scanned defaults.
    pub fn change_upscale_list(&mut self, remove: Option<&str>) {
        let Some(id) = remove else {
            self.model_files.remove(Catalog::UPSCALE_FILES);
            return;
        };
        let files = self
            .model_files
            .entry(Catalog::UPSCALE_FILES.into())
            .or_default();
        files.remove(&format!("model/{id}"));
        files.remove(&format!("ae/{id}"));
        files.insert(format!("hidden/{id}"), "1".into());
    }

    pub fn missing_count(&self, cat: &Catalog, id: &str) -> usize {
        let missing = cat.combinations.get(id).map_or_else(
            || {
                cat.models
                    .iter()
                    .find(|m| m.id == id)
                    .map_or(1, |m| m.missing.len())
            },
            |rows| rows.iter().filter(|r| r.missing).count(),
        );
        missing
            + self
                .extra_loras(cat, id)
                .iter()
                .filter(|r| r.missing)
                .count()
    }

    pub fn extra_loras(&self, cat: &Catalog, id: &str) -> Vec<ModelFile> {
        let mut files = Vec::new();
        let Some(preset) = self.presets.get(id) else {
            return files;
        };
        let base = cat
            .combinations
            .get(id)
            .and_then(|rows| rows.iter().find(|r| r.key == "lora"));
        for l in &preset.loras {
            let value = lora_value(&l.name);
            if base.is_some_and(|r| {
                r.value == value
                    || (r.value.is_empty()
                        && l.name
                            .rsplit('/')
                            .next()
                            .unwrap()
                            .eq_ignore_ascii_case(&r.expected))
            }) || files.iter().any(|r: &ModelFile| r.value == value)
            {
                continue;
            }
            files.push(ModelFile {
                key: format!("preset/{}", l.name),
                value,
                expected: l.name.clone(),
                missing: !cat.loras.contains_key(&l.name),
                custom: false,
            });
        }
        files
    }

    /// Work on a copy so an invalid edit never changes the running catalog.
    pub fn edit_files(
        &self,
        old: &Catalog,
        edits: &BTreeMap<String, BTreeMap<String, String>>,
    ) -> Result<(Self, Catalog)> {
        let mut next = self.clone();
        for (id, changes) in edits {
            let map = next.model_files.entry(id.clone()).or_default();
            for (key, name) in changes {
                if key.starts_with("preset/") {
                    continue;
                }
                if name.is_empty() {
                    map.remove(key);
                } else {
                    if id == Catalog::UPSCALE_FILES
                        && let Some(slot) = key.strip_prefix("model/")
                    {
                        map.remove(&format!("hidden/{slot}"));
                    }
                    map.insert(key.clone(), name.clone());
                }
            }
            if map.is_empty() {
                next.model_files.remove(id);
            }
        }
        let mut cat = next.catalog()?;
        for (id, changes) in edits {
            for (key, name) in changes {
                if key.starts_with("preset/") {
                    cat.register_external_lora(&next, name);
                    ensure!(
                        lora_name(name).is_some_and(|v| cat.loras.contains_key(v)),
                        "{}",
                        tr!(
                            "LoRA 파일을 확인하세요: {}",
                            "Check the LoRA file: {}",
                            name
                        )
                    );
                    continue;
                }
                if name.is_empty() {
                    continue;
                }
                let rows = if id == Catalog::UPSCALE_FILES {
                    Some(&cat.upscale_files)
                } else {
                    cat.combinations.get(id)
                };
                let row = rows.and_then(|rows| rows.iter().find(|r| r.key == *key));
                if id == Catalog::UPSCALE_FILES
                    && key.starts_with("model/")
                    && row.is_some_and(|r| r.missing)
                    && next.root.join(name).is_file()
                {
                    anyhow::bail!(
                        "{}",
                        tr!(
                            "지원하지 않거나 읽을 수 없는 업스케일 모델입니다: {}",
                            "Unsupported or unreadable upscale model: {}",
                            name
                        )
                    );
                }
                ensure!(
                    row.is_some_and(|r| !r.missing),
                    "{}",
                    tr!(
                        "{} · {} 파일을 찾을 수 없습니다. 경로를 확인하세요: {}",
                        "{} · {} file not found. Check the path: {}",
                        id,
                        key,
                        name
                    )
                );
                // Pin the resolved path so another file with the same name cannot take its place.
                next.model_files
                    .get_mut(id)
                    .unwrap()
                    .insert(key.clone(), row.unwrap().value.clone());
            }
            if let Some(preset) = next.presets.get_mut(id) {
                cat.update_loras(old, id, preset, changes);
            }
        }
        Ok((next, cat))
    }
}

impl Catalog {
    pub(crate) fn register_external_lora(&mut self, cfg: &Config, name: &str) {
        if Path::new(name).is_absolute()
            && let Some(path) = Resolver::new(cfg, &cfg.root, &self.loras).lookup("lora", name)
        {
            self.loras.insert(name.into(), path);
        }
    }

    pub(crate) fn resolve_upscalers(&mut self, cfg: &Config, root: &Path, ae: Option<&PathBuf>) {
        let resolver = Resolver::new(cfg, root, &self.loras);
        let overrides = cfg.model_files.get(Self::UPSCALE_FILES);
        let mut models = std::mem::take(&mut self.upscalers);
        // Keep a slot editable even if the original or its replacement disappears.
        let ids: std::collections::BTreeSet<_> = models
            .keys()
            .cloned()
            .chain(
                overrides
                    .into_iter()
                    .flat_map(|map| map.keys())
                    .filter_map(|key| {
                        key.strip_prefix("model/")
                            .or_else(|| key.strip_prefix("ae/"))
                            .map(str::to_owned)
                    }),
            )
            .collect();
        let sr = std::cell::OnceCell::new();
        for id in ids {
            if overrides.is_some_and(|map| map.contains_key(&format!("hidden/{id}"))) {
                continue;
            }
            let key = format!("model/{id}");
            let custom = overrides.and_then(|m| m.get(&key));
            let default = models.remove(&id);
            let model = match custom {
                Some(value) => resolver.lookup(&key, value).and_then(|path| {
                    let (arch, _) = crate::upscale::probe_upscaler(&path, &sr, Some(&cfg.cuda))?;
                    Some(crate::Upscaler {
                        path,
                        arch: arch.into(),
                        vae: None,
                    })
                }),
                None => default.clone(),
            };
            self.upscale_files.push(ModelFile {
                key,
                value: custom.unwrap_or(&id).clone(),
                expected: id.clone(),
                missing: model.is_none(),
                custom: custom.is_some(),
            });
            let key = format!("ae/{id}");
            let custom = overrides.and_then(|m| m.get(&key));
            let mut model = model;
            if model
                .as_ref()
                .or(default.as_ref())
                .is_some_and(crate::Upscaler::diffusion)
                || (model.is_none() && custom.is_some())
            {
                let vae = match custom {
                    Some(value) => resolver.lookup(&key, value),
                    None => ae.cloned(),
                };
                self.upscale_files.push(ModelFile {
                    key,
                    value: custom
                        .cloned()
                        .or_else(|| vae.as_ref().map(|p| ModelFile::selection(root, p, "ae")))
                        .unwrap_or_default(),
                    expected: "vae/ae.safetensors".into(),
                    missing: vae.is_none(),
                    custom: custom.is_some(),
                });
                if let Some(model) = &mut model {
                    model.vae = vae;
                }
            }
            if let Some(model) = model {
                self.upscalers.insert(id, model);
            }
        }
    }

    pub fn update_loras(
        &self,
        old: &Catalog,
        id: &str,
        settings: &mut Settings,
        changes: &BTreeMap<String, String>,
    ) {
        let base_changed = changes.contains_key("lora");
        let adapter = |cat: &Catalog| {
            cat.models
                .iter()
                .find(|m| m.id == id)
                .and_then(|m| m.preset_lora.clone())
        };
        let new = adapter(self);
        let previous = adapter(old);
        let base = old
            .combinations
            .get(id)
            .and_then(|rows| rows.iter().find(|r| r.key == "lora"));
        for l in &mut settings.loras {
            if let Some(name) = changes
                .get(&format!("preset/{}", l.name))
                .and_then(|v| lora_name(v))
            {
                l.name = name.into();
            } else if base_changed
                && let Some(name) = &new
                && (previous.as_ref() == Some(&l.name)
                    || base.is_some_and(|r| {
                        r.value == lora_value(&l.name)
                            || (previous.is_none()
                                && l.name
                                    .rsplit('/')
                                    .next()
                                    .unwrap()
                                    .eq_ignore_ascii_case(&r.expected))
                    }))
            {
                l.name = name.clone();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Lora, Request, model::WAN_T2V};
    use std::fs;
    fn fixture(root: &Path, names: &[&str]) -> Result<Config> {
        for name in names {
            let p = root.join(name);
            fs::create_dir_all(p.parent().unwrap())?;
            fs::write(p, [])?;
        }
        Ok(Config {
            root: root.into(),
            ..Default::default()
        })
    }
    #[test]
    fn manual_paths_survive_reload_without_expanding_the_scan() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let outside = dir.path();
        let root = outside.join("models");
        let mut cfg = fixture(&root, &["checkpoints/same.safetensors"])?;
        let pick = |name: &str, key: &str| -> Result<String> {
            let path = outside.join(name);
            fs::write(&path, [])?;
            Ok(ModelFile::selection(&root, &path, key))
        };
        let id = pick("외부 모델.safetensors", "add-model")?;
        let replacement = pick("same.safetensors", "model_path")?;
        let encoder = pick("custom.gguf", "add-enhance")?;
        let adapter = pick("style.safetensors", "preset/old")?;
        let film = pick("film.pt", "film.pt")?;
        assert!(!cfg.catalog()?.combinations.contains_key(&id));
        cfg.added_models.insert(id.clone(), crate::Family::Sdxl);
        cfg.enhance_files.insert(encoder.clone(), true);
        cfg.enhance_model = encoder;
        cfg.package_files.insert("film.pt".into(), film);
        let cat = cfg.catalog()?;
        assert_eq!(
            cat.find(&id)?.files["model_path"],
            outside.join("외부 모델.safetensors")
        );
        let mut preset = cat.find(&id)?.defaults();
        preset.loras.push(Lora {
            name: "old".into(),
            weight: 0.5,
            high: false,
        });
        cfg.presets.insert(id.clone(), preset);
        let edits = BTreeMap::from([(
            id.clone(),
            BTreeMap::from([
                ("model_path".into(), replacement.clone()),
                ("preset/old".into(), adapter.clone()),
            ]),
        )]);
        let (cfg, _) = cfg.edit_files(&cat, &edits)?;
        cfg.save_to(&root)?;
        let cfg = Config::read_from(&root)?;
        let cat = cfg.catalog()?;
        assert_eq!(cfg.model_files[&id]["model_path"], replacement);
        assert_eq!(
            cat.find(&id)?.files["model_path"],
            outside.join("same.safetensors")
        );
        assert!(cat.enhance_choice(&cfg.enhance_model).is_some());
        assert_eq!(cfg.package_path("film.pt"), outside.join("film.pt"));
        assert_eq!(cat.loras[&adapter], outside.join("style.safetensors"));
        assert_eq!(cfg.missing_count(&cat, &id), 0);
        fs::remove_file(outside.join("same.safetensors"))?;
        assert_eq!(cfg.missing_count(&cfg.catalog()?, &id), 1);
        assert!(selected_path(&root, "../same.safetensors").is_none());
        Ok(())
    }

    #[test]
    fn remove_readd_and_reset_upscalers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let id = "upscale_models/kandinsky-imagesr.safetensors";
        let custom = "custom/manual.pth";
        let mut cfg = fixture(
            root,
            &[id, custom, "vae/ae.safetensors", "vae/other.safetensors"],
        )?;
        cfg.model_files.insert(
            "other".into(),
            BTreeMap::from([("vae_path".into(), "vae/other.safetensors".into())]),
        );
        let edits = BTreeMap::from([(
            Catalog::UPSCALE_FILES.into(),
            BTreeMap::from([
                (format!("model/{custom}"), custom.into()),
                (format!("ae/{id}"), "vae/other.safetensors".into()),
            ]),
        )]);
        let (mut cfg, cat) = cfg.edit_files(&cfg.catalog()?, &edits)?;
        assert_eq!(cat.upscalers.len(), 2);
        cfg.change_upscale_list(Some(id));
        cfg.change_upscale_list(Some(custom));
        cfg.save_to(root)?;
        let cfg = Config::read_from(root)?;
        let cat = cfg.catalog()?;
        assert!(cat.upscale_files.is_empty() && cat.upscalers.is_empty());
        assert!(root.join(id).is_file() && root.join(custom).is_file());
        let add = BTreeMap::from([(
            Catalog::UPSCALE_FILES.into(),
            BTreeMap::from([(format!("model/{custom}"), custom.into())]),
        )]);
        let (mut cfg, cat) = cfg.edit_files(&cat, &add)?;
        assert_eq!(cat.upscalers.len(), 1);
        assert!(cat.upscalers.contains_key(custom));
        cfg.change_upscale_list(None);
        let cat = cfg.catalog()?;
        assert_eq!(cat.upscalers.len(), 1);
        assert_eq!(cat.upscalers[id].vae, Some(root.join("vae/ae.safetensors")));
        assert!(cfg.model_files.contains_key("other"));
        Ok(())
    }

    #[test]
    fn add_first_upscaler_outside_scanned_folders() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let id = "custom/first.safetensors";
        let cfg = fixture(root, &[id])?;
        let header = br#"{"gblocks.0.weight":{}}"#;
        fs::write(
            root.join(id),
            [&(header.len() as u64).to_le_bytes()[..], header].concat(),
        )?;
        let cat = cfg.catalog()?;
        assert!(cat.upscale_files.is_empty());
        let edits = BTreeMap::from([(
            Catalog::UPSCALE_FILES.into(),
            BTreeMap::from([(format!("model/{id}"), id.into())]),
        )]);
        let (cfg, _) = cfg.edit_files(&cat, &edits)?;
        cfg.save_to(root)?;
        let cat = Config::read_from(root)?.catalog()?;
        assert_eq!(cat.upscalers.len(), 1);
        assert_eq!(cat.upscalers[id].arch, "mosr");
        assert_eq!(cat.upscalers[id].path, root.join(id));
        Ok(())
    }

    #[test]
    fn upscaler_and_ae_overrides_survive_reload_and_reset() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let id = "diffusion_models/kandinsky-imagesr.safetensors";
        let replacement = "other/renamed.safetensors";
        let ae = "vae/custom.safetensors";
        let cfg = fixture(root, &[id, replacement, ae])?;
        let header = br#"{"time_embed_table":{},"visual_transformer_blocks.0.test":{}}"#;
        fs::write(
            root.join(replacement),
            [&(header.len() as u64).to_le_bytes()[..], header].concat(),
        )?;
        let cat = cfg.catalog()?;
        assert!(cat.upscale_files[1].missing);
        let edit = |model: &str, vae: &str| {
            BTreeMap::from([(
                Catalog::UPSCALE_FILES.into(),
                BTreeMap::from([
                    (format!("model/{id}"), model.into()),
                    (format!("ae/{id}"), vae.into()),
                ]),
            )])
        };
        let (cfg, _) = cfg.edit_files(&cat, &edit(replacement, ae))?;
        cfg.save_to(root)?;
        let cfg = Config::read_from(root)?;
        let cat = cfg.catalog()?;
        assert_eq!(cat.upscalers[id].path, root.join(replacement));
        assert_eq!(cat.upscalers[id].vae, Some(root.join(ae)));
        fs::rename(root.join(ae), root.join("vae/ae.safetensors"))?;
        let cat = cfg.catalog()?;
        assert!(cat.upscale_files[1].missing);
        assert!(cat.upscalers[id].vae.is_none());
        let (_, cat) = cfg.edit_files(&cat, &edit("", ""))?;
        assert_eq!(cat.upscalers[id].path, root.join(id));
        assert_eq!(cat.upscalers[id].vae, Some(root.join("vae/ae.safetensors")));
        Ok(())
    }

    #[test]
    fn picked_files_survive_reload_and_missing_weights() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let id = "unet/flux1-dev.gguf";
        let cfg = fixture(
            root,
            &[
                id,
                "unet/replacement.gguf",
                "clip/a/custom.gguf",
                "clip/b/custom.gguf",
                "text_encoders/t5xxl.gguf",
                "vae/ae.safetensors",
                "loras/style.safetensors",
            ],
        )?;
        let old = cfg.catalog()?;
        assert_eq!(cfg.missing_count(&old, id), 1);
        let edit = |clip: &str| {
            BTreeMap::from([(
                id.to_owned(),
                BTreeMap::from([
                    ("clip_l_path".into(), clip.into()),
                    (
                        "diffusion_model_path".into(),
                        "unet/replacement.gguf".into(),
                    ),
                ]),
            )])
        };
        assert!(cfg.edit_files(&old, &edit("custom.gguf")).is_err());
        assert!(cfg.edit_files(&old, &edit("clip/absent.gguf")).is_err());
        let (mut cfg, cat) = cfg.edit_files(&old, &edit("clip/b/custom.gguf"))?;
        assert_eq!(cfg.missing_count(&cat, id), 0);
        let mut preset = cat.find(id)?.defaults();
        preset.loras.push(Lora {
            name: "old.safetensors".into(),
            weight: 0.6,
            high: false,
        });
        cfg.presets.insert(id.into(), preset);
        assert_eq!(cfg.missing_count(&cat, id), 1);
        let (cfg, _) = cfg.edit_files(
            &cat,
            &BTreeMap::from([(
                id.into(),
                BTreeMap::from([(
                    "preset/old.safetensors".into(),
                    "loras/style.safetensors".into(),
                )]),
            )]),
        )?;
        cfg.save_to(root)?;
        fs::remove_file(root.join(id))?;
        let cfg = Config::read_from(root)?;
        let cat = cfg.catalog()?;
        assert_eq!(cfg.missing_count(&cat, id), 0);
        let job = Request {
            model: id.into(),
            prompt: "test".into(),
            ..Default::default()
        }
        .job(&cat, &cfg)?;
        assert_eq!(
            job.model.files["clip_l_path"],
            root.join("clip/b/custom.gguf")
        );
        assert_eq!(
            job.model.files["diffusion_model_path"],
            root.join("unet/replacement.gguf")
        );
        assert_eq!(
            job.adapters,
            vec![(root.join("loras/style.safetensors"), 0.6, false)]
        );
        fs::remove_file(root.join("clip/b/custom.gguf"))?;
        assert_eq!(cfg.missing_count(&cfg.catalog()?, id), 1);
        Ok(())
    }

    #[test]
    fn missing_workflow_can_be_activated_and_lora_replaced() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let cfg = fixture(
            root,
            &[
                "unet/low.gguf",
                "unet/high.gguf",
                "text_encoders/encoder.gguf",
                "vae/wan.safetensors",
                "loras/a.safetensors",
                "loras/b.safetensors",
            ],
        )?;
        let cat = cfg.catalog()?;
        assert_eq!(cfg.missing_count(&cat, WAN_T2V), 5);
        let edits = BTreeMap::from([(
            WAN_T2V.into(),
            BTreeMap::from([
                ("diffusion_model_path".into(), "unet/low.gguf".into()),
                (
                    "high_noise_diffusion_model_path".into(),
                    "unet/high.gguf".into(),
                ),
                ("t5xxl_path".into(), "text_encoders/encoder.gguf".into()),
                ("vae_path".into(), "vae/wan.safetensors".into()),
                ("lora".into(), "loras/a.safetensors".into()),
            ]),
        )]);
        let (mut cfg, cat) = cfg.edit_files(&cat, &edits)?;
        assert_eq!(cfg.missing_count(&cat, WAN_T2V), 0);
        cfg.presets
            .insert(WAN_T2V.into(), cat.find(WAN_T2V)?.defaults());
        let change = |name: &str| {
            BTreeMap::from([(
                WAN_T2V.into(),
                BTreeMap::from([("lora".into(), name.into())]),
            )])
        };
        let (cfg, cat) = cfg.edit_files(&cat, &change("loras/b.safetensors"))?;
        let job = Request {
            model: WAN_T2V.into(),
            prompt: "test".into(),
            ..Default::default()
        }
        .job(&cat, &cfg)?;
        let file = root.join("loras/b.safetensors");
        assert_eq!(
            job.adapters,
            vec![(file.clone(), 2.5, true), (file, 1.5, false)]
        );
        let (cfg, cat) = cfg.edit_files(&cat, &change(""))?;
        assert!(cfg.missing_count(&cat, WAN_T2V) > 0);
        Ok(())
    }
}
