use super::{Catalog, MOSS_LLM, MOSS_TOKENIZER};
use crate::{
    Config,
    Family::*,
    Model, Upscaler,
    model::{PH3, PIKA_FL, PIKA_REF, WAN_I2V, WAN_T2V},
    model_files::Resolver,
    tr, upscaler_architecture,
};
use anyhow::{Result, ensure};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};
use walkdir::WalkDir;

impl Catalog {
    pub fn scan(root: &Path) -> Result<Self> {
        Config {
            root: root.into(),
            ..Default::default()
        }
        .catalog()
    }
    pub(crate) fn scan_config(cfg: &Config) -> Result<Self> {
        let root = &cfg.root;
        ensure!(
            root.is_dir(),
            "{}",
            tr!(
                "모델 폴더를 찾을 수 없습니다 {}",
                "Model folder not found {}",
                root.display()
            )
        );
        let root = std::path::absolute(root)?;
        let mut cat = Self::default();
        cat.enhance_system_prompt = cfg.enhance_system_prompt.trim().to_owned();
        cat.enhance_replace_system = cfg.enhance_replace_system && !cat.enhance_system_prompt.is_empty();
        let mut parts = Vec::new();
        let mut weights = vec![];
        let mut upscale_files = Vec::new();
        for dir in [
            "checkpoints",
            "diffusion_models",
            "unet",
            "clip",
            "text_encoders",
            "vae",
            "loras",
            "latent_upscale_models",
            "upscale_models",
            "upscalers",
            "esrgan",
        ] {
            let base = root.join(dir);
            if !base.is_dir() {
                continue;
            }
            for e in WalkDir::new(&base).sort_by_file_name() {
                let e = e?;
                if !e.file_type().is_file() {
                    continue;
                }
                let p = e.into_path();
                let n = p.file_name().unwrap().to_string_lossy().to_lowercase();
                if !n.ends_with(".safetensors") && !n.ends_with(".gguf") && !n.ends_with(".pth") {
                    continue;
                }
                let id = p.strip_prefix(&root)?.to_string_lossy().replace('\\', "/");
                match dir {
                    "loras" => {
                        cat.loras.insert(id[6..].into(), p);
                    }
                    "checkpoints" | "diffusion_models" | "unet" => weights.push((id, n, p)),
                    "upscale_models" | "upscalers" | "esrgan" => upscale_files.push((id, p)),
                    _ => parts.push((n, p)),
                }
            }
        }
        // Keep Qwen first for existing automatic selections.
        for (prefix, label) in [
            (MOSS_LLM, "MOSS Image · Qwen3.5 9B INT8"),
            ("qwen3.5_9b_flux3_prompt_upsampler_w4a8", "FLUX.3 · W4A8"),
            ("p-h3-image_prompt_upsampler_w4a8", "P-H3 Image · W4A8"),
            (super::GEMMA_ENHANCE, "Gemma 4 12B · INT8 ConvRot"),
        ] {
            for (name, path) in &parts {
                if name.starts_with(prefix)
                    && (prefix != super::GEMMA_ENHANCE || name.ends_with(".safetensors"))
                    && (name.ends_with(".safetensors") || name.ends_with(".gguf"))
                    && (path.starts_with(root.join("text_encoders")) || path.starts_with(root.join("clip")))
                {
                    let id = path.strip_prefix(&root)?.to_string_lossy().replace('\\', "/");
                    if cfg.enhance_files.get(&id) != Some(&false) {
                        cat.enhance_models.push(crate::ModelFile {
                            key: "llm_path".into(),
                            value: id,
                            expected: label.into(),
                            missing: false,
                            custom: false,
                        });
                    }
                }
            }
        }
        let resolver = Resolver::new(cfg, &root, &cat.loras);
        for (id, enabled) in &cfg.enhance_files {
            if !enabled || cat.enhance_models.iter().any(|row| row.value.eq_ignore_ascii_case(id)) {
                continue;
            }
            let path = Path::new(id);
            let supported = !Catalog::ltx_gemma(path) && path.extension().and_then(|ext| ext.to_str())
                .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "gguf" | "safetensors"));
            cat.enhance_models.push(crate::ModelFile {
                key: "llm_path".into(),
                value: id.clone(),
                expected: path.file_stem().unwrap_or_default().to_string_lossy().into_owned(),
                missing: !supported || resolver.lookup("llm_path", id).is_none(),
                custom: true,
            });
        }
        let moss_llm = parts
            .iter()
            .find(|(name, _)| name.starts_with(MOSS_LLM))
            .map(|(_, path)| path.clone());
        cat.enhance_llm = cat.enhance_choice(&cfg.enhance_model).map(|row| root.join(&row.value));
        cat.moss_tokenizer = [
            root.join("tokenizers").join(MOSS_TOKENIZER),
            std::env::current_exe()?.with_file_name(MOSS_TOKENIZER),
        ]
        .into_iter()
        .find(|path| path.is_file());
        let flux_vae = parts
            .iter()
            .find(|(name, _)| name.starts_with("ae."))
            .map(|(_, path)| path.clone());
        let sr = std::cell::OnceCell::new();
        for (id, p) in upscale_files {
            if let Some((arch, _)) = crate::upscale::probe_upscaler(&p, &sr, Some(&cfg.cuda)) {
                cat.upscalers.insert(
                    id,
                    Upscaler {
                        path: p,
                        arch: arch.into(),
                        vae: None,
                    },
                );
            }
        }
        drop(sr);
        let resolver = Resolver::new(cfg, &root, &cat.loras);
        // Explicit additions may be outside the auto-scanned subdirectories.
        let scanned = weights.len();
        for id in cfg.added_models.keys() {
            if !weights.iter().any(|(key, _, _)| key == id) {
                weights.push((
                    id.clone(),
                    id.rsplit('/').next().unwrap().to_lowercase(),
                    root.join(id),
                ));
            }
        }
        // Preserve the workflow identity and family when its original weight is renamed.
        for id in cfg
            .model_files
            .keys()
            .chain(cfg.presets.keys())
            .chain(std::iter::once(&cfg.last))
        {
            if matches!(
                id.split('/').next(),
                Some("checkpoints" | "diffusion_models" | "unet")
            ) && !id.contains(['\\', ':'])
                && id.split('/').all(|part| !matches!(part, "" | "." | ".."))
                && !weights.iter().any(|(key, _, _)| key == id)
            {
                weights.push((
                    id.clone(),
                    id.rsplit('/').next().unwrap().to_lowercase(),
                    root.join(id),
                ));
            }
        }
        let highs: Vec<_> = weights[..scanned]
            .iter()
            .filter(|(_, n, _)| n.contains("wan2.2") && n.contains("high"))
            .collect();
        for (i, (id, n, p)) in weights.iter().enumerate() {
            if cfg.hidden_models.contains_key(id) {
                continue;
            }
            let xl = id.to_lowercase().contains("xl");
            let family = if let Some(&family) = cfg.added_models.get(id) {
                family
            } else if id.starts_with("checkpoints/") {
                if xl { Sdxl } else { Sd15 }
            } else if n.starts_with("sdxl-inpaint") {
                Sdxl
            } else if n.starts_with("sd15-inpaint") {
                Sd15
            } else if n.contains("ideogram_4.6") {
                Ideogram46
            } else if n.contains("moss") {
                MossImage
            } else if n.contains("qwen_image_2.1") {
                QwenImage21
            } else if n.contains("z_image_turbo") {
                ZImageTurbo
            } else if n.contains("anima") && !n.contains("animat") {
                // Wan Animate / AnimateDiff처럼 "animat"으로 이어지는 이름은 Anima가 아니다.
                Anima
            } else if n.contains("flux1") {
                Flux1
            } else if n.contains("flux3") && n.contains("klein") {
                Flux3Klein
            } else if n.contains("krea2") {
                Krea2
            } else if n.starts_with("ltx-2.5-22b-distilled") {
                Ltx25
            } else if n.contains("minimax_h3_image") {
                MiniMaxH3Image
            } else if n.contains("minimax_h3") {
                MiniMaxH3
            } else if n.contains("wan2.2") && n.contains("low") {
                Wan22
            } else if let Some((arch, true)) = upscaler_architecture(p) {
                // Diffusion upscalers (Kandinsky ImageSR) are not generators.
                cat.upscalers.insert(
                    id.clone(),
                    Upscaler {
                        path: p.clone(),
                        arch: arch.into(),
                        vae: None,
                    },
                );
                continue;
            } else {
                continue;
            };
            let mut m = Model {
                id: id.clone(),
                family,
                files: BTreeMap::new(),
                missing: vec![],
                preset_lora: None,
            };
            let rows = cat.combinations.entry(id.clone()).or_default();
            cat.combination_families.insert(id.clone(), family);
            let primary = if matches!(family, Sdxl | Sd15)
                && !id.starts_with("unet/")
                && !id.starts_with("diffusion_models/")
            {
                "model_path"
            } else {
                "diffusion_model_path"
            };
            let default = if i < scanned {
                Some(p.clone())
            } else if cfg.added_models.contains_key(id) {
                resolver.lookup(primary, id)
            } else {
                None
            };
            resolver.bind(&mut m, rows, primary, id, default.as_ref());
            if primary == "diffusion_model_path" {
                let mut part = |key: &str, prefix: &str| {
                    let file = parts
                        .iter()
                        .find(|(name, _)| name.starts_with(prefix))
                        .map(|(_, p)| p);
                    resolver.bind(&mut m, rows, key, prefix, file);
                };
                let (llm, vae) = match family {
                    Sdxl => {
                        part("clip_l_path", "clip_l.");
                        part("clip_g_path", "clip_g.");
                        ("", "sdxl_vae.")
                    }
                    Sd15 => {
                        part("clip_l_path", "clip_l.");
                        ("", "vae-ft-mse-")
                    }
                    Ideogram46 => ("qwen3vl_8b", "flux2-vae"),
                    MossImage => ("", "flux2-vae"),
                    QwenImage21 => ("qwen3vl_8b", "qwen_image_2.1_vae"),
                    ZImageTurbo => ("qwen_3_4b", "ae."),
                    Flux1 => {
                        part("clip_l_path", "clip_l.");
                        part("t5xxl_path", "t5xxl");
                        ("", "ae.")
                    }
                    Flux3Klein => ("qwen3vl_4b", "flux2-vae"),
                    Krea2 => ("qwen3vl_4b", "wan_2.1_vae"),
                    Ltx25 => {
                        part("audio_vae_path", "ltx-2.5-audio-vae-");
                        ("gemma4-12b-with-proj-ltx-2.5-", "ltx-2.5-video-vae-conv-")
                    }
                    MiniMaxH3 => {
                        part("audio_vae_path", "minimax_h3_audio_vae");
                        ("p-h3-image_text_encoder", "minimax_h3_video_vae")
                    }
                    MiniMaxH3Image => ("p-h3-image_text_encoder", "minimax_h3_image_vae"),
                    Wan22 => {
                        part("t5xxl_path", "umt5_xxl");
                        ("", "wan_2.1_vae")
                    }
                    Anima => ("qwen_3_06b", "qwen_image_vae"),
                };
                if !llm.is_empty() {
                    part("llm_path", llm)
                }
                part("vae_path", vae);
                if family == Ltx25 {
                    part("ltx_spatial", "ltx-2.5-latent-spatial-upscaler-x2-");
                }
                if family == MossImage {
                    for (key, name, file) in [
                        ("llm_path", MOSS_LLM, &moss_llm),
                        ("tokenizer", MOSS_TOKENIZER, &cat.moss_tokenizer),
                    ] {
                        resolver.bind(&mut m, rows, key, name, file.as_ref());
                    }
                }
                if family == Wan22 {
                    let high = highs
                        .iter()
                        .find(|(_, h, _)| h.contains("i2v") == n.contains("i2v"))
                        .map(|(_, _, p)| p);
                    resolver.bind(
                        &mut m,
                        rows,
                        "high_noise_diffusion_model_path",
                        "Wan high noise",
                        high,
                    );
                }
            }
            cat.models.push(m);
        }
        // Each workflow is independently selectable even when it shares the diffusion weights.
        for (id, base, lora) in [
            (
                WAN_T2V,
                "t2v",
                "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank256_bf16.safetensors",
            ),
            (
                WAN_I2V,
                "i2v",
                "lightx2v_I2V_14B_480p_cfg_step_distill_rank256_bf16.safetensors",
            ),
            (PH3, "fl2va", "p-h3-image_lora_bf16.safetensors"),
            (PIKA_FL, "fl2va", "pika_h3_flex_fl2va_v1_bf16.safetensors"),
            (
                PIKA_REF,
                "ref2va",
                "pika_h3_flex_ref2va_v1_bf16.safetensors",
            ),
        ] {
            if cfg.hidden_models.contains_key(id) {
                continue;
            }
            let adapter = cat
                .loras
                .values()
                .find(|p| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(lora)));
            let mut model = Model {
                id: id.into(),
                family: match id {
                    PH3 => MiniMaxH3Image,
                    WAN_T2V | WAN_I2V => Wan22,
                    _ => MiniMaxH3,
                },
                files: BTreeMap::new(),
                missing: vec![],
                preset_lora: None,
            };
            cat.combination_families.insert(id.into(), model.family);
            let rows = cat.combinations.entry(id.into()).or_default();
            resolver.bind(&mut model, rows, "lora", lora, adapter);
            let enabled = model.preset_lora.is_some() || cfg.model_files.contains_key(id);
            let family = model.family;
            let mut require = |key: &str, file: &str, path: Option<&PathBuf>| {
                resolver.bind(&mut model, rows, key, file, path);
            };
            let mut weight = |key: &str, file: &str| {
                require(
                    key,
                    file,
                    weights[..scanned]
                        .iter()
                        .find(|(_, n, _)| n == file)
                        .map(|(_, _, p)| p),
                )
            };
            if family == Wan22 {
                weight(
                    "diffusion_model_path",
                    &format!("wan2.2_{base}_low_noise_14b_q4_k_m.gguf"),
                );
                weight(
                    "high_noise_diffusion_model_path",
                    &format!("wan2.2-{base}-a14b-highnoise-q4_k_m.gguf"),
                );
            } else {
                weight(
                    "diffusion_model_path",
                    &format!("minimax_h3_{base}_pruned_int8_convrot.safetensors"),
                );
            }
            let mut part = |key: &str, file: &str| {
                require(
                    key,
                    file,
                    parts.iter().find(|(n, _)| n == file).map(|(_, p)| p),
                )
            };
            if family == Wan22 {
                part("t5xxl_path", "umt5_xxl_fp8_e4m3fn_scaled.safetensors");
                part("vae_path", "wan_2.1_vae.safetensors");
                if enabled {
                    cat.models.push(model);
                }
                continue;
            }
            // The bundled loader cannot decode the 32B NVFP4-AWQ block scales.
            // P-H3 includes the 4B -> 5120 connector used by the H3 video runner.
            part(
                "llm_path",
                "p-h3-image_text_encoder_int8_convrot.safetensors",
            );
            if id == PH3 {
                part("vae_path", "p-h3-image_vae_int8_convrot.safetensors");
            } else {
                part("vae_path", "minimax_h3_video_vae_int8_convrot.safetensors");
                part("audio_vae_path", "minimax_h3_audio_vae_fp32.safetensors");
            }
            if enabled {
                cat.models.push(model);
            }
        }
        cat.models.sort_by_key(|m| {
            (
                match m.family {
                    ZImageTurbo => 0,
                    Sdxl | Sd15 => 2,
                    _ => 1,
                },
                m.id.clone(),
            )
        });
        // Register manual LoRAs after automatic matching so they cannot replace defaults.
        for name in cfg.model_files.values().filter_map(|files| files.get("lora"))
            .chain(cfg.presets.values().flat_map(|preset| preset.loras.iter().map(|l| &l.name)))
        {
            cat.register_external_lora(cfg, name);
        }
        cat.resolve_upscalers(cfg, &root, flux_vae.as_ref());
        Ok(cat)
    }
}
