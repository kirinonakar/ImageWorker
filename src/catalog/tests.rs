use super::*;
use crate::{
    Config, Request, media,
    model::{PH3, PIKA_FL, PIKA_REF, WAN_I2V, WAN_T2V},
};
use std::fs;

#[test]
fn ltx25_workflows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    for file in [
        "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
        "vae/ltx-2.5-video-vae-bf16.safetensors",
        "vae/ltx-2.5-audio-vae-bf16.safetensors",
        "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    ] {
        let path = root.join(file);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, [])?;
    }
    let conv = root.join("vae/ltx-2.5-video-vae-conv-bf16.safetensors");
    assert_eq!(
        Catalog::scan(root)?.find("ltx25")?.missing,
        ["ltx-2.5-video-vae-conv-"]
    );
    fs::write(&conv, [])?;
    let cat = Catalog::scan(root)?;
    let model = cat.find("ltx25")?;
    assert!(model.video() && model.multiple_inputs() && !model.reference());
    assert_eq!(model.files["vae_path"], conv);
    let spatial = &model.files["ltx_spatial"];
    let cfg = Config {
        root: root.into(),
        ..Default::default()
    };
    let edit = |value: &str| {
        [(
            model.id.clone(),
            [("ltx_spatial".into(), value.into())].into(),
        )]
        .into()
    };
    let alt = "latent_upscale_models/custom.safetensors";
    fs::write(root.join(alt), [])?;
    let (custom, changed) = cfg.edit_files(&cat, &edit(alt))?;
    assert_eq!(changed.find("ltx25")?.files["ltx_spatial"], root.join(alt));
    let (_, reset) = custom.edit_files(&changed, &edit(""))?;
    assert_eq!(&reset.find("ltx25")?.files["ltx_spatial"], spatial);
    let input = root.join("input.png");
    image::RgbImage::new(16, 9).save(&input)?;
    for count in 0..=3usize {
        let job = Request {
            model: model.id.clone(),
            prompt: "test".into(),
            input: (count > 0).then(|| input.clone()),
            refs: vec![input.clone(); count.saturating_sub(1)],
            ..Default::default()
        }
        .job(&cat, &cfg);
        if count == 3 {
            assert!(job.is_err());
            continue;
        }
        let mut s = job?.settings;
        assert_eq!((s.steps, s.cfg, s.frames, s.fps), (8, 1., 121, 24));
        assert_eq!(model.sigmas(&s).unwrap().len(), 9);
        s.frames = 120;
        assert!(s.validate(model).is_err());
    }
    fs::remove_file(spatial)?;
    let single = cfg.catalog()?;
    assert_eq!(cfg.missing_count(&single, &model.id), 0);
    assert!(single.find("ltx25")?.missing.is_empty());
    assert!(
        single.combinations[&model.id]
            .iter()
            .any(|r| r.key == "ltx_spatial" && r.value.is_empty())
    );
    Ok(())
}

#[test]
fn wan_turbo_workflows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    for file in [
        "unet/wan2.2_t2v_low_noise_14B_Q4_K_M.gguf",
        "unet/wan2.2_i2v_low_noise_14B_Q4_K_M.gguf",
        "unet/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf",
        "unet/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf",
        "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "vae/wan_2.1_vae.safetensors",
        "loras/WAN/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank256_bf16.safetensors",
        "loras/WAN/lightx2v_I2V_14B_480p_cfg_step_distill_rank256_bf16.safetensors",
    ] {
        let path = root.join(file);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, [])?;
    }
    let cat = Catalog::scan(root)?;
    let cfg = Config::read_from(root)?;
    let input = root.join("input.png");
    image::RgbImage::new(16, 9).save(&input)?;
    for (id, mode, frames) in [(WAN_T2V, "T2V", 33), (WAN_I2V, "I2V", 49)] {
        let job = Request {
            model: id.into(),
            input: (id == WAN_I2V).then(|| input.clone()),
            prompt: "test".into(),
            ..Default::default()
        }
        .job(&cat, &cfg)?;
        let s = job.settings;
        assert_eq!(
            (s.width, s.height, s.frames, s.fps),
            (1280, 720, frames, 16)
        );
        assert_eq!((s.steps, s.cfg), (4, 1.));
        assert_eq!(s.sampler, "euler");
        assert_eq!(s.scheduler, "simple");
        assert!(
            job.model.files["high_noise_diffusion_model_path"]
                .to_string_lossy()
                .contains(mode)
        );
        assert!(s.loras[0].name.starts_with(&format!("WAN/lightx2v_{mode}")));
        let path = cat.loras[&s.loras[0].name].clone();
        assert_eq!(
            job.adapters,
            vec![(path.clone(), 2.5, true), (path, 1.5, false)]
        );
        let base = cat.find(id.trim_end_matches("_turbo"))?;
        assert_eq!(base.defaults().steps, 20);
        assert!(base.defaults().loras.is_empty());
    }
    Ok(())
}

fn h3_workflow_catalog(root: &Path) -> Result<Catalog> {
    for file in [
        "unet/minimax_h3_fl2va_pruned_int8_convrot",
        "unet/minimax_h3_ref2va_pruned_int8_convrot",
        "text_encoders/p-h3-image_text_encoder_int8_convrot",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq",
        "vae/p-h3-image_vae_int8_convrot",
        "vae/minimax_h3_video_vae_int8_convrot",
        "vae/minimax_h3_audio_vae_fp32",
        "loras/h3/p-h3-image_lora_bf16",
        "loras/h3/pika_h3_flex_fl2va_v1_bf16",
        "loras/h3/pika_h3_flex_ref2va_v1_bf16",
    ] {
        let path = root.join(format!("{file}.safetensors"));
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, [])?;
    }
    Catalog::scan(root)
}

#[test]
fn h3_workflow_models() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let cat = h3_workflow_catalog(root)?;
    assert_eq!(cat.models.len(), 5);
    let cfg = Config::read_from(root)?;
    let input = root.join("input.png");
    image::RgbImage::new(16, 9).save(&input)?;
    for (id, sampler, steps, size) in [
        (PH3, "er_sde", 8, (3360, 2496)),
        (PIKA_FL, "lcm", 6, (1344, 768)),
        (PIKA_REF, "lcm", 6, (1344, 768)),
    ] {
        let job = Request {
            model: id.into(),
            input: (id != PH3).then(|| input.clone()),
            prompt: "test".into(),
            ..Default::default()
        }
        .job(&cat, &cfg)?;
        let m = job.model;
        let mut s = job.settings;
        assert_eq!(m.video(), id != PH3);
        assert!(m.files["llm_path"].ends_with("p-h3-image_text_encoder_int8_convrot.safetensors"));
        assert_eq!(m.reference(), id != PIKA_FL);
        let defaults = m.defaults();
        assert_eq!((defaults.width, defaults.height), size);
        assert_eq!((s.width, s.height), size);
        assert_eq!(s.sampler, sampler);
        assert_eq!(s.steps, steps);
        assert_eq!(job.adapters.len(), 1);
        assert_eq!(job.adapters[0].1, 1.);
        assert!(s.loras[0].name.starts_with("h3/"));
        assert_eq!(m.sigmas(&s).unwrap().len(), steps as usize + 1);
        s.steps += 1;
        assert!(m.sigmas(&s).is_none());
    }
    Ok(())
}

#[test]
fn h3_endpoints_and_references_are_distinct() -> Result<()> {
    use image::{Rgb, RgbImage};
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut cat = h3_workflow_catalog(root)?;
    let cfg = Config::read_from(root)?;
    let (first, last) = (root.join("wide.png"), root.join("tall.png"));
    let red = Rgb([220, 30, 10]);
    let blue = Rgb([10, 30, 220]);
    let edge = Rgb([10, 240, 10]);
    RgbImage::from_fn(
        128,
        64,
        |x, _| {
            if (32..96).contains(&x) { red } else { edge }
        },
    )
    .save(&first)?;
    RgbImage::from_fn(
        64,
        128,
        |_, y| {
            if (32..96).contains(&y) { blue } else { edge }
        },
    )
    .save(&last)?;
    cat.moss_llm = Some(first.clone());
    cat.moss_tokenizer = Some(last.clone());

    for id in [PIKA_FL, "minimax_h3_fl2va", PIKA_REF, "minimax_h3_ref2va"] {
        let m = cat.find(id)?;
        let endpoints = id.contains("fl2va");
        assert_eq!(m.accepts_end_frame(), endpoints);
        assert_eq!(m.reference(), !endpoints);
        let request = |input: Option<&Path>, refs: &[PathBuf]| Request {
            model: id.into(),
            prompt: "transition".into(),
            input: input.map(Path::to_owned),
            refs: refs.to_vec(),
            ..Default::default()
        };
        let end = std::slice::from_ref(&last);
        assert!(request(None, end).job(&cat, &cfg).is_err());
        assert_eq!(
            request(Some(&first), &[last.clone(), last.clone()])
                .job(&cat, &cfg)
                .is_err(),
            endpoints,
        );
        if endpoints {
            request(None, &[]).job(&cat, &cfg)?;
            request(Some(&first), &[]).job(&cat, &cfg)?;
        }
        if id == PIKA_FL {
            for (a, b) in [(&first, &last), (&last, &first)] {
                let expected = m.input_size(a).unwrap();
                let j = request(Some(a), std::slice::from_ref(b)).job(&cat, &cfg)?;
                assert_eq!((j.settings.width, j.settings.height), expected);
            }
        }
        let mut req = request(Some(&first), end);
        req.settings.insert("width".into(), 64.into());
        req.settings.insert("height".into(), 64.into());
        let v = media::Inputs::new(&req.job(&cat, &cfg)?)?;
        let start = v.rgb.unwrap();
        let finish = &v.refs[0];
        if endpoints {
            assert_eq!(
                (start.dimensions(), finish.dimensions()),
                ((64, 64), (64, 64))
            );
            assert!(start.pixels().all(|p| *p == red));
            assert!(finish.pixels().all(|p| *p == blue));
        } else {
            assert_eq!(
                (start.dimensions(), finish.dimensions()),
                ((128, 64), (64, 128))
            );
            assert_eq!((start[(0, 0)], finish[(0, 0)]), (edge, edge));
        }
        let enhance = cat.enhance_with_input("transition", 0., m, Some(&first), end, None)?;
        assert_eq!(enhance.images, [first.clone(), last.clone()]);
        assert_eq!(
            enhance.system.contains("opening frame and the second"),
            endpoints
        );
    }
    assert!(!cat.find(PH3)?.accepts_end_frame());
    Ok(())
}
