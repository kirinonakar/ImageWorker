use super::*;
use crate::{
    Config, Request, media,
    model::{PH3, PIKA_FL, PIKA_REF},
};
use std::fs;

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
fn video_generation_inputs() -> Result<()> {
    use std::{process::Command, sync::atomic::AtomicBool};
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let path = root.join("clip.mp4");
    assert!(Command::new("ffmpeg")
        .args(["-v", "error", "-f", "lavfi", "-i",
            "color=red:s=96x64:r=12:d=0.5[a];color=blue:s=96x64:r=12:d=0.5[b];[a][b]concat=n=2:v=1:a=0",
            "-r", "12"])
        .arg(&path).status()?.success());
    let cancel = AtomicBool::new(false);
    let clip = media::ReferenceVideo::decode(&path, 56, &cancel)?;
    let stride = 96 * 64 * 3;
    assert_eq!(clip.pixels.len(), stride * 22);
    assert!(clip.audio.is_none());
    assert!(clip.pixels[0] > 200 && clip.pixels[21 * stride + 2] > 200);
    let short = media::ReferenceVideo::decode(&path, 10, &cancel)?;
    assert_eq!(short.pixels.len(), stride * 5);
    assert!(short.pixels[0] > 200 && short.pixels[4 * stride + 2] > 200);
    let cat = h3_workflow_catalog(root)?;
    let cfg = Config::read_from(root)?;
    let mut request = Request {
        model: PIKA_FL.into(), prompt: "transition".into(), input: Some(path.clone()),
        ..Default::default()
    };
    request.settings.insert("width".into(), 96.into());
    request.settings.insert("height".into(), 64.into());
    let job = request.job(&cat, &cfg)?;
    let inputs = media::Inputs::new(&job)?;
    assert!(inputs.rgb.unwrap().as_raw()[0] > 200);
    assert!(inputs.refs[0].as_raw()[2] > 200);
    let mut job = job;
    job.model = cat.find(PIKA_REF)?.clone();
    job.validate()?;
    assert!(media::Inputs::new(&job)?.rgb.is_none());
    let audio = root.join("test.wav");
    assert!(Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i", "anullsrc=d=1"])
        .arg(&audio).status()?.success());
    assert_eq!(media::ReferenceVideo::decode_audio(&audio, &cancel)?.len(), 32000 * 8);
    let image = root.join("still.png");
    image::RgbImage::new(96, 64).save(&image)?;
    job.refs = vec![audio.clone(), image.clone(), path.clone(), audio, image];
    job.validate()?;
    let mixed = media::Inputs::new(&job)?;
    assert!(mixed.rgb.is_some());
    assert_eq!(mixed.refs.len(), 1);
    job.refs = vec![path.clone(); 11];
    job.validate()?;
    job.refs.push(path);
    assert!(job.validate().is_err());
    Ok(())
}

#[test]
fn gemma_enhance_uses_embedded_tokenizer_and_respects_disabled_files() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let gemma = format!("text_encoders/{}.safetensors", super::GEMMA_ENHANCE);
    let moss = "text_encoders/qwen3.5_9b_int8_convrot.safetensors";
    fs::create_dir_all(dir.path().join("text_encoders"))?;
    for file in [&gemma[..], moss] {
        fs::write(dir.path().join(file), [])?;
    }
    let mut cfg = Config { root: dir.path().into(), ..Default::default() };
    assert_eq!(cfg.catalog()?.enhance_choice("").unwrap().value, moss);
    cfg.enhance_model = gemma.clone();
    let saved: Config = serde_json::from_str(&serde_json::to_string(&cfg)?)?;
    let mut cat = saved.catalog()?;
    cat.moss_tokenizer = None;
    let job = cat.enhance_job("sky", 0., EnhanceMode::Generate)?;
    assert_eq!(job.llm_path, dir.path().join(&gemma));
    assert!(job.tokenizer.as_os_str().is_empty());
    cfg.enhance_files.insert(gemma, false);
    assert!(cfg.catalog()?.enhance_job("sky", 0., EnhanceMode::Generate).is_err());
    Ok(())
}

#[test]
fn enhance_selection_is_persistent_and_independent() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let moss = "text_encoders/qwen3.5_9b_int8_convrot.safetensors";
    let flux = "clip/sub/qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors";
    let h3 = "text_encoders/p-h3-image_prompt_upsampler_w4a8.safetensors";
    for file in [moss, flux, h3, "tokenizers/tokenizer_qwen3.5.json",
        "text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors"] {
        let p = root.join(file);
        fs::create_dir_all(p.parent().unwrap())?;
        fs::write(p, [])?;
    }
    let mut cfg = Config { root: root.into(), ..Default::default() };
    let job = |cfg: &Config| cfg.catalog()?.enhance_job("sky", 0., EnhanceMode::Generate);
    assert_eq!(cfg.catalog()?.enhance_models.len(), 3);
    assert_eq!(job(&cfg)?.llm_path, root.join(moss));
    for id in [flux, h3] {
        cfg.enhance_model = id.into();
        let saved = serde_json::from_str(&serde_json::to_string(&cfg)?)?;
        assert_eq!(job(&saved)?.llm_path, root.join(id));
    }
    fs::remove_file(root.join(h3))?;
    assert!(job(&cfg).is_err());
    cfg.enhance_model.clear();
    fs::remove_file(root.join(moss))?;
    assert_eq!(job(&cfg)?.llm_path, root.join(flux));
    Ok(())
}

#[test]
fn custom_enhance_system_is_applied_once_after_model_guidance() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let model = h3_workflow_catalog(root)?.find(PIKA_REF)?.clone();
    fs::write(root.join("text_encoders/gemma4_12b_int8_convrot.safetensors"), [])?;
    let custom = "한국어로만 작성.\nKeep names.";
    let prompt = "use <Picture 1>";
    let input = root.join("first.png");
    let refs = [root.join("second.png")];
    let video = |cat: &Catalog| cat.enhance_with_input(prompt, 0., &model, Some(&input), &refs, None);
    let mut cfg = Config { root: root.into(), ..Default::default() };
    let original = video(&cfg.catalog()?)?;
    cfg.enhance_system_prompt = custom.into();
    cfg.save_to(root)?;
    let appended = video(&Config::read_from(root)?.catalog()?)?;
    assert_eq!(appended.system, format!("{}\n\n{custom}", original.system));
    assert_eq!(appended.prompt, original.prompt);
    cfg.enhance_replace_system = true;
    cfg.save_to(root)?;
    let cat = Config::read_from(root)?.catalog()?;
    let replaced = video(&cat)?;
    assert_eq!(replaced.system, custom);
    assert_eq!(replaced.prompt, prompt);
    assert_eq!(replaced.images, original.images);
    assert_eq!(cat.enhance_job(prompt, 0., EnhanceMode::Generate)?.system, custom);
    let mut image = model;
    image.family = crate::Family::QwenImage21;
    let region = Some([0., 0., 0.5, 0.5]);
    let edit = cat.enhance_with_input(prompt, 0., &image, Some(&input), &refs, region)?;
    assert_eq!(edit.system, custom);
    assert_eq!(edit.prompt, prompt);
    assert_eq!(edit.region, region);
    assert_eq!(edit.images, [input.clone(), refs[0].clone()]);
    cfg.enhance_system_prompt = "  \n".into();
    let fallback = cfg.catalog()?.enhance_with_input(prompt, 0., &image, Some(&input), &refs, region)?;
    assert!(fallback.system.contains("close-up"));
    assert_eq!(fallback.temperature, edit.temperature);
    Ok(())
}

#[test]
fn enhance_video_sound_and_reference_tags() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut cat = h3_workflow_catalog(root)?;
    cat.enhance_llm = Some(root.join("encoder"));
    cat.moss_tokenizer = Some(root.join("tokenizer"));
    let model = cat.find(PIKA_REF)?;
    let mixed = cat.enhance_with_input(
        "use <Audio 1>", 0., model, Some(&root.join("voice.wav")),
        &[root.join("a.mp4"), root.join("b.png"), root.join("c.mp4")], None,
    )?;
    assert!(mixed.prompt.starts_with("use <Audio 1>"));
    assert!(mixed.prompt.contains("<Video 1>, <Picture 1>, <Video 2>"));
    assert!(mixed.system.contains("Preserve supplied dialogue"));
    let mut video = model.clone();
    for family in [crate::Family::Ltx25, crate::Family::Wan22] {
        video.family = family;
        let job = cat.enhance_with_input("rain", 0., &video, None, &[], None)?;
        assert_eq!(job.temperature, 0.7);
        assert_eq!(job.system.contains("Sound and speech"), family == crate::Family::Ltx25);
        assert_eq!(job.system.contains("silent video"), family == crate::Family::Wan22);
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
    cat.enhance_llm = Some(first.clone());
    cat.moss_tokenizer = Some(last.clone());

    for id in [PIKA_FL, "minimax_h3_fl2va", PIKA_REF, "minimax_h3_ref2va"] {
        let m = cat.find(id)?;
        if matches!(id, PIKA_FL | PIKA_REF) {
            let defaults = m.defaults();
            assert_eq!((defaults.width, defaults.height), (1280, 720));
        }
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
                assert!((expected.0 * expected.1).abs_diff(1280 * 720) < 4096);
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
                ((64, 32), (16, 32))
            );
            assert_eq!((start[(0, 0)], finish[(0, 0)]), (edge, edge));
            assert_eq!((start[(32, 16)], finish[(8, 16)]), (red, blue));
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
            enhance.system.contains("ending frame in image 2"),
            endpoints
        );
        assert!(enhance.system.contains("Sound and speech"));
        if endpoints {
            assert!(enhance.prompt.contains("image 1, image 2."));
        } else {
            assert!(enhance.prompt.contains("<Picture 1>, <Picture 2>"));
        }
    }
    let edit = cat.find(PH3)?;
    assert!(!edit.accepts_end_frame());
    let plain = cat.enhance_with_input("draw", 0., edit, None, &[], None)?;
    assert_eq!(plain.prompt, "draw");
    assert!(plain.system.starts_with(EnhanceMode::Generate.system_prompt()));
    let single = cat.enhance_with_input("edit", 0., edit, Some(&first), &[], None)?;
    assert!(single.prompt.starts_with("edit"));
    assert!(!single.system.contains("image 1"));
    let request = "use the fabric from image 2 on the dress in image 1";
    let selected = cat.enhance_with_input(
        request, 0., edit, Some(&first), &[root.join("audio.wav"), last],
        Some([0.25, 0., 0.5, 1.]),
    )?;
    assert!(selected.prompt.starts_with(request));
    assert!(selected.prompt.contains("<Picture 1>, <Picture 2>"));
    assert!(!selected.prompt.contains("<Picture 3>"));
    assert!(selected.system.contains("close-up"));
    let pictures = media::enhance_pixels(&selected)?;
    assert_eq!(pictures.len(), 3);
    assert_eq!(pictures[0][(64, 32)], red);
    assert_eq!(pictures[1][(32, 64)], blue);
    assert_eq!(pictures[2][(0, 0)], red);
    Ok(())
}

#[test]
fn enhance_without_a_model_does_not_impose_a_style() {
    for text in ["muted charcoal sketch", "vibrant gouache!", "masterpiece, (fox:1.2)"] {
        assert_eq!(crate::enhance_prompt(text), text);
    }
}

#[test]
fn enhance_allows_quality_keywords() {
    use EnhanceMode::*;
    for mode in [Generate, Edit, TextToVideo, ImageToVideo, ReferenceToVideo] {
        let system = mode.system_prompt().to_ascii_lowercase();
        assert!(!system.contains("no quality keywords"));
        assert!(!system.contains("no negative prompt"));
        assert!(!system.contains("never output a separate negative prompt"));
    }
}

#[test]
fn enhance_uses_target_image_family_and_input_mode() -> Result<()> {
    use crate::Family::*;
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut cat = h3_workflow_catalog(root)?;
    cat.enhance_llm = Some(root.join("encoder"));
    cat.moss_tokenizer = Some(root.join("tokenizer"));
    let mut model = cat.find(PH3)?.clone();
    let image = root.join("source.png");
    let prompt = "masterpiece, (red fox:1.2)";
    for (family, style) in [
        (Anima, "anime illustration tags"),
        (Sd15, "comma-separated tags"),
        (Sdxl, "comma-separated tags"),
        (Flux1, "natural sentences"),
        (Flux3Klein, "natural sentences"),
        (Krea2, "natural sentences"),
        (ZImageTurbo, "natural sentences"),
        (MossImage, "cohesive caption"),
        (MiniMaxH3Image, "complete finished image"),
        (Ideogram46, "reading order"),
        (QwenImage21, "observer"),
    ] {
        model.family = family;
        let plain = cat.enhance_with_input(prompt, 0., &model, None, &[], None)?;
        assert_eq!(plain.prompt, prompt);
        assert!(plain.system.starts_with(EnhanceMode::Generate.system_prompt()));
        assert!(plain.system.contains(style), "{family:?}");
        assert!(!plain.system.to_lowercase().contains("vibrant"));
        let next = cat.enhance_with_input(prompt, 0., &model, None, &[], None)?;
        assert_eq!(plain.system, next.system);
        assert_eq!(plain.seed, -1);
        let edit = cat.enhance_with_input(
            prompt, 0., &model, Some(&image), &[], Some([0., 0., 0.5, 0.5]),
        )?;
        assert!(edit.temperature < plain.temperature);
        assert!(edit.repetition_penalty > 1.0);
        assert_eq!(edit.system.starts_with(EnhanceMode::Edit.system_prompt()), model.reference());
        assert!(edit.system.contains("close-up"));
        assert!(edit.prompt.starts_with(prompt));
        assert!(!edit.system.contains("image 1"));
        assert!(!edit.system.contains("Attach each image label"));
        if model.reference() {
            let multi = cat.enhance_with_input(
                prompt, 0., &model, Some(&image), &[root.join("reference.png")], edit.region,
            )?;
            let (labels, crop) = match family {
                QwenImage21 => ("<image1>, <image2>", "<image3>"),
                MiniMaxH3Image => ("<Picture 1>, <Picture 2>", "<Picture 3>"),
                _ => ("image 1, image 2", "image 3"),
            };
            assert!(multi.prompt.contains(labels));
            assert!(!multi.prompt.contains(crop));
            assert!(!edit.prompt.contains(labels));
            assert!(multi.prompt.starts_with(prompt));
        } else {
            let canvas_style = match family {
                Anima => "natural sentences",
                MossImage => "cohesive caption",
                _ => style,
            };
            assert!(edit.system.contains(canvas_style));
            assert!(edit.system.contains("starting canvas"));
        }
    }
    Ok(())
}
