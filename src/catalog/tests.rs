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
            enhance.system.contains("opening frame and the second"),
            endpoints
        );
    }
    assert!(!cat.find(PH3)?.accepts_end_frame());
    Ok(())
}
