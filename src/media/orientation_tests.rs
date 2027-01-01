#[path = "../../tests/fixtures/orientation.rs"]
mod fixture;
use super::*;
use crate::Config;

#[test]
fn qwen_keeps_source_detail_and_reserves_room_for_text() {
    assert_eq!(qwen_vision_size(448, 448, 1), (448, 448));
    assert_eq!(qwen_vision_size(1920, 1080, 2), (1920, 1080));
    assert_eq!(qwen_vision_size(3840, 2160, 1), (2112, 1184));
    assert_eq!(qwen_vision_size(3840, 2160, 2), (2112, 1184));
    assert_eq!(qwen_vision_size(3840, 2160, 4), (1504, 832));
    for count in 1..=16 {
        for (w, h) in [(3840, 2160), (1024, 1024), (900, 1440), (16000, 100), (1920, 1080)] {
            let (x, y) = qwen_vision_size(w, h, count);
            assert_eq!((y, x), qwen_vision_size(h, w, count));
            if (x, y) != (w, h) {
                assert_eq!((x % 32, y % 32), (0, 0));
            }
            let tokens = ((x + 16) / 32) * ((y + 16) / 32);
            assert!(tokens * count as u32 <= 5040);
        }
    }
}

#[test]
fn gemma_grids_preserve_detail_and_bound_multi_image_inputs() {
    assert_eq!(gemma_vision_size(448, 448, 1), (768, 768));
    assert_eq!(gemma_vision_size(1440, 900, 1), (2016, 1248));
    for count in 1..=16 {
        for (w, h) in [(1, 50000), (3840, 2160), (1024, 1024), (10, 30), (900, 1440)] {
            let (x, y) = gemma_vision_size(w, h, count);
            assert_eq!((y, x), gemma_vision_size(h, w, count));
            assert!(x.max(y) <= 16384 && x.min(y) >= 48);
            assert_eq!((x % 48, y % 48), (0, 0));
            assert!(x / 48 * (y / 48) * count as u32 <= 4480);
        }
    }
}

#[test]
fn exif_orientation_survives_loading_saving_and_reference_processing() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let quadrants = fixture::quadrants();
    for format in ["jpg", "png", "webp"] {
        // JPEG's raw pixels may differ slightly from the lossless fixture.
        // Compare against its actual unrotated decoded pixels instead.
        for tag in 1..=8 {
            let path = temp.path().join(format!("{tag}.{format}"));
            fixture::write(&path, &quadrants, tag)?;
            let before = fs::read(&path)?;
            let raw = image::open(&path)?.into_rgb8();
            let (w, h) = raw.dimensions();
            assert_eq!((w, h), quadrants.dimensions());
            let expected = if tag >= 5 { (h, w) } else { (w, h) };
            assert_eq!(dimensions(&path)?, expected, "{format} EXIF {tag}");
            let img = load_image(&path)?.into_rgb8();
            assert_eq!(img.dimensions(), expected);
            for (x, y, pixel) in img.enumerate_pixels() {
                let xy = match tag {
                    1 => (x, y),
                    2 => (w - 1 - x, y),
                    3 => (w - 1 - x, h - 1 - y),
                    4 => (x, h - 1 - y),
                    5 => (y, x),
                    6 => (y, h - 1 - x),
                    7 => (w - 1 - y, h - 1 - x),
                    8 => (w - 1 - y, x),
                    _ => unreachable!(),
                };
                assert_eq!(
                    pixel,
                    raw.get_pixel(xy.0, xy.1),
                    "{format} EXIF {tag} at {x},{y}"
                );
            }
            let saved = temp.path().join(format!("{tag}-{format}-saved.png"));
            save_image(&saved, "png", img.clone())?;
            assert_eq!(
                load_image(&saved)?.into_rgb8(),
                img,
                "no double rotation on save"
            );
            assert_eq!(dimensions(&saved)?, expected);
            assert_eq!(fs::read(path)?, before);
        }
    }

    let first = temp.path().join("source.png");
    let mirrored = temp.path().join("reference.webp");
    fixture::write(&first, &quadrants, 6)?;
    fixture::write(&mirrored, &quadrants, 2)?;
    let front = load_image(&first)?.into_rgb8();
    let reference = load_image(&mirrored)?.into_rgb8();
    assert_eq!(front[(0, 0)], quadrants[(0, 95)]);
    assert_eq!(reference[(0, 0)], quadrants[(159, 0)]);
    let mut text: TextJob = serde_json::from_value(serde_json::json!({
        "llm_path":"fixture", "tokenizer":"fixture", "prompt":"x",
        "system":"", "vram":0, "max_tokens":1, "temperature":0,
        "top_k":1, "top_p":1, "min_p":0, "repetition_penalty":1, "seed":1
    }))?;
    text.images = vec![first.clone(), mirrored.clone()];
    text.region = Some([0., 0., 0.5, 0.5]);
    let prepared = enhance_pixels(&text)?;
    assert_eq!(prepared[0], front);
    assert_eq!(prepared[1], reference);
    assert_eq!(prepared[2].dimensions(), (48, 80));
    assert!(prepared[2].pixels().all(|p| *p == quadrants[(0, 95)]));
    let model = Model {
        id: "fixture".into(),
        family: Family::QwenImage21,
        files: Default::default(),
        missing: vec![],
        preset_lora: None,
    };
    let cfg = Config::default();
    let mut job = Job {
        settings: cfg.settings(&model),
        model,
        prompt: "edit".into(),
        negative: "".into(),
        input: Some(first.clone()),
        refs: vec![mirrored],
        mask: None,
        region: None,
        output: temp.path().join("out.png"),
        adapters: vec![],
        upscale: None,
    };
    let input = Inputs::new(&job)?;
    assert_eq!(input.rgb.as_ref(), Some(&front));
    assert_eq!(input.refs, vec![reference]);
    job.refs.clear();
    job.settings.width = 96;
    job.settings.height = 160;
    job.region = Some([0, 0, 48, 80]);
    let inputs = Inputs::new(&job)?;
    let rgb = inputs.rgb.as_ref().unwrap();
    let edit = RgbImage::from_pixel(rgb.width(), rgb.height(), image::Rgb([0, 0, 0]));
    let blended = flatten_image(&inputs, edit.into())?.into_rgb8();
    assert_eq!(blended.dimensions(), front.dimensions());
    for (x, y, pixel) in blended.enumerate_pixels() {
        if x >= 48 || y >= 80 {
            assert_eq!(pixel, &front[(x, y)]);
        }
    }
    assert_eq!(blended[(0, 0)].0, [0, 0, 0]);
    let resized = temp.path().join("resize.png");
    resize_image(&first, &resized, "png", 96, 160)?;
    assert_eq!(load_image(&resized)?.into_rgb8(), front);
    // Do not retain stale dimensions after an external overwrite.
    fixture::write(&first, &RgbImage::new(45, 21), 1)?;
    assert_eq!(dimensions(&first)?, (45, 21));
    Ok(())
}
