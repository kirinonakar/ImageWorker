//! Set IW_MODEL_ROOT and run cargo test --release --test enhance_gpu -- --ignored --nocapture
//! after building the release DLL and installing the Qwen tokenizer.
use anyhow::{Context, Result, ensure};
use image::{Rgb, RgbImage};
use imageworker::{Config, EnhanceMode};
use serde_json::{Value, json};
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

#[test]
#[ignore = "requires local Gemma 4 12B and Qwen3.5 9B weights and CUDA"]
fn switch_encoders_and_read_ordered_images() -> Result<()> {
    let root = std::env::var_os("IW_MODEL_ROOT").context("Set IW_MODEL_ROOT")?;
    let exe = Path::new(env!("CARGO_BIN_EXE_iw"));
    let dir = tempfile::tempdir()?;
    let mut images = Vec::new();
    for (i, color) in [[255, 0, 0], [0, 128, 0]].into_iter().enumerate() {
        let path = dir.path().join(format!("{i}.png"));
        RgbImage::from_fn(448, 448, |x, y| {
            let d = x.abs_diff(224).pow(2) + y.abs_diff(224).pow(2);
            Rgb(if d < 135 * 135 { color } else { [255; 3] })
        })
        .save(&path)?;
        images.push(path);
    }
    // The Gemma patch projection can exceed FP16 range on saturated blue.
    let blue = dir.path().join("2.png");
    RgbImage::from_fn(448, 448, |x, y| {
        Rgb(if (90..=358).contains(&x) && (90..=358).contains(&y) {
            [0, 0, 255]
        } else {
            [255; 3]
        })
    })
    .save(&blue)?;
    let mut input = Vec::new();
    for name in ["gemma4_12b_int8_convrot", "qwen3.5_9b_int8_convrot"] {
        let mut cfg = Config {
            root: root.clone().into(),
            enhance_model: format!("text_encoders/{name}.safetensors"),
            enhance_system_prompt: "Mention the city and weather in the first sentence.".into(),
            ..Default::default()
        };
        let mut cat = cfg.catalog()?;
        cat.moss_tokenizer = Some(exe.with_file_name("tokenizer_qwen3.5.json"));
        let mut job = cat.enhance_job("비 내리는 밤의 서울 거리", 0., EnhanceMode::Generate)?;
        job.seed = 42;
        job.max_tokens = 100;
        job.temperature = 0.;
        assert!(job.system.ends_with(&cfg.enhance_system_prompt));
        writeln!(input, "{}", json!({"text_generation": job}))?;
        cfg.enhance_replace_system = true;
        cfg.enhance_system_prompt = "Report only the colors of the shapes in picture order.".into();
        let mut cat = cfg.catalog()?;
        cat.moss_tokenizer = Some(exe.with_file_name("tokenizer_qwen3.5.json"));
        let mut job = cat.enhance_job("Which color is each circle?", 0., EnhanceMode::Edit)?;
        assert_eq!(job.system, cfg.enhance_system_prompt);
        job.seed = 42;
        job.temperature = 0.;
        job.max_tokens = 32;
        for refs in [images.clone(), images.iter().rev().cloned().collect()] {
            job.images = refs;
            writeln!(input, "{}", json!({"text_generation": job}))?;
        }
        job.images = vec![blue.clone()];
        job.system = "Answer concisely in English. Output only the requested description.".into();
        job.prompt = "Describe the color and shape in each picture in order.".into();
        writeln!(input, "{}", json!({"text_generation": job}))?;
    }
    let mut child = Command::new(exe)
        .arg("worker")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    child.stdin.take().unwrap().write_all(&input)?;
    let result = child.wait_with_output()?;
    ensure!(
        result.status.success(),
        "Worker failed with {}",
        result.status
    );
    let stdout = String::from_utf8_lossy(&result.stdout);
    let replies: Vec<_> = stdout
        .lines()
        .filter_map(|s| s.strip_prefix("@text "))
        .collect();
    assert_eq!(replies.len(), 8);
    for (i, reply) in replies.iter().enumerate() {
        println!("{reply}");
        let value: Value = serde_json::from_str(reply)?;
        let text = value["text"]
            .as_str()
            .context("Missing worker output")?
            .to_lowercase();
        if i % 4 == 0 {
            assert!(text.contains("seoul") && text.contains("rain"));
        } else if i % 4 == 3 {
            assert!(text.contains("blue") && text.contains("square"));
        } else {
            let red = text.find("red").context("Missing red")?;
            let green = text.find("green").context("Missing green")?;
            assert_eq!(red < green, i % 4 == 1);
        }
    }
    Ok(())
}
