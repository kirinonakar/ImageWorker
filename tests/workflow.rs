use anyhow::Result;
use imageworker::*;
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
};

#[test]
fn rgba_stride_and_alpha() -> Result<()> {
    let data = [255, 0, 0, 17, 0, 200, 1, 255];
    let decoded = media::decode_image(2, 1, 4, &data)?;
    assert_eq!(decoded.to_rgba8().as_raw(), &data);
    assert_eq!(decoded.to_rgb8().as_raw(), &[255, 0, 0, 0, 200, 1]);
    assert!(media::decode_image(2, 1, 3, &data).is_err());
    assert!(media::decode_image(2, 1, 4, &data[..7]).is_err());
    Ok(())
}

fn catalog(root: &Path) -> Result<Catalog> {
    for file in [
        "checkpoints/SDXL/a.safetensors",
        "checkpoints/SDXL/b.safetensors",
        "unet/wan2.2_i2v_low_noise.gguf",
        "unet/Wan2.2-I2V-high.gguf",
        "unet/Wan2.2-T2V-high.gguf",
        "text_encoders/umt5_xxl_fp8.safetensors",
        "vae/wan_2.1_vae.safetensors",
        "loras/test.safetensors",
        "diffusion_models/z_image_turbo_bf16.safetensors",
    ] {
        let p = root.join(file);
        fs::create_dir_all(p.parent().unwrap())?;
        fs::write(p, [])?;
    }
    Catalog::scan(root)
}
#[test]
fn enhance_uses_moss_encoder_without_moss_weights() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    catalog(root)?;
    fs::write(root.join("text_encoders/qwen_3_4b.gguf"), [])?;
    fs::create_dir(root.join("tokenizers"))?;
    let tokenizer = root.join("tokenizers/tokenizer_qwen3.5.json");
    fs::write(&tokenizer, [])?;
    let cat = Catalog::scan(root)?;
    assert!(cat.find("z_image")?.files.contains_key("llm_path"));
    let error = cat.enhance_job("cat", -1.5, EnhanceMode::Generate).unwrap_err();
    assert!(error.to_string().contains("qwen3.5_9b_int8"));

    let encoder = root.join("text_encoders/qwen3.5_9b_int8_convrot.safetensors");
    fs::write(&encoder, [])?;
    let job = Catalog::scan(root)?.enhance_job("cat", -1.5, EnhanceMode::Generate)?;
    assert_eq!(job.llm_path, encoder);
    assert_eq!(job.tokenizer, tokenizer);
    let primary = root.join("primary.png");
    let refs = vec![root.join("second.png"), root.join("third.png")];
    let cat = Catalog::scan(root)?;
    let mut model = cat.find("z_image")?.clone();
    assert!(cat.enhance_with_input("cat", 0., &model, None, &refs, None)?.images.is_empty());
    let hidden = cat.enhance_with_input("cat", 0., &model, Some(&primary), &refs, None)?;
    assert_eq!(hidden.images, vec![primary.clone()]); // stale refs from another model
    model.family = Family::QwenImage21;
    let all = cat.enhance_with_input("cat", 0., &model, Some(&primary), &refs, None)?;
    assert_eq!(all.images, vec![primary.clone(), refs[0].clone(), refs[1].clone()]);
    assert!(cat.enhance_with_input("cat", 0., &model, Some(&primary), &vec![primary.clone();16], None).is_err());
    fs::write(root.join("diffusion_models/moss_image.safetensors"), [])?;
    let cat = Catalog::scan(root)?;
    let moss = cat.find("moss_image")?;
    assert_eq!(moss.files["llm_path"], job.llm_path);
    assert_eq!(moss.files["tokenizer"], job.tokenizer);
    Ok(())
}

#[test]
fn enhance_prompts_are_mode_specific() {
    let modes = [
        EnhanceMode::Generate,
        EnhanceMode::Edit,
        EnhanceMode::TextToVideo,
        EnhanceMode::ImageToVideo,
        EnhanceMode::ReferenceToVideo,
    ];
    for (i, a) in modes.iter().enumerate() {
        for b in &modes[i + 1..] {
            assert_ne!(a.system_prompt(), b.system_prompt());
        }
    }
}

#[test]
fn scan_and_pair() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cat = catalog(dir.path())?;
    assert_eq!(cat.models.len(), 4);
    assert!(cat.find("sdxl").is_err());
    let wan = cat.find("wan22")?;
    assert!(wan.files["high_noise_diffusion_model_path"].ends_with("Wan2.2-I2V-high.gguf"));
    assert!(wan.missing.is_empty());
    assert_eq!(wan.defaults().format, "mp4");
    assert_eq!(cat.find("z_image")?.missing.len(), 2);
    assert!(cat.loras.contains_key("test.safetensors"));
    Ok(())
}
#[test]
fn reference_model_keeps_reference_resolution_separate_from_output() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("reference.png");
    image::RgbImage::from_pixel(96, 64, image::Rgb([20, 30, 40])).save(&input)?;
    let model = Model {
        id: "qwen_image_edit".into(),
        family: Family::QwenImage21,
        files: Default::default(),
        missing: vec![],
        preset_lora: None,
    };
    let mut settings = model.defaults();
    settings.width = 256;
    settings.height = 256;
    let job = Job {
        model,
        settings,
        prompt: "edit".into(),
        negative: String::new(),
        input: Some(input),
        refs: vec![],
        mask: None,
        region: Some([32, 32, 64, 64]),
        output: dir.path().join("out.png"),
        adapters: vec![],
        upscale: None,
    };
    job.validate()?;
    let inputs = media::Inputs::new(&job)?;
    assert_eq!(inputs.rgb.as_ref().unwrap().dimensions(), (96, 64));
    assert_eq!(inputs.mask.as_ref().unwrap().dimensions(), (256, 256));
    let out = media::flatten_image(
        &inputs,
        image::RgbImage::from_pixel(256, 256, image::Rgb([220; 3])).into(),
    )?
    .to_rgb8();
    // 영역 편집 결과는 원본 해상도에 합성되므로 원본 크기를 유지한다.
    assert_eq!(out.dimensions(), (96, 64));
    assert_eq!(out[(4, 4)].0, [20, 30, 40]);
    Ok(())
}

#[test]
fn hires_fix_is_opt_in_for_sdxl_and_sd15_but_not_anima() -> Result<()> {
    let dir = tempfile::tempdir()?;
    catalog(dir.path())?;
    let sd15 = dir.path().join("checkpoints/SD15/sd15.safetensors");
    fs::create_dir_all(sd15.parent().unwrap())?;
    fs::write(&sd15, [])?;
    for file in [
        "diffusion_models/anima-base-v1.0.safetensors",
        "text_encoders/qwen_3_06b_base.safetensors",
        "vae/qwen_image_vae.safetensors",
    ] {
        let path = dir.path().join(file);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, [])?;
    }
    let cat = Catalog::scan(dir.path())?;
    let model = cat.find("/a.")?;
    let mut settings = model.defaults();
    assert_eq!((settings.width, settings.height), (832, 1216));
    assert_eq!((settings.steps, settings.cfg), (30, 7.0));
    assert_eq!(settings.sampler, "euler_a");
    assert_eq!(settings.scheduler, "normal");
    assert_eq!(settings.strength, 0.45);
    assert!(!settings.hires_fix);
    settings.hires_fix = true;
    assert!(settings.validate(cat.find("z_image")?).is_err());
    let sd15_model = cat.find("sd15")?;
    assert_eq!(sd15_model.family, Family::Sd15);
    assert!(!sd15_model.defaults().hires_fix);
    assert!(settings.validate(sd15_model).is_ok());
    let anima = cat.find("anima")?;
    assert_eq!(anima.family, Family::Anima);
    assert!(!anima.defaults().hires_fix);
    assert!(settings.validate(anima).is_err());
    for id in [model.id.as_str(), sd15_model.id.as_str()] {
        let req = json!({
            "model":id, "prompt":"generate",
            "output":dir.path().join("result.png"),
            "settings":{"width":320,"height":240,"hires_fix":true}
        });
        let job = serde_json::from_value::<Request>(req)?.job(&cat, &Config::default())?;
        assert!(job.settings.hires_fix);
    }
    Ok(())
}

#[test]
fn settings_override_and_mask() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cat = catalog(dir.path())?;
    let m = cat.find("/a.")?;
    let mut cfg = Config::default();
    let mut preset = m.defaults();
    preset.steps = 14;
    cfg.presets.insert(m.id.clone(), preset);
    let input = dir.path().join("source.png");
    image::RgbImage::from_pixel(64, 64, image::Rgb([20, 30, 40])).save(&input)?;
    let request = json!({"model":m.id,"prompt":"convert","input":input,"region":[5,6,8,9],"settings":{"width":64,"height":64,"loras":[{"name":"test.safetensors","weight":0.7}]}});
    for ext in ["png", "jpg", "webp"] {
        let mut req = request.clone();
        let output = dir.path().join(format!("out.{ext}"));
        req["output"] = json!(output);
        let j = serde_json::from_value::<Request>(req)?.job(&cat, &cfg)?;
        assert_eq!(j.settings.steps, 14);
        assert_eq!(j.adapters.len(), 1);
        let inputs = media::Inputs::new(&j)?;
        let pixels = media::flatten_image(
            &inputs,
            image::RgbImage::from_pixel(64, 64, image::Rgb([204, 80, 90])).into(),
        )?;
        media::save_image(&j.output, &j.settings.format, pixels)?;
        let result = image::open(&output)?.into_rgb8();
        assert!(j.validate().is_err());
        assert_eq!(result.dimensions(), (64, 64));
        if ext != "jpg" {
            for (x, y, p) in result.enumerate_pixels() {
                if !(5..13).contains(&x) || !(6..15).contains(&y) {
                    assert_eq!(p.0, [20, 30, 40]);
                }
            }
            assert_eq!(result[(9, 10)].0, [204, 80, 90]);
            assert!((21..204).contains(&result[(5, 10)][0]));
        }
    }
    let mut bad = serde_json::from_value::<Request>(request)?;
    bad.region = Some([60, 60, 10, 10]);
    assert!(bad.job(&cat, &cfg).is_err());
    Ok(())
}
#[test]
fn encoder_round_trip() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let bytes: Vec<_> = (0..4)
        .flat_map(|i| std::iter::repeat_n(i * 60, 64 * 64 * 3))
        .collect();
    for ext in ["mp4", "webp", "avif"] {
        let file = dir.path().join(format!("test.{ext}"));
        media::save_video(&file, ext, 64, 64, 8, &bytes, None)?;
        let poster = media::video_poster(&file)?;
        assert!(poster.width() > 0 && poster.width() == poster.height());
        if ext == "avif" {
            let still = media::load_image(&file)?;
            assert_eq!((still.width(), still.height()), (64, 64));
            assert_eq!(media::dimensions(&file)?, (64, 64));
        }
        let data = fs::read(&file)?;
        if ext == "webp" {
            assert_eq!(data.windows(4).filter(|s| *s == b"ANMF").count(), 4)
        } else {
            let output = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-count_frames",
                    "-select_streams",
                    "v",
                    "-show_entries",
                    "stream=nb_read_frames",
                    "-of",
                    "csv=p=0",
                ])
                .arg(&file)
                .output()?;
            assert_eq!(
                String::from_utf8_lossy(&output.stdout)
                    .lines()
                    .filter_map(|line| line.parse::<u32>().ok())
                    .max(),
                Some(4),
                "{ext} {}",
                String::from_utf8_lossy(&output.stderr)
            )
        }
    }
    Ok(())
}
#[test]
fn mcp_stdio() -> Result<()> {
    let dir = tempfile::tempdir()?;
    catalog(dir.path())?;
    let mut proc = Command::new(env!("CARGO_BIN_EXE_iw"))
        .arg("mcp")
        .arg("--root")
        .arg(dir.path())
        .env("IMAGEWORKER_HOME", dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = proc.stdin.take().unwrap();
    for req in [
        json!({"id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}),
        json!({"method":"notifications/initialized"}),
        json!({"id":2,"method":"tools/list"}),
        json!({"id":3,"method":"tools/call","params":{"name":"models"}}),
        json!({"id":4,"method":"tools/call","params":{"name":"generate","arguments":{"model":"sdxl","prompt":"test"}}}),
        json!({"id":5,"method":"tools/call","params":{"name":"release_memory"}}),
    ] {
        let mut req = req;
        req["jsonrpc"] = json!("2.0");
        writeln!(input, "{req}")?
    }
    drop(input);
    let out = proc.wait_with_output()?;
    assert!(out.status.success());
    let lines = String::from_utf8(out.stdout)?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(lines.len(), 5);
    assert_eq!(lines[0]["result"]["serverInfo"]["name"], "imageworker");
    let mut names = lines[1]["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect::<Vec<_>>();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "generate",
            "job_cancel",
            "job_status",
            "loras",
            "models",
            "release_memory",
            "upscale",
            "upscalers"
        ]
    );
    assert_eq!(lines[2]["result"]["isError"], false);
    assert_eq!(lines[3]["result"]["isError"], true);
    assert_eq!(lines[4]["result"]["isError"], false);
    Ok(())
}
#[test]
fn mcp_answers_ping_out_of_order_and_ignores_cancel_notice() -> Result<()> {
    let dir = tempfile::tempdir()?;
    catalog(dir.path())?;
    let mut proc = Command::new(env!("CARGO_BIN_EXE_iw"))
        .arg("mcp")
        .arg("--root")
        .arg(dir.path())
        .env("IMAGEWORKER_HOME", dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = proc.stdin.take().unwrap();
    for req in [
        json!({"id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}),
        json!({"id":2,"method":"ping"}),
        json!({"method":"notifications/cancelled","params":{"requestId":99}}),
        json!({"id":3,"method":"tools/call","params":{"name":"release_memory"}}),
    ] {
        let mut req = req;
        req["jsonrpc"] = json!("2.0");
        writeln!(input, "{req}")?
    }
    drop(input);
    let out = proc.wait_with_output()?;
    assert!(out.status.success());
    let replies = String::from_utf8(out.stdout)?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(replies.len(), 3);
    let reply = |id: i64| {
        replies
            .iter()
            .find(|v| v["id"].as_i64() == Some(id))
            .unwrap()
    };
    assert_eq!(reply(1)["result"]["serverInfo"]["name"], "imageworker");
    assert_eq!(reply(2)["result"], json!({}));
    assert_eq!(reply(3)["result"]["isError"], false);
    Ok(())
}
#[test]
fn mcp_background_job_reports_status() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cat = catalog(dir.path())?;
    let model = cat.find("/a.")?.id.clone();
    let mut proc = Command::new(env!("CARGO_BIN_EXE_iw"))
        .arg("mcp")
        .arg("--root")
        .arg(dir.path())
        .env("IMAGEWORKER_HOME", dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = proc.stdin.take().unwrap();
    let mut output = BufReader::new(proc.stdout.take().unwrap());
    let mut call = |id: i64, method: &str, params: Value| -> Result<Value> {
        let req = json!({"jsonrpc":"2.0","id":id,"method":method,"params":params});
        writeln!(input, "{req}")?;
        input.flush()?;
        let mut line = String::new();
        output.read_line(&mut line)?;
        let reply: Value = serde_json::from_str(&line)?;
        assert_eq!(reply["id"], json!(id), "{line}");
        Ok(reply)
    };
    call(1, "initialize", json!({"protocolVersion":"2025-06-18"}))?;
    let reply = call(
        2,
        "tools/call",
        json!({"name":"generate","arguments":{"model":model,"prompt":"test","background":true}}),
    )?;
    assert_eq!(reply["result"]["isError"], false);
    let content: Value =
        serde_json::from_str(reply["result"]["content"][0]["text"].as_str().unwrap())?;
    let job = content["job_id"].as_str().unwrap().to_string();
    let mut status = String::new();
    for i in 0..100 {
        let reply = call(
            10 + i,
            "tools/call",
            json!({"name":"job_status","arguments":{"job_id":job}}),
        )?;
        let content: Value =
            serde_json::from_str(reply["result"]["content"][0]["text"].as_str().unwrap())?;
        status = content["status"].as_str().unwrap().to_string();
        if status != "queued" && status != "running" {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(matches!(status.as_str(), "done" | "error"), "{status}");
    let reply = call(
        200,
        "tools/call",
        json!({"name":"job_cancel","arguments":{"job_id":"missing"}}),
    )?;
    assert_eq!(reply["result"]["isError"], true);
    drop(input);
    assert!(proc.wait()?.success());
    Ok(())
}
#[test]
fn mcp_background_jobs_get_unique_output_paths() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cat = catalog(dir.path())?;
    let model = cat.find("/a.")?.id.clone();
    let file = dir.path().join("same.png");
    let mut proc = Command::new(env!("CARGO_BIN_EXE_iw"))
        .arg("mcp")
        .arg("--root")
        .arg(dir.path())
        .env("IMAGEWORKER_HOME", dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = proc.stdin.take().unwrap();
    let mut out = BufReader::new(proc.stdout.take().unwrap());
    let mut call = |id: i64, method: &str, params: Value| -> Result<Value> {
        let req = json!({"jsonrpc":"2.0","id":id,"method":method,"params":params});
        writeln!(input, "{req}")?;
        input.flush()?;
        let mut line = String::new();
        out.read_line(&mut line)?;
        Ok(serde_json::from_str(&line)?)
    };
    call(1, "initialize", json!({"protocolVersion":"2025-06-18"}))?;
    let mut jobs = Vec::new();
    for id in [2, 3] {
        let reply = call(
            id,
            "tools/call",
            json!({"name":"generate","arguments":{
                "model":model,"prompt":"test","background":true,"output":file
            }}),
        )?;
        let content: Value =
            serde_json::from_str(reply["result"]["content"][0]["text"].as_str().unwrap())?;
        jobs.push(content["job_id"].as_str().unwrap().to_string());
    }
    let mut paths = Vec::new();
    for (i, job) in jobs.iter().enumerate() {
        let reply = call(
            10 + i as i64,
            "tools/call",
            json!({"name":"job_status","arguments":{"job_id":job}}),
        )?;
        let content: Value =
            serde_json::from_str(reply["result"]["content"][0]["text"].as_str().unwrap())?;
        paths.push(content["output"].as_str().unwrap().to_string());
    }
    assert_ne!(paths[0], paths[1]);
    assert!(paths[0].ends_with("same.png"), "{paths:?}");
    assert!(paths[1].ends_with("same_01.png"), "{paths:?}");
    drop(input);
    assert!(proc.wait()?.success());
    Ok(())
}

#[test]
fn mcp_stays_up_when_model_folder_is_missing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let missing = dir.path().join("missing_models");
    let mut proc = Command::new(env!("CARGO_BIN_EXE_iw"))
        .arg("mcp")
        .arg("--root")
        .arg(&missing)
        .env("IMAGEWORKER_HOME", dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = proc.stdin.take().unwrap();
    for req in [
        json!({"id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}),
        json!({"id":2,"method":"tools/list"}),
        json!({"id":3,"method":"tools/call","params":{"name":"models"}}),
        json!({"id":4,"method":"tools/call","params":{"name":"loras"}}),
    ] {
        let mut req = req;
        req["jsonrpc"] = json!("2.0");
        writeln!(input, "{req}")?
    }
    drop(input);
    let out = proc.wait_with_output()?;
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = String::from_utf8(out.stdout)?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0]["result"]["serverInfo"]["name"], "imageworker");
    assert!(lines[1]["result"]["tools"].is_array());
    assert_eq!(lines[2]["result"]["isError"], true);
    let error = lines[2]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(error.contains("Model folder not found"), "{error}");
    assert!(error.contains("missing_models"), "{error}");
    assert!(error.contains("--root"), "{error}");
    assert_eq!(lines[3]["result"]["isError"], true);
    Ok(())
}
