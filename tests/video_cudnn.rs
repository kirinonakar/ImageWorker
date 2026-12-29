//! Run with IW_SR_MODEL pointing at a supported x4 FP32 safetensors or PTH file.
use anyhow::Result;
use std::{
    fs,
    process::Stdio,
};

#[test]
#[ignore = "requires release iw, cuDNN, CUDA and IW_SR_MODEL"]
fn cudnn_batch_and_tail_match_tiled_frames() -> Result<()> {
    let model = std::env::var_os("IW_SR_MODEL").expect("Set IW_SR_MODEL");
    let dir = tempfile::tempdir()?;
    let raw = dir.path().join("source.rgb");
    let pixels = 160 * 90;
    let input: Vec<u8> = (0..pixels * 3 * 7)
        .map(|i| ((i * 37 + i / 71) % 256) as u8)
        .collect();
    fs::write(&raw, input)?;
    let run = |enabled: &str| -> Result<Vec<u8>> {
        let out = imageworker::cuda::command(std::path::Path::new(env!("CARGO_BIN_EXE_iw")), &imageworker::Config::read()?.cuda)?
            .arg("esrgan-worker")
            .arg(&model)
            .args(["2", "160", "90"])
            .env("IW_ESRGAN_LEGACY", "0")
            .env("IW_ESRGAN_CUDNN", enabled)
            .env("IW_ESRGAN_BATCH", "4")
            .stdin(Stdio::from(fs::File::open(&raw)?))
            .output()?;
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        assert_eq!(
            log.contains("video cuDNN FP16 batch 4"),
            enabled == "1",
            "{log}"
        );
        assert_eq!(out.stdout.len(), pixels * 3 * 4 * 7);
        Ok(out.stdout)
    };
    let reference = run("0")?;
    let fast = run("1")?;
    for (index, (a, b)) in reference
        .chunks_exact(pixels * 12)
        .zip(fast.chunks_exact(pixels * 12))
        .enumerate()
    {
        let error = a
            .iter()
            .zip(b)
            .map(|(x, y)| x.abs_diff(*y) as f64)
            .sum::<f64>()
            / a.len() as f64;
        assert!(error < 1.0, "frame {index} mean absolute error {error}");
    }
    Ok(())
}
