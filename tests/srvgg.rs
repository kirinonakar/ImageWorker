//! A tiny deterministic SRVGG checkpoint: channel-dependent PReLU,
//! subpixel-dependent final convolution, and the nearest RGB residual.
use anyhow::Result;
use serde_json::{Map, Value, json};
use std::{fs, io::Write, path::Path, process::{Command, Stdio}};

fn tiny_srvgg(path: &Path) -> Result<()> {
    let mut header = Map::new();
    let mut bytes = Vec::new();
    let mut put = |name: &str, shape: &[usize], data: Vec<f32>| {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        let start = bytes.len();
        for value in data { bytes.extend_from_slice(&value.to_le_bytes()); }
        header.insert(name.into(), json!({"dtype":"F32", "shape":shape, "data_offsets":[start, bytes.len()]}));
    };
    let mut first = vec![0.; 3 * 3 * 9];
    for c in 0..3 { first[(c * 3 + c) * 9 + 4] = 1.; }
    put("body.0.weight", &[3, 3, 3, 3], first);
    put("body.0.bias", &[3], vec![-0.5; 3]);
    put("body.1.weight", &[3], vec![0.25, -0.125, 0.75]);
    let mut final_w = vec![0.; 48 * 3 * 9];
    let mut bias = vec![0.; 48];
    for c in 0..3 { for y in 0..4 { for x in 0..4 {
        let i = c * 16 + y * 4 + x;
        final_w[(i * 3 + c) * 9 + 4] = (1. + y as f32 - x as f32) * 0.0625;
        bias[i] = (x as f32 + y as f32 - 3.) * 0.015625;
    } } }
    put("body.2.weight", &[48, 3, 3, 3], final_w);
    put("body.2.bias", &[48], bias);
    let mut header = serde_json::to_vec(&Value::Object(header))?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut f = fs::File::create(path)?;
    f.write_all(&(header.len() as u64).to_le_bytes())?;
    f.write_all(&header)?;
    f.write_all(&bytes)?;
    Ok(())
}

#[test]
#[ignore = "requires CUDA and the release iw executable with the native DLL"]
fn srvgg_pixel_shuffle_prelu_and_residual_match_oracle() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let weights = dir.path().join("no-model-name-hint.safetensors");
    tiny_srvgg(&weights)?;
    assert_eq!(imageworker::upscaler_architecture(&weights), Some(("srvgg", false)));
    let (w, h) = (31usize, 17usize);
    let raw = dir.path().join("input.rgb");
    let data: Vec<u8> = (0..w*h*3*2).map(|i| ((i*37 + 19) % 256) as u8).collect();
    fs::write(&raw, &data)?;
    let mut paths = vec![std::path::PathBuf::from(imageworker::session::DEFAULT_CUDA)];
    paths.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()));
    let env = std::env::join_paths(paths)?;
    for legacy in ["0", "1"] {
        let out = Command::new("target/release/iw.exe").arg("esrgan-worker").arg(&weights)
            .args(["0", "31", "17"]).env("PATH", &env).env("IW_ESRGAN_LEGACY", legacy)
            .stdin(Stdio::from(fs::File::open(&raw)?)).output()?;
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.stdout.len(), w * h * 3 * 16 * 2);
        for f in 0..2 { for y in 0..h*4 { for x in 0..w*4 { for c in 0..3 {
            let input = data[((f*h + y/4)*w+x/4)*3+c] as f32 / 255.;
            let v = input - 0.5;
            let v = if v < 0. { v * [0.25, -0.125, 0.75][c] } else { v };
            let (sx, sy) = ((x%4) as f32, (y%4) as f32);
            let expected = ((input + v * (1. + sy - sx) * 0.0625 + (sx+sy-3.)*0.015625).clamp(0.,1.)*255.).round() as u8;
            let actual = out.stdout[((f*h*4+y)*w*4+x)*3+c];
            assert!(actual.abs_diff(expected) <= 2, "{legacy}: frame {f} ({x},{y},{c}) {actual} vs {expected}");
        } } } }
    }
    Ok(())
}
