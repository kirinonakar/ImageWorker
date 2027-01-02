use anyhow::Result;
use imageworker::film;

#[test]
fn capture_uses_the_final_video_frame_even_with_trailing_audio() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for duration in ["2", "4"] {
        let input = dir.path().join(format!("clip-{duration}.mp4"));
        let output = input.with_extension("png");
        assert!(
            std::process::Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=black:s=96x64:r=8:d=2,drawbox=color=white:t=fill:enable='eq(n,15)'",
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("anullsrc=d={duration}")
                ])
                .arg(&input)
                .status()?
                .success()
        );
        film::capture_last_frame(&input, &output, &false.into())?;
        let frame = image::open(output)?.to_rgb8();
        assert_eq!(frame.dimensions(), (96, 64));
        assert!(frame.as_raw().iter().all(|&v| v > 240));
    }
    Ok(())
}

#[test]
fn film_weights_follow_the_selected_root() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("models");
    let nested = root.join("video/weights/film_net_fp32.pt");
    std::fs::create_dir_all(nested.parent().unwrap())?;
    std::fs::write(dir.path().join("film_net_fp32.pt"), [])?;
    assert!(film::find_weights(&root).is_err());
    std::fs::write(&nested, [])?;
    assert_eq!(film::find_weights(&root)?, nested);
    let preferred = root.join("etcs/film_net_fp32.pt");
    std::fs::create_dir_all(preferred.parent().unwrap())?;
    std::fs::write(&preferred, [])?;
    assert_eq!(film::find_weights(&root)?, preferred);
    Ok(())
}

#[test]
#[ignore = "requires CUDA 13, cuDNN 9, release iw-sr.dll and IW_GIMM_WEIGHTS"]
fn gimm_translates_texture_and_preserves_originals() -> Result<()> {
    use std::io::Write;
    use std::process::Stdio;
    let weights = std::env::var("IW_GIMM_WEIGHTS")?;
    for (external, fixed_60) in [(false, false), (true, false), (true, true), (false, true)] {
        let mut command = imageworker::cuda::command(
            env!("CARGO_BIN_EXE_iw").as_ref(),
            std::path::Path::new(""),
        )?;
        command.arg("gimm-worker").arg(&weights);
        if fixed_60 {
            command.args(["--interval", "60", "--step", "24"]);
        }
        if external {
            command.arg("--sintel").arg(
                std::path::Path::new(&weights).with_file_name("flowformer_sintel_fp32.safetensors"),
            );
        }
        let mut child = command
            .args(["224", "150"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let frame = |shift: usize| -> Vec<u8> {
            (0..224 * 150 * 3)
                .map(|i| {
                    let x = i / 3 % 224 + shift;
                    let y = i / 3 / 224;
                    (((x / 8 * 137) ^ (y / 8 * 61) ^ (x / 16 * y / 16 * 23)) % 256) as u8
                })
                .collect()
        };
        let (start, mid, end) = (frame(0), frame(8), frame(16));
        let third = frame(32);
        let mut stdin = child.stdin.take().unwrap();
        let mut input = [start.as_slice(), end.as_slice()].concat();
        if fixed_60 && external {
            input.extend_from_slice(&third);
        } else if external {
            // Freeze, then resume motion to exercise the cached left frame.
            input.extend_from_slice(&end);
            input.extend_from_slice(&third);
        }
        let writer = std::thread::spawn(move || stdin.write_all(&input));
        let result = child.wait_with_output()?;
        writer.join().unwrap()?;
        assert!(result.status.success());
        let frames: Vec<_> = result.stdout.chunks(start.len()).collect();
        if fixed_60 {
            assert_eq!(frames.len(), if external { 8 } else { 5 });
            assert_eq!(frames[0], start);
            assert_ne!(frames[1], frames[2]);
            if external {
                assert_ne!(frames[3], frames[4]);
                assert_eq!(frames[5], third);
                assert_eq!(frames[6], third);
                assert_eq!(frames[7], third);
            } else {
                assert_eq!(frames[3], end);
                assert_eq!(frames[4], end);
            }
            continue;
        }
        assert_eq!(frames.len(), if external { 8 } else { 4 });
        assert_eq!(frames[0], start);
        assert_eq!(frames[2], end);
        assert_eq!(frames[3], end);
        if external {
            assert_eq!(frames[4], end);
            assert_ne!(frames[5], end);
            assert_eq!(frames[6], third);
            assert_eq!(frames[7], third);
        }
        let error = |data: &[u8]| -> u64 {
            data.iter()
                .zip(&mid)
                .map(|(a, b)| a.abs_diff(*b) as u64)
                .sum()
        };
        let blend: Vec<_> = start
            .iter()
            .zip(&end)
            .map(|(a, b)| a.midpoint(*b))
            .collect();
        assert!(error(frames[1]) < error(&blend));
    }
    Ok(())
}

#[test]
#[ignore = "requires release CUDA DLLs, IW_FILM_WEIGHTS and IW_GIMM_WEIGHTS"]
fn cuts_hold_until_source_timestamp_then_resume_motion() -> Result<()> {
    use std::io::Write;
    use std::process::Stdio;
    let red = [220, 20, 20].repeat(224 * 150);
    let blue = [20, 20, 220].repeat(224 * 150);
    let texture = |shift: usize| -> Vec<u8> {
        (0..red.len())
            .map(|i| {
                let x = i / 3 % 224 + shift;
                let y = i / 3 / 224;
                ((x / 8 * 137) ^ (y / 8 * 61) ^ (x / 16 * y / 16 * 23)) as u8
            })
            .collect()
    };
    let (start, end) = (texture(0), texture(16));
    for backend in ["film", "ggml", "gimm", "gimm60"] {
        let mut command = imageworker::cuda::command(
            env!("CARGO_BIN_EXE_iw").as_ref(),
            std::path::Path::new(""),
        )?;
        if backend.starts_with("gimm") {
            command
                .arg("gimm-worker")
                .arg(std::env::var("IW_GIMM_WEIGHTS")?);
            if backend == "gimm60" {
                command.args(["--interval", "60", "--step", "24"]);
            }
        } else {
            command
                .arg("film-worker")
                .arg(std::env::var("IW_FILM_WEIGHTS")?)
                .env("IW_FILM_CUDNN", if backend == "ggml" { "0" } else { "1" });
        }
        let mut child = command
            .args(["224", "150"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut stdin = child.stdin.take().unwrap();
        let input = [red.as_slice(), &blue, &start, &end].concat();
        let writer = std::thread::spawn(move || stdin.write_all(&input));
        let result = child.wait_with_output()?;
        let log = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{backend} {log}");
        writer.join().unwrap()?;
        if backend == "film" {
            assert!(log.contains("FILM cuDNN FP16"), "{log}");
        }
        let frames: Vec<_> = result.stdout.chunks(red.len()).collect();
        let fixed = backend == "gimm60";
        assert_eq!(frames.len(), if fixed { 10 } else { 8 });
        let first = if fixed { 3 } else { 2 };
        let second = first + 2;
        assert!(frames[..first].iter().all(|&f| f == red), "{backend}");
        assert!(
            frames[first..second].iter().all(|&f| f == blue),
            "{backend}"
        );
        assert!(frames[second] == start);
        assert!(frames[second + 1] != start && frames[second + 1] != end);
        assert!(frames[frames.len() - 2..].iter().all(|&f| f == end));
    }
    Ok(())
}
