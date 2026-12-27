//! RGB24 carries no color metadata across the worker pipe. Convert RGB to
//! limited-range Y'CbCr explicitly, and describe that *same* matrix to both
//! the filter graph and encoder. Setting codec flags alone is not sufficient.
use anyhow::{Result, ensure};
use serde_json::Value;
use std::process::Command;

pub(crate) struct SdrColor {
    primaries: String,
    transfer: String,
}

impl SdrColor {
    pub(crate) fn bt709() -> Self {
        Self {
            primaries: "bt709".into(),
            transfer: "bt709".into(),
        }
    }

    pub(crate) fn from_stream(stream: &Value) -> Result<Self> {
        let transfer = stream["color_transfer"].as_str().unwrap_or("");
        let dolby_vision = stream["side_data_list"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|side| {
                let kind = side["side_data_type"]
                    .as_str()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                kind.contains("dovi") || kind.contains("dolby vision")
            });
        ensure!(
            !matches!(transfer, "smpte2084" | "arib-std-b67") && !dolby_vision,
            "FILM and VSR process 8-bit SDR RGB; tone-map HDR video to SDR before processing"
        );

        // Decoding uses the input's own YUV matrix/range. The worker does
        // not convert primaries or transfer: retain explicitly tagged SDR
        // values even when encoding the result using a BT.709 YUV matrix.
        let fallback = match stream["color_space"].as_str() {
            None | Some("unknown" | "unspecified" | "bt709" | "gbr") => "bt709",
            _ => "unknown", // don't invent BT.709 primaries for tagged 601/2020
        };
        let tag = |value: Option<&str>| match value {
            Some(s)
                if !matches!(s, "" | "reserved" | "unknown" | "unspecified")
                    && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-') =>
            {
                s.to_owned()
            }
            _ => fallback.to_owned(),
        };
        Ok(Self {
            primaries: tag(stream["color_primaries"].as_str()),
            // ffprobe uses gamma22/gamma28, while setparams calls these bt470m/bt470bg.
            transfer: match transfer {
                "gamma22" => "bt470m".into(),
                "gamma28" => "bt470bg".into(),
                _ => tag(Some(transfer)),
            },
        })
    }

    /// `crop`, if present, operates on the original RGB grid before chroma subsampling.
    pub(crate) fn encode<'a>(
        &self,
        cmd: &'a mut Command,
        crop: Option<&str>,
        pix: &str,
    ) -> &'a mut Command {
        let mut filters = crop.map_or_else(String::new, |s| format!("{s},"));
        filters.push_str(&format!(
            "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format={pix},setparams=range=limited:colorspace=bt709:color_primaries={}:color_trc={}",
            self.primaries, self.transfer));
        cmd.args([
            "-vf",
            &filters,
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            &self.primaries,
            "-color_trc",
            &self.transfer,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sdr_output_keeps_source_transfer_and_primaries_but_refuses_hdr() -> Result<()> {
        let tagged = SdrColor::from_stream(&json!({
            "color_space": "smpte170m", "color_primaries":"smpte170m",
            "color_transfer":"smpte170m", "color_range":"pc"
        }))?;
        assert_eq!(tagged.primaries, "smpte170m");
        assert_eq!(tagged.transfer, "smpte170m");
        assert_eq!(SdrColor::from_stream(&json!({}))?.transfer, "bt709");
        assert_eq!(
            SdrColor::from_stream(&json!({"color_space":"bt470bg"}))?.primaries,
            "unknown"
        );
        for hdr in [
            json!({"color_transfer":"smpte2084"}),
            json!({"color_transfer":"arib-std-b67"}),
            json!({"side_data_list":[{"side_data_type":"DOVI configuration record"}]}),
        ] {
            assert!(SdrColor::from_stream(&hdr).is_err());
        }
        Ok(())
    }

    #[test]
    fn generated_yuv_encoders_preserve_rgb_patches_and_signal_bt709() -> Result<()> {
        use crate::media::save_video;
        let dir = tempfile::tempdir()?;
        let (w, h) = (128u32, 64u32);
        let patches = [[29, 188, 59], [193, 64, 54], [42, 78, 181], [128, 128, 128]];
        let row: Vec<u8> = (0..w).flat_map(|x| patches[(x / 32) as usize]).collect();
        let frames = row.repeat(2 * h as usize);
        for format in ["mp4", "avif"] {
            let output = dir.path().join(format!("patches.{format}"));
            save_video(&output, format, w, h, 8, &frames, None)?;
            let info = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=color_space,color_range,color_transfer,color_primaries",
                    "-of",
                    "json",
                ])
                .arg(&output)
                .output()?;
            ensure!(
                info.status.success(),
                "ffprobe: {}",
                String::from_utf8_lossy(&info.stderr)
            );
            let json: Value = serde_json::from_slice(&info.stdout)?;
            let stream = &json["streams"][0];
            for tag in ["color_space", "color_transfer", "color_primaries"] {
                assert_eq!(stream[tag], "bt709", "{format}: {tag}");
            }
            assert_eq!(stream["color_range"], "tv");
            let rgb = Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(&output)
                .args([
                    "-frames:v",
                    "1",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ])
                .output()?;
            ensure!(
                rgb.status.success(),
                "ffmpeg: {}",
                String::from_utf8_lossy(&rgb.stderr)
            );
            assert_eq!(rgb.stdout.len(), (w * h * 3) as usize);
            for (n, expected) in patches.iter().enumerate() {
                let offset = 3 * (w as usize * 32 + n * 32 + 16);
                let actual = &rgb.stdout[offset..offset + 3];
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .all(|(&a, &b)| a.abs_diff(b) <= 5),
                    "{format}: {expected:?} -> {actual:?}"
                );
            }
        }
        Ok(())
    }
}
