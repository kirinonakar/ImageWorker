use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// An upscaler weight file that stable-diffusion.cpp can load.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Upscaler {
    pub path: PathBuf,
    /// Architecture name detected from the weights: esrgan, srvgg, mosr or kandinsky.
    pub arch: String,
    /// FLUX VAE used by diffusion upscalers (Kandinsky ImageSR).
    #[serde(default)]
    pub vae: Option<PathBuf>,
}
impl Upscaler {
    /// Diffusion upscalers run through a DGL script instead of sd_upscale.
    pub fn diffusion(&self) -> bool {
        self.arch == "kandinsky"
    }
    /// Frame-local native upscalers suitable for a streamed video.
    pub fn video(&self) -> bool {
        matches!(self.arch.as_str(), "esrgan" | "srvgg" | "mosr")
    }
}
/// Upscale pass resolved for one job.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Upscale {
    pub path: PathBuf,
    #[serde(default)]
    pub diffusion: bool,
    #[serde(default)]
    pub vae: Option<PathBuf>,
    /// Requested total scale factor; 0 uses the model's native scale once.
    #[serde(default)]
    pub scale: f32,
}

/// Reads safetensors tensor names without touching tensor data.
fn safetensors_header(path: &Path) -> Option<serde_json::Value> {
    use std::io::Read;
    let mut file = fs::File::open(path).ok()?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len).ok()?;
    let size = u64::from_le_bytes(len);
    if size == 0 || size > 64 << 20 {
        return None;
    }
    let mut buf = vec![0u8; size as usize];
    file.read_exact(&mut buf).ok()?;
    serde_json::from_slice(&buf).ok()
}

/// Detect the learned PReLU SRVGGNetCompact used by RealESRGAN video models.
/// Check the actual sequential layer shapes, including the final RGB pixel
/// shuffle, not a checkpoint's filename. PyTorch safetensors are OIHW.
fn srvgg_header(header: &serde_json::Value) -> bool {
    let Some(tensors) = header.as_object() else { return false; };
    let shape = |name: &str| -> Option<Vec<u64>> {
        let value = tensors.get(name)?;
        if !matches!(value["dtype"].as_str(), Some("F32" | "F16" | "BF16")) { return None; }
        value["shape"].as_array()?.iter().map(|v| v.as_u64()).collect()
    };
    let Some(first) = shape("body.0.weight") else { return false; };
    let [features, 3, 3, 3] = first.as_slice() else { return false; };
    let last = tensors.keys().filter_map(|k| k.strip_prefix("body.")?.strip_suffix(".weight")?.parse::<usize>().ok()).max().unwrap_or(0);
    if *features == 0 || *features > 1024 || !(2..=256).contains(&last) || last % 2 != 0 { return false; }
    let Some(final_conv) = shape(&format!("body.{last}.weight")) else { return false; };
    let [out, hidden, 3, 3] = final_conv.as_slice() else { return false; };
    if hidden != features || !(1..=4).any(|scale| *out == 3 * scale * scale) { return false; }
    for index in 0..=last {
        let weight = shape(&format!("body.{index}.weight"));
        if index % 2 == 0 {
            let input = if index == 0 { 3 } else { *features };
            let channels = if index == last { *out } else { *features };
            if weight.as_deref() != Some(&[channels, input, 3, 3])
                || shape(&format!("body.{index}.bias")).as_deref() != Some(&[channels]) {
                return false;
            }
        } else if weight.as_deref() != Some(&[*features]) && weight.as_deref() != Some(&[1]) {
            return false;
        }
    }
    let expected = (last + 1) + (last / 2 + 1);
    // Reject nonstandard or ambiguous nested body layouts.
    tensors.keys().filter(|k| k.starts_with("body.")).count() == expected
}

/// Older ImageSR exports omit the seven lowest timesteps.
pub(crate) fn kandinsky_short_schedule(path: &Path) -> bool {
    safetensors_header(path).and_then(|h| h["time_embed_table"]["shape"][0].as_u64()) == Some(19)
}

/// Mirrors the image upscalers bundled stable-diffusion.cpp can load.
/// Returns the architecture name and whether it is a diffusion upscaler.
pub fn upscaler_architecture(path: &Path) -> Option<(&'static str, bool)> {
    if let Some(header) = safetensors_header(path) {
        let keys = header.as_object()?;
        let has = |name: &str| keys.contains_key(name);
        if has("time_embed_table")
            && keys
                .keys()
                .any(|key| key.starts_with("visual_transformer_blocks.0."))
        {
            return Some(("kandinsky", true));
        }
        if srvgg_header(&header) {
            return Some(("srvgg", false));
        }
        if has("gblocks.0.weight") {
            return Some(("mosr", false));
        }
        if has("conv_first.weight") && has("conv_last.weight") && has("body.0.rdb1.conv1.weight") {
            return Some(("esrgan", false));
        }
        return None;
    }
    let name = path.file_name()?.to_string_lossy().to_lowercase();
    if name.contains("kandinsky") && name.contains("vsr") {
        return None;
    }
    if name.contains("kandinsky") && name.contains("sr") {
        Some(("kandinsky", true))
    } else if name.ends_with(".pth") || name.ends_with(".gguf") {
        Some(("esrgan", false))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn fixture(last: usize) -> Value {
        let mut weights = serde_json::Map::new();
        for i in 0..=last {
            if i % 2 == 0 {
                let input = if i == 0 { 3 } else { 64 };
                let output = if i == last { 48 } else { 64 };
                weights.insert(format!("body.{i}.weight"), json!({"dtype":"F32","shape":[output, input, 3, 3]}));
                weights.insert(format!("body.{i}.bias"), json!({"dtype":"F32","shape":[output]}));
            } else {
                weights.insert(format!("body.{i}.weight"), json!({"dtype":"F32","shape":[64]}));
            }
        }
        Value::Object(weights)
    }
    #[test]
    fn srvgg_is_discovered_by_shape_not_filename() -> anyhow::Result<()> {
        let header = fixture(34);
        assert!(srvgg_header(&header));
        // The 32-convolution general/WDN models use the same topology,
        // with a later final convolution and no special filename handling.
        assert!(srvgg_header(&fixture(66)));
        let mut scalar = header.clone();
        scalar["body.1.weight"]["shape"] = json!([1]);
        assert!(srvgg_header(&scalar));
        let mut invalid_scale = header.clone();
        invalid_scale["body.34.weight"]["shape"][0] = json!(75);
        invalid_scale["body.34.bias"]["shape"][0] = json!(75);
        assert!(!srvgg_header(&invalid_scale));
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("unrelated-name.safetensors");
        let write = |header: &Value| -> anyhow::Result<()> {
            let header = serde_json::to_vec(header)?;
            let mut data = (header.len() as u64).to_le_bytes().to_vec();
            data.extend(header);
            fs::write(&path, data)?;
            Ok(())
        };
        write(&header)?;
        assert_eq!(upscaler_architecture(&path), Some(("srvgg", false)));
        let mut invalid = header.clone();
        invalid["body.34.weight"]["shape"][0] = json!(47);
        write(&invalid)?;
        assert_eq!(upscaler_architecture(&path), None);
        let mut invalid = header.clone();
        invalid.as_object_mut().unwrap().remove("body.17.weight");
        write(&invalid)?;
        assert_eq!(upscaler_architecture(&path), None);
        let mut invalid = header.clone();
        invalid["body.8.weight"]["shape"][1] = json!(32);
        write(&invalid)?;
        assert_eq!(upscaler_architecture(&path), None);
        Ok(())
    }
}
