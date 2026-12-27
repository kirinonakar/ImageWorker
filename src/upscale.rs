use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// An upscaler weight file that stable-diffusion.cpp can load.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Upscaler {
    pub path: PathBuf,
    /// Architecture name detected from the weights: esrgan, mosr or kandinsky.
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

fn safetensors_keys(path: &Path) -> Option<Vec<String>> {
    let value = safetensors_header(path)?;
    let keys = value
        .as_object()?
        .keys()
        .filter(|key| key.as_str() != "__metadata__")
        .cloned()
        .collect();
    Some(keys)
}

/// Older ImageSR exports omit the seven lowest timesteps.
pub(crate) fn kandinsky_short_schedule(path: &Path) -> bool {
    safetensors_header(path).and_then(|h| h["time_embed_table"]["shape"][0].as_u64()) == Some(19)
}

/// Mirrors the image upscalers bundled stable-diffusion.cpp can load.
/// Returns the architecture name and whether it is a diffusion upscaler.
pub fn upscaler_architecture(path: &Path) -> Option<(&'static str, bool)> {
    if let Some(keys) = safetensors_keys(path) {
        let has = |name: &str| keys.iter().any(|key| key == name);
        if has("time_embed_table")
            && keys
                .iter()
                .any(|key| key.starts_with("visual_transformer_blocks.0."))
        {
            return Some(("kandinsky", true));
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
