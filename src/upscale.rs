use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// An upscaler weight file supported by ImageWorker.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Upscaler {
    pub path: PathBuf,
    /// Architecture name detected from the weights: esrgan, srvgg, mosr, dat, hat or kandinsky.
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
        matches!(self.arch.as_str(), "esrgan" | "srvgg" | "mosr" | "dat" | "hat")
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

/// Restrict the native transformer path to the x4 layouts implemented in sr/transformer.cu.
fn transformer_header(h: &serde_json::Value) -> Option<&'static str> {
    let shape = |key: &str, dims: &[u32]| {
        h[key]["dtype"] == "F32" && h[key]["shape"] == serde_json::json!(dims)
    };
    if !shape("conv_first.weight", &[180, 3, 3, 3])
        || !shape("conv_last.weight", &[3, 64, 3, 3])
        || !shape("upsample.0.weight", &[256, 64, 3, 3])
        || !shape("upsample.2.weight", &[256, 64, 3, 3])
        || !h["upsample.4.weight"].is_null()
        || !h["layers.6.conv.weight"].is_null()
    {
        return None;
    }
    let (arch, group) = if shape("before_RG.1.weight", &[180])
        && shape("layers.0.blocks.0.attn.attns.0.rpe_biases", &[945, 2])
        && shape("layers.0.blocks.1.attn.temperature", &[6, 1, 1])
    {
        ("dat", "")
    } else if shape("patch_embed.norm.weight", &[180])
        && shape("layers.0.residual_group.overlap_attn.relative_position_bias_table", &[1521, 6])
        && shape("layers.0.residual_group.blocks.0.attn.relative_position_bias_table", &[961, 6])
        && shape("layers.0.residual_group.blocks.0.conv_block.cab.0.weight", &[60, 180, 3, 3])
    {
        ("hat", "residual_group.")
    } else {
        return None;
    };
    // DAT uses a gated FFN. UltraSharpV2 has half the hidden channels of Nomos8kDAT.
    let hidden = if arch == "dat" {
        [180, 360].into_iter().find(|&c| shape("layers.0.blocks.0.ffn.fc1.weight", &[2 * c, 180]))?
    } else {
        0
    };
    for i in 0..6 {
        let prefix = format!("layers.{i}.{group}blocks.");
        if !shape(&format!("layers.{i}.conv.weight"), &[180, 180, 3, 3])
            || !h[format!("{prefix}6.norm1.weight")].is_null()
            || !(0..6).all(|j| {
                let block = format!("{prefix}{j}");
                shape(&format!("{block}.attn.qkv.weight"), &[540, 180])
                    && (arch != "dat" || (
                        shape(&format!("{block}.ffn.fc1.weight"), &[2 * hidden, 180])
                        && shape(&format!("{block}.ffn.fc2.weight"), &[180, hidden])
                        && shape(&format!("{block}.ffn.sg.conv.weight"), &[hidden, 1, 3, 3])
                    ))
            })
        {
            return None;
        }
    }
    Some(arch)
}

pub fn sr_library() -> anyhow::Result<libloading::Library> {
    let _cudnn = crate::cuda::cudnn()?;
    load_sr_dll()
}

// PTH metadata reads do not run GPU kernels.
fn load_sr_dll() -> anyhow::Result<libloading::Library> {
    use anyhow::Context;
    #[cfg(not(test))]
    let dll = std::env::current_exe()?.with_file_name("iw-sr.dll");
    #[cfg(test)]
    let dll = std::path::absolute("target/release/iw-sr.dll")?;
    unsafe { libloading::Library::new(dll).context("Cannot load iw-sr.dll (requires CUDA and cuDNN)") }
}

// Catalog scans run in the parent, outside the worker PATH. Resolve the DLL's
// imports explicitly for the CPU-only PTH reader without changing process PATH.
fn probe_library(cuda: Option<&Path>) -> Option<libloading::Library> {
    let Some(cuda) = cuda else { return load_sr_dll().ok() };
    let dirs = crate::cuda::runtime_dirs(cuda);
    let load = |name: &str| {
        let file = dirs.iter().filter(|d| d.is_absolute())
            .map(|d| d.join(name)).find(|p| p.is_file())?;
        unsafe { libloading::Library::new(file).ok() }
    };
    let _lt = load("cublasLt64_13.dll")?;
    let _blas = load("cublas64_13.dll")?;
    let _dnn = load("cudnn64_9.dll")?;
    load_sr_dll().ok()
}

// The native reader only parses tensor metadata from the ZIP's data.pkl.
// Reuse the safetensors shape checks and keep the legacy fallback for other PTHs.
fn pth_transformer(path: &Path, lib: &libloading::Library) -> Option<&'static str> {
    use std::ffi::{CString, c_char};
    type Header = unsafe extern "C" fn(*const c_char, *mut u8, usize) -> usize;
    let path = CString::new(path.to_str()?).ok()?;
    let mut buf = vec![0u8; 1 << 20];
    let len = unsafe {
        let read = lib.get::<Header>(b"sr_pth_header\0").ok()?;
        read(path.as_ptr(), buf.as_mut_ptr(), buf.len())
    };
    transformer_header(&serde_json::from_slice(buf.get(..len)?).ok()?)
}

/// Detect an image upscaler supported by the bundled backends.
/// Returns the architecture name and whether it is a diffusion upscaler.
pub fn upscaler_architecture(path: &Path) -> Option<(&'static str, bool)> {
    probe_upscaler(path, &Default::default(), None)
}

// Load the optional DLL once per scan, then release it with the catalog probe.
pub(crate) fn probe_upscaler(
    path: &Path,
    sr: &std::cell::OnceCell<Option<libloading::Library>>,
    cuda: Option<&Path>,
) -> Option<(&'static str, bool)> {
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
        if let Some(arch) = transformer_header(&header) {
            return Some((arch, false));
        }
        if srvgg_header(&header) {
            return Some(("srvgg", false));
        }
        if has("gblocks.0.weight") {
            return Some(("mosr", false));
        }
        // The native ESRGAN loader also maps the original sequential RRDB layout.
        if (has("conv_first.weight") && has("conv_last.weight") && has("body.0.rdb1.conv1.weight"))
            || (has("model.0.weight") && has("model.1.sub.0.RDB1.conv1.0.weight") && has("model.10.weight"))
        {
            return Some(("esrgan", false));
        }
        return None;
    }
    let name = path.file_name()?.to_string_lossy().to_lowercase();
    if name.ends_with(".pth")
        && let Some(lib) = sr.get_or_init(|| probe_library(cuda)).as_ref()
        && let Some(arch) = pth_transformer(path, lib)
    {
        return Some((arch, false));
    }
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

    #[test]
    fn transformer_detection_requires_supported_x4_layout() {
        for (arch, group, hidden) in [("dat", "", 180), ("dat", "", 360), ("hat", "residual_group.", 360)] {
            let mut h = json!({});
            let mut add = |key: &str, dims: &[u32]| {
                h[key] = json!({"dtype":"F32", "shape":dims});
            };
            add("conv_first.weight", &[180, 3, 3, 3]);
            add("conv_last.weight", &[3, 64, 3, 3]);
            for i in [0, 2] {
                add(&format!("upsample.{i}.weight"), &[256, 64, 3, 3]);
            }
            for i in 0..6 {
                add(&format!("layers.{i}.conv.weight"), &[180, 180, 3, 3]);
                for j in 0..6 {
                    add(&format!("layers.{i}.{group}blocks.{j}.attn.qkv.weight"), &[540, 180]);
                    if arch == "dat" {
                        let ffn = format!("layers.{i}.blocks.{j}.ffn");
                        add(&format!("{ffn}.fc1.weight"), &[2 * hidden, 180]);
                        add(&format!("{ffn}.fc2.weight"), &[180, hidden]);
                        add(&format!("{ffn}.sg.conv.weight"), &[hidden, 1, 3, 3]);
                    }
                }
            }
            if arch == "dat" {
                add("before_RG.1.weight", &[180]);
                add("layers.0.blocks.0.attn.attns.0.rpe_biases", &[945, 2]);
                add("layers.0.blocks.1.attn.temperature", &[6, 1, 1]);
            } else {
                add("patch_embed.norm.weight", &[180]);
                add("layers.0.residual_group.overlap_attn.relative_position_bias_table", &[1521, 6]);
                add("layers.0.residual_group.blocks.0.attn.relative_position_bias_table", &[961, 6]);
                add("layers.0.residual_group.blocks.0.conv_block.cab.0.weight", &[60, 180, 3, 3]);
            }
            assert_eq!(transformer_header(&h), Some(arch));
            h["layers.6.conv.weight"] = json!({});
            assert_eq!(transformer_header(&h), None);
            h.as_object_mut().unwrap().remove("layers.6.conv.weight");
            h["upsample.2.weight"]["dtype"] = json!("F16");
            assert_eq!(transformer_header(&h), None);
        }
    }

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
