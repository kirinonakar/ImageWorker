# ImageWorker

An image and video generation app for Windows x64, built with Rust + GPUI. Inference is powered by [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) and GGML CUDA.

[Download for Windows](https://github.com/kirinonakar/ImageWorker/releases/latest)

![screenshot](screenshot.png)

## Quick Start

1. Launch `ImageWorker.exe` from the distribution folder. This build targets SM120a for the RTX 50 series and requires CUDA 13 cuBLAS/cuBLASLt and the MSVC runtime.
 - **Options → CUDA path** accepts the `ComfyUI_windows_portable` root, a CUDA 13 toolkit root or the folder containing the runtime DLLs (`bin\x64` or a PyTorch `torch\lib` folder). For ComfyUI portable with CUDA 13 PyTorch, ImageWorker finds CUDA 13 cuBLAS and cuDNN 9 in `python_embeded/Lib/site-packages/torch/lib`. No separate CUDA Toolkit or cuDNN installation is needed to run this configuration. A compatible NVIDIA driver is required. When unset, ImageWorker uses a CUDA 13 toolkit from `CUDA_PATH` or the newest installed CUDA 13 toolkit.
 - Image and video upscaling, FILM, and background removal share the same CUDA path. Workers search the selected runtime folder first, then (if cuDNN is absent there) the highest cuDNN 9 version installed under `%ProgramFiles%\NVIDIA\CUDNN\v9.*\bin\13.*\x64`, then PATH. The accelerated backends check that cuDNN was built for CUDA 13. Changing the CUDA path takes effect on the next job.
2. The default model folder is `D:\ComfyUI_windows_portable\ComfyUI\models`. Change it with **Model Folder** in the toolbar, or reselect the same folder to rescan. Model families are identified by file and folder names, so renaming files may change the reported list or pairings.
3. Click a model name on the left to search for models. Click ☆ to pin a favorite above the other matching models, or ★ to unpin it. Favorites are saved in settings.json. **Save Model Settings** and **Restore Defaults** apply only to the current model. Enter `auto` for the sampler or scheduler to let the engine choose. A seed of `-1` is random. In sequential generation, the seed increments by 1 per image.
4. Enter a prompt and press **Generate** or `Ctrl+Enter`. Enable **Enhance** to rewrite the prompt locally before generation, or click **Enhance now** to review it first. Click **Queue** while the prompt is being expanded to generate with the finished prompt and the settings selected at that click. With an input image selected, Enhance reads its pixels and the active model's additional references, in order; a region selection also supplies a close-up.
5. Outputs are saved to `output` next to the executable by default; change this with **Output Folder**. Click a thumbnail at the bottom to use it as the input for the next edit. Press `F11` to maximize or restore the window.
6. Enter the image size in megapixels and pick an aspect ratio. **Landscape** follows the longer side; click it to swap width and height. Resize and image presets use whole pixels. Video dimensions are even. You can also enter a custom ratio such as `16:9` or `2.35`. See [Image Edit](#image-edit) for inputs, regions, masks, and brushes.
7. Add multiple LoRAs and set individual strengths. For Wan 2.2, enable **High** for high-noise LoRAs. Pick LoRAs that match the model.

## Diagnostics

Open **Settings → Diagnostics** or run `iw doctor` to check the local files, GPU 0 free VRAM via NVML, worker DLL loading with the configured CUDA path, FFmpeg, ffprobe and the model folder. Refresh after changing paths. Copy includes local file paths. Model readiness checks the catalog for missing files. This check does not run inference. If settings.json cannot be read, diagnostics report the error and continue with defaults without overwriting the file. In that case the CLI exits with a nonzero status after printing the report.

## Image Edit

Choose a model under **Model Settings → Background Removal**. The selection is saved automatically and defaults to RMBG 2.0 when available. Open an image and click **Remove BG** next to **Resize** to save a transparent PNG at the original resolution. Existing transparency is preserved.

- **RMBG 2.0** and **BiRefNet** use the native CUDA backend in iw-sr.dll with cuDNN 9 for CUDA 13. Install either `RMBG/RMBG2.safetensors` or `RMBG/BiRefNet-general-epoch_244.pth`.
- **RMBG 3.0** uses the native Fibo2 CUDA engine in stable-diffusion.dll. NVFP4 weights stay packed in ggml blocks for native Blackwell W4A4 matrix multiplication. The first image loads the models, and subsequent images reuse them until the worker exits or switches models.
- Install one of `RMBG/RMBG-3.0-fp8.safetensors`, `RMBG/RMBG-3.0-nvfp4.safetensors`, or `RMBG/rmbg3_int8_convrot.safetensors` together with both `text_encoders/qwen3vl_4b_int8_convrot.safetensors` and `vae/flux2-vae.safetensors` under the model folder.

Choose **Model settings → Prompt Enhance** and save to use a specific installed encoder for both automatic Enhance and Enhance now. Without a saved selection, the first available model is highlighted. ImageWorker prefers MOSS Image Qwen3.5 9B INT8, then the FLUX.3 and P-H3 Image W4A8 prompt upsamplers, in that order. ImageWorker searches `text_encoders` and `clip` recursively. Use **Add file** for compatible Qwen3.5 9B weights (.safetensors or .gguf) under the model folder. Click a filename to replace it or a model name to select it. Remove keeps the file on disk. Reset restores discovery and the default selection. Save applies the changes. This setting leaves the MOSS Image generation encoder unchanged.

Editing works on the whole image, a rectangle, or a painted mask. **Enhance** uses the selected image model and input type. Use **Enhance now** to check the result, especially character names, weights and literal artwork text. The local encoder adapts the following prompt conventions. It does not use the vendors' hosted rewriting services.

| Image model | Text to image | With input images |
| --- | --- | --- |
| [Anima](https://huggingface.co/circlestone-labs/Anima#prompting) | Ordered tags, with prose for complex actions and relationships | Natural caption of the desired appearance and pose |
| [MOSS Image](https://github.com/OpenMOSS/MOSS-Image/blob/main/skills/moss-image-prompt-enhancer/SKILL.md) | A scene caption with spatial descriptions, reading order and quoted copy | Caption of the changed canvas or selected region |
| [Qwen Image 2.1](https://github.com/QwenLM/Qwen-Image-2.1/tree/main/prompt_rewrite) | A detailed paragraph describing the finished image | Describe the change, how it fits and what stays consistent. Multiple inputs use `<image1>`, `<image2>`, etc. |
| [MiniMax H3 Image](https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/skills/h3-image-prompt-writing/SKILL.md) | Overall layout and subject relationships before styling and lettering | Describe the sources, resulting composition and changed details. Multiple inputs use `<Picture 1>`, `<Picture 2>`, etc. |
| SD 1.5 and SDXL | Weighted tags and short phrases | Describe the desired appearance, starting with the changed subject |
| Other image models | Natural descriptions with layout guidance for Ideogram | Reference models receive edit instructions. Canvas models receive descriptions of the intended result. |

A selection close-up guides the rewrite and does not count as an additional reference. The image size and sampling settings remain under your control.

### Input

- Use **Open file** or drag an image (PNG, JPEG, WebP, AVIF, or GIF) or video onto the window. Animated GIF, WebP and AVIF files open as videos for video editing, upscaling and interpolation. Still images keep their usual image controls. Video filters process one loop and use the average frame rate for variable delays.
- Opening or dropping files replaces the selection. Hold **Ctrl** when clicking **Open file** or dropping files to add them to the current selection.
- Open or drop a UTF-8 `.txt` or `.md` file to replace the main prompt with its contents.
- In the sidebar, **Output format** has independent **Image** and **Video** rows. Collapse the section to see both choices in the header. The app remembers the selections and collapsed state. A saved model preset or workflow can restore its own format.
- For video generation, open a video such as MP4, MOV, MKV or WebM as input. FL2VA and LTX 2.5 take the first and last frames. Wan I2V takes the first frame. The same rules apply to CLI `--input` and MCP `input`.
- Pika/MiniMax-H3 REF2VA accepts up to **12 files total**. Open images, videos and audio together or Ctrl-click thumbnails to change the selection. Drag to reorder. Each video and audio tile has a play button and seek bar. Starting another tile pauses the previous one. **Merge** combines only the selected videos in order.
- Use `-i scene.png --ref first.mp4 --ref second.mp4 --ref voice.wav --ref ambience.flac` in the CLI. In Batch or MCP use `input` and the ordered `refs` array. Number images and videos separately as `<Picture 1>`, `<Video 1>`, etc. Audio numbering starts at `<Audio 1>` with embedded tracks in video order, followed by standalone audio files. Embedded tracks do not count against the file limit.
- REF2VA samples each video evenly across the full clip, including both endpoints. The smaller of the output frame count and the clip length at 24 fps is rounded down to 5 + 17n frames. The first embedded audio track, if present, is automatically supplied at 32 kHz stereo, with tempo adjusted to the sampled reference duration. The model generates new audio. Requires FFmpeg and ffprobe. The worker checks H.264/HEVC packet timestamps for a uniform presentation grid and falls back to decoded frame timestamps when it cannot verify one. It caches the most recent clip’s timeline and decodes audio alongside video.
- For image models, **Match Input Size** applies the closest supported resolution to the source image. For video models, **Match Input Aspect Ratio** keeps the selected MP and fits the primary input's aspect ratio, subject to model alignment and video size limits.
- **Source** and **Result** keep the same zoom level and pan position when you switch. **☑ Frame** hides or shows the selection rectangle.
- Right-click drag pans the image, and the mouse wheel zooms around the cursor.

### Merge and cut videos

- **Merge** — Open multiple videos or Ctrl-click another thumbnail to add it after the current video. Drag thumbnails to reorder, then click **Merge** to save a new MP4 in numbered order.
- **Cut** — Set **A** and **B** at the start and end positions. Playback stays within that range. Click **Cut** to save it as a new MP4.

### Canvas and resolution

Rectangle coordinates refer to the requested size. Image-to-image generation fits the source inside that size, extends its edges to the model grid, and removes the padding before compositing or upscaling. The saved dimensions can be smaller when the aspect ratios differ. Region and mask edits are composited back onto the source image at its original resolution, so the saved file keeps the source pixel size and aspect ratio. Matching the output size to the input keeps the canvas aligned with it.

### Region and mask edits

- Edit the whole image, or drag a rectangle in the original view. For precise selection, use **Open Mask** with a grayscale image: white is replaced, black is preserved, and gray is blended proportionally.
- Outside the selection, the original RGB pixels are preserved. Rectangular edits blend color and brightness gradually inside the edge, while fine lines and texture transition over a shorter distance. Leaving a small margin around the target reduces edge overlap with the original. Use PNG or lossless WebP to preserve pixels; JPEG is lossy.
- For SDXL, Anima, MOSS, Z-Image, and Krea 2, drag a rectangle on the source. ImageWorker takes the crop and its surrounding context directly from the full-resolution original, enlarges small crops toward 1024×1024 pixels of working area, and samples with a mask. Describe the desired local detail and use Strength to control how much it changes. The result is composited back at the source image's resolution, so the saved file keeps the source size and aspect ratio. Full-frame selections and file masks use the regular canvas.

### Brush on Source

Turn on **Brush** to paint black on the opened image, or select the **red outline** and drag between opposite corners to draw a hollow rectangle.
- Turn the brush off to select a crop; generation, Enhance, resize and upscale use the painted input without a manual save.
- With multiple references the brush edits only the first one. The original file is never overwritten.
- **Reset** clears all brush strokes on the current tab. The curved arrow **Undo** reverses the last stroke or reset. The disk icon **Save result** writes a separate copy.

### Brush on Result

After an edit, **Brush** on the **Result** tab restores pixels from the input used for that edit instead of painting black. It starts at 30% opacity, independent of the source brush.
- While the result brush is on, the right panel shows the restore mask cropped to the selection: white is the result, black is the original, and a semi-transparent original image is overlaid to show where you are. **Mask only** below it shows the same mask without the overlay.
- The restore mask is also visible on **Source** unless you turn on the source brush.
- **Reset** removes the current restoration strokes and shows the unbrushed result again. **Save result** writes the blend to a new file.

## Models and Settings

| Model | Default steps / CFG | Wiring |
|---|---:|---|
| SDXL | 30 / 7 | checkpoints/SDXL unified model, or sdxl-inpaint + CLIP L/G + SDXL VAE |
| Ideogram 4.6 | 12 / 1 | Qwen3-VL 8B + FLUX.2 VAE |
| MOSS-Image SFT | 25 / 2.5 | Qwen3.5 9B + FLUX.2 VAE + Qwen3.5 tokenizer, Simple scheduler |
| Qwen-Image 2.1 | 25 / 1 | Qwen3-VL 8B + dedicated 2.1 VAE, Simple scheduler |
| Z-Image Turbo | 8 / 1 | Qwen3 4B + ae |
| Anima | 30 / 4 (8 / 1 if `turbo` in the name) | Qwen3 0.6B + Qwen-Image VAE, euler / simple |
| FLUX.1 dev | 20 / 1 | CLIP L + T5 XXL + ae |
| FLUX.3 Image Klein | 16 / 1 | Qwen3-VL 4B + FLUX.2 VAE |
| Krea 2 Turbo | 8 / 1 | Qwen3-VL 4B + Wan 2.1 VAE |
| MiniMax-H3 Image | 6 / 1 | P-H3 encoder + MiniMax-H3 Image VAE |
| `p_h3_image` | 8 / 1 | FL2VA + P-H3 Image LoRA, er_sde, 3360×2496 |
| MiniMax-H3 FL2VA / REF2VA | 20 / 1 | P-H3 encoder + video/audio VAE |
| `pika_h3_flex_fl2va` | 6 / 1 | FL2VA + Pika Flex LoRA, lcm, 1344×768 (0.98 MP relative to the first frame) |
| `pika_h3_flex_ref2va` | 6 / 1 | REF2VA + Pika Flex LoRA, lcm, 1344×768 |
| LTX 2.5 22B Distilled | 8 / 1 | Gemma 4 12B with LTX projection, Conv video VAE, audio VAE, optional spatial ×2 upscaler |
| Wan 2.2 A14B | 20 / 3.5 | High/Low T2V or I2V pair + UMT5 XXL + Wan 2.1 VAE |
| `wan2.2_t2v_turbo` | 4 / 1 | Wan A14B Q4_K_M + Lightx2v T2V v2 rank 256, 1280×720, 33 frames |
| `wan2.2_i2v_turbo` | 4 / 1 | Wan A14B Q4_K_M + Lightx2v I2V 480p rank 256, 1280×720, 49 frames |

The **Wiring** column shows the default file pairing for each model. In **Options → Model settings**, choose a category on the left and expand a model on the right. Click a filename to choose another file from the model folder. **Auto** restores default matching for that component.

**Add file** assigns a file in the model folder to the selected category, overriding automatic classification. **Remove** hides the model without deleting its file. **Reset** restores automatic discovery for that category, keeping saved component choices. Press **Save** to apply changes or **Close** to discard them.

In **Kandinsky VSR**, **FILM**, and **Background Removal**, click any weight filename to select a local copy under the model folder. **Auto** restores the default path or FILM search. Save before verifying. Download and repair skips manually selected paths.
- Video encoding requires FFmpeg on `PATH`. FFmpeg also decodes AVIF input images; PNG, JPEG, GIF, and WebP are read in-process. MP4 uses H.264 with AAC when available. Animated GIF output loops indefinitely and uses a separate palette for each frame. GIF delays have 10 ms precision.
- Generated MP4 and AVIF use limited-range BT.709 conversion and matching color tags. Video post-processing uses the source color information when decoding and keep known SDR primaries and transfer in the output MP4 or AVIF. Their GPU workers process 8-bit RGB: tone-map PQ, HLG or Dolby Vision sources to SDR before filtering; they are rejected rather than silently relabeled. WebP keeps its own color convention.
- Each Wan Turbo entry appears when its Lightx2v LoRA is present. Both use the matching high/low GGUF pair, scaled FP8 UMT5 XXL and Wan 2.1 VAE. The same LoRA is applied twice, with High checked at 2.5 and unchecked at 1.5. Euler with the simple scheduler and flow shift 8 runs two high-noise steps followed by two low-noise steps. Changing the total steps assigns half (rounded down) to high noise.
- The P-H3 and two Pika workflow models appear as separate entries when their LoRA files are present. The default LoRA strength is 1, and using the default step count with the `auto` scheduler applies the workflow's manual sigma schedule. Both Pika models render 24 fps, 124 frames. Both default to 1344×768 (about 0.98 MP) when no input is provided; FL2VA scales that budget to the first frame when one is given. P-H3's separate prompt upsampler is not included.
- Both Pika presets use `p-h3-image_text_encoder_int8_convrot.safetensors` with its built-in H3 connector. The bundled engine cannot load the block scales in the original Qwen3-VL 32B NVFP4-AWQ encoder.
- For Wan, T2V runs without input and I2V opens a first frame; Pika Flex FL2VA and MiniMax-H3 FL2VA accept no image (text to video), one image (first frame), or two images (first and last frames). Open both images together, or select the first thumbnail and Ctrl-click the last. The preview shows their order. The first frame sets the visible aspect ratio. The last frame fits inside it with extended edges. REF2VA uses its images as references, not as endpoints.
- SDXL defaults to 832×1216, Euler Ancestral (`euler_a`), Normal (`normal`) and CLIP skip 2. Saved dimensions and presets take precedence. SD 1.5 uses 512×512 and enables Batched CFG by default. Existing saved presets retain their CFG setting. Most other image models use 1024×1024. SDXL, MOSS, Z-Image, Krea 2, FLUX.1, and similar models use a base image and denoise strength. Dedicated inpaint models require a mask. Ideogram, Qwen, FLUX.3, and MiniMax-H3 Image pass the input as a reference image; denoise strength is unused in that case, and drawing a rectangle adds an instruction to match its position, lighting, perspective, and texture. Strict region masking is applied during the final compositing step. Edit capability and required LoRAs differ by model.
- LTX 2.5: Use the distilled transformer in `diffusion_models`, `gemma4-12b-with-proj-ltx-2.5-*` in `text_encoders`, and both `ltx-2.5-video-vae-conv-bf16.safetensors` and `ltx-2.5-audio-vae-bf16.safetensors` in `vae`. The native decoder requires the **Conv** video VAE. Leave the input empty for T2V, open one image for I2V, or select two images in first/last order for FLF2V.
- Install the optional LTX 2.5 spatial ×2 model in `latent_upscale_models` for a half-size draft and three refinement steps in all three modes. Set the **final** dimensions (even numbers, 64–4096). For example, 1920×1080 uses a 960×544 draft and a 1920×1088 internal canvas, then removes four rows at the top and bottom to save exactly 1920×1080 without stretching. In FLF2V both input images guide both passes. Without the upscaler, a single full-resolution pass pads internally to multiples of 32. That pass is also used for 32-aligned outputs if padding would exceed the video size limit. Frame count stays 8n+1.

### Upscale and resize

- The upscaler scan covers the `upscale_models`, `upscalers`, and `esrgan` folders (RealESRGAN RRDB, SRVGG (realesr-animevideov3, realesr-general-x4v3, realesr-general-wdn-x4v3), MoSR) and Kandinsky ImageSR in `diffusion_models`. SRVGG accepts safetensors and PyTorch tensor-only PTH checkpoints; general and WDN are separate models. Kandinsky ImageSR 2.0 reads official weights and ComfyUI BF16/FP8 files without conversion, and requires the FLUX VAE (`ae.safetensors`). Models with only 19 saved timesteps use the lowest usable noise value (0.07) for 1× refinement; 2× and 4× keep their existing settings.
- Enable **Hires fix 1.5×** in the SDXL or SD 1.5 settings. The second pass uses nearest-exact latent upscaling, 20 steps, CFG 5 and denoising strength 0.6 with the selected sampler and scheduler.

- The CUDA backend in `iw-sr.dll` also supports FP32 x4 safetensors and PyTorch ZIP PTH checkpoints (bare weights, `params_ema`, `params`, or `state_dict`) for 4xNomos8kDAT (8×32 windows) and Real_HAT_GAN_sharper / Real_HAT_GAN_SRx4 (16×16 windows). These 180-channel, six-group models use cuBLAS and require the CUDA/cuDNN build. Images and individual video frames use overlapping tiles when needed. A custom scale resizes the 4× result with Lanczos. No Python runtime or weight conversion is required.

### Video upscaling

Open a video or select a video result. Choose the video upscaler in the preview toolbar, then click **Upscale**. The default Kandinsky VSR uses temporal context and doubles both dimensions; installed ESRGAN/SRVGG/MoSR/DAT/HAT models upscale frames individually and support a custom scale (0 = native). VSR input is limited to 2,088,960 pixels after alignment and padding. Both stream frames and preserve their count and average FPS. Choose MP4, animated WebP, AVIF or GIF in **Output format → Video**. Only MP4 retains audio, encoding the first track as AAC. The status shows model loading, first-window/frame processing and completed frames even when the source has no total frame count. With cuDNN 9 for CUDA 13, standard FP32 x4 RealESRGAN (6/23 RRDB blocks), SRVGG (16/32 hidden convolutions), and 24-block Nomos2 HQ MoSR models in safetensors or PyTorch ZIP PTH format use FP16 GPU inference for image and video scales up to 4×. This includes automatic upscaling after generation. Large stills are divided into overlapping tiles with 64 input pixels of context at internal boundaries. The worker overlaps inference with Lanczos resizing and pipe writes. Small inputs use up to four frames per batch depending on resolution and free VRAM. FP16 rounding and full-frame processing can slightly change pixels. Set `IW_ESRGAN_BATCH=1` through `4` to tune batching within memory limits or `IW_ESRGAN_CUDNN=0` to disable this backend. The build looks for cuDNN headers and import libraries in the selected toolkit or the standalone NVIDIA cuDNN 9 SDK for CUDA 13.

PTH loading uses the native tensor-only reader in memory, preferring EMA parameters when available. For other formats or unsupported model layouts, insufficient VRAM, or missing cuDNN, ESRGAN/SRVGG use direct GPU convolution and adaptive tiles when VRAM permits, with 256-pixel fallback and a cached, parallel Lanczos3 resize (same filtering). To use conservative tiles and standard convolution, set `IW_ESRGAN_LEGACY=1`.

The [native CUDA engine](https://github.com/tummypics/kandinsky-vsr-2.0-cpp-engine) runs in **iw-vsr.exe** with no Python runtime. The supplied build targets SM 120 and requires CUDA 13 cuBLAS, FFmpeg and ffprobe. The GGUF loader converts the Q8_0 weights to the engine’s rotated INT8 and floating-point formats in memory. The native engine uses the 2× branch only.

Open **Options → Model settings → Kandinsky VSR**. Check the three [official weights](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) by size or run SHA-256 verification. Download installs missing weights and replaces damaged ones only after verification. A full installation uses 12.3 GB. ImageWorker uses Windows curl.exe and the configured model folder. No setup script is needed.

- `unet/Kandinsky-6.0-VSR-2.0-distilled2steps-Q8_0.gguf`
- `vae/kandinsky6_vsr2_kvae_bf16.safetensors`
- `latent_upscale_models/kandinsky6_vsr2_latent_upscaler_x2_x4_bf16.safetensors`

### FILM frame interpolation

Open or drop a video (MP4, MOV, MKV, WebM, AVI and others), or select a generated video from history. Click **Interpolate 2× (FILM)** in the preview toolbar. The result appears in the output folder and history in the selected video format. FILM doubles the frame count and average frame rate. MP4 retains the first audio track as AAC. Variable-rate clips are converted to constant frame rate.

Select **Options → Model settings → FILM 2×** to verify or download the weights (138 MB). New installations use `etcs/film_net_fp32.pt`. When cuDNN 9 and `iw-sr.dll` are available, FILM reuses each frame’s GPU feature pyramid for the next pair and uses FP16 convolutions with FP32 flow accumulation. Midpoints may differ slightly from GGML. Original RGB frames are passed through unchanged before encoding. The worker falls back to GGML CUDA in `stable-diffusion.dll` if initialization fails, the padded input exceeds 4,194,304 pixels, or available VRAM is insufficient. Set `IW_FILM_CUDNN=0` to force GGML. It requires FFmpeg and ffprobe on PATH and the original [`film_net_fp32.pt`](https://github.com/dajes/frame-interpolation-pytorch/releases/download/v1.0.0/film_net_fp32.pt). ImageWorker searches the selected **Model Folder**, checking `etcs`, `vfi`, `film`, `checkpoints/film` and the root first, then all subfolders.

## CLI

Run from the distribution folder in PowerShell. `--root` temporarily overrides the model folder and `--output-dir` the output folder for that invocation. The `IMAGEWORKER_HOME` environment variable changes where settings and default outputs are stored.

```powershell
.\iw.exe models
.\iw.exe model-details z_image_turbo
.\iw.exe loras
.\iw.exe upscalers
.\iw.exe background-models
.\iw.exe remove-background -i photo.jpg -m rmbg3-int8 -o cutout.png
.\iw.exe defaults z_image_turbo
.\iw.exe generate --help
.\iw.exe upscale -i photo.png -m RealESRGAN_x4plus.safetensors --scale 2 -o big.png
.\iw.exe video-upscale -i clip.mp4 -o clip-2x.mp4
.\iw.exe video-upscalers
.\iw.exe video-upscale -i clip.mp4 -m realesr-animevideov3 --scale 2 -o clip-esrgan.mp4
.\iw.exe video-interpolate -i clip.mp4 -o clip-smooth.mp4
.\iw.exe merge -i first.mp4 second.mp4 -o joined.mp4
.\iw.exe cut -i joined.mp4 --start 1.5 --end 6 -o clip-cut.mp4
.\iw.exe generate -m z_image_turbo -p "A red lighthouse by the sea" --seed 99 --count 2
.\iw.exe generate -m z_image_turbo --prompt-file .\prompt.md
.\iw.exe generate -m juggernaut -p "A yellow sailboat" -i input.png --region 150,300,680,500 --strength 0.8 -o edit.png
.\iw.exe generate -m sdxl-inpaint -p "A yellow sailboat" -i input.png --mask mask.png -o detail.webp
.\iw.exe generate -m juggernaut -p "A seaside village" --lora "Hyper-SDXL-8steps-CFG-lora.safetensors:0.8" --steps 8 -o village.jpg
.\iw.exe generate -m wan2.2_t2v -p "Waves breaking on a rocky shore" --frames 33 -o coast.mp4
.\iw.exe generate -m wan2.2_i2v -p "Clouds drifting" -i input.png -o clouds.webp
.\iw.exe generate -m ref2va -p "A lighthouse in the wind" -i input.png -o coast.avif
```

Use `--prompt-file` instead of `-p` to read a UTF-8 `.txt` or `.md` file (up to 1 MiB). Batch and MCP `generate` requests accept `"prompt_file":"D:/prompts/scene.md"` instead of `"prompt"`. The file is read when the job is submitted.

To continue a video, select a model listing `video_last_frame` in `inputs` (Wan I2V, FL2VA or LTX). The last decoded frame becomes the starting image. Audio and earlier frames are omitted.

```powershell
.\iw.exe generate -m wan2.2_i2v_turbo -p "The camera moves forward" -i clip.mp4 --video-last-frame --count 3
```

This saves three separate clips. Each starts from the preceding clip's final frame. With multiple outputs, you can also start from a still image or omit input if the model supports text. Without the flag, repeated generations reuse the original input. In `batch`, use `"input":"clip.mp4","video_last_frame":true` or `"input":"previous","video_last_frame":true` to continue the preceding video with a new prompt.

Model names can be a full ID or any unique substring. Existing files are never overwritten. Without `-o`, a unique filename is generated. When a path has no format, its extension decides the format. With `--count`, the first image resolves the seed (saved setting, `--seed`, or random for `-1`) and each following image increments it by 1, like the GUI. `--sage`, `--batched-cfg`, `--tile`, and `--vram 12` are also supported.

For an existing video, `video-upscale` runs [Kandinsky VSR or ESRGAN](#video-upscaling) (VSR is the default; use `video-upscalers` to list alternatives and `-m ID --scale N` to choose one); `video-interpolate` runs [FILM](#film-frame-interpolation) (2× average frame rate). Choose a new `.mp4`, `.webp`, `.avif` or `.gif` path with `-o`. Only MP4 includes audio. For automatic naming, omit `-o` and optionally specify `--format mp4|webp|avif|gif`. The default is the saved video format or MP4 if unset. The result JSON includes `path`, `width`, `height`, `frame_rate` (exact fraction) and elapsed `seconds`. Use Ctrl+C to cancel.

### Batch Mode

Send one JSON request per line to `iw.exe batch` on standard input. `output` sets the saved file and `output_dir` the folder for auto-named files. A line containing `clear` releases that session's inference memory.

```json
{"model":"flux3-image","prompt":"A sunny harbour","settings":{"width":1024,"height":1024,"seed":123}}
{"model":"flux3-image","prompt":"Replace the boat with a canoe","input":"input.png","region":[10,20,400,300],"settings":{"format":"webp"}}
```

## MCP

Use **MCP Settings** → **Copy JSON** in the GUI to connect an MCP client, or adjust this stdio configuration:

```json
{
  "mcpServers": {
    "imageworker": {
      "command": "D:/ImageWorker/dist/iw.exe",
      "args": ["mcp"]
    }
  }
}
```

Supports image and video generation, editing, upscaling, frame interpolation, and background jobs. Agents discover the available tools and their input schemas through `tools/list`.

`models` lists each model's ID, family, missing files, output type and input modes. The `edit` flag matches the studio's edit badge for reference-image and inpaint models. Check `inputs` for supported input modes. Call `model_details` with `{"model":"<id>"}` for one model's defaults, current settings and capabilities. `max_references` counts additional files after `input` (null means no fixed limit). `dimension_multiple` is the required alignment and `preferred_dimension_multiple` is the suggested grid.

When MCP and the GUI share an ImageWorker home, new requests use the latest saved presets, model folder, output folder and CUDA path. Model queries and generation rescan the catalog for new files. Passing `--root` or `--output-dir` pins the corresponding folder. Queued jobs keep their submitted settings and paths. If a generation worker fails to respond within 60 seconds of cancellation, ImageWorker terminates it.

Video generation returns a background job ID by default. Images and filters on local paths run synchronously by default. An explicit `background` overrides these defaults. To queue a pipeline without waiting between stages, use the actual IDs returned in the same MCP session in place of the examples below.

| Tool | Arguments |
| --- | --- |
| `generate` | `{"model":"wan2.2_t2v_turbo","prompt":"Waves breaking on a rocky shore","settings":{"format":"mp4"}}` |
| `video_upscale` | `{"input":"job1"}` |
| `video_interpolate` | `{"input":"job2"}` |
| `job_status` | `{"job_id":"job3","wait_seconds":20}` |

To queue a continuation immediately after the first `generate` above, call `generate` with `{"model":"wan2.2_i2v_turbo","prompt":"The camera follows the receding wave","input":"job1"}`. A video job ID selects its final frame automatically. Pass the returned ID to the next generation to keep chaining. For a local file use `"input":"clip.mp4","video_last_frame":true`. With `"input":"previous","video_last_frame":true`, the server binds the immediately preceding submitted job at queue time. Use explicit IDs when other tasks may be interleaved.

Use `video_merge` with `{"inputs":["first.mp4","second.mp4"]}` or `video_cut` with `{"input":"joined.mp4","start":1.5,"end":6}`. Both accept video paths or job IDs. Cut times are in seconds in both MCP and CLI.

Filters with a job ID run in the background by default. If a prior stage fails or is cancelled, its queued dependents report an error without processing a file. Keep the server connected until completion. Disconnecting cancels background work.

`job_status` returns immediately by default. Set `wait_seconds` to an integer from 0 to 60 below your client's timeout. The call returns on completion, failure, cancellation or expiry. Repeat while the status is `queued` or `running`, then read `result.path` on success. Cancelling a status request leaves the job running. Use `job_cancel` to stop the job.

To use another model folder, set `"args": ["--root", "D:/ComfyUI/models", "mcp"]`. For agents that use the CLI, the distribution includes `skills/ImageWorker/SKILL.md`.

## Memory and Speed

- Within a session, contexts and prompt caches are reused when the model, LoRAs, memory limit, and attention settings match. The inference process exits after 10 minutes without requests. **Release Memory** in the GUI takes effect after the current job finishes; **Stop** sends cancellation independently of progress events. If an upscale does not stop within 300 ms, the worker is terminated and the next task starts a fresh worker.
- VRAM values are in GiB. For videos, the default `0` caps managed memory at the available CUDA VRAM minus one eighth (at most 2 GiB is reserved). This leaves room for the display and CUDA workspace so the engine can stream layers from RAM rather than rely on slow Windows GPU paging. Image defaults are unchanged. A negative value reserves the specified amount, and a positive value sets your own cap. Usage may differ from Task Manager due to drivers and temporary buffers. If the workspace itself is insufficient, lower the resolution or frame count and enable VAE tiling.
- Wan 2.2 with two GGUF experts can reuse the loaded weights when changing LoRA strengths or switching between Turbo and base presets with the same component paths, VRAM limit and attention settings. LoRAs and sampling options are bound again for each request. Switching input modes with different weights still loads a new pair.
- After a model or workflow stays selected for 0.8 seconds, the GUI asks Windows to read its checkpoint, encoders, diffusion weights, VAE and selected LoRAs into reclaimable RAM. It leaves a 6 GiB margin in the initial memory budget and creates no disk cache. Changing models, starting a job or clearing memory cancels the selection hints. On a new Wan 2.2 context, the worker immediately requests file pages in generation order, including high-noise LoRAs before the low-noise model. This also works with queued jobs, CLI and MCP. Set `$env:IW_READ_AHEAD='0'` before launch to disable these hints.
- With automatic VRAM and no LoRAs, image models can skip redundant background staging when at least 12 GiB is free and the files fit with a 6 GiB margin. GGUF keeps layer streaming. Wan 2.2 uses larger VAE tiles for up to 81 frames with automatic VRAM and at least 28 GiB free.
- LTX 2.5 uses direct weight loading when the transformer is at most 21 GiB, at least 28 GiB of VRAM is free at context creation, VRAM is set to auto and no LoRAs are active. For tiled videos up to 121 frames, this path also fits the VAE tile sizes to the output dimensions. Different tile boundaries can slightly change pixels. Sampling steps, attention mode, output dimensions and frame count stay as configured.
- All model families can use read-only file mappings when enough host RAM and commit are available. LTX 2.5 keeps mappings enabled by default. On a busy or smaller PC it falls back to buffered reads; set `$env:IW_MMAP='0'` before launch to force that fallback, or `'1'` to test mapping explicitly. The worker log reports which automatic path was chosen.
- Flash Attention is the default. Enabling **Sage 2++** uses INT8 Q/K and FP8 V on supported CUDA layers. Short attention spans (either sequence below 1024 tokens), masked layers and unsupported shapes use the Flash path. Speedups vary with sequence length. Identical seeds can give different results. Existing Sage presets use this new mode.
- Qwen-Image 2.1 keeps the text and reference-image KV cache in FP16 with Sage. On CUDA the Sage 2++ path can append new tokens directly in FP16, avoiding a full FP32 copy of the prefix at every step.
- For long videos on Blackwell where temporary GPU memory is tight, set `IMAGEWORKER_SAGE_FP4=1` before launching ImageWorker to restore the previous Sage 3 NVFP4 mode when Sage is enabled. FP4 can change image details and motion more noticeably. Set `IMAGEWORKER_SAGE_TRACE=1` to log actual Sage kernels, shapes and temporary memory.
- Run `./tests/benchmark-sage.ps1 -ModelRoot 'D:\ComfyUI\models' -Reference 'input.png'` in PowerShell 7 to report reloads and step times after the first step of each pass. Add `-Flash` or `-FP4` for comparisons. For a text-to-video test, replace the reference argument with `-Model ltx-2.5 -Reference '' -Width 768 -Height 512 -Frames 49 -Steps 6`.
- The GUI, a one-shot CLI run, and an MCP connection are separate sessions. Running them concurrently may load models more than once. A one-shot CLI run exits right after saving; use `--count`, `batch`, or MCP to keep the cache warm.

## Building from Source

Requirements: Windows x64, Rust 1.100.1 MSVC, MSVC 14.44 from Visual Studio 2026 Community, Ninja, CMake, CUDA Toolkit 13.0, cuDNN 9 development files for CUDA 13, Git, and FFmpeg/FFprobe. The native engine, VSR and `iw-sr.dll` target CUDA 13.0 for compatibility with portable PyTorch. Set `CUDA_PATH_V13_0` for a custom toolkit location. CMake caches are kept separately under `native/cuda-<major.minor>`. Run `.\build.ps1 -Test` from the source root. The first build requires internet access. The `native` folder does not need to be backed up: if it is missing or damaged, `build.ps1` clones stable-diffusion.cpp again and applies the patches in the `patch/` folder in the order listed in `build.ps1`. When upgrading from `b76a6c3`, the script keeps the previous checkout and build cache under `native/sd-b76a6c3-*` and `native/cuda-b76a6c3-*`. Add `-RebuildNative` to rebuild the native engine. On an RTX 50-series GPU, `tests/check-sage-fp4.ps1` compares the native operator against the pinned original with no model download. `tests/live-mcp.ps1` generates three Z-Image Turbo images on a real GPU and checks caching and the 60-second expiry.

The engine is [stable-diffusion.cpp 400a530](https://github.com/leejet/stable-diffusion.cpp/tree/400a53052b71177602590abfb33f8a39829d7d0a) with the matching GGML and CUTLASS versions. The tokenizer comes from [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/tree/main/tokenizer). No model weights are included; each model is subject to its own license.