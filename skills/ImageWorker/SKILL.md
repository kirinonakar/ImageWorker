---
name: ImageWorker CLI
description: Use the ImageWorker iw.exe CLI to list models and run image generation, image editing (region/mask), and video rendering. Covers batch JSON, MCP stdio calls, and output/seed/validation rules.
---

# ImageWorker CLI (iw.exe)

A local CUDA inference app for Windows x64 only. It works without internet, Python, or a ComfyUI server.
`iw.exe` must be placed in the same folder as `ImageWorker.exe`, `stable-diffusion.dll`, and `tokenizer_qwen3.5.json`.

- Default model folder: `D:\ComfyUI_windows_portable\ComfyUI\models` (change it with `--root` or GUI settings)
- Settings file and default output location: the `IMAGEWORKER_HOME` folder if it is set, otherwise `settings.json` and `output\` in the executable folder
- GUI, one-shot CLI runs, and MCP connections are separate sessions. Running them at the same time may load models more than once.

## Subcommands

```powershell
.\iw.exe models                 # model IDs, missing files, defaults, current settings JSON
.\iw.exe loras                  # list of relative LoRA names under the model folder
.\iw.exe upscalers              # list of upscaler IDs (ESRGAN, MoSR, Kandinsky ImageSR)
.\iw.exe defaults <model>       # current effective settings JSON for that model
.\iw.exe generate [options]     # generate / edit / render video
.\iw.exe upscale -i in.png -m <upscaler> --scale 2 -o out.png  # upscale an existing image
.\iw.exe batch                  # process line-delimited JSON requests from stdin, keep the worker alive
.\iw.exe mcp                    # stdio MCP server
```

The global options `--root <path>` and `--output-dir <path>` can be attached to any subcommand and override the model folder or the output folder for that run only.
The `worker` subcommand is internal (hidden), so do not call it directly.

## Model selection

For `-m/--model`, pass the full ID from the `models` list or a unique substring. Family names (e.g. `Sdxl`, `ZImageTurbo`) also match, but two or more matches cause an error, so check IDs with `.\iw.exe models` first. The family is detected from the model name or folder layout, so renaming files can change how it is recognized.

## generate options

| Option | Description |
|---|---|
| `-m, --model <id>` | Model ID or unique substring (required) |
| `-p, --prompt <text>` | Prompt (required; whitespace-only is an error) |
| `--negative <text>` | Negative prompt. If empty, `low quality, worst quality, normal quality, extra limbs, mutated, blurry` |
| `-i, --input <path>` | Input image (edit / I2V / reference) |
| `--mask <path>` | Mask image. White changes, black keeps, gray blends proportionally |
| `--region x,y,w,h` | Edit rectangle relative to the output size (comma-separated, within output bounds) |
| `-o, --output <path>` | Output file. An existing file is not overwritten; it is an error |
| `--width`, `--height` | 64–4096, multiple of 16 |
| `--steps` | 1–200 |
| `--cfg` | 0–50 |
| `--strength` | (0, 1] |
| `--seed` | -1 (random) or higher. With `--count`, increases by 1 per image |
| `--format` | Images `png`/`jpeg`/`webp`, video `mp4`/`webp`/`avif` |
| `--frames`, `--fps` | Video only, frames 2–481, fps 1–60 |
| `--vram` | -32–128 (GiB). Default 0 (auto) |
| `--sampler`, `--scheduler` | Cannot be empty. `auto` lets the engine choose |
| `--tile` | VAE tiling |
| `--sage` | Blackwell NVFP4 attention. Results may differ |
| `--batched-cfg` | Merged CFG. Uses more VRAM |
| `--lora <name[:weight]>` | Repeatable. LoRA names are the relative names from the `loras` list |
| `--high-lora <name[:weight]>` | For Wan 2.2 high-noise, only when the family is Wan22 |
| `--count <n>` | 1–100. With `-o`, only count=1 is allowed |
| `--upscale <id>` | Upscaler ID from the `upscalers` list, applied to the result image |
| `--upscale-scale <n>` | Total scale for the upscale pass. Default 2; 0 uses the model scale once |

LoRA strength ranges from -4 to 4.

### Upscaling

- `upscalers` lists files in `upscale_models`, `upscalers` and `esrgan` (ESRGAN/RRDBNet and MoSR) plus Kandinsky ImageSR files in `diffusion_models`. Unsupported architectures (DAT, SwinIR, HAT, ...) are not listed and fail with an engine error if passed directly.
- `--upscale`/`--upscale-scale` work for image models only (not video). The upscale runs after the mask or region blend, so the saved file keeps the edit and is larger.
- `iw.exe upscale` accepts `-i/--input`, `-m/--model` (upscaler ID), `--scale`, `-o/--output`, `--format`, `--vram`. RealESRGAN models have a fixed 4× scale: 2 means one 4× pass finished with a Lanczos resize; 0 uses the native scale.
- Kandinsky ImageSR needs a FLUX VAE (`ae.safetensors`) in the `vae` folder and accepts only 0 (2×), 1, 2 or 4.

### Output and extension rules

- If `-o` is omitted, the file is saved in the output folder under a name like `iw_<yyyyMMdd>_<hhmmss>.<format>` (local time; standalone upscale adds `-up` right before the extension, e.g. `iw_<yyyyMMdd>_<hhmmss>-up.<format>`). The default is the app's `output` folder; `--output-dir <path>` or the GUI output folder setting changes it.
- If `--format` is omitted and `-o` has an extension, that extension is used as the format (`.jpg` means `jpeg`).
- If `--format` and the `-o` extension differ, it is an error. Video models allow only `mp4`/`webp`/`avif`, and image models allow only `png`/`jpeg`/`webp`.
- Auto-named files never overwrite: if the name is taken, `_01`, `_02` … is appended (`iw_<yyyyMMdd>_<hhmmss>_01.<format>`, `iw_<yyyyMMdd>_<hhmmss>-up_01.<format>`). An explicit `-o`/`output` path that already exists is an error.

### Editing and video rules

- `--mask` and `--region` cannot be used together.
- `--mask`/`--region` require `-i/--input` and cannot be used with video models.
- Models with `inpaint` in the name always require a mask or region.
- Wan 2.2 requires `-i` for `i2v` models, and `-i` must not be given for `t2v` models.
- Check model defaults (steps, CFG, resolution, format, etc.) with `.\iw.exe defaults <model>`. The default format is `png` for images and `mp4` for video.

## Examples

```powershell
.\iw.exe generate -m z_image_turbo -p "A red lighthouse by the sea" --seed 99 --count 2
.\iw.exe generate -m juggernaut -p "A yellow sailboat" -i input.png --region 150,300,680,500 --strength 0.8 -o edit.png
.\iw.exe generate -m sdxl-inpaint -p "A yellow sailboat" -i input.png --mask mask.png -o detail.webp
.\iw.exe generate -m juggernaut -p "A seaside village" --lora "Hyper-SDXL-8steps-CFG-lora.safetensors:0.8" --steps 8 -o village.jpg
.\iw.exe generate -m wan2.2_t2v -p "Waves breaking on a rocky shore" --frames 33 -o coast.mp4
.\iw.exe generate -m wan2.2_i2v -p "Clouds drifting" -i input.png -o clouds.webp
.\iw.exe generate -m ref2va -p "A lighthouse in the wind" -i input.png -o coast.avif
.\iw.exe --root D:\models models
```

## Result and progress output

- `generate` prints one result JSON line per generated file to stdout. It usually includes `path`, `seed`, `seconds`, `pid`, plus engine resolution and cache reuse information.
- Progress is written to stderr, so use only stdout when parsing results.
- A one-shot `generate` run exits right after saving the result. The internal worker also exits after 10 minutes without requests. To keep the cache, use `--count`, `batch`, or `mcp`.
- Video encoding requires FFmpeg on PATH. MP4 is H.264 with AAC when possible, while animated WebP and AVIF are silent.

## batch (JSONL stdin)

Send request JSON lines on stdin to receive one response JSON line each. Request fields are `model`, `prompt`, `negative`, `input`, `mask`, `region` ([x,y,w,h]), `output`, `output_dir`, and `settings`; `settings` contains the `Settings` fields (`width`, `height`, `steps`, `cfg`, `strength`, `seed`, `sampler`, `scheduler`, `format`, `frames`, `fps`, `vram`, `tile`, `sage`, `batched_cfg`, `loras`, `upscale`, `upscale_scale`). `upscale` is an upscaler ID from `upscalers` and `upscale_scale` is the total scale (0 uses the model scale). `output` is the destination file and `output_dir` is the destination folder for auto-named files (do not set both). Unknown fields are errors. A single `clear` line releases the session's GPU worker memory. Request errors come back as `{"error": "..."}` and the session keeps running.

```json
{"model":"flux3-image","prompt":"A sunny harbour","settings":{"width":1024,"height":1024,"seed":123}}
{"model":"flux3-image","prompt":"Replace the boat with a canoe","input":"input.png","region":[10,20,400,300],"settings":{"format":"webp"}}
```

## MCP

`iw.exe mcp` runs a JSON-RPC 2.0 MCP server over stdio. The tools are `models`, `loras`, `upscalers`, `upscale`, `generate`, `release_memory`, `job_status`, and `job_cancel`. `upscale` takes `input`, `model` (upscaler ID), `scale`, `output`, `output_dir`, `format`, `vram`; `generate` accepts `upscale` and `upscale_scale` in `settings`. `generate` accepts the same arguments as batch JSON, including `output` (destination file) and `output_dir` (destination folder for auto-named files); without them it saves to the app's `output` folder, or to `--output-dir <path>` given when the server starts, and returns the path, seed, resolution, time, and whether cache was reused. Absolute paths are recommended for input and output paths. The model list and settings are read at server start, so restart the server after changing files or presets. `generate` and `upscale` accept `background: true` to return a `job_id` immediately; poll `job_status` for progress (`stage`, `done`, `total`) and the result path, and call `job_cancel` to stop a queued or running job. GPU work runs on one dedicated thread in request order, so read-only tools, `ping`, and `notifications/cancelled` stay responsive while a job runs; requests with `_meta.progressToken` also receive `notifications/progress`.

## Troubleshooting

- "누락된 파일" (missing file): check `missing` in `models` and put the required component (checkpoint, text encoder, VAE, tokenizer, etc.) in the model folder.
- CUDA/DLL errors: check `stable-diffusion.dll` and the CUDA 13 cuBLAS/cuBLASLt path (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64` or PATH).
- Model not found or two or more matches: use the full ID from `.\iw.exe models`.
- Out of memory: lower the resolution or frame count and enable `--tile`.
