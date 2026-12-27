---
name: ImageWorker CLI
description: Use the ImageWorker iw.exe CLI to list models and run image generation, image editing (region/mask), video rendering, and batch JSON requests.
---

# ImageWorker CLI (iw.exe)

- Settings and default output folder: `IMAGEWORKER_HOME` if set, else `settings.json` and `output\` beside the executable
- Each one-shot run is a separate session; concurrent runs may load models more than once.

## Subcommands

```powershell
.\iw.exe models               # model IDs, missing files, defaults, settings JSON
.\iw.exe loras                # relative LoRA names
.\iw.exe upscalers            # upscaler IDs (ESRGAN, MoSR, Kandinsky ImageSR)
.\iw.exe defaults <model>     # effective settings JSON
.\iw.exe generate [options]   # generate / edit / render video
.\iw.exe upscale -i in.png -m <upscaler> --scale 2 -o out.png
.\iw.exe batch                # JSONL requests on stdin, keeps the worker alive
```

`--root <path>` and `--output-dir <path>` apply to any subcommand for that run only. `worker` is hidden (internal).

`-m/--model` takes a full ID from `models` or a unique substring; family names also match, but two or more matches error, so check IDs with `.\iw.exe models` first. Family detection uses the name or folder layout, so renaming files can change it.

## generate options

| Option | Description |
|---|---|
| `-m, --model <id>` | Model ID or unique substring (required) |
| `-p, --prompt <text>` | Prompt (required; whitespace-only errors) |
| `--negative <text>` | Empty means `worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, extra limbs, mutated` |
| `-i, --input <path>` | Input image (edit / I2V / reference) |
| `--end-image <path>` | Last frame for Pika/MiniMax-H3 FL2VA or LTX 2.5; set the first frame with `--input`. Batch/MCP: `"input":"first.png","refs":["last.png"]`. REF2VA inputs are references, not endpoints. |
| `--mask <path>` | White changes, black keeps, gray blends proportionally |
| `--region x,y,w,h` | Edit rectangle in output coordinates (within output bounds) |
| `-o, --output <path>` | Output file; an existing file is an error |
| `--width`, `--height` | Final dimensions, 64–4096. LTX 2.5 with its spatial ×2 model accepts even sizes; without it, use multiples of 32. Other models require multiples of 16. |
| `--steps` | 1–200 |
| `--cfg` | 0–50 |
| `--strength` | (0, 1] |
| `--seed` | -1 (random) or higher; +1 per image with `--count` |
| `--format` | Images `png`/`jpeg`/`webp`; video `mp4`/`webp`/`avif` |
| `--frames`, `--fps` | Video only: frames 2–481, fps 1–60 |
| `--vram` | -32–128 GiB; 0 = auto |
| `--sampler`, `--scheduler` | Non-empty; `auto` = engine choice |
| `--tile` | VAE tiling |
| `--sage` | Blackwell NVFP4 diffusion attention; reduced scratch on long sequences. Not always faster than Flash; results may differ. |
| `--batched-cfg` | Merged CFG; more VRAM |
| `--lora <name[:weight]>` | Repeatable; names from `loras`; weight -4–4 |
| `--high-lora <name[:weight]>` | Wan 2.2 high-noise only |
| `--count <n>` | 1–100; with `-o` only 1 allowed |
| `--upscale <id>` | Upscaler ID from `upscalers`, applied to the result image |
| `--upscale-scale <n>` | Total scale (default 2); 0 = model scale once |

### Upscaling

- `upscalers` lists `upscale_models`, `upscalers`, `esrgan` (ESRGAN/RRDBNet, MoSR) plus Kandinsky ImageSR in `diffusion_models`; unsupported architectures (DAT, SwinIR, HAT …) are omitted and fail if passed directly.
- `--upscale`/`--upscale-scale` are image-only and run after the mask/region blend.
- `iw.exe upscale`: `-i/--input`, `-m/--model` (upscaler ID), `--scale`, `-o/--output`, `--format`, `--vram`. RealESRGAN is fixed 4×: `2` = one 4× pass + Lanczos resize, `0` = native scale.
- Kandinsky ImageSR allowed scales 0 (2×), 1, 2, 4.

### Output rules

- No `-o` → output folder as `iw_<yyyyMMdd>_<hhmmss>.<format>` (local time; standalone upscale adds `-up`); taken names get `_01`, `_02` …
- No `--format` → the `-o` extension decides (`.jpg` = `jpeg`); a mismatch between `--format` and the extension is an error.

### Editing and video rules

- `--mask` and `--region` are mutually exclusive, need `-i/--input`, image models only.
- Models named `inpaint` always require a mask or region.
- Wan 2.2: `i2v` requires `-i`; `t2v` forbids `-i`.
- Defaults: `.\iw.exe defaults <model>`. Default format: `png` (images), `mp4` (video).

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

## Result output

- `generate` prints one result JSON line per file to stdout (`path`, `seed`, `seconds`, `pid`, resolution, cache reuse); progress goes to stderr, so parse stdout only.
- A one-shot run exits after saving; the internal worker exits after 10 idle minutes — use `--count` or `batch` to keep the cache.

## batch (JSONL stdin)

One request JSON line in, one response JSON line out. Fields: `model`, `prompt`, `negative`, `input`, `mask`, `region` ([x,y,w,h]), `output`, `output_dir`, `settings` (the `Settings` fields: `width`, `height`, `steps`, `cfg`, `strength`, `seed`, `sampler`, `scheduler`, `format`, `frames`, `fps`, `vram`, `tile`, `sage`, `batched_cfg`, `loras`, `upscale`, `upscale_scale`). `output` = destination file, `output_dir` = folder for auto-named files (not both). Unknown fields error. `clear` releases GPU worker memory. Errors return `{"error": "..."}` and the session continues.

```json
{"model":"flux3-image","prompt":"A sunny harbour","settings":{"width":1024,"height":1024,"seed":123}}
{"model":"flux3-image","prompt":"Replace the boat with a canoe","input":"input.png","region":[10,20,400,300],"settings":{"format":"webp"}}
```

## Troubleshooting

- Model not found or two or more matches: use the full ID from `.\iw.exe models`.
- Out of memory: lower resolution or frames and enable `--tile`.
