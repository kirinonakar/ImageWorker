---
name: ImageWorker CLI
description: Use local ImageWorker (iw.exe) to generate, edit, inpaint or upscale images, render, upscale or interpolate video, and batch requests.
---

# ImageWorker CLI

Run from the folder containing `iw.exe`. Use local files. Replace sample model names with installed IDs.

1. Run `.\iw.exe models`. Choose a matching family with `missing: []`. Use the full ID if a substring is ambiguous. To override the model folder, pass `--root D:\models` on each command.
2. Start with a nonblank prompt and only the overrides needed. `.\iw.exe defaults <id>` shows built-in defaults. Saved presets take precedence, then explicit options.
3. Read `path` and `seed` from each stdout JSON line. Progress goes to stderr. Without `-o`, files get unique names in the configured folder (override with `--output-dir`).

```powershell
.\iw.exe generate -m z_image_turbo -p "A lighthouse at dawn" --width 1024 --height 1024
.\iw.exe generate -m juggernaut -p "A yellow sailboat" -i coast.png --region "150,300,680,500" --strength 0.8 -o edit.png
.\iw.exe generate -m sdxl-inpaint -p "A wooden pier" -i coast.png --mask mask.png -o pier.webp
```

## Image controls

- For a full edit add `-i input.png`. For a local edit add one of `--mask` (white edits, black keeps, gray blends) or `--region "x,y,w,h"` (inside output bounds). Inpaint models require one. Set both dimensions when coordinates must match.
- Width and height are 64–4096 pixels, multiples of 16 except LTX below. `--strength` is (0,1], lower preserves more. `--steps` 1–200, `--cfg` 0–50. Blank `--negative` uses the default negative prompt.
- `--seed -1` randomizes. A fixed seed increments per image with `--count` (1–100). Use `-o` only for a single new file. Its extension sets the format unless `--format` is given and matches (png/jpeg/webp, jpg means jpeg).
- Use names from `.\iw.exe loras`. Repeat `--lora "name.safetensors:0.8"` as needed (weight -4 to 4). `--high-lora` is for Wan 2.2 high-noise only.
- `--hires-fix` adds a 1.5x pass for SDXL/SD 1.5. To enlarge a finished image, choose an ID from `.\iw.exe upscalers` and add `--upscale <id> --upscale-scale 2` or run `.\iw.exe upscale -i in.png -m <id> --scale 2 -o large.png`. Scale 0 uses native size. Kandinsky ImageSR accepts 0, 1, 2 or 4.
- On GPU memory errors try `--tile`, smaller dimensions or fewer frames. See `.\iw.exe generate --help` for advanced flags.

## Video

Use `generate` with a video model and mp4/webp/avif. Set `--frames` 2–481 and `--fps` 1–60 as needed. Width × height × frames must be ≤ 512000000.

- Wan 2.2 I2V requires `-i`. T2V forbids it.
- Pika/MiniMax-H3 FL2VA and LTX 2.5 take `-i first.png` and optional `--end-image last.png`. LTX requires 8n+1 frames (e.g. 33) and dimensions divisible by 32, or even with spatial x2.
- REF2VA uses `-i` as a reference. For multiple references use batch.

For a finished video, use the dedicated filters rather than image `upscale` or `generate`:

```powershell
.\iw.exe video-upscale -i clip.mp4 -o clip-2x.mp4
.\iw.exe video-upscalers
.\iw.exe video-upscale -i clip.mp4 -m <ID> --scale 2 -o clip-esrgan.mp4
.\iw.exe video-interpolate -i clip.mp4 -o clip-smooth.mp4
```

Kandinsky VSR (default) doubles width and height. ESRGAN/SRVGG/MoSR video models use `-m`/MCP `model` and `--scale`/`scale` (0 = native), available IDs from `video-upscalers`/`video_upscalers`. FILM doubles average fps. Both need the local filter weights, FFmpeg and ffprobe. Output is a new MP4 (first audio track retained as AAC).

For MCP, use `models` to choose a compatible model and `model_details` with its `model` ID for settings. Video `generate` returns a `job_id` by default. Pass that ID directly as `input` to `video_upscale`, then pass the returned ID to `video_interpolate` without waiting between calls. Both filters also accept an absolute video path. With a path, request `background:true` for long clips. Keep the session open and poll only the last job with `job_status` using its `job_id` and `wait_seconds:20` if the client timeout allows. Read `result.path` when done or use `job_cancel` to stop a job.

## Batch

Pipe one JSON object per line to `.\iw.exe batch` to reuse the worker. Use top-level paths and put generation options under `settings` with snake_case keys. Use either `output` or `output_dir`. Read one JSON result or error per line. Send `clear` to release memory.

```jsonl
{"model":"juggernaut","prompt":"A yellow sailboat","input":"coast.png","region":[150,300,680,500],"settings":{"strength":0.8,"seed":99}}
{"model":"pika_h3_flex_ref2va","prompt":"The person in <Picture 1> walks through <Picture 2>","input":"person.png","refs":["scene.png"]}
```

REF2VA accepts up to 9 images in input-then-refs order. For FL2VA or LTX, use `"input":"first.png","refs":["last.png"]`.
