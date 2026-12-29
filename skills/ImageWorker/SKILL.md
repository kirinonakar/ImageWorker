---
name: ImageWorker CLI
description: Generate, edit, inpaint and upscale local images or generate, upscale and interpolate video with iw.exe.
---

# ImageWorker CLI

Run from the folder containing `iw.exe`. Use local paths and replace placeholders with installed IDs.

1. Run `.\iw.exe models`. Select an `id` with `missing: []` and matching `output` and `inputs`. Use `.\iw.exe model-details <id>` for defaults and current settings.
2. Override only what the task needs. See `.\iw.exe generate --help` for flags. Use `--root <folder>` to override the model folder per command.
3. Read JSON from stdout and progress from stderr. Omit `-o` for automatic naming or specify a new file for a single result.

```powershell
.\iw.exe generate -m <id> -p "A lighthouse at dawn" --width 1024 --height 1024
.\iw.exe generate -m <id> -p "A wooden pier" -i coast.png --mask mask.png -o pier.webp
.\iw.exe upscale -i photo.png -m <upscaler-id> --scale 2 -o large.png
```

## Images

- Edit with `-i`. For local edits add `--mask` (white edits, black keeps) or `--region "x,y,w,h"` in output pixels. Inpaint requires one. Lower `--strength` preserves more detail.
- Use `loras` for `--lora "name:0.8"` and `upscalers` for `upscale -m` or `generate --upscale`. Scale 0 uses native size.
- Use multiples of 16 for dimensions. On GPU memory errors try `--tile`, smaller dimensions or fewer frames.

## Video

- Wan I2V requires `-i`. Omit it for Wan T2V. FL2VA and LTX accept `-i first.png --end-image last.png` or a clip for both endpoints.
- LTX 2.5 needs 8n+1 frames and dimensions divisible by 32 (even with spatial x2). Keep width × height × frames ≤ 512000000.
- Use `.\iw.exe video-upscale -i clip.mp4 -o large.mp4` for 2× resolution. Choose alternatives with `video-upscalers` and `-m`. Use `.\iw.exe video-interpolate -i clip.mp4 -o smooth.mp4` for 2× fps.

## Batch

Pipe JSON lines to `.\iw.exe batch` to reuse the worker. Read one result or error per line. REF2VA accepts up to nine images in input-then-refs order.

```jsonl
{"model":"<id>","prompt":"A yellow sailboat","input":"coast.png","settings":{"strength":0.8,"seed":99}}
{"model":"pika_h3_flex_ref2va","prompt":"<Picture 1> walks through <Picture 2>","input":"person.png","refs":["scene.png"]}
```
