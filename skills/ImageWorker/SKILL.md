---
name: ImageWorker
description: Use iw.exe to generate or edit local images and video, inpaint, remove backgrounds, upscale, interpolate frames, merge videos, and cut clips.
---

# ImageWorker

Run PowerShell in the folder containing `iw.exe`. Use `.\iw.exe generate --help` to check flags. Quote paths containing spaces. Use local files. Read JSON from stdout and progress from stderr. Check `$LASTEXITCODE` and report the actual returned `path`.

## Choose a command

- To create or edit with a prompt, use `generate`. For several references or repeated requests, see **Batch**.
- To process an existing file without a prompt, skip to **File filters**.
- Use `--root "D:\models"` on each command to override the configured model folder. Run `.\iw.exe doctor` for missing runtime or model dependencies.

## Generate

Specify `-m / --model` and either `-p / --prompt` for text or `--prompt-file` for a UTF-8 `.txt` or `.md` file (up to 1 MiB). In batch JSON, use `prompt_file` instead of `prompt` for a file path. From `models`, choose an exact ID with an empty `missing` list, the desired `output` (image or video), and the needed mode in `inputs`. Check `model-details` for saved settings and defaults before overriding them.

```powershell
$models = .\iw.exe models | ConvertFrom-Json
$models | Where-Object { !$_.missing.Count } | Format-Table id, output, inputs
$model = ($models | Where-Object { !$_.missing.Count -and $_.output -eq 'image' -and 'text' -in $_.inputs } | Select-Object -First 1).id
.\iw.exe model-details "$model"
.\iw.exe generate -m "$model" -p "A lighthouse at dusk" --width 1024 --height 768 --seed 42 -o lighthouse.png
```

### What to pass as `-i / --input`

| Mode in `inputs` | Files and interpretation |
|---|---|
| `text` | Omit `-i`. Use a text-to-video model for video from a prompt alone. |
| `image` | `-i photo.png` supplies the image to edit. Describe the desired result in `-p`. |
| `image_mask` | `-i photo.png --mask mask.png`. White changes, black stays, gray blends. |
| `image_region` | `-i photo.png --region "80,40,320,200"`. Left, top, width, height in output pixels. Keep the rectangle inside the output. |
| `first_frame`, `video_first_frame` | Wan I2V needs `-i first.png` or `-i clip.mp4` to extract its first frame. Wan T2V takes neither. |
| `video_last_frame` | Use `-i clip.mp4 --video-last-frame` to continue from the final frame. Add `--count N` to feed each result into the next. For different prompts in batch, use `"input":"previous","video_last_frame":true` after a video job. |
| `first_last_frames`, `video_endpoints` | FL2VA and LTX accept `-i first.png --end-image last.png`, just the first image, or `-i clip.mp4` for both endpoints. |
| `references` | `-i person.png` supplies the first reference. Repeat `--ref` for additional files. REF2VA uses these for content, without fixing the endpoints. |
| `reference_video` | REF2VA accepts up to 12 mixed files, e.g. `-i scene.png --ref clip.mp4 --ref second.mp4 --ref voice.wav --ref ambience.mp3`. |

Inpainting requires exactly one of `--mask` and `--region` plus the source image. A video must be the only input file. Replace the example IDs below with compatible installed IDs.

```powershell
.\iw.exe generate -m "EDIT_ID" -p "Replace the sky with clouds" -i coast.png --mask sky.png -o clouds.png
.\iw.exe generate -m "I2V_ID" -p "Waves roll ashore" -i coast.png --frames 33 --fps 24 -o waves.mp4
```

### Generation options

| Option | Effect |
|---|---|
| `--negative "text"` | Features to avoid. Empty uses the default negative prompt. |
| `--width W --height H` | Use 64-4096 pixels per side, even for video. Image-to-image and endpoint inputs fit inside these bounds. Internal padding is cropped after generation. |
| `--strength 0.6` | Image-to-image denoising, greater than 0 through 1. Lower preserves more source detail. |
| `--steps N`, `--cfg N` | Sampling iterations (1-200) and prompt guidance (0-50). Start with model defaults. |
| `--sampler NAME`, `--scheduler NAME` | Sampling method and noise schedule. Use the model's current values unless a change is requested. |
| `--seed N`, `--count N` | Nonnegative seed for repeatability, -1 for random. Count 1-100 increments the seed per result. Omit `-o` for multiple results. |
| `--frames N --fps N` | Video length in frames (2-481) and playback rate (1-60). LTX 2.5 needs 8n+1 frames. Keep width x height x frames <= 512000000. |
| `--lora "name:0.8"` | Use a name from `.\iw.exe loras`. Repeat for multiple adapters. Weight defaults to 1, range -4 to 4. `--high-lora` targets Wan 2.2 high-noise only. |
| `--upscale ID --upscale-scale 2` | Upscale the generated image with an ID from `upscalers`. Scale 0 uses native size. |
| `--hires-fix` | SDXL or SD 1.5 second diffusion pass at 1.5x resolution. |
| `--vram N`, `--tile` | VRAM budget in GiB (0 automatic). Tile the VAE to save memory. |
| `--sage`, `--batched-cfg` | Enable Sage attention with Flash fallback, or batch guidance passes at higher VRAM cost. |

## File filters

Use `-i` for local input files. Replace `UPSCALER_ID` with an exact ID from the preceding list.

```powershell
.\iw.exe background-models
.\iw.exe remove-background -i photo.jpg -o cutout.png
.\iw.exe upscalers
.\iw.exe upscale -i photo.jpg -m "UPSCALER_ID" --scale 2 -o large.png
.\iw.exe merge -i first.mp4 second.mp4 -o joined.mp4
.\iw.exe cut -i joined.mp4 --start 1.5 --end 6 -o clip.mp4
.\iw.exe video-upscalers
.\iw.exe video-upscale -i clip.mp4 -o large.mp4
.\iw.exe video-interpolate -i clip.mp4 -o smooth.mp4
```

- Background removal keeps the source size and transparency. Omit `-m` for the Studio selection or pass an ID with `available: true`, e.g. `-m rmbg3-int8`. See `missing` for required files. Output must be PNG.
- Image upscaling requires `-m`. `--scale` sets the total factor up to 8 (0 or omitted uses native). Kandinsky ImageSR accepts 1, 2 or 4. `--vram` applies to diffusion upscalers.
- Merge follows input order. Cut uses start and end times in seconds. Both write a new MP4.
- Video upscaling preserves fps. Default Kandinsky VSR is fixed at 2x. Use `-m` from `video-upscalers` and `--scale` for per-frame alternatives. Interpolation uses the saved VFI settings (FILM 2× or GIMM 2×/60 fps) without model or scale options. Both support MP4, animated WebP, AVIF and GIF. Use MP4 to preserve audio. Set the output extension or use `--format` for automatic naming. Without either, the saved video format applies, defaulting to MP4.

## Output

Use `-o / --output` for a new file, `--output-dir` for automatic naming in a folder, or omit both for the configured folder. For generation, upscaling and interpolation, the extension selects the format and must match any explicit `--format`. Images support png, jpeg (.jpg), webp. Generated videos support mp4, webp, avif, gif.

## Batch

Pipe one JSON request per line to `batch` to reuse the worker. Put file paths at the top level and generation overrides under `settings`. REF2VA accepts 12 files total across `input` and `refs`. Number pictures and videos separately from 1. Embedded tracks precede standalone files in `<Audio N>` order. For FL2VA/LTX a single `refs` entry is the last frame. Read one result or error per line.

```powershell
'{"model":"pika_h3_flex_ref2va","prompt":"<Picture 1> walks through <Picture 2>","input":"person.png","refs":["scene.png"],"settings":{"seed":42}}' | .\iw.exe batch
```