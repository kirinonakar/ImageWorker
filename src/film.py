"""Streaming FILM 2x worker. stdout carries progress, stderr carries diagnostics."""
import hashlib
import json
import subprocess as sp
import sys
import ctypes
import msvcrt
from fractions import Fraction

flags = getattr(sp, "CREATE_NO_WINDOW", 0)
source, target, weights = sys.argv[1:]
pipe = ctypes.c_void_p(msvcrt.get_osfhandle(0))


def check_stop():
    # The parent closes stdin on cancellation or shutdown.
    if not ctypes.windll.kernel32.PeekNamedPipe(pipe, None, 0, None, None, None):
        raise SystemExit(2)


def probe():
    data = json.loads(sp.check_output([
        "ffprobe", "-v", "error", "-select_streams", "V:0", "-show_streams",
        "-of", "json", source], creationflags=flags))
    if not data["streams"]:
        raise ValueError("No video stream")
    stream = data["streams"][0]
    w, h = stream["width"], stream["height"]
    for entry in stream.get("side_data_list", []):
        if abs(entry.get("rotation", 0)) % 180 == 90:
            w, h = h, w
    rate = stream["avg_frame_rate"]
    fps = Fraction(stream["r_frame_rate"] if rate in ("0/0", "0/1") else rate)
    if fps <= 0:
        raise ValueError("Invalid frame rate")
    return w, h, fps, int(stream.get("nb_frames") or 0)


def process():
    w, h, fps, total = probe()
    with open(weights, "rb") as file:
        digest = hashlib.sha256(file.read()).hexdigest()
        if digest != "10aadc0d25ad586e3af7dd7703f75ec1186fbfe2e11c0d219d30ecfe2db10aa3":
            raise ValueError("Unexpected FILM checkpoint. Use film_net_fp32.pt from ComfyUI VFI")
        check_stop()
        import torch
        file.seek(0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = torch.jit.load(file, map_location="cpu").eval().to(device)

    dt = torch.full((1, 1), 0.5, device=device)
    pw, ph = -w % 64, -h % 64
    x, y = pw // 2, ph // 2

    def tensor(raw):
        frame = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(h, w, 3)
        frame = frame.permute(2, 0, 1)[None].to(device, torch.float32) / 255
        return torch.nn.functional.pad(frame, (x, pw-x, y, ph-y))

    common = ["ffmpeg", "-nostdin", "-v", "error", "-xerror"]
    decode = common + ["-i", source, "-map", "0:V:0", "-fps_mode", "passthrough",
                       "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    encode = common + ["-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                       "-framerate", str(2*fps), "-i", "pipe:0", "-i", source,
                       "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k",
                       "-c:v", "libx264", "-crf", "17", "-pix_fmt",
                       "yuv444p" if (w | h) % 2 else "yuv420p", "-movflags", "+faststart",
                       "-f", "mp4", target]
    check_stop()
    with torch.inference_mode(), sp.Popen(decode, stdout=sp.PIPE, creationflags=flags) as reader, \
            sp.Popen(encode, stdin=sp.PIPE, creationflags=flags) as writer:
        try:
            previous = None
            count = 0
            while True:
                check_stop()
                raw = reader.stdout.read(w*h*3)
                if not raw:
                    break
                current = tensor(raw)
                if previous is not None:
                    mid = model(previous, current, dt)[0, :, y:y+h, x:x+w]
                    rgb = mid.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0)
                    writer.stdin.write(rgb.cpu().numpy().tobytes())
                writer.stdin.write(raw)
                previous, last = current, raw
                count += 1
                if count == 1 or count % 5 == 0 or count == total:
                    print("film", count, total, flush=True)
            if reader.wait() or count < 2:
                raise ValueError("FILM requires at least two decodable frames")
            # Hold the last frame for its full duration at double the frame rate.
            writer.stdin.write(last)
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("FFmpeg encoding failed")
        finally:
            for child in (reader, writer):
                if child.poll() is None:
                    child.kill()



process()
