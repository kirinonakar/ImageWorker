"""Run from repository root with CUDA 13 and cuDNN 9 on PATH. Requires numpy and Pillow."""

import ctypes as c
import json, os, sys, time, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

# Use new processes to isolate CUDA plans, model caches and environment flags.
if "--worker" not in sys.argv:
    for mode in ("0", "1"):
        env = dict(os.environ, IW_VAE_CUDNN=mode, IW_VAE_TRACE="1")
        if mode == "0" and "IW_BASELINE_BIN" in env:
            env["IW_BIN"] = env["IW_BASELINE_BIN"]
        result = subprocess.run(
            [sys.executable, *sys.argv, "--worker"],
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
        )
        print("GGML" if mode == "0" else "cuDNN", result.stdout, flush=True)
        if result.returncode:
            sys.exit(result.stderr)
        hits = [
            line
            for line in result.stderr.splitlines()
            if "VAE " in line and "D OK " in line
        ]
        print("cuDNN plans", len(hits), flush=True)
        expected = "3D" if int(sys.argv[4]) > 1 else "2D"
        if mode == "1" and not any(expected + " OK " in line for line in hits):
            sys.exit(f"No {expected} cuDNN execution detected. " + result.stderr)
    sys.exit(0)

family, width, height, frames, repeats = sys.argv[1:6]
width, height, frames, repeats = map(int, (width, height, frames, repeats))
work = Path("verification/vae")
work.mkdir(exist_ok=True, parents=True)
root = Path(
    json.loads(Path("dist/settings.json").read_text(encoding="utf-8-sig"))["root"]
)
model = (
    root
    / "vae"
    / dict(
        flux="ae.safetensors",
        sdxl="sdxl_vae.safetensors",
        wan2="wan_2.1_vae.safetensors",
        ltxav="ltx-2.5-video-vae-conv-bf16.safetensors",
    )[family]
)
dll = c.CDLL(
    str(Path(os.getenv("IW_BIN", "target/release"), "stable-diffusion.dll").resolve()),
    winmode=8,
)
P, S, I, L = c.c_void_p, c.c_char_p, c.c_int, c.c_size_t


def bind(name, ret, *args):
    f = getattr(dll, "sd_" + name)
    f.restype, f.argtypes = ret, args
    return f


class Input(c.Structure):
    _fields_ = [("name", S), ("kind", I), ("data", P), ("size", L)]


ctx = bind("dgl_ctx_create", P)()
create = bind("tensor_create", P, I, L, P, P, L)
run = bind("dgl_run", I, P, S, P, L, P)
get = bind("dgl_result_tensor", P, P, S)
rank = bind("tensor_rank", L, P)
dim = bind("tensor_dim", c.c_int64, P, L)
data = bind("tensor_data", P, P)
release = bind("dgl_result_free", None, P)


def measure(a, expr, count):
    a = np.ascontiguousarray(a, dtype=np.float32)
    shape = np.array(a.shape[::-1], dtype=np.int64)
    tensor = create(4, a.ndim, shape.ctypes.data, a.ctypes.data, a.nbytes)
    arg = Input(b"x", 0, tensor, 0)
    extra = ", conv_scale = 0.03125" if family == "sdxl" else ""
    source = f'''fn main(x) {{
    vae = load_vae("{model.as_posix()}", family = "{family}"{extra})
    y = {expr}
    return {{out = y}}
}}'''.encode()
    times = []
    for i in range(count + 1):
        result = P()
        t = time.perf_counter()
        if run(ctx, source, c.byref(arg), 1, c.byref(result)):
            raise RuntimeError(bind("dgl_error", S)().decode())
        times.append(round(1000 * (time.perf_counter() - t), 3))
        out = get(result, b"out")
        assert out
        if i == count:
            dims = tuple(dim(out, j) for j in reversed(range(rank(out))))
            y = np.ctypeslib.as_array(
                c.cast(data(out), c.POINTER(c.c_float)), shape=dims
            ).copy()
            assert np.isfinite(y).all()
        release(result)
    bind("tensor_free", None, P)(tensor)
    return y, times


img = (
    np.asarray(
        Image.open("screenshot.png").convert("RGB").resize((width, height)), np.float32
    ).transpose(2, 0, 1)
    / 255
)
if frames > 1:
    img = np.stack([np.roll(img, i * 3, axis=2) for i in range(frames)], axis=1)
prefix = work / f"{family}-{width}-{height}-{frames}"
baseline = os.getenv("IW_VAE_CUDNN") == "0"
z, enc = measure(
    img[None],
    'vae_encode(vae, x, rng = make_rng("cuda", seed = 42), posterior = "mode")',
    repeats,
)


def decode(x, n):
    return measure(x, 'vae_decode(vae, x, dtype = "f32")', n)


if baseline:
    np.save(str(prefix) + "-z.npy", z)
ref = np.load(str(prefix) + "-z.npy") if not baseline else z
y, dec = decode(ref, repeats)
assert y.shape == img[None].shape
assert y.std() > 0.001, "flat output"
print(
    "RESULT",
    family,
    z.shape,
    y.shape,
    enc,
    dec,
    np.median(enc[1:]),
    np.median(dec[1:]),
    flush=True,
)
if baseline:
    np.save(str(prefix) + "-y.npy", y)
else:
    original = np.load(str(prefix) + "-y.npy")
    print("latent relative L2", np.linalg.norm(z - ref) / np.linalg.norm(ref))
    for name, pixels in [("decode", y), ("roundtrip", decode(z, 1)[0])]:
        assert pixels.shape == original.shape and pixels.std() > 0.001
        diff = np.clip(pixels, 0, 1) - np.clip(original, 0, 1)
        print(
            name,
            "PSNR",
            -10 * np.log10(np.mean(diff**2)) if diff.any() else float("inf"),
            "MAE255",
            np.mean(abs(diff)) * 255,
            "p99",
            np.percentile(abs(diff), 99) * 255,
            "max",
            abs(diff).max() * 255,
            "temporal",
            np.mean(abs(np.diff(diff, axis=2))) * 255 if frames > 1 else "-",
        )
bind("dgl_ctx_free", None, P)(ctx)
