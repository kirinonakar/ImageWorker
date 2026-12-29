"""Benchmark the native background worker with Alpha Matting low-resolution training ZIPs.

Pass the model root, input_training_lowres.zip and gt_training_lowres.zip.
Run with CUDA/cuDNN on PATH. Requires Pillow and NumPy only for evaluation.
"""
import csv
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

MODELS = {
    "Fp8": "RMBG-3.0-fp8.safetensors",
    "Int8": "rmbg3_int8_convrot.safetensors",
    "Nvfp4": "RMBG-3.0-nvfp4.safetensors",
}


def evaluate(output, gt):
    with Image.open(output) as image:
        a = np.asarray(image.getchannel("A"), dtype=np.float32) / 255
    assert a.shape == gt.shape
    error = np.abs(a - gt)
    soft = (gt > 0) & (gt < 1)
    p, q = a >= 0.5, gt >= 0.5
    return [error.mean(), error[soft].mean() if soft.any() else np.nan,
            (p & q).sum() / (p | q).sum()]


def main(root, inputs, masks):
    exe = Path(__file__).resolve().parents[1] / "dist/ImageWorker.exe"
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "image", "cold", "seconds", "mae", "soft_mae", "iou"])
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(inputs) as images, zipfile.ZipFile(masks) as gt:
        source = Path(tmp) / "input.png"
        output = Path(tmp) / "output.png"
        names = sorted(images.namelist())
        for model, file in MODELS.items():
            with subprocess.Popen([exe, "--background-worker"], stdin=-1, stdout=-1,
                                  text=True, encoding="utf8") as worker:
                # Cold run, then the same complete sequence on each warm model.
                for index, name in enumerate([names[0], *names]):
                    source.write_bytes(images.read(name))
                    with gt.open(name) as stream:
                        target = np.asarray(Image.open(stream).convert("L"), dtype=np.float32) / 255
                    job = dict(input=str(source), output=str(output), path=str(Path(root) / "RMBG" / file),
                               model=model, from_result=False, replace_input=False)
                    start = time.perf_counter()
                    print(json.dumps(job), file=worker.stdin, flush=True)
                    for line in worker.stdout:
                        if "@result " in line:
                            result = json.loads(line.split("@result ", 1)[1])
                            if "error" in result:
                                raise RuntimeError(result["error"])
                            break
                    else:
                        raise RuntimeError("Background worker exited")
                    seconds = time.perf_counter() - start
                    writer.writerow([model, name, int(index == 0), seconds, *evaluate(output, target)])
                    sys.stdout.flush()
                    output.unlink()


if __name__ == "__main__":
    main(*sys.argv[1:])
