"""Real local Enhance worker smoke/benchmark. No downloads; fixtures are generated here."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import threading
import time
import zlib


def fixture(path, RGB):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind+data))
    data = b"".join(b"\0" + bytes(RGB) * 256 for _ in range(256))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", type=Path, default=Path("dist"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--cuda", help="CUDA 13 runtime directory (defaults to the selected toolkit)")
    ap.add_argument("--tokens", type=int, default=320)
    ap.add_argument("--greedy", action="store_true", help="compare cache on/off without sampler randomness")
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--cancel", action="store_true", help="cancel a warm rewrite and verify the next one succeeds")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--log", type=Path)
    opts = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    dist = opts.dist.resolve()
    prompts = (root/"src/enhance.rs").read_text(encoding="utf-8")
    system = re.search(r'pub const ENHANCE_SYSTEM_PROMPT: &str = r#"(.*?)"#;', prompts, re.S)[1]
    if not opts.cuda:
        script = Path(__file__).resolve().parents[1] / "cuda-toolkit.ps1"
        toolkit = subprocess.check_output(["powershell.exe", "-NoProfile", "-File", str(script), "-PrintRoot"], text=True)
        opts.cuda = str(Path(toolkit.strip()) / "bin/x64")
    env = {**os.environ, "PATH": opts.cuda + os.pathsep + os.environ["PATH"], "IMAGEWORKER_LANG":"en"}
    base = dict(llm_path=str(opts.model.resolve()), tokenizer=str(dist/"tokenizer_qwen3.5.json"),
                vram=0, prompt="A lighthouse at blue hour on the coast.", system=system, max_tokens=opts.tokens,
                temperature=0 if opts.greedy else 0.7, top_k=64, top_p=0.95, min_p=0.05, repetition_penalty=1., seed=42)
    with tempfile.TemporaryDirectory(prefix="iw-enhance-test-") as tmp, \
         open(opts.log or os.devnull, "wb") as stderr, \
         subprocess.Popen([str(dist/"iw.exe"), "worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=stderr, env=env, encoding="utf-8", errors="replace", bufsize=1) as p:
        def send(job, expect_error=None):
            start = time.perf_counter()
            print(json.dumps({"text_generation": job}), file=p.stdin, flush=True)
            for line in p.stdout:
                if "@text " in line:
                    reply = json.loads(line.split("@text ", 1)[1])
                    reply["wall_s"] = round(time.perf_counter()-start, 3)
                    print(json.dumps(reply, ensure_ascii=True), flush=True)
                    if expect_error:
                        assert expect_error(reply), reply
                        return ""
                    if not reply.get("text","").strip():
                        raise RuntimeError(reply)
                    return reply["text"]
            raise RuntimeError(f"worker closed unexpectedly: {p.poll()}")
        try:
            for _ in range(opts.repeat):
                send(base)
            if opts.vision:
                path = Path(tmp)/"reference.png"  # same path and prompt, different pixels
                for color, expected in [((255,0,0),"red"), ((0,0,255),"blue")]:
                    fixture(path, color)
                    text = send(dict(base, images=[str(path)], prompt="Name the single dominant color in this image.",
                                     temperature=0, max_tokens=12, system="Answer with only one English color word."))
                    assert expected in text.lower(), text
                green = Path(tmp)/"other.png"
                fixture(green, (0,255,0))
                for order, expected in [([green,path], "blue"), ([path,green], "green")]:
                    text = send(dict(base, images=list(map(str, order)), prompt="What color is Picture 2?",
                                     temperature=0, max_tokens=10, system="Answer with only one English color word."))
                    assert expected in text.lower(), text
                send(dict(base,images=[str(Path(tmp)/"missing.png")]),
                     lambda r:"missing.png" in r.get("error","") and "text" not in r)
            if opts.cancel:
                def cancel():
                    print('{"cancel":true}', file=p.stdin, flush=True)
                timer = threading.Timer(0.5, cancel)
                timer.start()
                try:
                    send(dict(base,max_tokens=320),lambda r:r.get("cancelled") is True and "text" not in r)
                finally:
                    timer.join()
                send(dict(base,max_tokens=8))
        finally:
            p.stdin.close()


if __name__ == "__main__":
    main()
