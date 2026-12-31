"""Check the native reference operation against one Lanczos pass plus edge padding.
Run from the repository root with NumPy and the built CUDA DLL on PATH.
"""
import ctypes as c
import os
from pathlib import Path

import numpy as np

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


def evaluate(image, expression):
    image = np.ascontiguousarray(image, dtype=np.float32)
    shape = np.array(image.shape[::-1], dtype=np.int64)
    tensor = create(4, image.ndim, shape.ctypes.data, image.ctypes.data, image.nbytes)
    arg = Input(b"x", 0, tensor, 0)
    source = f"""fn main(x) {{
    y = {expression}
    return {{out = y}}
}}""".encode()
    result = P()
    try:
        if run(ctx, source, c.byref(arg), 1, c.byref(result)):
            raise RuntimeError(bind("dgl_error", S)().decode())
        out = get(result, b"out")
        dims = tuple(dim(out, j) for j in reversed(range(rank(out))))
        return np.ctypeslib.as_array(
            c.cast(data(out), c.POINTER(c.c_float)), shape=dims
        ).copy()
    finally:
        if result:
            release(result)
        bind("tensor_free", None, P)(tensor)


rng = np.random.default_rng(42)
for shape, w, h, grid in [
    ((1, 3, 29, 41), 41, 29, 16),
    ((1, 3, 1556, 2068), 517, 389, 32),
    ((1, 3, 19, 13), 39, 57, 32),
    ((1, 3, 2, 27, 45), 30, 18, 32),
    ((1, 3, 32, 64), 64, 32, 32),
]:
    src = rng.random(shape, dtype=np.float32)
    actual = evaluate(src, f"image::fit_reference(x, width = {w}, height = {h}, grid = {grid})")
    content = src if shape[-2:] == (h, w) else evaluate(
        src, f'tensor::interpolate(x, size = [{w}, {h}], mode = "lanczos", antialias = true)'
    )
    pad = [(0, 0)] * (len(shape) - 2)
    for side in (h, w):
        extra = -side % grid
        pad.append((extra // 2, extra - extra // 2))
    np.testing.assert_array_equal(actual, np.pad(content, pad, mode="edge"))
    print(shape, "->", (w, h), "->", actual.shape)
bind("dgl_ctx_free", None, P)(ctx)
