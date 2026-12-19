"""Clip-level augmentation (same random parameters for every frame of a clip). numpy/cv2 only."""
import cv2
import numpy as np


def augment_clip(arr, rng):
    """arr: uint8 (T,H,W,3) RGB -> uint8 (T,H,W,3)."""
    T, H, W, _ = arr.shape
    if rng.random() < 0.5:
        arr = arr[:, :, ::-1]
    s = rng.uniform(0.85, 1.0)
    ch, cw = int(H * s), int(W * s)
    y, x = int(rng.integers(0, H - ch + 1)), int(rng.integers(0, W - cw + 1))
    arr = arr[:, y:y + ch, x:x + cw]
    out = np.empty((T, H, W, 3), np.uint8)
    for t in range(T):
        out[t] = cv2.resize(arr[t], (W, H), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.3:                                   # down/up-scaling blur (resolution change)
        f = rng.uniform(0.4, 0.8)
        sm = (max(8, int(W * f)), max(8, int(H * f)))
        for t in range(T):
            out[t] = cv2.resize(cv2.resize(out[t], sm, interpolation=cv2.INTER_AREA), (W, H),
                                interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.3:                                   # JPEG compression artefacts
        q = int(rng.integers(30, 90))
        for t in range(T):
            bgr = cv2.cvtColor(out[t], cv2.COLOR_RGB2BGR)
            ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
            if not ok:
                raise RuntimeError("JPEG augmentation failed")
            out[t] = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if rng.random() < 0.5:                                   # brightness / contrast
        a, b = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
        out = np.clip(out.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out)
