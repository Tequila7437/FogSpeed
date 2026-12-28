import json
from pathlib import Path
import numpy as np
from PIL import Image


def load_table(root):
    return json.load(open(Path(root) / "table.json"))


def mean_image(root, rec, max_frames=0):
    root = Path(root)
    cache = (
        root / "means" / (rec.replace("/", "__") + (f"_n{max_frames}" if max_frames else "") + ".npy")
    )
    if cache.exists():
        return np.load(cache).astype(np.float64)
    files = sorted((root / "frames" / rec / "rgb").glob("*.jpg"))
    if max_frames:
        files = [
            files[i]
            for i in np.linspace(0, len(files) - 1, min(max_frames, len(files))).round().astype(int)
        ]
    acc = None
    for f in files:
        x = np.asarray(Image.open(f).convert("RGB"), np.float64)
        acc = x if acc is None else acc + x
    m = acc / len(files)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, m.astype(np.float32))
    return m
