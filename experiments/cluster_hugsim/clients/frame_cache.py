"""Memoize a deterministic observer on byte-identical image packets."""

import hashlib
import json
from pathlib import Path


class FrameCache:
    def __init__(self, path, questions, front, version):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.front = front
        self.cameras = ("CAM_FRONT",) if front else ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
        spec = [self.cameras, list(questions), version]
        self.base = hashlib.sha256(json.dumps(spec, ensure_ascii=True).encode())
        self.refs, self.new = {}, {}
        for source in sorted(self.path.glob("*.json")):
            for key, rec in json.loads(source.read_text()).items():
                if key in self.refs and self.refs[key] != rec:
                    raise ValueError("Conflicting observer scores on the same pixels")
                self.refs[key] = rec

    def fingerprint(self, rgb):
        obj = self.base.copy()
        for name in self.cameras:
            a = rgb[name]
            assert a.ndim == 3 and a.shape[2] == 3 and str(a.dtype) == "uint8"
            obj.update(str(a.shape).encode())
            obj.update(a.tobytes(order="C"))
        return obj.hexdigest()

    def answer(self, obs, k, query):
        key = self.fingerprint(obs["rgb"])
        if key in self.refs:
            return dict(self.refs[key], fingerprint=key, cache=True)
        result = query(obs, k)
        rec = dict(q=result["q"], shape=result["shape"])
        self.refs[key] = self.new[key] = rec
        return dict(rec, fingerprint=key, cache=False)

    def save(self, name):
        if self.new:
            dest = self.path / (name + ".json")
            tmp = dest.with_suffix(".part")
            tmp.write_text(json.dumps(self.new, allow_nan=False))
            tmp.replace(dest)
