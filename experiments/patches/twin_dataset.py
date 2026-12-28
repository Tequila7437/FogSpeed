import copy
import hashlib
import os
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_KW = ("rain", "night", "wet", "dark")
CAMS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"]
CAM_IDX = torch.tensor([0, 1, 2], dtype=torch.int64)
_CALIB_PATH = ROOT / "configs" / "phys_weather_calib.json"
_CALIB = json.loads(_CALIB_PATH.read_text()) if _CALIB_PATH.exists() else None


def physical_weather(
    x: torch.Tensor, kind: str, rng: np.random.Generator, override: dict | None = None
) -> torch.Tensor:
    if override is not None:
        c = override
        jitter = 1.0
    else:
        assert _CALIB is not None, f"Missing calibration file {_CALIB_PATH}"
        c = _CALIB[kind]
        jitter = float(rng.uniform(0.9, 1.1))
    beta = c["beta"] * jitter
    airlight = c["airlight"]
    streak_amp = c.get("streak", 0.0)
    darken = c.get("darken", 1.0)
    gamma = c.get("gamma", 1.0)
    f = x.float() / 255.0
    _, _, h, w = f.shape
    if os.environ.get("TWIN_PHYS_LEGACY", "") == "1":
        depth = torch.linspace(0.25, 1.0, h, device=f.device).view(1, 1, h, 1)
    else:
        depth = torch.linspace(1.0, 0.25, h, device=f.device).view(1, 1, h, 1)
    t = torch.exp(-beta * depth)
    f = f * t + airlight * (1.0 - t)
    if kind == "rain" and streak_amp > 0:
        streak = torch.zeros(1, 1, h, w, device=f.device)
        n_drop = int(w * h * 0.0016)
        ys = torch.from_numpy(rng.integers(0, h - 24, n_drop))
        xs = torch.from_numpy(rng.integers(0, w, n_drop))
        length, slant = (int(rng.integers(12, 24)), int(rng.integers(-3, 4)))
        for k in range(length):
            yy = (ys + k).clamp(0, h - 1)
            xx = (xs + k * slant // max(length // 4, 1)).clamp(0, w - 1)
            streak[0, 0, yy, xx] = 1.0
        kern = torch.ones(1, 1, 5, 1, device=f.device) / 5.0
        streak = torch.nn.functional.conv2d(streak, kern, padding=(2, 0))
        f = (f + streak_amp * streak).clamp(0, 1)
    f = (f * darken).clamp(0, 1)
    if abs(gamma - 1.0) > 0.001:
        f = f.clamp(0.0001, 1.0) ** gamma
    return (f.clamp(0, 1) * 255).to(torch.uint8)


SFOG_AIRLIGHT = torch.tensor([0.81, 0.8, 0.83]).view(1, 3, 1, 1)
SFOG_VIS_RANGE = (40.0, 150.0)


def synthetic_fog(
    x: torch.Tensor, depth_m: torch.Tensor, vis: float, uniform: bool = False
) -> torch.Tensor:
    f = x.float() / 255.0
    t = torch.exp(-(3.912 / vis) * depth_m)
    if uniform:
        t = t.mean(dim=(1, 2, 3), keepdim=True).expand_as(t)
    a = SFOG_AIRLIGHT.to(f.device, f.dtype)
    return ((f * t + a * (1 - t)).clamp(0, 1) * 255).to(torch.uint8)


HYB_VIS_RANGE = (40.0, 400.0)
HYB_GAMMA_RANGE = (0.0, 1.4)


def hybrid_weather(x, depth_m, log_rho, airlight, vis, gamma):
    f = x.float() / 255.0
    beta = 3.912 / vis
    t = torch.exp(-beta * depth_m + gamma * log_rho).clamp(0.0, 1.0)
    a = airlight.to(f.device, f.dtype).view(1, 3, 1, 1)
    return ((f * t + a * (1 - t)).clamp(0, 1) * 255).to(torch.uint8)


class TwinPairDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        pairs_dir: str,
        mode: str,
        preprocess_fn,
        weathers=("rainy", "foggy"),
        nusc=None,
        dataroot=str(_ROOT / "data/nuscenes"),
    ):
        assert mode in (
            "adverse",
            "twin_anchor",
            "rand_clear_anchor",
            "replay",
            "input_kd",
            "clear_only",
            "phys_aug",
        )
        self.mode = mode
        self._rng = np.random.default_rng(0)
        self.pairs = ROOT / pairs_dir
        self.pre = preprocess_fn
        self.meta = json.loads((self.pairs / "metadata.json").read_text())
        n_scenes = len({v["scene"] for k, v in self.meta.items() if not k.startswith("__")})
        self.n_scenes = n_scenes
        cache_f = self.pairs / "ego_cache.pt"
        if cache_f.exists():
            cache = torch.load(cache_f, weights_only=False)
            assert len(cache["ego"]) == n_scenes, (
                f"Ego cache contains {len(cache['ego'])} scenes but the metadata lists {n_scenes}"
            )
            self.scene_names = cache["scene_names"]
            self.ego = cache["ego"]
        else:
            if nusc is None:
                from nuscenes.nuscenes import NuScenes

                nusc = NuScenes(version="v1.0-trainval", dataroot=dataroot, verbose=False)
            by_name = {s["name"]: s for s in nusc.scene}
            self.scene_names = [self.meta[f"{si:02d}00_0.jpg"]["scene"] for si in range(n_scenes)]
            self.scenes = [by_name[n] for n in self.scene_names]
            for s in self.scenes:
                assert not any((k in s["description"].lower() for k in EXCLUDE_KW)), (
                    f"Training scene includes an excluded weather term: {s['name']}"
                )
            self.ego = []
            from nusc_common import ego_traj_interp

            for si, sc in enumerate(self.scenes):
                t0 = nusc.get("sample", sc["first_sample_token"])["timestamp"] + 3000000
                hist_t = t0 + (np.arange(-15, 1) * 100000).astype(np.int64)
                fut_t = t0 + (np.arange(1, 65) * 100000).astype(np.int64)
                hp, hr = ego_traj_interp(nusc, sc, hist_t)
                fp, fr = ego_traj_interp(nusc, sc, fut_t)
                r0i = hr[-1].inv()
                p0 = hp[-1].copy()
                img_t = t0 + (np.array([-3, -2, -1, 0]) * 100000).astype(np.int64)
                abs_ts = np.stack([img_t] * 3)
                self.ego.append(
                    {
                        "clip_id": sc["name"],
                        "t0_us": int(t0),
                        "ego_history_xyz": torch.from_numpy(r0i.apply(hp - p0)).float()[None],
                        "ego_history_rot": torch.from_numpy((r0i * hr).as_matrix()).float()[None],
                        "ego_future_xyz": torch.from_numpy(r0i.apply(fp - p0)).float()[None],
                        "ego_future_rot": torch.from_numpy((r0i * fr).as_matrix()).float()[None],
                        "absolute_timestamps": torch.from_numpy(abs_ts.astype(np.int64)),
                        "relative_timestamps": torch.from_numpy(
                            ((abs_ts - abs_ts.min()) * 1e-06).astype(np.float32)
                        ),
                    }
                )
        for si, name in enumerate(self.scene_names):
            key = f"{si:02d}00_0.jpg"
            assert self.meta[key]["scene"] == name, f"Scene mismatch at pair {si}"
            assert abs(self.meta[key]["t0_us"] - self.ego[si]["t0_us"]) < 1000, f"Timestamp mismatch at pair {si}"
        es = json.loads((ROOT / "configs" / "eval_sets.json").read_text())
        frozen = set(es["nusc_clear_eval"]) | set(es["nusc_rain_eval"]) | set(es["nusc_night_eval"])
        leak = set(self.scene_names) & frozen
        assert not leak, f"Training includes reserved evaluation scenes: {sorted(leak)[:5]}"
        if mode == "replay":
            self.items = []
            for si in range(len(self.scene_names)):
                for w in weathers:
                    self.items.append((si, w))
                    self.items.append((si, "clear"))
        elif mode == "clear_only":
            self.items = [(si, "clear") for si in range(len(self.scene_names)) for _ in weathers]
        elif mode == "phys_aug":
            self.items = [
                (si, f"phys_{('rain' if w == 'rainy' else 'fog')}")
                for si in range(len(self.scene_names))
                for w in weathers
            ]
        else:
            self.items = [(si, w) for si in range(len(self.scene_names)) for w in weathers]

    def __len__(self):
        return len(self.items)

    def _frames(self, cond: str, si: int) -> torch.Tensor:
        synth = cond.startswith(("sfog", "sveil"))
        hyb = cond.startswith("hyb")
        read_cond = "clear" if cond.startswith("phys_") or synth or hyb else cond
        imgs = []
        for ci in range(3):
            for fi in range(4):
                p = self.pairs / read_cond / f"{si:02d}{ci}{fi}_0.jpg"
                imgs.append(torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1))
        x = torch.stack(imgs)
        if cond.startswith("phys_"):
            x = physical_weather(x, cond.split("_", 1)[1], self._rng)
        elif synth:
            x = synthetic_fog(
                x, self._depth(si, x.shape[-2:]), self._vis(cond, si), uniform=cond.startswith("sveil")
            )
        elif hyb:
            vis, gamma = self._hyb_params(cond, si)
            rho, A = self._rho(si, x.shape[-2:])
            x = hybrid_weather(x, self._depth(si, x.shape[-2:]), rho, A, vis, gamma)
        return x.view(3, 4, *x.shape[1:])

    def _depth(self, si: int, hw=None) -> torch.Tensor:
        sub = "depth_half" if (self.pairs / "depth_half").is_dir() else "depth_m"
        ds = []
        for ci in range(3):
            for fi in range(4):
                p = self.pairs / sub / f"{si:02d}{ci}{fi}_0.png"
                ds.append(torch.from_numpy(np.array(Image.open(p), dtype=np.float32) / 100.0))
        d = torch.stack(ds).unsqueeze(1)
        if hw is not None and d.shape[-2:] != hw:
            d = torch.nn.functional.interpolate(d, size=hw, mode="bilinear", align_corners=False)
        return d

    def _rho(self, si: int, hw):
        if not hasattr(self, "_rho_meta"):
            import json as _json

            f = self.pairs / "rho_foggy_beta.json"
            assert f.exists(), f"Missing cached fog parameters at {f}"
            self._rho_meta = _json.loads(f.read_text())
        rs, As = ([], [])
        for ci in range(3):
            for fi in range(4):
                nm = f"{si:02d}{ci}{fi}_0.jpg"
                q = np.asarray(
                    Image.open(self.pairs / "rho_foggy" / nm.replace(".jpg", ".png")), dtype=np.float32
                )
                rs.append(torch.from_numpy(q / 255.0 * 4.0 - 2.0).permute(2, 0, 1))
                As.append(self._rho_meta[nm]["airlight"])
        r = torch.stack(rs)
        if r.shape[-2:] != hw:
            r = torch.nn.functional.interpolate(r, size=hw, mode="bilinear", align_corners=False)
        return (r, torch.tensor(np.mean(As, axis=0), dtype=torch.float32))

    def _hyb_params(self, cond: str, si: int):
        import re

        m = re.search("_v(\\d+)", cond)
        g = re.search("_g(\\d+)", cond)
        if m and g:
            return (float(m.group(1)), float(g.group(1)) / 100.0)
        h = hashlib.blake2b(f"{cond}:{si}".encode(), digest_size=16).digest()
        u1 = int.from_bytes(h[:8], "big") % 10**6 / (10**6 - 1)
        u2 = int.from_bytes(h[8:], "big") % 10**6 / (10**6 - 1)
        lo, hi = HYB_VIS_RANGE
        vis = float(np.exp(np.log(lo) + u1 * (np.log(hi) - np.log(lo))))
        gl, gh = HYB_GAMMA_RANGE
        return (vis, float(gl + u2 * (gh - gl)))

    def _vis(self, cond: str, si: int) -> float:
        tail = cond.split("_v")[-1] if "_v" in cond else ""
        if tail.isdigit():
            return float(tail)
        lo, hi = SFOG_VIS_RANGE
        h = hashlib.blake2b(f"{cond}:{si}".encode(), digest_size=8).digest()
        u = int.from_bytes(h, "big") % 10**6 / (10**6 - 1)
        return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))

    def _raw(self, si: int, cond: str) -> dict:
        d = {k: v.clone() if torch.is_tensor(v) else v for k, v in self.ego[si].items()}
        d["image_frames"] = self._frames(cond, si)
        d["camera_indices"] = CAM_IDX.clone()
        return d

    def _rand_offset(self, si):
        return si * 7919 % max(1, self.n_scenes - 1)

    def _full_sample(self, si: int, cond: str) -> dict:
        raw = self._raw(si, cond)
        raw["tokenized_data"] = self.pre(data=raw)
        return raw

    def __getitem__(self, idx: int) -> dict:
        si, cond = self.items[idx]
        sample = self._full_sample(si, cond)
        sample["__cond__"] = cond
        if self.mode == "twin_anchor" and cond != "clear":
            sample["__anchor__"] = self._full_sample(si, "clear")
        elif self.mode == "rand_clear_anchor" and cond != "clear":
            other = (si + 1 + self._rand_offset(si)) % self.n_scenes
            sample["__anchor__"] = self._full_sample(other, "clear")
        elif self.mode == "input_kd" and cond != "clear":
            sample["__anchor__"] = copy.deepcopy(
                {k: v for k, v in sample.items() if not k.startswith("__")}
            )
        return sample


def make_twin_collate(base_collate):

    def collate(batch):
        anchors = [b.pop("__anchor__", None) for b in batch]
        conds = [b.pop("__cond__") for b in batch]
        out = base_collate(batch)
        if any((a is not None for a in anchors)):
            assert all((a is not None for a in anchors)), "Missing anchor inputs for some samples in the same batch"
            out["anchor_batch"] = base_collate(anchors)
        out["__conds__"] = conds
        return out

    return collate
