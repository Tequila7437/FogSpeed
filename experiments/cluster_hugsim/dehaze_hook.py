import numpy as np

P = {"patch": 15, "omega": 0.95, "top_frac": 0.001, "gf_r": 60, "gf_eps": 0.001, "t0": 0.1}
T_MIN = 0.05
_T = {}


def _torch():
    if "torch" not in _T:
        import torch
        import torch.nn.functional as F

        _T["torch"], _T["F"] = (torch, F)
        _T["dev"] = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return (_T["torch"], _T["F"], _T["dev"])


def _min_filter(x, k):
    torch, F, _ = _torch()
    return -F.max_pool2d(-x[None, None], k, stride=1, padding=k // 2)[0, 0]


def _box(x, r):
    torch, F, _ = _torch()
    return F.avg_pool2d(x[None, None], 2 * r + 1, stride=1, padding=r, count_include_pad=False)[0, 0]


def _guided(I, p, r, eps):
    mI, mp = (_box(I, r), _box(p, r))
    cIp, cII = (_box(I * p, r), _box(I * I, r))
    a = (cIp - mI * mp) / (cII - mI * mI + eps)
    b = mp - a * mI
    return _box(a, r) * I + _box(b, r)


def dcp_tensor(I):
    torch, F, _ = _torch()
    dark = _min_filter(I.min(0)[0], P["patch"])
    n = max(1, int(dark.numel() * P["top_frac"]))
    idx = torch.topk(dark.flatten(), n).indices
    cand = I.reshape(3, -1)[:, idx]
    A = cand[:, cand.sum(0).argmax()].clamp(min=0.001)
    t = 1 - P["omega"] * _min_filter((I / A[:, None, None]).min(0)[0], P["patch"])
    gray = 0.299 * I[0] + 0.587 * I[1] + 0.114 * I[2]
    t = _guided(gray, t, P["gf_r"], P["gf_eps"]).clamp(min=P["t0"], max=1.0)
    return (((I - A[:, None, None]) / t[None] + A[:, None, None]).clamp(0, 1), A)


def oracle(rgb, depth, semantic, V, model):
    import fog_hook as FH

    d = depth.astype(np.float64)
    d = np.where(~np.isfinite(d) | (d <= 0), 400.0, d)
    if semantic is not None:
        d = np.where(semantic == 10, 400.0, d)
    t = np.maximum(np.exp(-(3.912 / V) * d)[..., None], T_MIN)
    I = (rgb.astype(np.float64) + 0.5) / 255.0
    if model == "S":
        J = (I - FH.AIR) / t + FH.AIR
    elif model == "L":
        A = FH.lin(FH.AIR)
        J = FH.enc(np.clip((FH.lin(I) - A) / t + A, 0, None))
    else:
        raise ValueError(model)
    return (np.clip(J, 0, 1) * 255 + 0.5).astype(np.uint8)


def apply(rgb, method, depth=None, semantic=None, V=None, model=None):
    if method == "none":
        return rgb
    if method == "oracle":
        return oracle(rgb, depth, semantic, V, model)
    if method != "dcp":
        raise ValueError(method)
    torch, F, dev = _torch()
    I = torch.from_numpy(np.array(rgb, copy=True)).to(dev).float().permute(2, 0, 1) / 255
    with torch.no_grad():
        J, _ = dcp_tensor(I)
    return (J * 255 + 0.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
