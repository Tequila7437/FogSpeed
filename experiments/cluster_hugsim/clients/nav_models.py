"""DrivoR adapter for the released NAVSIM checkpoint."""

import hashlib
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch


WEIGHTS = {
    "drivor": (
        "drivor_Nav1_25epochs.pth",
        "e1a678f201e4f1ab93d117caad42782cd7ead293bdced2b5f80212bc92426ae3",
    ),
}
CAMS = ("CAM_FRONT", "CAM_BACK", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")


def checkpoint(policy, root):
    name, digest = WEIGHTS[policy]
    p = Path(root) / name
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"Wrong checkpoint for {policy}")
    data = torch.load(p, map_location="cpu", weights_only=True)
    sd = data["state_dict"]
    prefix = "agent._drivor_model."
    assert all(k.startswith(prefix) for k in sd)
    print(policy, name, digest, "epoch", data["epoch"], "keys", len(sd), flush=True)
    return {k.removeprefix(prefix): v for k, v in sd.items()}


def build(policy, navsim, weights, device):
    root = Path(navsim).resolve()
    cfg = root / "navsim/planning/script/config/common/agent"
    state = checkpoint(policy, weights)
    if policy == "drivor":
        import logging
        import types
        import timm

        sys.path.insert(0, str(root))
        log = types.ModuleType("pylogger")
        log.get_pylogger = logging.getLogger
        sys.modules["navsim.agents.drivoR.utils.pylogger"] = log
        from navsim.agents.drivoR.drivor_model import DrivoRModel

        config = OmegaConf.load(cfg / "drivoR.yaml").config
        assert config.image_backbone.focus_front_cam is False and not config.full_history_status
        assert (config.ref_num, config.proposal_num, config.tf_d_model) == (4, 64, 256)
        assert [c for c in config if c.startswith("cam_") and config[c]] == [
            "cam_f0",
            "cam_l0",
            "cam_r0",
            "cam_b0",
        ]
        assert not config.lidar_pc and list(config.image_size) == [1148, 672]
        create = timm.create_model

        def architecture(name, **kwargs):
            kwargs.pop("pretrained_cfg_overlay", None)
            kwargs["pretrained"] = False
            return create(name, **kwargs)

        # The full policy checkpoint contains the backbone and adapters.
        with patch.object(timm, "create_model", architecture):
            model = DrivoRModel(config)
    else:
        raise ValueError(policy)
    report = model.load_state_dict(state, strict=True)
    assert not report.unexpected_keys and not report.missing_keys
    model.requires_grad_(False).eval()
    assert not any(m.training for m in model.modules())
    assert not any(p.requires_grad for p in model.parameters())
    print(
        "Strict restore",
        len(state),
        "keys, frozen",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    return model.to(device), config


def camera_feature(rgb, policy):
    names = CAMS
    for name in names:
        if rgb[name].ndim != 3 or rgb[name].shape[-1] != 3 or rgb[name].dtype != np.uint8:
            raise ValueError(name)
    if policy == "drivor":
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        images = []
        for c in names:
            a = Image.fromarray(rgb[c]).resize((1148, 672))
            x = (np.asarray(a, dtype=np.float32) / 255.0 - mean) / std
            images.append(torch.from_numpy(x).permute(2, 0, 1))
        return torch.stack(images)
    raise ValueError(policy)


def features(cam, st, policy, device):
    status = torch.from_numpy(np.asarray(st, np.float32)).reshape(1, 8)
    image = cam[None].to(device)
    if policy == "drivor":
        # The current pose in the current rear-axle frame is the origin.
        state = torch.cat((torch.zeros((1, 3)), status[:, 4:], status[:, :4]), dim=-1)
        return {"image": image, "ego_status": state[:, None].to(device)}
    raise ValueError(policy)


@torch.inference_mode()
def predict(model, policy, cam, st, device):
    pred = model(features(cam, st, policy, device))["trajectory"][0]
    assert pred.shape == (8, 3) and torch.isfinite(pred).all()
    return pred.float().cpu().numpy()
