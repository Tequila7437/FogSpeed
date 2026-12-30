"""Serve the frozen LTF steering network on a job-local Unix socket."""

import argparse
import hashlib
from multiprocessing.connection import Listener
from pathlib import Path
import os

import numpy as np

from ltf_client import install_stubs


def load_forward(navsim, weights):
    import torch

    install_stubs(navsim)
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.agents.transfuser.transfuser_model import TransfuserModel

    cfg = TransfuserConfig()
    cfg.latent = True
    model = TransfuserModel(cfg)
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    prefix = "_transfuser_model."
    tensors = {k[k.index(prefix) + len(prefix) :]: v for k, v in sd.items() if prefix in k}
    model.load_state_dict(tensors, strict=True)
    model = model.cuda().eval()
    if any(layer.training for layer in model.modules()):
        raise RuntimeError("The steering model must be frozen for inference")
    lidar = torch.zeros(1, 1, 256, 256).cuda()

    def forward(camera, status):
        with torch.no_grad():
            output = model(
                {
                    "camera_feature": torch.from_numpy(camera)[None].cuda(),
                    "lidar_feature": lidar,
                    "status_feature": torch.from_numpy(status)[None].cuda(),
                }
            )
        return output["trajectory"][0].float().cpu().numpy()

    return forward


def serve(address, forward):
    if Path(address).parent.stat().st_mode & 0o077:
        raise PermissionError("The socket directory must be private")
    count = 0
    with Listener(address, family="AF_UNIX") as server:
        print("STEERING_READY", flush=True)
        while True:
            with server.accept() as connection:
                image = connection.recv_bytes(3 * 256 * 1024 * 4)
                camera = np.frombuffer(image, np.float32).reshape(3, 256, 1024).copy()
                status = np.frombuffer(connection.recv_bytes(32), np.float32).reshape(8).copy()
                if not (0 <= camera.min() and camera.max() <= 1 and np.isfinite(status).all()):
                    raise ValueError("Unexpected model inputs")
                path = forward(camera, status)
                if count == 0:
                    if not np.array_equal(path, forward(camera, status)):
                        raise RuntimeError("The repeated path changed")
                    print(
                        "STEERING_CHECK",
                        camera.shape,
                        camera.min(),
                        camera.max(),
                        status,
                        path.shape,
                        path.min(),
                        path.max(),
                        flush=True,
                    )
                connection.send_bytes(path.tobytes())
                count += 1


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--navsim", required=True)
    options.add_argument("--weights", type=Path, required=True)
    args = options.parse_args()
    print("STEERING_WEIGHTS", hashlib.sha256(args.weights.read_bytes()).hexdigest(), flush=True)
    serve(os.environ["FOGSPEED_STEERING_SOCKET"], load_forward(args.navsim, args.weights))
