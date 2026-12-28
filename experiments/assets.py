"""List, verify or prepare external HUGSIM assets for a selection of jobs."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
import zipfile

if __package__:
    from . import run
else:
    import run

DOWNLOADS = run.WORK / "downloads"


def manifest():
    with (run.CONF / "assets.csv").open(newline="") as f:
        items = list(csv.DictReader(f))
    by_path = {r["path"]: r for r in items}
    if len(items) != len(by_path):
        raise ValueError("Repeated asset path")
    return by_path


def requested(task, key=None):
    """Return only the external archives, car and policy weights for this selection."""
    rows = manifest()
    paths = set()
    if task == "all":
        return rows
    if task == "record":
        if key not in ("ltf", "uniad"):
            raise ValueError("Select a recording policy, ltf or uniad")
        jobs = (job for _, job in run.recordings() if Path(job["output"]).name.startswith(key + "_"))
    elif task == "drive":
        jobs = (job for rid, job in run.evaluation() if int(rid) == int(key))
    else:
        raise ValueError(task)
    for job in jobs:
        files = job["files"]
        scenario = files["scenario"]
        street = scenario["scene_name"]
        paths.add(f"scenes/{run.dataset(street)}/{street}.zip")
        for lead in scenario["plan_list"]:
            for name in ("gs.pth", "wlh.json"):
                paths.add(f"3DRealCar/{lead[5]}/{name}")
        client = files["client"]
        if "command" in client:
            if "ltf" in Path(client["command"][2]).name:
                paths.add("ltf/ltf_seed_0.ckpt")
            else:
                paths.add("ckpts/uniad_base_e2e.pth")
    if not paths:
        raise ValueError("No matching job")
    return {p: rows[p] for p in sorted(paths)}


def verify(path, row):
    if not path.is_file() or path.stat().st_size != int(row["bytes"]):
        raise OSError(f"Missing file or unexpected size for {path}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != row["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")


def download(row):
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=row["repository"],
            repo_type=row["type"],
            filename=row["path"],
            revision=row["revision"],
            local_dir=str(DOWNLOADS),
        )
    )


def unpack(archive, destination):
    """Accept archives with either a scene folder or a dataset/scene prefix."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as temp, zipfile.ZipFile(archive) as z:
        root = Path(temp)
        for entry in z.infolist():
            rel = PurePosixPath(entry.filename)
            if rel.is_absolute() or ".." in rel.parts or "\\" in entry.filename:
                raise ValueError("Unsafe member path")
            if entry.is_dir():
                continue
            file = root / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            with z.open(entry) as src, file.open("xb") as out:
                shutil.copyfileobj(src, out)
        candidates = [p.parent for p in root.rglob("scene.pth") if p.parent.name == destination.name]
        if len(candidates) != 1:
            raise ValueError(f"Expected one {destination.name} directory in {archive}")
        folder = candidates[0]
        for name in ("cfg.yaml", "ground_param.pkl", "scene.pth"):
            if not (folder / name).is_file():
                raise FileNotFoundError(name)
        folder.rename(destination)


def ltf_weights(source, destination):
    import torch

    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    if len(state) != 669 or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError("Expected 669 LTF state entries")
    if not any("_transfuser_model." in k for k in state):
        raise ValueError("Missing LTF key prefix")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        part = Path(tmp) / destination.name
        torch.save(state, part)
        destination.hardlink_to(part)


def prepare(path, row):
    rel = Path(row["path"])
    if rel.suffix == ".zip":
        target = run.DATA / "scenes_unz" / rel.parent.name / rel.stem
    elif rel.suffix == ".ckpt":
        target = run.LTF
    elif rel.name == "uniad_base_e2e.pth":
        target = run.UNI
    else:
        target = run.DATA / rel
    if target.exists() or target.is_symlink():
        print("Already present, leaving in place", target)
        return
    if rel.suffix == ".zip":
        unpack(path, target)
    elif rel.suffix == ".ckpt":
        ltf_weights(path, target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(path.resolve())
    print("Prepared", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=["drive", "record", "all"])
    parser.add_argument("key", nargs="?", help="Drive ID or recording policy")
    parser.add_argument(
        "--fetch", action="store_true", help="Download the listed files from Hugging Face"
    )
    parser.add_argument("--verify", action="store_true", help="Check local downloads using SHA-256")
    parser.add_argument(
        "--prepare", action="store_true", help="Verify and prepare inputs under FOGSPEED_HOME"
    )
    opts = parser.parse_args()
    if (opts.scope == "all") != (opts.key is None):
        parser.error("Use drive ID, record POLICY or all")
    if opts.scope == "drive" and not opts.key.isdigit():
        parser.error("Drive IDs are numeric")
    selected = requested(opts.scope, opts.key)
    total = sum(int(r["bytes"]) for r in selected.values()) / 1e9
    print(f"{len(selected)} source files · {total:.3f} GB before extraction")
    for name, row in selected.items():
        print(f"{row['repository']} · {name}", flush=True)
        path = download(row) if opts.fetch else DOWNLOADS / name
        if opts.fetch or opts.verify or opts.prepare:
            verify(path, row)
        if opts.prepare:
            prepare(path, row)


if __name__ == "__main__":
    main()
