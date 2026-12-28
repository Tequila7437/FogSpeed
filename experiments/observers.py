"""Prepare the nuScenes camera triplets and train the two chamber observers."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

BASE = Path(__file__).resolve().parent
CONFIG = BASE / "configs"
DATA = BASE / "data"
SCENES = ("v2", "v3a", "v3b", "v3c", "v3d")
CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
CHECKPOINT = DATA / "Alpamayo-1.5-10B-A1-format"
SCRIPTS = BASE / "scripts"


def pools():
    groups = {key: [] for key in SCENES}
    with (CONFIG / "observer_scenes.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            names = groups[row["pool"]]
            if int(row["index"]) != len(names):
                raise ValueError("Keep the within-pool order used for sampling visibility")
            names.append(row["scene"])
    excluded = json.loads((CONFIG / "eval_sets.json").read_text())
    train = set().union(*groups.values())
    if len(train) != 500 or any(len(g) != 100 for g in groups.values()):
        raise ValueError("Expected five disjoint pools of 100 scenes each")
    if train.intersection(set().union(*excluded.values())):
        raise ValueError("An excluded nuScenes scene appears in the training set")
    return groups


def extract(nusc, scenes, folder):
    """Use the nearest image to each 10 Hz tick. Resolve ties in capture order."""
    mapping = {}
    by_name = {s["name"]: s for s in nusc.scene}
    clear = folder / "clear"
    links = folder / "_seg/images"
    clear.mkdir(parents=True, exist_ok=True)
    links.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(scenes):
        scene = by_name[name]
        sample = nusc.get("sample", scene["first_sample_token"])
        t0 = sample["timestamp"] + 3_000_000
        for ci, cam in enumerate(CAMERAS):
            token = sample["data"][cam]
            frames = []
            while token:
                sd = nusc.get("sample_data", token)
                frames.append((sd["timestamp"], token))
                if sd["timestamp"] >= t0:
                    break
                token = sd["next"]
            for fi in range(4):
                t = t0 + (fi - 3) * 100_000
                _, token = min(frames, key=lambda item: abs(item[0] - t))
                src = Path(nusc.get_sample_data_path(token)).resolve()
                filename = f"{i:02d}{ci}{fi}_0.jpg"
                for target in [clear / filename, links / filename]:
                    if not target.is_symlink() and not target.exists():
                        target.symlink_to(src)
                    if target.resolve(strict=True) != src:
                        raise FileExistsError(target)
                mapping[filename] = dict(scene=name, cam=cam, frame_idx=fi, t0_us=t0, src=src.name)
    return mapping


def check_pool(folder, scenes):
    meta = json.loads((folder / "metadata.json").read_text())
    for i, name in enumerate(scenes):
        for ci in range(3):
            for fi in range(4):
                key = f"{i:02d}{ci}{fi}_0.jpg"
                if meta[key]["scene"] != name:
                    raise ValueError(f"Unexpected scene for {key} in {folder.name}")
                for image in [
                    folder / "clear" / key,
                    folder / "depth_half" / key.replace(".jpg", ".png"),
                ]:
                    if not image.is_file() or image.stat().st_size == 0:
                        raise FileNotFoundError(image)


def prepare(pool, scenes):
    from nuscenes.nuscenes import NuScenes

    folder = DATA / ("twin_pairs_" + pool)
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(DATA / "nuscenes"), verbose=False)
    meta = extract(nusc, scenes, folder)
    del nusc
    file = folder / "metadata.json"
    if file.exists():
        previous = json.loads(file.read_text())
        for key, row in meta.items():
            if previous[key]["scene"] != row["scene"] or Path(previous[key]["src"]).name != row["src"]:
                raise FileExistsError(file)
    else:
        with file.open("x") as f:
            json.dump(meta, f, indent=2)
    run_script("w1_wedit_gen_masks.py", folder / "_seg/images")
    env = dict(
        os.environ, WR_PAIRS=str(folder), WR_SAVE_DEPTH="1", WR_ONLY_MISSING="1", WR_DEPTH_ONLY="1"
    )
    for threshold in (500, 50):
        missing = [k for k in meta if not (folder / "depth_m" / k.replace(".jpg", ".png")).is_file()]
        if not missing:
            break
        run_script("wR_synth_fog.py", "40,80,150", "1200", env=dict(env, WR_MIN_PTS=str(threshold)))
    run_script("wR_shrink_depth.py", folder.name)
    check_pool(folder, scenes)
    print(f"{pool} · {len(scenes)} scenes · {len(meta)} colour/depth pairs verified")


def run_script(script, *args, env=None):
    subprocess.run([sys.executable, SCRIPTS / script, *args], cwd=BASE, env=env, check=True)


def paths(variant, seed):
    folder = BASE / "outputs" / "observers" / f"{variant}_{seed}"
    return folder, folder / "final/lora_only.pt"


def training(variant, seed):
    output, _ = paths(variant, seed)
    script = "train_twin_dense.py" if variant == "ftd" else "train_twin.py"
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=1",
        str(BASE / "patches" / script),
        "--mode",
        "adverse",
        "--seed",
        str(seed),
        "--pairs-dir",
        ",".join("data/twin_pairs_" + p for p in SCENES),
        "--weathers",
        "sfog,sfogb",
        "--lora-rank",
        "16",
        "--max-steps",
        "450",
        "--lr",
        "0.0001",
        "--output",
        str(output),
    ]


def merge(variant, seed):
    output, adapter = paths(variant, seed)
    dst = output / "inference"
    if dst.exists():
        raise FileExistsError(dst)
    run_script(
        "merge_lora_statedict_wo.py",
        "--lora-pt",
        adapter,
        "--base-dir",
        CHECKPOINT,
        "--output",
        dst,
        "--rank",
        "16",
        "--alpha",
        "32",
    )
    file = dst / "config.json"
    cfg = json.loads(file.read_text().replace("alpamayo_r1.", "alpamayo1_5."))
    cfg.update(model_type="alpamayo1_5", architectures=["Alpamayo1_5"])
    file.write_text(json.dumps(cfg, indent=2))
    print(dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train", "merge"])
    parser.add_argument("key", help="Pool for preparation, ft or ftd for training and merging")
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    parser.add_argument("--execute", action="store_true", help="Run the selected stage")
    args = parser.parse_args()
    groups = pools()
    if args.stage == "prepare":
        if args.key not in groups:
            parser.error("Choose a pool from " + ", ".join(groups))
        print(f"Pool {args.key} · 100 scenes · 3 cameras · 4 frames")
        if args.execute:
            prepare(args.key, groups[args.key])
        return
    if args.key not in {"ft", "ftd"}:
        parser.error("Choose ft or ftd")
    output, adapter = paths(args.key, args.seed)
    if args.stage == "merge":
        print(f"{adapter} → {output / 'inference'}")
        if args.execute:
            merge(args.key, args.seed)
        return
    cmd = training(args.key, args.seed)
    visibility = "10,150" if args.key == "ftd" else "40,150"
    print(f"SFOG_VIS_RANGE={visibility} {shlex.join(cmd)}")
    if args.execute:
        if adapter.exists():
            raise FileExistsError(adapter)
        for name, scenes in groups.items():
            check_pool(DATA / ("twin_pairs_" + name), scenes)
        env = dict(os.environ, SFOG_VIS_RANGE=visibility, TOKENIZERS_PARALLELISM="false")
        subprocess.run(cmd, cwd=BASE, env=env, check=True)


if __name__ == "__main__":
    main()
