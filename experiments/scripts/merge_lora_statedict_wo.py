import argparse
import json
import shutil
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="Input")
    ap.add_argument("--output", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--alpha", type=int, required=True)
    ap.add_argument("--base-dir", default=None, help="Base dir")
    ap.add_argument("--lora-pt", default=None, help="Lora pt")
    ap.add_argument("--interp", type=float, default=1.0, help="Interp")
    args = ap.parse_args()
    dst = Path(args.output)
    dst.mkdir(parents=True, exist_ok=True)
    assert 0.0 <= args.interp <= 1.0, "The interpolation coefficient must be between 0 and 1"
    scale = args.interp * args.alpha / args.rank
    if args.lora_pt:
        assert args.base_dir, "Set --base-dir when using --lora-pt"
        pack = torch.load(args.lora_pt, map_location="cpu", weights_only=True)
        assert pack.get("rank") == args.rank and pack.get("alpha") == args.alpha, (
            f"The rank and alpha saved in lora_only.pt ({pack.get('rank')}/{pack.get('alpha')}) differ from the command-line settings"
        )
        tensors = dict(pack["lora_state_dict"])
        src = Path(args.base_dir)
    else:
        assert args.input, "Specify --input or --lora-pt"
        src = Path(args.input)
        index = json.loads((src / "model.safetensors.index.json").read_text())
        weight_map = index["weight_map"]
        tensors: dict[str, torch.Tensor] = {}
        for shard in sorted(set(weight_map.values())):
            tensors.update(load_file(str(src / shard)))
    base_tensors: dict[str, torch.Tensor] = {}
    if args.base_dir:
        bsrc = Path(args.base_dir)
        b_index = json.loads((bsrc / "model.safetensors.index.json").read_text())
        for shard in sorted(set(b_index["weight_map"].values())):
            base_tensors.update(load_file(str(bsrc / shard)))
        print(f"Base model keys {len(base_tensors)} | training checkpoint keys {len(tensors)}")
    if args.lora_pt:
        assert base_tensors, "Loading --lora-pt requires base model tensors"
        seeded = 0
        for ka in [k for k in tensors if ".lora_A." in k]:
            kw = ka.split(".lora_A.")[0] + ".weight"
            assert kw in base_tensors, f"Missing LoRA target weight {kw} in the base model"
            tensors[kw] = base_tensors[kw].clone()
            seeded += 1
        print(f"Loaded {seeded} target weights from the base model for the adapter merge")
    lora_a = {k for k in tensors if ".lora_A." in k}
    merged, dropped = (0, 0)
    for ka in sorted(lora_a):
        kb = ka.replace(".lora_A.", ".lora_B.")
        kw = ka.split(".lora_A.")[0] + ".weight"
        if kw not in tensors and ka.split(".lora_A.")[0] + ".base_layer.weight" in tensors:
            kw = ka.split(".lora_A.")[0] + ".base_layer.weight"
        if kb not in tensors or kw not in tensors:
            dropped += 1
            print(f"Skipping an unmatched pair of LoRA keys at {ka}")
            continue
        a, b, w = (tensors[ka].float(), tensors[kb].float(), tensors[kw])
        assert a.shape[0] == args.rank and b.shape[1] == args.rank, (
            f"Rank mismatch for {ka} with A{tuple(a.shape)} and B{tuple(b.shape)}, expected --rank {args.rank}"
        )
        tensors[kw] = (w.float() + scale * (b @ a)).to(w.dtype)
        merged += 1
    if dropped:
        raise RuntimeError(f"Cannot merge {dropped} unmatched pairs of LoRA keys without losing adaptations")
    mts = [k for k in tensors if "modules_to_save" in k]
    if mts:
        raise RuntimeError(f"Found unsupported modules_to_save keys starting with {mts[:3]}")
    for k in [k for k in tensors if ".lora_A." in k or ".lora_B." in k]:
        del tensors[k]
    assert not any((".lora_" in k or "modules_to_save" in k for k in tensors)), "Adapter keys remain after the merge"
    renames = {
        k: k.replace(".base_layer.weight", ".weight") for k in tensors if ".base_layer.weight" in k
    }
    for old, new in renames.items():
        tensors[new] = tensors.pop(old)
    print(f"Merged {merged} LoRA pairs at scale {scale}, skipped {dropped} unmatched pairs, retained {len(tensors)} keys")
    if base_tensors:
        overlaid = 0
        for k, v in tensors.items():
            base_tensors[k] = v
            overlaid += 1
        tensors = base_tensors
        print(f"Replaced {overlaid} keys in the base model, leaving {len(tensors)} keys")
    out_file = "model.safetensors"
    save_file(tensors, str(dst / out_file), metadata={"format": "pt"})
    new_index = {
        "metadata": {"total_size": sum((t.numel() * t.element_size() for t in tensors.values()))},
        "weight_map": {k: out_file for k in tensors},
    }
    (dst / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=1))
    for aux in src.glob("*.json"):
        if aux.name != "model.safetensors.index.json":
            shutil.copy(aux, dst / aux.name)
    print(f"Saved {dst}")


if __name__ == "__main__":
    main()
