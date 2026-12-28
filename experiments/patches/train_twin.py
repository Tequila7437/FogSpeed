import argparse
import functools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "patches"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        required=True,
        choices=[
            "adverse",
            "twin_anchor",
            "rand_clear_anchor",
            "replay",
            "input_kd",
            "clear_only",
            "phys_aug",
        ],
    )
    ap.add_argument("--kd-lambda", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--pairs-dir", default="data/twin_pairs_v2")
    ap.add_argument("--weathers", default="rainy,foggy", help="Weathers")
    ap.add_argument("--output", required=True)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reg-mode", default="none", choices=["none", "l2sp", "ewc"], help="Reg mode")
    ap.add_argument("--reg-coef", type=float, default=0.0)
    ap.add_argument("--fisher-pt", default=None, help="Fisher pt")
    ap.add_argument(
        "--kd-target",
        default="clear_teacher",
        choices=["clear_teacher", "cf_inv", "pair_cons"],
        help="Kd target",
    )
    args = ap.parse_args()
    from omegaconf import OmegaConf
    import torch
    from alpamayo.processor.qwen_processor import (
        collate_fn_from_model_config,
        get_preprocess_data_fn_from_model_config,
    )
    from alpamayo1_5_sft.trainer import TrainingArguments
    from lora_model import from_alpamayo_checkpoint_lora
    from twin_dataset import TwinPairDataset, make_twin_collate
    from twin_anchor_trainer import TwinAnchorTrainer

    ckpt = str(ROOT / "data" / "Alpamayo-1.5-10B-A1-format")
    cfg = OmegaConf.create(json.load(open(f"{ckpt}/config.json")))
    model = from_alpamayo_checkpoint_lora(
        checkpoint_path=ckpt,
        vlm_name_or_path=cfg.vlm_name_or_path,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        override_min_pixels=102400,
        override_max_pixels=131072,
    )
    pre = get_preprocess_data_fn_from_model_config(
        components_order=["image", "traj_history", "prompt", "traj_future"],
        components_prompt=["traj_future"],
        label_components=["traj_future"],
        generation_mode=False,
        include_camera_ids=True,
        include_frame_nums=True,
        model_config=model.config,
        chat_template_version="r1_5",
    )
    dirs = [d.strip() for d in args.pairs_dir.split(",") if d.strip()]
    wx = tuple((w.strip() for w in args.weathers.split(",") if w.strip()))
    parts = [TwinPairDataset(d, mode=args.mode, preprocess_fn=pre, weathers=wx) for d in dirs]
    print(f"[train_twin] Adverse conditions {wx}", flush=True)
    if len(parts) == 1:
        ds = parts[0]
    else:
        names = [n for p in parts for n in p.scene_names]
        assert len(names) == len(set(names)), "Scene IDs overlap across training pools"
        ds = torch.utils.data.ConcatDataset(parts)
        print(f"[train_twin] Combined {len(dirs)} directories with {len(names)} scenes", flush=True)
    base_collate = functools.partial(
        collate_fn_from_model_config,
        model_config=model.config,
        chat_template_version="r1_5",
        include_camera_ids=True,
        include_frame_nums=True,
    )
    collate = make_twin_collate(base_collate)
    print(f"[train_twin] mode={args.mode} samples={len(ds)} lambda={args.kd_lambda}", flush=True)
    targs = TrainingArguments(
        output_dir=str(ROOT / args.output),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        warmup_steps=20,
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        logging_steps=1000,
        save_strategy="no",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=2,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )
    fisher = None
    if args.fisher_pt:
        fisher = torch.load(args.fisher_pt, map_location="cpu", weights_only=False)
    trainer = TwinAnchorTrainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=collate,
        kd_lambda=args.kd_lambda if args.mode in ("twin_anchor", "input_kd") else 0.0,
        reg_mode=args.reg_mode,
        reg_coef=args.reg_coef,
        fisher=fisher,
        kd_target=args.kd_target,
    )
    trainer.train()
    out = ROOT / args.output / "final"
    out.mkdir(parents=True, exist_ok=True)
    lora_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if ".lora_" in k}
    assert lora_sd, "Cannot save an adapter with no LoRA keys"
    torch.save(
        {
            "lora_state_dict": lora_sd,
            "rank": args.lora_rank,
            "alpha": args.lora_rank * 2,
            "mode": args.mode,
            "kd_lambda": args.kd_lambda,
            "max_steps": args.max_steps,
            "seed": args.seed,
        },
        out / "lora_only.pt",
    )
    print(f"[train_twin] Saved {out}/lora_only.pt with {len(lora_sd)} keys", flush=True)


if __name__ == "__main__":
    main()
