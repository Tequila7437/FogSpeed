import argparse
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from a2_anchor_utils import SharedNoise


class TeacherMode:
    def __init__(self, model):
        from peft.tuners.lora import LoraLayer

        self.layers = [m for m in model.modules() if isinstance(m, LoraLayer)]
        assert self.layers, "No LoRA layers found. Check the target modules"

    def __enter__(self):
        for m in self.layers:
            m.enable_adapters(False)
        return self

    def __exit__(self, *a):
        for m in self.layers:
            m.enable_adapters(True)
        return False


ROOT = Path(__file__).resolve().parent.parent
SUF = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EXPERT_RE = "^expert\\.expert\\.layers\\.\\d+\\.(self_attn|mlp)\\.(" + "|".join(SUF) + ")$"
BACKBONE_RE = (
    "^vlm\\.model\\.language_model\\.layers\\.\\d+\\.(self_attn|mlp)\\.(" + "|".join(SUF) + ")$"
)
CAMS, FRAMES = (3, 4)


def load_scene(pairs, cond, idx, cache):
    from PIL import Image

    ego = cache["ego"][idx]
    imgs = [
        torch.stack(
            [
                torch.from_numpy(
                    np.asarray(Image.open(pairs / cond / f"{idx:02d}{c}{f}_0.jpg").convert("RGB")).copy()
                ).permute(2, 0, 1)
                for f in range(FRAMES)
            ]
        )
        for c in range(CAMS)
    ]
    return {
        "image_frames": torch.stack(imgs),
        "camera_indices": torch.tensor([0, 1, 2]),
        "camera_names": ["cross_left", "front_wide", "cross_right"],
        "absolute_timestamps": ego["absolute_timestamps"],
        "relative_timestamps": ego["relative_timestamps"],
        "ego_t0": torch.tensor([ego["t0_us"]]),
        "ego_history_xyz": ego["ego_history_xyz"].unsqueeze(1),
        "ego_history_rot": ego["ego_history_rot"].unsqueeze(1),
        "ego_future_xyz": ego["ego_future_xyz"].unsqueeze(1),
        "ego_future_rot": ego["ego_future_rot"].unsqueeze(1),
    }


def train_inputs(model, helper, tok, data):
    from alpamayo2_super.chat_template.conversation import build_conversation

    messages = build_conversation(
        data=data,
        num_tokens_per_history_traj=model.config.tokens_per_history_traj,
        num_tokens_per_future_traj=model.config.tokens_per_future_traj,
        components_order=["image", "traj_history", "prompt", "traj_future"],
        components_prompt=["traj_future"],
        generation_mode=False,
        include_camera_ids=model.config.include_camera_ids,
        camera_ids=data["camera_indices"],
        include_frame_nums=model.config.frame_label == "frame_num",
    )
    processor = helper.get_processor(tok, model.config)
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        add_vision_id=False,
        continue_final_message=True,
    )
    images = data["image_frames"].flatten(0, 1)
    images = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
    td = dict(
        processor(
            text=text, images=images, videos=None, padding=False, return_tensors="pt", do_rescale=False
        )
    )
    return helper.to_device({"tokenized_data": td}, "cuda")


def traj_token_mask(model, input_ids):
    tid = model.config.traj_ids
    lo = tid["future_id0"]
    return (
        (input_ids >= lo) & (input_ids < lo + model.config.future_vocab_size)
        | (input_ids == tid["future_start"])
        | (input_ids == tid["future_end"])
    )


def backbone_traj_ce(model, helper, tok, data):
    mi = train_inputs(model, helper, tok, data)
    ids = mi["tokenized_data"]["input_ids"]
    m_full = traj_token_mask(model, ids)
    assert m_full.any(), "No trajectory tokens in the sample. Check the prompt"
    pos = m_full[0].nonzero().flatten()
    keep = int(ids.shape[-1] - pos.min().item())
    out = model.vlm(**mi["tokenized_data"], use_cache=False, logits_to_keep=keep)
    lg = out.logits[0]
    tgt = ids[0][-keep:]
    sel = m_full[0][-keep:]
    return torch.nn.functional.cross_entropy(lg[:-1][sel[1:]].float(), tgt[1:][sel[1:]])


def forward_arm(model, helper, tok, data, where, want_traj=True):
    mi = (
        train_inputs(model, helper, tok, data)
        if where == "backbone"
        else helper.to_device(helper.prepare_model_inputs(data, model.config, tok), "cuda")
    )
    if where == "backbone":
        ids = mi["tokenized_data"]["input_ids"]
        m_full = traj_token_mask(model, ids)
        assert m_full.any(), "No trajectory tokens in the anchor input. Check the prompt"
        pos = m_full[0].nonzero().flatten()
        keep = int(ids.shape[-1] - pos.min().item())
        out = model.vlm(**mi["tokenized_data"], use_cache=False, logits_to_keep=keep)
        return (out.logits[0][m_full[0][-keep:]], None)
    vlm_out = model.vlm(**mi["tokenized_data"], use_cache=True)
    traj = {
        k: data[k].to("cuda")
        for k in ("ego_history_xyz", "ego_history_rot", "ego_future_xyz", "ego_future_rot")
    }
    exp = model.expert(traj_data=traj, vlm_outputs=vlm_out)
    return (exp.logits, exp.loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--where", choices=["expert", "backbone"], required=True)
    ap.add_argument("--anchor", choices=["clear", "adverse"], required=True, help="Anchor")
    ap.add_argument("--pairs-dir", default="data/twin_pairs_v2")
    ap.add_argument("--adverse", default="foggy,rainy")
    ap.add_argument("--rank", type=int, default=16, help="Rank")
    ap.add_argument("--max-pixels", type=int, default=None, help="Max pixels")
    ap.add_argument("--kd-lambda", type=float, default=4.0)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    from peft import LoraConfig, inject_adapter_in_model
    from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super
    from alpamayo2_super import helper

    ckpt = os.environ.get("A2_CKPT", "nvidia/Alpamayo2-Super")
    model = Alpamayo2Super.from_pretrained(ckpt, dtype=torch.bfloat16)
    tok = model.tokenizer
    if args.max_pixels:
        old_mx = model.config.max_pixels
        model.config.max_pixels = args.max_pixels
        model.config.min_pixels = min(model.config.min_pixels, args.max_pixels)
        print(f"[train] Rescaling the pixel budget from {old_mx} to {args.max_pixels} and adjusting the visual token count", flush=True)
    model.requires_grad_(False)
    pat = EXPERT_RE if args.where == "expert" else BACKBONE_RE
    model = inject_adapter_in_model(
        LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=pat, bias="none"
        ),
        model,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    model = model.to("cuda")
    for sub in (getattr(model, "vlm", None), getattr(getattr(model, "expert", None), "expert", None)):
        if sub is not None and hasattr(sub, "gradient_checkpointing_enable"):
            try:
                sub.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except ValueError:
                pass
    print(
        f"[train] target={args.where} anchor={args.anchor} lambda={args.kd_lambda} trainable={sum((p.numel() for p in trainable)) / 1000000.0:.1f}M",
        flush=True,
    )
    pairs = ROOT / args.pairs_dir
    cache = torch.load(pairs / "ego_cache.pt", weights_only=False)
    n_scene = len(cache["ego"])
    conds = [c.strip() for c in args.adverse.split(",") if c.strip()]
    print(f"[train] scenes={n_scene} adverse conditions={conds} samples={n_scene * len(conds)}", flush=True)
    teacher = TeacherMode(model)
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    rng = np.random.default_rng(args.seed)
    order = [(i, c) for i in range(n_scene) for c in conds]
    t0 = time.time()
    for step in range(args.max_steps):
        idx, cond = order[int(rng.integers(len(order)))]
        adv = load_scene(pairs, cond, idx, cache)
        anchor_cond = "clear" if args.anchor == "clear" else cond
        anc = load_scene(pairs, anchor_cond, idx, cache)
        if args.where == "expert":
            _, task = forward_arm(model, helper, tok, adv, "expert")
        else:
            task = backbone_traj_ce(model, helper, tok, adv)
        sn = SharedNoise("cuda")
        with sn, torch.no_grad(), teacher:
            t_out, _ = forward_arm(model, helper, tok, anc, args.where)
        with sn:
            s_out, _ = forward_arm(model, helper, tok, anc, args.where)
        if args.where == "backbone":
            anchor = F.kl_div(
                F.log_softmax(s_out.float(), -1),
                F.log_softmax(t_out.float(), -1),
                log_target=True,
                reduction="batchmean",
            )
        else:
            anchor = F.mse_loss(s_out.float(), t_out.float())
        loss = task + args.kd_lambda * anchor
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 10 == 0:
            print(
                f"[loss] step {step + 1}/{args.max_steps} task {float(task):.4f} anchor {float(anchor):.5f} elapsed {time.time() - t0:.0f} s",
                flush=True,
            )
    out = ROOT / args.output / "final"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
        out / "lora_only.pt",
    )
    print(f"[train] Saved adapter to {out / 'lora_only.pt'}", flush=True)


if __name__ == "__main__":
    main()
