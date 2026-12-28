from typing import Any
import torch
from peft import LoraConfig, inject_adapter_in_model
import os as _os

if _os.environ.get("LORA_CHOLESKY_WARMUP") == "1" and torch.cuda.is_available():
    torch.linalg.cholesky(torch.eye(2, device="cuda", dtype=torch.float32))
from alpamayo1_5_sft.models.sft_base_model import TrainableReasoningVLA

DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def from_alpamayo_checkpoint_lora(
    checkpoint_path: str,
    vlm_name_or_path: str,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_target_modules: list[str] | None = None,
    override_min_pixels: int | None = None,
    override_max_pixels: int | None = None,
    **kwargs: Any,
):
    model = TrainableReasoningVLA.from_alpamayo_checkpoint(
        checkpoint_path=checkpoint_path, vlm_name_or_path=vlm_name_or_path, **kwargs
    )
    if override_min_pixels is not None:
        model.config.min_pixels = override_min_pixels
    if override_max_pixels is not None:
        model.config.max_pixels = override_max_pixels
        print(f"[lora_model] Pixel limits min={model.config.min_pixels} max={model.config.max_pixels}")
    model.requires_grad_(False)
    cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=lora_target_modules or DEFAULT_TARGETS,
        bias="none",
    )
    model = inject_adapter_in_model(cfg, model)
    trainable = sum((p.numel() for p in model.parameters() if p.requires_grad))
    total = sum((p.numel() for p in model.parameters()))
    print(
        f"[lora_model] {trainable / 1000000.0:.1f}M trainable parameters out of {total / 1000000000.0:.2f}B ({100 * trainable / total:.3f}%) | rank={lora_rank} alpha={lora_alpha} targets={lora_target_modules or DEFAULT_TARGETS}"
    )
    return model
