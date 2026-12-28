import copy
import torch
import torch.nn.functional as F
from peft.tuners.lora import LoraLayer
from alpamayo1_5_sft.trainer import ReasoningVLA_Trainer


def _clone_batch(batch: dict) -> dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v
        elif isinstance(v, dict):
            out[k] = _clone_batch(v)
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    return out


class _AdaptersOff:
    def __init__(self, model):
        self.layers = [m for m in model.modules() if isinstance(m, LoraLayer)]

    def __enter__(self):
        for m in self.layers:
            m.enable_adapters(False)

    def __exit__(self, *a):
        for m in self.layers:
            m.enable_adapters(True)


class TwinAnchorTrainer(ReasoningVLA_Trainer):
    def __init__(
        self,
        *args,
        kd_lambda: float = 1.0,
        reg_mode: str = "none",
        reg_coef: float = 0.0,
        fisher: dict | None = None,
        kd_target: str = "clear_teacher",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.kd_lambda = kd_lambda
        assert kd_target in ("clear_teacher", "cf_inv", "pair_cons")
        self.kd_target = kd_target
        self.reg_mode = reg_mode
        self.reg_coef = reg_coef
        self.fisher = fisher or {}
        assert reg_mode in ("none", "l2sp", "ewc")
        if reg_mode == "ewc":
            assert self.fisher, "Estimate parameter importance before using EWC"
        self._kd_log = {"n": 0, "ce": 0.0, "kl": 0.0, "reg": 0.0}

    def _reg_term(self, model):
        if self.reg_mode == "none" or self.reg_coef == 0:
            return None
        total = None
        for name, p in model.named_parameters():
            if not p.requires_grad or ".lora_" not in name:
                continue
            if self.reg_mode == "l2sp":
                term = (p**2).sum()
            else:
                f = self.fisher.get(name)
                if f is None:
                    continue
                if f.device != p.device:
                    f = f.to(p.device)
                    self.fisher[name] = f
                term = (f * p**2).sum()
            total = term if total is None else total + term
        return None if total is None else self.reg_coef * total

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        anchor = inputs.pop("anchor_batch", None)
        inputs.pop("__conds__", None)
        out = model(**_clone_batch(inputs))
        loss = out.loss
        kl = None
        if anchor is not None and self.kd_lambda > 0:
            anchor = {k: v for k, v in anchor.items() if k != "__conds__"}
            mask_a = anchor["labels_mask"].bool()
            if self.kd_target == "clear_teacher":
                with torch.no_grad(), _AdaptersOff(model):
                    t_logits = model(**_clone_batch(anchor)).logits[mask_a].float()
                s_logits = model(**_clone_batch(anchor)).logits[mask_a].float()
            else:
                mask_m = inputs["labels_mask"].bool()
                s_logits = out.logits[mask_m].float()
                if self.kd_target == "cf_inv":
                    with torch.no_grad(), _AdaptersOff(model):
                        t_logits = model(**_clone_batch(anchor)).logits[mask_a].float()
                else:
                    with torch.no_grad():
                        t_logits = model(**_clone_batch(anchor)).logits[mask_a].float()
                assert s_logits.shape == t_logits.shape, (
                    f"Paired logits must have matching shapes at labeled positions, got {s_logits.shape} and {t_logits.shape}"
                )
            kl = F.kl_div(F.log_softmax(s_logits, -1), F.softmax(t_logits, -1), reduction="batchmean")
            loss = loss + self.kd_lambda * kl
        reg = self._reg_term(model)
        if reg is not None:
            loss = loss + reg
            self._kd_log["reg"] += float(reg.detach())
        self._kd_log["n"] += 1
        self._kd_log["ce"] += float(out.loss.detach())
        if kl is not None:
            self._kd_log["kl"] += float(kl.detach())
        if self._kd_log["n"] % 10 == 0:
            n = self._kd_log["n"]
            print(
                f"[loss] step~{n}: ce_avg {self._kd_log['ce'] / n:.4f} kl_avg {self._kd_log['kl'] / max(n, 1):.4f}",
                flush=True,
            )
        return (loss, out) if return_outputs else loss
