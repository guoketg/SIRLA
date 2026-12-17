"""evaluate.py —— 评估：overall + Many/Medium/Few 分组精度（G3）。

口径（论文硬要求，见 `src/README.md` §4.4）：**必须同时报 overall 与三组分组精度**，
否则看不出"长尾方法靠牺牲尾部换 overall"这类问题。

⚠️ **分组依据 = 训练集的类频**（不是测试集）：
测试集通常是均衡的（CIFAR-LT 的 test 恒为 10,000 均衡），
在测试集上按类频分组会得到全 Many 的假结果。
→ 分组掩码由调用方从**训练 dataset** 取（`ds.group_masks()`），再传给本模块。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

__all__ = ["group_accuracy", "evaluate"]


def group_accuracy(
    preds: np.ndarray,
    labels: np.ndarray,
    group_masks: dict | None = None,
) -> dict:
    """算 overall + 三个分组精度。

    Args:
        preds: `[N]` 预测类别。
        labels: `[N]` 真实类别（测试集是干净的）。
        group_masks: `{"many": [C]bool, "medium": ..., "few": ...}`；`None` 则只算 overall。

    Returns:
        `{"overall": float, "many": float|None, "medium": ..., "few": ..., "n_*": int}`
        组为空时值为 `None`（不拿 0 冒充，避免拉低/掩盖问题）。
    """
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    correct = preds == labels

    out = {"overall": float(correct.mean()) if len(correct) else float("nan"), "n_total": int(len(correct))}
    for g in ("many", "medium", "few"):
        if not group_masks or g not in group_masks:
            out[g] = None
            out[f"n_{g}"] = 0
            continue
        mask = np.asarray(group_masks[g])
        sel = mask[labels] if mask.ndim == 1 and len(mask) > labels.max() else np.zeros_like(correct)
        n = int(sel.sum())
        out[g] = float(correct[sel].mean()) if n else None
        out[f"n_{g}"] = n
    return out


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device | str = "cuda",
    group_masks: dict | None = None,
    amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    loss_fn: nn.Module | None = None,
    predict_adjust=None,
) -> dict:
    """在 `loader` 上跑一遍，返回 `group_accuracy` 的结果 + 平均 loss。

    Args:
        group_masks: 由**训练集**类频算出的 Many/Med/Few 掩码。
        amp: 与训练一致的混合精度（只影响速度，不影响精度口径）。
        loss_fn: 传了就顺带算平均 CE（监控用；标签含噪的验证集上不要拿它做选择）。
        predict_adjust: **预测期**的 logit 调整（`logits -> logits`），默认恒等。
            Unlocker 的 Eq.5（训练/选净用 θ，预测用 θ′ = θ − α）走这里；
            训练期 `hooks.logit_adjust` 与本参数是两件事，不要混用。
    """
    was_training = model.training
    model.eval()

    preds, labels, losses = [], [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with torch.autocast(device_type=str(device).split(":")[0], dtype=amp_dtype, enabled=amp):
            logits = model(x)
        logits = logits.float()
        if predict_adjust is not None:
            logits = predict_adjust(logits)
        preds.append(logits.argmax(dim=1).cpu())
        labels.append(y.cpu())
        if loss_fn is not None:
            losses.append(loss_fn(logits, y).detach().cpu())

    model.train(was_training)

    preds = torch.cat(preds).numpy() if preds else np.zeros(0, dtype=np.int64)
    labels = torch.cat(labels).numpy() if labels else np.zeros(0, dtype=np.int64)
    out = group_accuracy(preds, labels, group_masks)
    out["loss"] = float(torch.stack(losses).mean()) if losses else None
    return out
