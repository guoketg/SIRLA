"""lora.py —— LoRA 微调（从 `src/train_clip_lora.py` 移植，论文线唯一入口）。

⚠️ **为什么用"继承 `nn.Linear`"而不是"包一层"**：CLIP 的 `nn.MultiheadAttention`
会直接访问 `out_proj.weight` / `.bias`，所以被替换的模块**必须保留标准 Linear 属性**，
再叠加一条可训练的 LoRA 残差分支。这段理由与原实现一起搬过来，别改成包装式。

与 ViT-B/32 线的差别：
- 目标骨干默认 **ViT-B/16**（D2），目标模块沿用 `out_proj / c_fc / c_proj`；
- 只冻结**骨干**，分类头保持可训练（见 `classifier.py` 与 `engine/train.py`）。

保存时只需存 LoRA + head（几 MB），base CLIP 不进 checkpoint（见 `lora_state_dict`）。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["LoRALinear", "inject_lora", "freeze_all", "mark_trainable", "count_trainable", "lora_state_dict"]

# 社区与 ViT-B/32 线的默认落点：attention 输出投影 + MLP 两段
DEFAULT_TARGETS = ("out_proj", "c_fc", "c_proj")


class LoRALinear(nn.Linear):
    """带 LoRA 残差分支的 `nn.Linear`。

    基权重冻结并原样保留（保证 CLIP 预训练分布不被破坏），
    `lora_a` 用 kaiming 初始化、`lora_b` 置零 —— 训练起点恒等于原模型。
    """

    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__(base_layer.in_features, base_layer.out_features, bias=base_layer.bias is not None)
        with torch.no_grad():
            self.weight.copy_(base_layer.weight)
            if self.bias is not None:
                self.bias.copy_(base_layer.bias)
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

        self.lora_a = nn.Linear(base_layer.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base_layer.out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scaling = float(alpha) / float(rank)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) + self.lora_b(self.lora_a(self.dropout(x))) * self.scaling


def inject_lora(
    module: nn.Module,
    target_substrings=DEFAULT_TARGETS,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
) -> list[str]:
    """把 `module` 里名字命中 `target_substrings` 的 Linear 换成 `LoRALinear`。

    Returns:
        被替换的模块名列表（空会抛错，防止"配错名字 → 静默全冻结 → 训了个寂寞"）。
    """
    replaced: list[str] = []
    for name, child in list(module.named_modules()):
        if not isinstance(child, nn.Linear) or isinstance(child, LoRALinear):
            continue
        if not any(t in name for t in target_substrings):
            continue
        parent = module
        parts = name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], LoRALinear(child, rank, alpha, dropout))
        replaced.append(name)

    if not replaced:
        raise ValueError(f"没有任何 Linear 命中 LoRA 目标 {target_substrings}")
    return replaced


def freeze_all(module: nn.Module) -> None:
    """冻结全部参数（注入 LoRA 之前调用，或用于"只训 head"的基线）。"""
    for p in module.parameters():
        p.requires_grad_(False)


def mark_trainable(module: nn.Module, name_substrings) -> int:
    """把名字命中 `name_substrings` 的参数解冻，返回解冻的参数量。"""
    n = 0
    for name, p in module.named_parameters():
        if any(t in name for t in name_substrings):
            p.requires_grad_(True)
            n += p.numel()
    return n


def count_trainable(module: nn.Module) -> int:
    """可训练参数量。"""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def lora_state_dict(module: nn.Module, extra_prefixes=("head.",)) -> dict:
    """取出**可训练**参数的 state_dict（默认含 LoRA + 分类头）。

    只存这些即可复现实验：base CLIP 权重固定不变，不需要进 checkpoint。
    """
    keys = ("lora_",) + tuple(extra_prefixes)
    return {
        n: v.detach().cpu()
        for n, v in module.state_dict().items()
        if any(k in n for k in keys)
    }
