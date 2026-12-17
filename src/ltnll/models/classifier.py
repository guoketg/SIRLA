"""classifier.py —— 论文线的分类模型：CLIP 视觉骨干（+ LoRA） + 线性头。

骨干是 `backbone.CLIPImageEncoder`，**没有 text 分支**，
因此本模型结构上无法使用类别名/文本（E8 的"有类名"对照变体需另写）。

与铁律 1（禁集成）的关系：单骨干单头，一次前向一份权重，**合规**；
权重平均（SWA/EMA/WiSE-FT）可在此之上叠加（M3）。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .backbone import CLIPImageEncoder

__all__ = ["CLIPLoRAClassifier", "build_classifier"]


class CLIPLoRAClassifier(nn.Module):
    """视觉骨干（可含 LoRA）+ 线性分类头。

    Args:
        encoder: `load_image_encoder` 的返回值（只含视觉分支）。
        num_classes: 类别数。
        normalize: 是否对特征做 L2 归一化（= cosine 分类头，与 CLIP 用法一致，默认开）。
                   关掉后是普通线性头，可作为消融。
        logit_scale: cosine 头的 logits 缩放（**默认 1.0 = 旧行为，保证老数字可复现**）。

    🔥 **为什么必须要有 `logit_scale`（2026-09-11 实测发现）**：
        cosine 头 + `head.weight` 用 `std=0.01` 初始化时，**logits 的 std 只有 0.0103**，
        abs-max 0.032 —— 即 logits 的动态范围被压在百分之一量级，softmax 几乎均匀。
        而 **CLIP 原生的 zero-shot 头是 `logit_scale = 100`**（单位向量点积后再 ×100），
        社区 cosine 分类器也普遍用 `1/τ`（τ=0.07 → ≈14.3）。
        ⇒ 我们等于在用一个**没有温度的分类器**训练 20 轮，优化难度被人为放大，
        这也解释了"SGD 完全推不动、只有 AdamW 靠二阶矩归一化才勉强推动"。
    """

    def __init__(
        self,
        encoder: "CLIPImageEncoder",
        num_classes: int,
        normalize: bool = True,
        logit_scale: float = 1.0,
        num_heads: int = 1,
    ):
        super().__init__()
        self.encoder = encoder
        feature_dim = int(encoder.feature_dim)
        # 头 0 永远叫 `head`（兼容 `model.head.parameters()` / `mark_trainable(("head.",))` /
        # `lora_state_dict(extra_prefixes=("head.",))` 等既有路径，默认 1 头时逐位不变）。
        self.head = nn.Linear(feature_dim, num_classes)
        self.normalize = bool(normalize)
        self.logit_scale = float(logit_scale)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        # 第 2..H 头（shot 多专家：IBC Eq.10–12 / SoREL Eq.8–10）。默认空 ⇒ 与旧行为完全一致。
        self.num_heads = max(1, int(num_heads))
        self.extra_heads = nn.ModuleList(
            [nn.Linear(feature_dim, num_classes) for _ in range(self.num_heads - 1)]
        )
        for h in self.extra_heads:
            nn.init.normal_(h.weight, std=0.01)
            nn.init.zeros_(h.bias)

    @property
    def feature_dim(self) -> int:
        return int(self.encoder.feature_dim)

    def head_logits(self, feat: torch.Tensor) -> list:
        """全部头的 logits 列表 `[H][B,C]`（头 0 = `self.head`）。"""
        scale = self.logit_scale
        return [self.head(feat) * scale] + [h(feat) * scale for h in self.extra_heads]

    def forward(self, x: torch.Tensor, return_features: bool = False, return_heads: bool = False):
        feat = self.encoder(x)
        if self.normalize:
            feat = torch.nn.functional.normalize(feat, dim=-1)
        if return_heads and self.num_heads > 1:
            outs = self.head_logits(feat)
            return (outs, feat) if return_features else outs
        logits = self.head(feat) * self.logit_scale
        if self.num_heads > 1:
            # 集成口径（SoREL §3.5「三个头输出平均」/ IBC §2.7）：对 **raw logits** 取均值。
            # ⚠️ 不在推理期加 log n_k 偏置（那是各专家训练期的损失项，不是预测期校准）。
            for h in self.extra_heads:
                logits = logits + h(feat) * self.logit_scale
            logits = logits / float(self.num_heads)
        return (logits, feat) if return_features else logits


def build_classifier(
    encoder: CLIPImageEncoder,
    num_classes: int,
    normalize: bool = True,
    logit_scale: float = 1.0,
    num_heads: int = 1,
) -> CLIPLoRAClassifier:
    """一行构造分类模型（语义同 `CLIPLoRAClassifier`，便于 engine 侧调用）。"""
    return CLIPLoRAClassifier(
        encoder, num_classes, normalize=normalize, logit_scale=logit_scale, num_heads=num_heads
    )
