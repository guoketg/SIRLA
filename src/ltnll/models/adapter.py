"""adapter.py —— **AdapterFormer**（并联瓶颈适配器），LoRA 的替代微调范式。

## 为什么写它（2026-09-11）

用户的判断：**LoRA 在小数据集上很快记住噪声，适合大数据集；噪声标签 + CLIP 的论文
（如 CARE）常用 AdapterFormer**。实测证据全部支持这个判断：

1. **R3 容量探针（11 §2.4）**：LoRA rank 8→64 时 last **0.3632 → 0.2683 单调下降** ——
   可训参数越多，越快拟合噪声。LoRA 的容量维度已被证明是**负资产**。
2. **NCM 诊断（11 §2.3）**：CLIP 原特征零训练就有 **65.11**，微调后只剩 36.32，
   且损失 100% 集中在尾部（few 54.70 → 2.67）→ **微调在破坏预训练特征**。
3. **CARE 的锚点数字**：CARE 的 `CLIP+AdapterFormer+CE` 只比 CLIP zero-shot（64.4）
   低 0.6（≈63.8），我们是 36.32 —— 差的 27 点里，微调范式是头号嫌疑。

## 为什么 AdapterFormer 结构上更抗噪（论文可用论据）

| | LoRA | AdapterFormer |
|---|---|---|
| 作用方式 | **改写**预训练权重：`W' = W + B·A` | **并联残差分支**：`x + MLP(h) + s·Adapter(h)` |
| 原始特征路径 | 被 ΔW 扭曲（随训练越扭越狠） | **原封不动**流到最后（初始时 s·Adapter = 0） |
| 上限约束 | 无显式约束，ΔW 可以任意大 | 有 **scale s** 显式约束改动幅度 |

⇒ NCM 已证明"CLIP 原特征本身就有 65.11"，那么**最能保住这份特征的适配器就该赢**。
AdapterFormer 的并联残差 + up 零初始化，正是"无损害起步、小步修正"的结构。

## 实现要点

- 挂在 **MLP 子层**（与 MLP 并联、共享 `ln_2` 的输入）—— AdaptFormer 原论文的位置；
- `up` 投影**零初始化** → 训练开始时 adapter 输出恒为 0，模型行为与原 CLIP 完全一致；
- 只替换 `ResidualAttentionBlock.forward`（`MethodType` 绑到**实例**），
  **不碰 CLIP 的任何原始权重**，因此旧 checkpoint 与旧数字完全不受影响。

参考：AdaptFormer（Chen et al., NeurIPS 2022）；CARE（ICML26）用其做 CLIP 微调
（SGD lr 0.01 / bs128 / wd5e-4 / 20ep）。
"""

from __future__ import annotations

from types import MethodType

import torch
import torch.nn as nn

__all__ = ["Adapter", "inject_adapterformer", "count_adapter_params"]


class Adapter(nn.Module):
    """瓶颈适配器：`scale · up(drop(act(down(x))))`。

    ⚠️ `up` **必须零初始化**：保证第 0 步 adapter 输出恒为 0 → 模型行为与原 CLIP
    完全一致（"无损害起步"）。这与 LoRA 的 B 零初始化同理，但区别在下一步 ——
    LoRA 一旦训起来就会改写 `W`，而 Adapter 只在**并联分支**上加一个小残差。

    Args:
        dim: 特征维度（ViT-B/16 = 768）。
        bottleneck: 瓶颈维度（AdaptFormer 默认 64）。
        scale: 残差缩放 s（AdaptFormer 默认 0.1）。
        dropout: 激活后 dropout（默认 0）。
        act: `relu`（原论文）/ `gelu`（与 CLIP MLP 的 QuickGELU 同族）。
    """

    def __init__(
        self,
        dim: int,
        bottleneck: int = 64,
        scale: float = 0.1,
        dropout: float = 0.0,
        act: str = "relu",
    ):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.act = nn.ReLU() if act == "relu" else nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.up = nn.Linear(bottleneck, dim)
        # down 用 nn.Linear 默认（kaiming_uniform）初始化 —— 非零，保证梯度能流动
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.scale = float(scale)
        self.bottleneck = int(bottleneck)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * self.up(self.drop(self.act(self.down(x))))

    def extra_repr(self) -> str:  # pragma: no cover - 仅打印用
        return f"bottleneck={self.bottleneck}, scale={self.scale}"


def _block_forward_with_adapter(self, x: torch.Tensor) -> torch.Tensor:
    """替换 `ResidualAttentionBlock.forward`：adapter 与 MLP **并联**、共享 `ln_2` 输入。

    原：`x = x + mlp(ln_2(x))`
    新：`x = x + mlp(ln_2(x)) + s · adapter(ln_2(x))`

    注意 `self.adapter` 是在 `inject_adapterformer` 里挂上去的实例属性。
    """
    x = x + self.attention(self.ln_1(x))
    h = self.ln_2(x)
    return x + self.mlp(h) + self.adapter(h)


def inject_adapterformer(
    visual: nn.Module,
    bottleneck: int = 64,
    scale: float = 0.1,
    dropout: float = 0.0,
    blocks=None,
) -> list[str]:
    """给 `visual.transformer.resblocks` 的每个 block 并联一个 Adapter。

    Args:
        visual: CLIP 的视觉分支（`CLIPImageEncoder.visual`）。
        bottleneck / scale / dropout: 见 `Adapter`。
        blocks: 显式给 block 列表（默认取 `visual.transformer.resblocks`）。

    Returns:
        被注入的 block 名列表（空则抛错，防止"配错结构 → 静默没注入 → 训了个寂寞"）。
    """
    blocks = blocks if blocks is not None else visual.transformer.resblocks
    replaced: list[str] = []
    for i, blk in enumerate(blocks):
        if not hasattr(blk, "mlp") or not hasattr(blk, "ln_2"):
            raise AttributeError(f"block {i} 没有 mlp/ln_2，不是标准 ResidualAttentionBlock：{type(blk)}")
        dim = int(blk.mlp.c_fc.in_features)
        blk.adapter = Adapter(dim, bottleneck=bottleneck, scale=scale, dropout=dropout)
        # ⚠️ 必须用 MethodType 绑到**实例**：`nn.Module.__call__` 取 `self.forward`，
        #    实例属性优先于类属性 → 补丁生效；CLIP 原权重与类定义均不被改动。
        blk.forward = MethodType(_block_forward_with_adapter, blk)
        replaced.append(f"resblocks.{i}")

    if not replaced:
        raise ValueError("没有找到任何可注入的 transformer block")
    return replaced


def count_adapter_params(model: nn.Module) -> int:
    """adapter 参数量（不含分类头），用于日志核对。"""
    return sum(
        p.numel() for n, p in model.named_parameters() if ".adapter." in n
    )
