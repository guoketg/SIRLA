"""hooks.py —— SIRLA 的可替换钩子注册表。

SIRLA = M1 (label refurbishment) + M2 (purified logit adjustment) + R-AHA
(frequency-aware anchor head alignment). 完整方法 = `--hooks m1_m2_rha`。

本仓库只包含 SIRLA 本体所需的钩子：`vanilla`（CE 基线）、`m1`、`m1a`、
`m2`、`m1_m2`（LR+PLA）和 `m1_m2_rha`（完整 SIRLA）。竞品基线复现与探索性
方法不在本仓库范围内。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

__all__ = [
    "identity_sample_selection",
    "identity_loss_weight",
    "identity_logit_adjust",
    "identity_target",
    "identity_prepare_epoch",
    "Hooks",
    "REGISTRY",
    "get_hooks",
    "scan_forward",
]


# --------------------------------------------------------------------------- #
# vanilla（恒等）钩子
# --------------------------------------------------------------------------- #
def identity_sample_selection(ctx: dict) -> torch.Tensor:
    return torch.ones_like(ctx["losses"])


def identity_loss_weight(ctx: dict) -> torch.Tensor:
    return torch.ones_like(ctx["losses"])


def identity_logit_adjust(logits: torch.Tensor, ctx: dict) -> torch.Tensor:
    return logits


def identity_predict_adjust(logits: torch.Tensor) -> torch.Tensor:
    return logits


def identity_target(ctx: dict) -> Optional[torch.Tensor]:
    return None


def identity_prepare_epoch(ctx: dict) -> None:
    return None


def identity_mixup(x: torch.Tensor, y: torch.Tensor, ctx: dict):
    return x, None, 1.0


def identity_aux_loss(ctx: dict) -> Optional[torch.Tensor]:
    return None


def identity_finalize(ctx: dict) -> None:
    return None


def identity_head_targets(ctx: dict):
    return None


def identity_head_biases(ctx: dict):
    return None


@dataclass
class Hooks:
    """钩子集合 + 名字（写进 run.json，避免事后分不清跑的是哪个机制）。"""

    name: str = "vanilla"
    sample_selection: Callable[[dict], torch.Tensor] = field(default_factory=lambda: identity_sample_selection)
    loss_weight: Callable[[dict], torch.Tensor] = field(default_factory=lambda: identity_loss_weight)
    logit_adjust: Callable[[torch.Tensor, dict], torch.Tensor] = field(default_factory=lambda: identity_logit_adjust)
    predict_adjust: Callable[[torch.Tensor], torch.Tensor] = field(default_factory=lambda: identity_predict_adjust)
    target: Callable[[dict], Optional[torch.Tensor]] = field(default_factory=lambda: identity_target)
    prepare_epoch: Callable[[dict], None] = field(default_factory=lambda: identity_prepare_epoch)
    mixup: Callable[[torch.Tensor, torch.Tensor, dict], tuple] = field(default_factory=lambda: identity_mixup)
    aux_loss: Callable[[dict], Optional[torch.Tensor]] = field(default_factory=lambda: identity_aux_loss)
    finalize: Callable[[dict], None] = field(default_factory=lambda: identity_finalize)
    head_targets: Callable[[dict], Optional[list]] = field(default_factory=lambda: identity_head_targets)
    head_biases: Callable[[dict], Optional[torch.Tensor]] = field(default_factory=lambda: identity_head_biases)
    needs_heads: int = 0
    needs_features: bool = False
    needs_strong: bool = False
    needs_z0: bool = False


# --------------------------------------------------------------------------- #
# 共享前向扫描：M1 与 cats 复用同一趟无梯度前向，按 epoch 缓存
# --------------------------------------------------------------------------- #
SCAN_CACHE_KEY = "_scan_cache"


def scan_forward(ctx: dict) -> dict:
    """用当前模型对训练集跑一趟无梯度前向，按 epoch 缓存进 ctx。

    返回（全部 CPU / float32，与 index 逐行对齐）：
      index [N] / label [N] / logits [N,C] / feat [N,D]。
    缓存以 epoch 为键：模型每轮都在变，跨轮复用是错的。
    """
    epoch = int(ctx.get("epoch", 1))
    cache = ctx.get(SCAN_CACHE_KEY)
    if cache is not None and int(cache.get("epoch", -1)) == epoch:
        return cache

    model, loader, device = ctx["model"], ctx["loader"], ctx["device"]
    amp = bool(ctx.get("amp", False))
    amp_dtype = ctx.get("amp_dtype", torch.bfloat16)
    dev_type = str(device).split(":")[0]

    idx_l, lab_l, log_l, feat_l = [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp):
                logits, feat = model(x, return_features=True)
            idx_l.append(batch["index"].cpu().long())
            lab_l.append(batch["label"].cpu().long())
            log_l.append(logits.float().cpu())
            feat_l.append(feat.float().cpu())

    empty = torch.empty(0)
    cache = {
        "epoch": epoch,
        "index": torch.cat(idx_l) if idx_l else empty.long(),
        "label": torch.cat(lab_l) if lab_l else empty.long(),
        "logits": torch.cat(log_l) if log_l else empty,
        "feat": torch.cat(feat_l) if feat_l else empty,
    }
    ctx[SCAN_CACHE_KEY] = cache
    return cache


# --------------------------------------------------------------------------- #
# Builder：SIRLA 本体 + 其组成的消融臂
# --------------------------------------------------------------------------- #
def _build_vanilla(cfg=None) -> Hooks:
    return Hooks()


def _build_m1(cfg=None) -> Hooks:
    from .m1 import build_m1_hooks  # 局部导入：m1 也 import 本模块，避免成环
    return build_m1_hooks(cfg, use_gmm=True, name="m1")


def _build_m1a(cfg=None) -> Hooks:
    from .m1 import build_m1_hooks
    return build_m1_hooks(cfg, use_gmm=True, name="m1a")


def _build_m2(cfg=None) -> Hooks:
    from .m2 import build_m2_hooks
    return build_m2_hooks(cfg, name="m2")


def _build_m1_m2(cfg=None) -> Hooks:
    """M1（判噪 / 软标）+ M2（用净化的类频做长尾校正）。

    M1 先更新干净判定，M2 再据干净样本的观测标签与被判噪样本的
    NCM 归位刷新净化类频——这正是 PLA 的核心。
    """
    from .m1 import build_m1_hooks
    from .m2 import build_m2_hooks

    h1 = build_m1_hooks(cfg, use_gmm=True, name="m1a")
    m1 = h1._m1

    def clean_counts():
        if not m1.ready:
            return None
        lab = m1.labels.clamp(min=0)
        keep = m1.clean
        return torch.bincount(lab[keep], minlength=int(m1.c)).float()

    def noise_stats():
        """给 M2 的 `--m2-prior-mode ncp` 提供两项计数：

        - `clean`：判净样本按给定标签计数；
        - `recovered`：判噪样本的 NCM 归位类计数（把它们加回估计的真实类）。
        """
        if not m1.ready:
            return None
        lab = m1.labels.clamp(min=0)
        c = int(m1.c)
        clean_cnt = torch.bincount(lab[m1.clean], minlength=c).float()
        flagged = (~m1.clean) & (m1.labels >= 0)
        if bool(flagged.any()):
            idx = flagged.nonzero(as_tuple=True)[0]
            y_hat = m1.q_ncm[idx].argmax(1)
            rec = torch.bincount(y_hat, minlength=c).float()
        else:
            rec = torch.zeros(c)
        return {"clean": clean_cnt, "recovered": rec}

    h2 = build_m2_hooks(cfg, clean_counts_fn=clean_counts, noise_stats_fn=noise_stats, name="m1_m2")

    def prepare_epoch(ctx):
        h1.prepare_epoch(ctx)  # 先：M1 扫特征 → 更新 clean
        h2.prepare_epoch(ctx)  # 后：M2 刷新净化频率

    h = Hooks(
        name="m1_m2",
        sample_selection=h1.sample_selection,
        loss_weight=h2.loss_weight,
        logit_adjust=h2.logit_adjust,
        target=h1.target,
        prepare_epoch=prepare_epoch,
    )
    h._m1 = m1
    return h


def _build_m1_m2_ract(cfg=None) -> Hooks:
    """M1 + M2 + R-AHA（稀有度自适应头方向锚定，权重由净化类频给出）。

    这是 SIRLA 的 F-AHA 来源；C-GBANC 默认关闭时逐位等价 SIRLA 的 m1_m2_rha。
    """
    from .ract import build_ract_hooks

    base = _build_m1_m2(cfg)
    rh = build_ract_hooks(cfg, name="m1_m2_ract")

    h = Hooks(
        name="m1_m2_ract",
        sample_selection=base.sample_selection,
        loss_weight=base.loss_weight,
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=lambda ctx: (base.prepare_epoch(ctx), rh.prepare_epoch(ctx)),
        aux_loss=rh.aux_loss,
        needs_features=True,
    )
    h._m1 = base._m1
    h._ract = rh._ract
    return h


def _build_m1_m2_rha(cfg=None) -> Hooks:
    """完整 SIRLA：R-AHA only，强制 `ract_banc_weight=0`。"""
    cfg2 = dict(cfg or {})
    cfg2["ract_banc_weight"] = 0.0
    h = _build_m1_m2_ract(cfg2)
    h.name = "m1_m2_rha"
    return h


REGISTRY: dict[str, Callable[[dict | None], Hooks]] = {
    "vanilla": _build_vanilla,
    "m1": _build_m1,
    "m1a": _build_m1a,
    "m2": _build_m2,
    "m1_m2": _build_m1_m2,
    "m1_m2_rha": _build_m1_m2_rha,
}


def get_hooks(name: str, cfg: dict | None = None) -> Hooks:
    """按名字取钩子；未知名字直接报错（防止拼错后静默退化成 vanilla）。"""
    if name not in REGISTRY:
        raise KeyError(f"未知 hooks: {name}；已注册: {sorted(REGISTRY)}")
    return REGISTRY[name](cfg)
