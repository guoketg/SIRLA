"""pala.py —— 候选 A：PALA（Prototype-Anchored Logit Adjustment，2026-10-12）。

# 一句话

用 CLIP **类名文本原型** T（噪声无关 + 频率无关的「双免疫锚」）在**前向里**给 logits
追加一项 `α·⟨f̂, t_c⟩`，让**决策边界**（而非监督信号）被图文相似度校准 —— 替代 LA
（Menon ICLR21）里**被噪声污染的训练类频先验** π_train。

# 为什么是「前向 patch」而不是钩子（关键决策）

`pala_probe`（post-hoc、零训练）已给出数字：在 m1 检查点上
`logits + α·(f̂·Tᵀ)` 能把 Few 从 0.43 抬到 0.61（α=20），与 `PALA+LA` 组合 overall 最高。
但**推理期 `evaluate()` 只走 `model(x)` 裸前向，不调任何 hook**（`engine/evaluate.py`）。
⇒ 若把 PALA 落成 `aux_loss` 钩子 `CE(logits+α·sim, y)`，模型会在训练中学着**抵消** α·sim
（因测试期没有），**自伤**。
⇒ 唯一忠实且有效的落地 = **patch `model.forward`**，让图文相似度在 **train 与 eval 双端生效**
（复刻 `fg_finetune.py` 的 `T.build_model` wrap + `MethodType` 重绑范式）。

# 与既有的关系（单一变量）

- 本 patch **只改前向**，不新增可训练参数（T 是普通属性、**不进** state_dict）⇒ 与
  `--hooks m1` / `--hooks m1_m2 --m2-mode la --m2-prior-mode ncp` **正交**，可直接叠加。
- 已知耦合（如实记录）：`scan_forward`（M1 判噪证据）也用 `model(x, return_features=True)`
  ⇒ M1 看到的 `logits` 是**已锚定**的（`feat` 不受影响）。锚定使置信度更校准，视为可用；
  但比较 `pala_*` 与 `noisegrid_*` 时须记住这一点。

# 与 pala_probe 的公式对齐

`classifier.py::forward` 已对 `feat` 做 L2 归一（`normalize=True`），故 `f̂ = feat`；
本实现再做一次 `F.normalize`（对 `--no-feature-norm` 也稳健），`T` 亦 L2 归一，
于是 `sim = f̂ @ Tᵀ` 是标准余弦，`logits += α·sim` 与探针**完全同尺度**。

⛔ 本文件为**新增**（不动正在跑 / 被 import 的 `train.py`、`hooks.py`、`classifier.py`，红线 §3.3-7）。
接入：`tools/run_pala.py` 调 `patch_train(...)` 后再调 `train.main`。
"""

from __future__ import annotations

from types import MethodType

import torch
import torch.nn.functional as F

from ..data.names_meta import checked_names_meta, read_class_names
from ..utils import save_json


def load_class_names(meta_path: str, num_classes: int, *, manifest: str | None = None) -> list[str]:
    """Resolve class names via names_meta; auto-correct a wrong-sized meta by manifest/class count."""
    path = checked_names_meta(meta_path, num_classes, manifest=manifest)
    names = read_class_names(path)
    if len(names) != int(num_classes):
        raise RuntimeError(f"类名数 {len(names)} != num_classes {num_classes}（{path}）")
    return names

__all__ = ["patch_train", "load_text_prototypes", "_pala_forward"]

_DEFAULT_NAMES_META = "/root/datasets/cifar/cifar-100-python/meta"
_CIFAR10_NAMES_META = "/root/datasets/cifar/cifar-10-batches-py/meta_fine_label_names.pkl"
_DEFAULT_PROMPT = "a photo of a {}."


def load_text_prototypes(
    backbone: str,
    num_classes: int,
    device: str,
    names_meta: str = _DEFAULT_NAMES_META,
    prompt: str = _DEFAULT_PROMPT,
    names: list | None = None,
    manifest: str | None = None,
    text_backbone: str | None = None,
) -> torch.Tensor:
    """CLIP 类名文本原型 `T [C, d]`（float32，L2 归一，留在 `device` 上）。

    prompt 口径：`a photo of a {name}.`。
    用完即删文本模型、`empty_cache`（只借 text 分支算一次常数，不影响后续训练显存）。
    `names` 非空时直接用它（离线分析用数据集自带类名，避免依赖训练期的 `M1_NAMES_META`）。
    视觉骨干不是 CLIP 时（如 ResNet 从头训），用 `text_backbone` 显式指定借哪套 CLIP 文本塔；
    文本塔输出维与视觉特征维无关，只用于余弦相似度。
    """
    from clip import clip as clipmod

    from ..models.backbone import load_clip

    if names:
        names = list(names)
    else:
        # 统一由 names_meta resolver 按 manifest / 类数纠正，不再依赖调用方注入环境变量。
        names = load_class_names(names_meta, num_classes, manifest=manifest)
    text_backbone = str(text_backbone or backbone)
    clip_model, _ = load_clip(text_backbone, device=device)
    clip_model.eval()
    prompts = [prompt.format(n.replace("_", " ")) for n in names]
    tokens = clipmod.tokenize(prompts, truncate=True).to(device)
    with torch.no_grad():
        T = F.normalize(clip_model.encode_text(tokens).float(), dim=-1)
    del clip_model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return T.contiguous()


def _pala_similarity(model, feat: torch.Tensor) -> torch.Tensor:
    """图文相似度 `f̂ · Tᵀ`：特征维不同（如 ResNet+CLIP 文本）时先过可学线性投影。"""
    fh = F.normalize(feat.float(), dim=-1)                 # [B, d] float32
    proj = getattr(model, "_pala_proj", None)
    if proj is not None:
        fh = F.normalize(proj(fh), dim=-1)                 # [B, d_text]
    return fh @ model._pala_T.t()                          # [B, C] float32


def _pala_forward(self, x: torch.Tensor, return_features: bool = False):
    """锚定前向（`MethodType` 绑到 `CLIPLoRAClassifier` 实例，替换其 forward）。

    `logits = head(feat)·s + α·(f̂·Tᵀ)`；`feat` 原样返回（M1/RLA/NCM 拿到的表征不变）。
    `orig_forward` 由 `patch_train` 在绑定时闭包捕获（= 绑定到本实例的原 forward）。
    """
    logits, feat = self._pala_orig_forward(x, return_features=True)
    sim = _pala_similarity(self, feat)
    logits = logits + (self._pala_alpha * sim).to(logits.dtype)
    return (logits, feat) if return_features else logits


def patch_train(
    alpha: float,
    names_meta: str = _DEFAULT_NAMES_META,
    prompt: str = _DEFAULT_PROMPT,
    shm_safe: bool = True,
    text_backbone: str | None = None,
) -> dict:
    """把图文相似度挂到 `model.forward` 上，返回口径说明（写进 `pala.json`）。

    wrap `engine.train.build_model`：建模后加载文本原型 T、`MethodType` 重绑 `forward`。
    与 `fg_finetune.patch_train` 同范式（换头/重绑 + `/dev/shm` 防护）。
    """
    from ..engine import train as T

    alpha = float(alpha)
    if alpha <= 0:
        raise ValueError(f"--pala-alpha 必须 > 0，got {alpha}")

    orig_build = T.build_model

    def build_model(args, num_classes, device, num_heads: int = 1):
        # num_heads 由 engine/train.py 依 hooks.needs_heads 传入（多专家 SoREL/IBC）；
        # 本包装器必须透传，否则报 unexpected keyword argument（2026-11-01 修）。
        model, replaced = orig_build(args, num_classes, device, num_heads=num_heads)
        Tprot = load_text_prototypes(
            str(args.backbone), int(num_classes), device, names_meta=names_meta, prompt=prompt,
            manifest=str(args.train_manifest), text_backbone=text_backbone,
        )
        model._pala_T = Tprot
        model._pala_alpha = alpha
        model._pala_orig_forward = model.forward   # 捕获原绑定 forward
        model.forward = MethodType(_pala_forward, model)
        print(
            f"[pala] forward 已重绑：alpha={alpha} T={tuple(Tprot.shape)} "
            f"dtype={Tprot.dtype}｜图文相似度 train+eval 双端生效（prompt='{prompt}'）",
            flush=True,
        )
        return model, replaced

    T.build_model = build_model

    # /dev/shm 4GB 防护（同 fg_finetune 2026-09-26 修）：prefetch_factor=1 且 num_workers≤8。
    from ..data import datasets as ds_mod

    T.DEFAULT_PREFETCH_FACTOR = 1
    ds_mod.DEFAULT_PREFETCH_FACTOR = 1
    _orig_loader = T.build_loader

    def _shm_safe_loader(*a, **kw):
        kw["prefetch_factor"] = 1
        if "num_workers" in kw:
            kw["num_workers"] = min(int(kw["num_workers"]), 8)
        return _orig_loader(*a, **kw)

    T.build_loader = _shm_safe_loader

    return {
        "pala_alpha": alpha,
        "pala_prompt": prompt,
        "pala_names_meta": names_meta,
        "text_backbone": str(text_backbone or "(same as visual backbone)"),
        "formula": "logits = head(feat)*logit_scale + alpha * (normalize(feat) @ T^T)",
        "applied": "patch model.forward（train+eval 双端生效；T 为非参数属性，不进 state_dict）",
        "known_coupling": "scan_forward（M1 判噪证据）也吃锚定后的 logits；feat 不变",
        "dev_shm_safe": "prefetch_factor=1 且 num_workers≤8（沿用 fg_finetune 的 2026-09-26 修）",
        "anchor_m1_m2ncp_sym40": {"overall": 0.7874, "few": 0.7097},
        "anchor_m1_sym40": {"overall": 0.6645, "few": 0.3493},
    }


def write_pala_info(run_dir, info: dict) -> None:
    """口径落盘（中途崩了也不丢）。"""
    from pathlib import Path

    Path(run_dir).mkdir(parents=True, exist_ok=True)
    save_json(Path(run_dir) / "pala.json", info)
