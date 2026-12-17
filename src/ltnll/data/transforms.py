"""transforms.py —— CLIP 图像预处理与数据增强（G2）。

职责：给出 train / eval 两条图像管线，**所有数据集共用**。

归一化常数与评测期流程**严格照抄 CLIP 官方 `clip.clip._transform`**
(bicubic resize → center crop → /255 → normalize)，保证与预训练分布对齐。
训练期在此之上加随机增强。

本模块只处理像素，不涉及任何类别名/文本。
"""

from __future__ import annotations

import torch
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

# CLIP 官方常数（ViT-B/32 与 ViT-B/16 相同，只与 input_resolution=224 有关）
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_SIZE = 224


def clip_normalize() -> T.Normalize:
    """CLIP 的归一化（常量见上）。"""
    return T.Normalize(CLIP_MEAN, CLIP_STD)


def eval_transform(size: int = CLIP_SIZE) -> T.Compose:
    """评测期：bicubic resize → center crop → normalize（与 CLIP 官方一致）。"""
    return T.Compose(
        [
            T.Resize(size, interpolation=InterpolationMode.BICUBIC),
            T.CenterCrop(size),
            T.ToTensor(),
            clip_normalize(),
        ]
    )


def train_transform(
    size: int = CLIP_SIZE,
    augment: str = "default",
    scale: tuple = (0.6, 1.0),
    randaugment: str = "",
) -> T.Compose:
    """训练期增强。

    Args:
        size: 输出分辨率（CLIP 固定 224，铁律 1：不得提高分辨率）。
        augment:
            `none`    —— 不做随机增强（仅 resize + crop，调试用）；
            `default` —— RandomResizedCrop + 水平翻转（默认）；
            `strong`  —— default + ColorJitter（细粒度任务常用，待实验验证）。
        scale: RandomResizedCrop 的裁剪面积比。下限 0.6 而不是社区常见的 0.08，
            是因为**细粒度识别不能裁掉判别部位**（鸟类/菜品的关键区域往往很小）。
        randaugment: `"N,M"` 形式（如 `"2,9"`）；留空 = 不启用。
            RandAugment 属"待验证增益"，默认关闭，需要时由实验显式打开。
    """
    ops = []
    if augment == "none":
        ops.append(T.Resize(size, interpolation=InterpolationMode.BICUBIC))
        ops.append(T.CenterCrop(size))
    else:
        ops.append(T.RandomResizedCrop(size, scale=scale, interpolation=InterpolationMode.BICUBIC))
        ops.append(T.RandomHorizontalFlip(p=0.5))
        if augment == "strong":
            ops.append(
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)
            )
        elif augment != "default":
            raise ValueError(f"unknown augment: {augment}")

    if randaugment:
        n, m = (int(v) for v in randaugment.split(","))
        try:
            from torchvision.transforms.autoaugment import RandAugment
        except ImportError as e:  # pragma: no cover - torchvision 过旧
            raise ImportError("RandAugment 需要 torchvision >= 0.9") from e
        ops.append(RandAugment(num_ops=n, magnitude=m))

    ops += [T.ToTensor(), clip_normalize()]
    return T.Compose(ops)


def build_transform(
    train: bool,
    size: int = CLIP_SIZE,
    augment: str | None = None,
    scale: tuple = (0.6, 1.0),
    randaugment: str = "",
) -> T.Compose:
    """按 split 选管线：`augment=None` 时 train → default，eval → none。"""
    if not train:
        return eval_transform(size)
    return train_transform(size, augment or "default", scale, randaugment)


# --------------------------------------------------------------------------- #
# 强增强视图（consreg 一致性正则用，见 methods/consreg.py）
# --------------------------------------------------------------------------- #
_STRONG_MEAN = torch.tensor(CLIP_MEAN).view(3, 1, 1)
_STRONG_STD = torch.tensor(CLIP_STD).view(3, 1, 1)


def strong_view() -> T.Compose:
    """在**已归一化**的弱视图之上再加**光度**强增强（FixMatch 式，consreg 用）。

    弱视图已是「RandomResizedCrop + 翻转 + 归一化」的张量；强视图 =
    反归一化 → ColorJitter → 再归一化。细粒度任务不能裁掉判别部位，故强增强
    只做光度扰动（幅度与 `train_transform(augment="strong")` 统一）；几何不变性
    已由弱视图的 RandomResizedCrop + 翻转覆盖，两轴互补。

    输入/输出均为 CLIP 口径的归一化张量，可直接喂给 image encoder。
    """
    return T.Compose(
        [
            T.Lambda(lambda t: t * _STRONG_STD.to(t.device) + _STRONG_MEAN.to(t.device)),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            T.Lambda(lambda t: (t - _STRONG_MEAN.to(t.device)) / _STRONG_STD.to(t.device)),
        ]
    )
