"""manifest —— LTNLL 全部数据集的统一中间表示。

职责：定义样本记录格式，并提供读写与统计工具。

设计意图（见 `prd/paper/08-implementation-plan.md` §5 推进顺序）：
所有数据集（合成的 CIFAR-LT、真实的 Food-101N / WebFG-496 / mini-WebVision）
都先被 `make_lt.py` 之类的构造脚本转成 manifest（JSONL），
下游 Dataset **只读 manifest**。这样"数据构造"与"训练"彻底解耦，
换噪声设定 = 换一行命令行参数，不用重跑数据准备。

记录字段（JSONL 每行一条）：

| 字段 | 类型 | 含义 |
|------|------|------|
| `path` | str | 图像路径，**相对 `meta.json` 里的 `root`** |
| `label` | int | 训练时使用的标签（注入噪声后即 noisy label） |
| `clean_label` | int | 干净标签；真实噪声数据集填 `-1`（不可知） |
| `is_noisy` | int | 1 = `label` 与真实类别不一致；真实噪声数据集填 `-1`（不可知） |

约定：真实噪声集（Food-101N / WebFG-496 / mini-WebVision）不掌握 clean 标签，
`clean_label` 与 `is_noisy` 一律为 `-1`；下游代码必须先判断 `-1` 再使用，
**不要把 -1 当成类别索引**。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# 写入顺序即字段顺序
FIELDS = ("path", "label", "clean_label", "is_noisy")

# 真实噪声集表示"不可知"的哨兵值
UNKNOWN = -1


def read_manifest(path):
    """读 JSONL manifest，返回 `list[dict]`。"""
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec.setdefault("clean_label", UNKNOWN)
            rec.setdefault("is_noisy", UNKNOWN)
            records.append(rec)
    return records


def write_manifest(path, records) -> Path:
    """写 JSONL manifest（父目录自动创建），返回路径。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(
                json.dumps(
                    {k: rec[k] for k in FIELDS if k in rec},
                    ensure_ascii=False,
                )
                + "\n"
            )
    return path


def labels_of(records, key: str = "label") -> np.ndarray:
    """取出某一标签字段为 int64 数组。"""
    return np.asarray([r[key] for r in records], dtype=np.int64)


def class_counts(records, num_classes: int, key: str = "label") -> np.ndarray:
    """每类样本数，长度 `num_classes`。"""
    return np.bincount(labels_of(records, key), minlength=num_classes)


def group_masks(counts, many: int = 100, med: int = 20) -> dict:
    """按**每类训练样本数**划分 Many / Medium / Few。

    阈值取社区惯例（长尾论文常用 100 / 20），可用参数覆盖以适配不同规模的数据集
    （例如 Food-101N-LT 的 n_max 很大，应相应放大）。

    Returns:
        dict[str, np.ndarray[bool]]: 键为 `many` / `medium` / `few`，
        每个都是长度 `num_classes` 的布尔掩码。
    """
    counts = np.asarray(counts)
    return {
        "many": counts > many,
        "medium": (counts >= med) & (counts <= many),
        "few": counts < med,
    }


def imbalance_factor(counts) -> float:
    """实际不平衡因子 = max / min（min 为 0 时退化为 max）。"""
    counts = np.asarray(counts, dtype=np.float64)
    return float(counts.max() / max(counts.min(), 1.0))
