"""CIFAR-100N(-LT) → LTNLL manifest。**独立脚本，不改 build_real.py**。

职责：把 **CIFAR-100N**（真实**人工**标注噪声）转成 LTNLL manifest，可选长尾重采样。

为什么单独一个脚本（不塞进 `build_real.py`）：

| 数据集 | 噪声来源 | **训练集有真值？** |
|---|---|---|
| WebFG-496 / Food-101N / WebVision | 网络爬取，天生带噪 | ❌（`-1` 契约，决策 D7） |
| **CIFAR-100N** | 众包标注错误 | ✅ **有 `clean_label`** |

有真值 ⇒ **这是唯一能算"检测 P/R / 估计噪声率下降曲线"的真实集**（04 §1 的 **E9**）。
因此这里**不能**套 -1 契约，必须把 `clean_label` / `is_noisy` 一起写进 train manifest。

图片不重新落盘：直接复用 `make_lt.py` 已 dump 的
`/root/datasets/ltnll/cifar100/images/{train,test}/<class>/{tr,te}_{k:06d}.png`，
按**同一套顺序规则**（遍历原始 pickle 顺序、类内序号递增）重建 index → path 映射。
（CIFAR-100N 的标注数组与 CIFAR-100 train 的原始顺序一一对应，脚本内做断言校验。）

⚠️ 长尾口径：`--lt-by clean` 按**真实类频**构造长尾分布（默认，IF 可控且可复现）；
`--lt-by noisy` 按噪声标签的类频采样（更贴近"我们只观测到噪声标签"的现实，但 IF 不精确）。
两种都保留，论文里要写明用了哪种。

用法：
```bash
cd /root/code/NLPrompt
# 均衡版（50,000 条，噪声率 ≈40.2%）
PYTHONPATH=. OMP_NUM_THREADS=4 ./.venv/bin/python -m src.ltnll.data.build_cifar100n \
    --out-dir /root/datasets/ltnll/cifar100n/natural

# 长尾版（IF=100）
PYTHONPATH=. OMP_NUM_THREADS=4 ./.venv/bin/python -m src.ltnll.data.build_cifar100n \
    --out-dir /root/datasets/ltnll/cifar100n/IF100 --imbalance-factor 100
```
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

from ..utils import DATA_SEED, ensure_dir, save_json, set_seed
from .make_lt import lt_class_counts, sample_lt_indices
from .manifest import write_manifest

CIFAR100_TRAIN = 50_000
CIFAR100_TEST = 10_000
NUM_CLASSES = 100
IMAGE_EXT = ".png"


# --------------------------------------------------------------------------- 读


def _load_pickle_labels(root: Path, split: str) -> np.ndarray:
    """读 CIFAR-100 pickle 的 fine label（顺序 = 数据集原始顺序）。"""
    f = root / split
    if not f.is_file():
        raise RuntimeError(f"CIFAR-100 缺少 {f}（--cifar-root 指到 cifar-100-python/）")
    with f.open("rb") as fh:
        d = pickle.load(fh, encoding="latin1")
    key = "fine_labels"
    if key not in d:
        raise RuntimeError(f"{f} 里没有 {key!r}（keys={list(d)[:6]}）")
    return np.asarray(d[key], dtype=np.int64)


def _load_human(pt_path: Path):
    """读 CIFAR-N 的 `CIFAR-100_human.pt` → (noisy, clean)。

    ⚠️ torch 2.6 起 `weights_only=True` 是默认，而这个文件含 numpy 对象 → 必须显式关掉。
    """
    if not pt_path.is_file():
        raise RuntimeError(f"找不到 CIFAR-N 标注文件：{pt_path}")
    d = torch.load(pt_path, map_location="cpu", weights_only=False)
    noisy = np.asarray(d["noisy_label"], dtype=np.int64)
    clean = np.asarray(d["clean_label"], dtype=np.int64)
    return noisy, clean


def _rebuild_paths(labels: np.ndarray, prefix: str, rel_prefix: str) -> list[str]:
    """按 `make_lt.dump_cifar_images` 的同一套规则重建相对路径（不落盘）。"""
    seen: dict[int, int] = {}
    out: list[str] = []
    for y in labels:
        y = int(y)
        k = seen.get(y, 0)
        seen[y] = k + 1
        out.append(f"{rel_prefix}/{y}/{prefix}_{k:06d}{IMAGE_EXT}")
    return out


# ------------------------------------------------------------------------- 构建


def build(args) -> Path:
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    cifar_root = Path(args.cifar_root).expanduser().resolve()
    pt_path = Path(args.human_pt).expanduser().resolve()
    img_root = Path(args.image_dir).expanduser().resolve()
    out_dir = ensure_dir(args.out_dir)

    tr_y = _load_pickle_labels(cifar_root, "train")
    te_y = _load_pickle_labels(cifar_root, "test")
    noisy, clean = _load_human(pt_path)

    if len(tr_y) != CIFAR100_TRAIN or len(noisy) != CIFAR100_TRAIN:
        raise RuntimeError(f"规模不符：cifar train={len(tr_y)} / human={len(noisy)}（都应 50000）")

    # ⚠️ 顺序校验：CIFAR-N 的 clean_label 必须与 CIFAR-100 原始标签逐条一致，
    # 否则下面的 index→path 映射整体错位，整个 manifest 就是错的。
    agree = float((clean == tr_y).mean())
    if agree < 0.999:
        raise RuntimeError(
            f"标注顺序与 CIFAR-100 原始顺序不一致（一致率 {agree:.4f}）→ 拒绝生成，避免路径错位"
        )
    print(f"[cifar100n] 顺序校验通过：clean_label 与 CIFAR-100 原始标签一致率 {agree:.4f}")

    real_rate = float((noisy != clean).mean())
    print(f"[cifar100n] 真实人工噪声率 = {real_rate:.4f}（{int((noisy != clean).sum())}/{len(noisy)}）")

    tr_paths = _rebuild_paths(tr_y, "tr", "train")
    te_paths = _rebuild_paths(te_y, "te", "test")

    # 长尾重采样（IF<=1 = 保留均衡的 500/类）
    idx = np.arange(len(tr_paths))
    if args.imbalance_factor and args.imbalance_factor > 1:
        freq_src = clean if args.lt_by == "clean" else noisy
        counts = lt_class_counts(NUM_CLASSES, args.imbalance_factor, n_max=args.n_max)
        idx = sample_lt_indices(freq_src, counts, rng)
        print(
            f"[cifar100n] 长尾重采样 IF={args.imbalance_factor} (by {args.lt_by}) "
            f"→ train={len(idx)}（max {counts.max()} / min {counts.min()}）"
        )

    if args.verify:
        keep = [i for i in idx if (img_root / tr_paths[i]).is_file()]
        if len(keep) != len(idx):
            print(f"[cifar100n] ⚠️ 丢弃 {len(idx) - len(keep)} 条不存在的图片")
        idx = np.asarray(keep, dtype=np.int64)
    keep_te = [i for i in range(len(te_paths)) if (img_root / te_paths[i]).is_file()] if args.verify \
        else list(range(len(te_paths)))
    if len(keep_te) != CIFAR100_TEST:
        print(f"[cifar100n] ⚠️ test 只找到 {len(keep_te)}/{CIFAR100_TEST} 张图片")

    idx = np.asarray(idx, dtype=np.int64)
    rng.shuffle(idx)  # 不打乱的话 --limit-train 冒烟只会见到第 0 类

    train_records = [
        {
            "path": tr_paths[i],
            "label": int(noisy[i]),
            "clean_label": int(clean[i]),
            "is_noisy": int(noisy[i] != clean[i]),
        }
        for i in idx
    ]
    test_records = [
        {"path": te_paths[i], "label": int(te_y[i]), "clean_label": int(te_y[i]), "is_noisy": 0}
        for i in keep_te
    ]

    write_manifest(out_dir / "train.jsonl", train_records)
    write_manifest(out_dir / "test.jsonl", test_records)

    y_tr = np.asarray([r["label"] for r in train_records], dtype=np.int64)
    counts_tr = np.bincount(y_tr, minlength=NUM_CLASSES)
    save_json(
        out_dir / "meta.json",
        {
            "dataset": "cifar100n",
            "root": str(img_root),
            "num_classes": NUM_CLASSES,
            "class_names": [str(i) for i in range(NUM_CLASSES)],
            "imbalance_factor": float(args.imbalance_factor) if args.imbalance_factor else None,
            "lt_by": args.lt_by,
            "n_max": int(args.n_max),
            "train_class_counts": [int(c) for c in counts_tr],
            "test_size": len(test_records),
            "real_noise": True,
            "has_clean_train": True,          # ← 与 -1 契约的真实集区分开的唯一标志
            "actual_noise_rate": real_rate,
            "noise": {"type": "human", "target_rate": None},
            "seed": int(args.seed),
        },
    )

    print(
        f"[cifar100n] ✅ -> {out_dir}\n"
        f"            train={len(train_records)} (max {counts_tr.max()} / min {counts_tr.min()}, "
        f"IF={counts_tr.max() / max(counts_tr.min(), 1):.1f}) | 组内实际噪声率 "
        f"{np.mean([r['is_noisy'] for r in train_records]):.4f}\n"
        f"            test ={len(test_records)} | 训练集**带真值** → 可用于 E9 检测 P/R"
    )
    return out_dir


def parse_args():
    p = argparse.ArgumentParser(
        description="CIFAR-100N(-LT) → LTNLL manifest（真实人工噪声，训练集带真值）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--cifar-root", default="/root/datasets/cifar/cifar-100-python",
                   help="CIFAR-100 pickle 目录（含 train / test）")
    p.add_argument("--human-pt", default="/root/datasets/cifar-n/data/CIFAR-100_human.pt",
                   help="CIFAR-N 人工标注文件")
    p.add_argument("--image-dir", default="/root/datasets/ltnll/cifar100/images",
                   help="make_lt.py 已落盘的图片根目录（不重新落盘）")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--imbalance-factor", type=float, default=0, help=">1 做长尾重采样；0/1 = 均衡")
    p.add_argument("--lt-by", choices=["clean", "noisy"], default="clean",
                   help="长尾按哪套标签的类频采样（默认 clean：IF 精确可控）")
    p.add_argument("--n-max", type=int, default=500, help="头部类样本数（CIFAR-100 每类上限 500）")
    p.add_argument("--no-verify", dest="verify", action="store_false", default=True,
                   help="跳过图片存在性检查")
    p.add_argument("--seed", type=int, default=DATA_SEED)
    return p.parse_args()


def main():
    build(parse_args())


if __name__ == "__main__":
    main()
