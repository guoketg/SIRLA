"""make_lt.py —— 从「干净且均衡」的源数据集构造长尾训练集（G1 第 1 步）。

职责：把均衡源集（CIFAR-10/100 的 pickle，或任意 `<class>/*.jpg` 图像目录）
转成**长尾训练 manifest + 均衡测试 manifest**，供 `inject_noise.py` 继续加噪。

长尾公式（照抄 LTNLL 社区标准，见 `prd/paper/03-datasets.md` §2.1）：

    n_i = n_max * IF^(-i / (C - 1))

其中 `n_max` 默认取源集每类可用样本数（保证抽样不超额），`IF` 即不平衡因子。

用法：

```bash
cd /root/code/NLPrompt

# CIFAR-100（pickle → 先落盘成图片目录，再生成 manifest）
PYTHONPATH=. ./.venv/bin/python -m src.ltnll.data.make_lt \
    --source cifar100 --data-root /root/datasets/cifar/cifar-100-python \
    --out-dir /root/datasets/ltnll/cifar100/IF100 \
    --imbalance-factor 100 --seed 0

# 已经是 <class>/*.jpg 目录的数据集（Tiny-ImageNet / Food-101 等）
PYTHONPATH=. ./.venv/bin/python -m src.ltnll.data.make_lt \
    --source folder --data-root /root/datasets/tiny-imagenet-200/train \
    --out-dir /root/datasets/ltnll/tiny200/IF100 --imbalance-factor 100
```

产出（都在 `--out-dir` 下）：

| 文件 | 内容 |
|------|------|
| `train_clean.jsonl` | 长尾训练集，**干净标签**（`label == clean_label`，`is_noisy == 0`） |
| `test.jsonl` | 均衡测试集（不做长尾、不加噪） |
| `meta.json` | 类别数 / IF / seed / 每类样本数 / manifest 的 `root` |

⚠️ 测试集**必须保持均衡且干净**——长尾与噪声只作用于训练集，
否则无法与 LTNLL 社区的数字对齐（见 03-datasets.md §2.1）。
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

from ..utils import DATA_SEED, ensure_dir, save_json, set_seed
from .manifest import UNKNOWN, write_manifest

IMAGE_EXT = ".png"
VALID_IMAGE_SUFFIX = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# --------------------------------------------------------------------------- #
# 源数据集读取
# --------------------------------------------------------------------------- #
def _load_pickle(path: Path) -> dict:
    with path.open("rb") as f:
        return pickle.load(f, encoding="latin1")


def _load_cifar(root: Path, name: str):
    """读 CIFAR pickle，返回 (train_x, train_y, test_x, test_y, num_classes)。

    train_x / test_x: uint8 数组 [N, H, W, 3]（H=W=32）
    """
    if name == "cifar10":
        xs, ys = [], []
        for i in range(1, 6):
            d = _load_pickle(root / f"data_batch_{i}")
            xs.append(d["data"])
            ys.extend(d["labels"])
        tr_x = np.concatenate(xs, axis=0)
        tr_y = np.asarray(ys, dtype=np.int64)
        te = _load_pickle(root / "test_batch")
        te_x, te_y = te["data"], np.asarray(te["labels"], dtype=np.int64)
        num_classes = 10
    elif name == "cifar100":
        tr = _load_pickle(root / "train")
        te = _load_pickle(root / "test")
        tr_x = tr["data"]
        tr_y = np.asarray(tr["fine_labels"], dtype=np.int64)  # 用 fine label，与社区一致
        te_x = te["data"]
        te_y = np.asarray(te["fine_labels"], dtype=np.int64)
        num_classes = 100
    else:  # pragma: no cover - argparse 已限定
        raise ValueError(f"unknown cifar source: {name}")

    to_img = lambda x: x.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return to_img(tr_x), tr_y, to_img(te_x), te_y, num_classes


def _load_folder(root: Path):
    """读 `<class_dir>/*.jpg` 目录，返回 (paths_rel, labels, class_names)。

    类别名 = 子目录名，按 **字典序** 排序（保证多次运行结果一致）。
    """
    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if not class_dirs:
        raise RuntimeError(f"no class sub-directory found under {root}")

    paths, labels, names = [], [], []
    for cid, cdir in enumerate(class_dirs):
        files = sorted(
            p for p in cdir.rglob("*") if p.suffix.lower() in VALID_IMAGE_SUFFIX
        )
        if not files:
            raise RuntimeError(f"class dir has no image: {cdir}")
        paths.extend(str(p.relative_to(root)) for p in files)
        labels.extend([cid] * len(files))
        names.append(cdir.name)
    return paths, np.asarray(labels, dtype=np.int64), names


# --------------------------------------------------------------------------- #
# 长尾划分
# --------------------------------------------------------------------------- #
def lt_class_counts(num_classes: int, imbalance_factor: float, n_max: int) -> np.ndarray:
    """指数衰减类频 `n_i = n_max * IF^(-i/(C-1))`，至少 1 张。"""
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2 for a long-tailed split")
    exp = np.linspace(0.0, 1.0, num_classes)  # i / (C - 1)
    counts = n_max * np.power(float(imbalance_factor), -exp)
    return np.maximum(np.rint(counts).astype(np.int64), 1)


def sample_lt_indices(labels: np.ndarray, counts: np.ndarray, rng: np.random.Generator):
    """按 `counts` 从每类无放回抽样，返回选中的全局下标（已打乱）。"""
    idx = []
    for c, n_c in enumerate(counts):
        pool = np.flatnonzero(labels == c)
        if n_c > pool.size:
            raise RuntimeError(
                f"class {c}: requested {n_c} but only {pool.size} available. "
                f"降低 --n-max 或 --imbalance-factor。"
            )
        idx.append(rng.choice(pool, size=int(n_c), replace=False))
    idx = np.concatenate(idx)
    rng.shuffle(idx)
    return idx


# --------------------------------------------------------------------------- #
# 落盘（仅 CIFAR 需要：pickle 不能当图片目录用）
# --------------------------------------------------------------------------- #
def dump_cifar_images(
    arr: np.ndarray,
    labels: np.ndarray,
    out_dir: Path,
    prefix: str,
    rel_prefix: str,
):
    """把 CIFAR 的 [N,32,32,3] uint8 写进 `<out_dir>/<class>/<prefix>_i.png`。

    一次落盘、多个 IF 复用：不同 IF 只是从这批图里抽不同子集。

    Args:
        rel_prefix: 返回路径的前缀（"train" / "test"），使路径相对于
            **image root**（而不是 image root/train），与 `meta.json` 的
            `root` 字段口径一致。
    """
    out_dir = ensure_dir(out_dir)
    rel_paths = [None] * len(arr)
    per_class_seen = {}
    for i in range(len(arr)):
        y = int(labels[i])
        k = per_class_seen.get(y, 0)
        per_class_seen[y] = k + 1
        cdir = ensure_dir(out_dir / str(y))
        Image.fromarray(arr[i]).save(cdir / f"{prefix}_{k:06d}{IMAGE_EXT}")
        rel_paths[i] = f"{rel_prefix}/{y}/{prefix}_{k:06d}{IMAGE_EXT}"
    return rel_paths


def load_dumped_images(img_dir: Path, num_classes: int, rel_prefix: str):
    """读回已落盘的 `<class>/*.png` 目录；不完整则返回 None。

    用于跨 IF 复用同一次 dump（IF=10/50/100 只需要一份图片）。

    Args:
        rel_prefix: 路径前缀（"train" / "test"），与 `dump_cifar_images` 对齐。
    """
    if not img_dir.is_dir():
        return None
    paths, labels = [], []
    for c in range(num_classes):
        cdir = img_dir / str(c)
        if not cdir.is_dir():
            return None
        files = sorted(cdir.glob(f"*{IMAGE_EXT}"))
        if not files:
            return None
        paths.extend(f"{rel_prefix}/{c}/{p.name}" for p in files)
        labels.extend([c] * len(files))
    return paths, np.asarray(labels, dtype=np.int64)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def build(args) -> Path:
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    out_dir = ensure_dir(args.out_dir)
    data_root = Path(args.data_root).expanduser().resolve()

    # 1) 读源集，统一成 (paths, labels, num_classes)
    if args.source in ("cifar10", "cifar100"):
        num_classes = 10 if args.source == "cifar10" else 100
        class_names = [str(i) for i in range(num_classes)]
        img_root = ensure_dir(Path(args.image_dir) if args.image_dir else out_dir / "images")

        # 图片一次落盘、多个 IF 复用（否则每个 IF 都要重 dump 60k 张）
        cached_tr = load_dumped_images(img_root / "train", num_classes, "train")
        cached_te = load_dumped_images(img_root / "test", num_classes, "test")
        if cached_tr is not None and cached_te is not None:
            print(f"[make_lt] 复用已落盘图片 {img_root}（跳过 dump）")
            tr_paths, tr_y = cached_tr
            te_paths, te_y = cached_te
        else:
            tr_x, tr_y, te_x, te_y, num_classes = _load_cifar(data_root, args.source)
            print(f"[make_lt] dumping train images -> {img_root / 'train'}")
            tr_paths = dump_cifar_images(tr_x, tr_y, img_root / "train", "tr", "train")
            print(f"[make_lt] dumping test images  -> {img_root / 'test'}")
            te_paths = dump_cifar_images(te_x, te_y, img_root / "test", "te", "test")
        manifest_root = str(img_root)
    else:
        tr_paths, tr_y, class_names = _load_folder(data_root / args.train_subdir)
        num_classes = len(class_names)
        te_paths, te_y = None, None
        if args.test_subdir:
            te_dir = data_root / args.test_subdir
            if te_dir.is_dir():
                te_paths, te_y, te_names = _load_folder(te_dir)
                if te_names != class_names:
                    raise RuntimeError(
                        f"test 类别与 train 不一致：{te_names[:3]} vs {class_names[:3]}"
                    )
        manifest_root = str(data_root)

    # 2) 长尾训练划分
    per_class_avail = int(np.bincount(tr_y, minlength=num_classes).min())
    n_max = args.n_max if args.n_max and args.n_max > 0 else per_class_avail
    if n_max > per_class_avail:
        print(f"[make_lt] ⚠️ n_max {n_max} > 可用每类 {per_class_avail}，已收敛到 {per_class_avail}")
        n_max = per_class_avail

    counts = lt_class_counts(num_classes, args.imbalance_factor, n_max)
    if args.permute_class_order:
        # 打乱"哪个类拿多少样本"，避免类别 0 永远最多的伪规律
        counts = counts[rng.permutation(num_classes)]
    tr_idx = sample_lt_indices(tr_y, counts, rng)

    # ⚠️ --real-noise（决策 D7）：源集**本身带噪**（如 Food-101N / Clothing1M 的 folder 模式），
    # 目录名不等于真值 → clean_label / is_noisy 一律写 UNKNOWN(-1)。
    # 不写 -1 的话下游会把"噪声标签"当干净标签算噪声率，得到 0% 的假结果。
    tr_clean = UNKNOWN if args.real_noise else None
    tr_flag = UNKNOWN if args.real_noise else 0
    train_records = [
        {
            "path": tr_paths[i],
            "label": int(tr_y[i]),
            "clean_label": int(tr_y[i]) if tr_clean is None else tr_clean,
            "is_noisy": tr_flag,
        }
        for i in tr_idx
    ]

    # 3) 测试集：均衡 + 干净，原样全量保留
    # ⚠️ 必须打乱：dump 是按类别顺序落盘的，不打乱的话 manifest 前 N 条全是同一类，
    # 后面取子集做冒烟评估时会得到荒谬的数字（G3 一定会踩）。
    test_records = []
    if te_paths is not None:
        te_order = np.arange(len(te_paths))
        rng.shuffle(te_order)
        test_records = [
            {
                "path": te_paths[i],
                "label": int(te_y[i]),
                "clean_label": int(te_y[i]),
                "is_noisy": 0,
            }
            for i in te_order
        ]

    write_manifest(out_dir / "train_clean.jsonl", train_records)
    if test_records:
        write_manifest(out_dir / "test.jsonl", test_records)

    # 4) meta
    save_json(
        out_dir / "meta.json",
        {
            "dataset": args.source,
            "root": manifest_root,
            "num_classes": num_classes,
            "class_names": class_names,
            "imbalance_factor": args.imbalance_factor,
            "n_max": int(n_max),
            "permute_class_order": bool(args.permute_class_order),
            "seed": args.seed,
            "n_train": len(train_records),
            "n_test": len(test_records),
            "train_class_counts": [int(c) for c in counts],
            "actual_imbalance_factor": float(counts.max() / max(counts.min(), 1)),
            "noise": None,  # 由 inject_noise.py 填充
            "real_noise": bool(args.real_noise),  # D7：True 时 train 无干净标签真值
        },
    )

    print(
        f"[make_lt] ✅ {args.source} IF={args.imbalance_factor} seed={args.seed}\n"
        f"          train={len(train_records)} (max {counts.max()} / min {counts.min()} "
        f"per class), test={len(test_records)}\n"
        f"          -> {out_dir}"
    )
    return out_dir


def parse_args():
    p = argparse.ArgumentParser(
        description="构造长尾训练集 manifest（G1）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--source",
        default="cifar100",
        choices=["cifar10", "cifar100", "folder"],
        help="源数据集类型；folder = <class>/*.jpg 目录",
    )
    p.add_argument("--data-root", required=True, help="源数据集根目录")
    p.add_argument("--train-subdir", default="train", help="folder 模式下的训练子目录")
    p.add_argument(
        "--test-subdir",
        default="",
        help="folder 模式下的测试子目录（留空 = 该数据集暂无测试集）",
    )
    p.add_argument("--out-dir", required=True, help="manifest 输出目录")
    p.add_argument(
        "--image-dir",
        default="",
        help="图片目录；留空 = <out-dir>/images。多个 IF 共享同一目录可避免重复落盘",
    )
    p.add_argument(
        "--imbalance-factor", type=float, default=100.0, help="不平衡因子 IF"
    )
    p.add_argument("--n-max", type=int, default=0, help="头部类样本数；0 = 取源集每类可用数")
    p.add_argument(
        "--permute-class-order",
        action="store_true",
        help="打乱类→样本数的分配（默认按类别索引顺序，与社区实现一致）",
    )
    p.add_argument("--seed", type=int, default=DATA_SEED, help="划分用随机种子（D3：数据 seed 固定，不随实验 seed 变）")
    p.add_argument(
        "--real-noise",
        action="store_true",
        help="源集本身带真实噪声（folder 模式）：train 的 clean_label/is_noisy 写 -1（D7）",
    )
    return p.parse_args()


def main():
    build(parse_args())


if __name__ == "__main__":
    main()
