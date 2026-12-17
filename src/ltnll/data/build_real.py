"""build_real.py —— 真实噪声数据集 → LTNLL manifest（**G1 扩展**）。

职责：把 **WebFG-496 / Food-101N / (mini-)WebVision** 三个天然带噪的真实数据集，
转成与合成 CIFAR-LT 完全同构的 manifest，使 G2（`LTNLLDataset`）与 G3（`engine/train.py`）
**一行都不用改**就能在真实噪声上训练。

与 `make_lt.py` 的分工（别混用）：

| 脚本 | 输入 | 噪声来源 |
|------|------|---------|
| `make_lt.py` | 干净且均衡的源集（CIFAR / 任意 folder） | 无；长尾划分后交给 `inject_noise.py` **注入** |
| `build_real.py` | 天然带噪的真实集 | **天生就有**，不存在"注入"这一步 |

⚠️ **-1 契约（决策 D7）**：真实噪声集拿不到干净标签真值，
训练集一律 `clean_label == is_noisy == UNKNOWN(-1)`；
**测试集是干净集**（WebFG-496 的 val、Food-101 的 test、WebVision 的 val），照常给真值。
下游必须先用 `ds.has_clean` 判断，不要把 -1 当类别索引。

产物（都在 `--out-dir` 下）：

| 文件 | 内容 |
|------|------|
| `train.jsonl` | 训练集，**真实噪声**（`clean_label = is_noisy = -1`） |
| `test.jsonl` | 干净测试集（`label == clean_label`，`is_noisy = 0`） |
| `meta.json` | `dataset` / `root` / `num_classes` / `class_names` / `imbalance_factor` / `train_class_counts` |

用法：

```bash
cd /root/code/NLPrompt

# WebFG-496（真实噪声 + 细粒度，最贴近原始数据；天然分布，IF=0）
PYTHONPATH=. ./.venv/bin/python -m src.ltnll.data.build_real \
    --dataset webfg496 --data-root /root/datasets/webfg496 \
    --out-dir /root/datasets/ltnll/webfg496/natural

# Food-101N-LT（E2 要求：IF=100 的长尾重采样版）
PYTHONPATH=. ./.venv/bin/python -m src.ltnll.data.build_real \
    --dataset food101n --data-root /root/datasets/food101n \
    --out-dir /root/datasets/ltnll/food101n/IF100 --imbalance-factor 100

# Food-101N 天然分布版
PYTHONPATH=. ./.venv/bin/python -m src.ltnll.data.build_real \
    --dataset food101n --data-root /root/datasets/food101n \
    --out-dir /root/datasets/ltnll/food101n/natural

# mini-WebVision（默认只取前 50 类；本机的 filelist 实为 1000 类完整 google 子集）
PYTHONPATH=. ./.venv/bin/python -m src.ltnll.data.build_real \
    --dataset webvision --data-root /root/datasets/Mini-WebVision \
    --out-dir /root/datasets/ltnll/webvision50/natural --num-classes 50
```

⚠️ 本机 `Mini-WebVision/` **不是** 50 类的 mini 版，而是 **1000 类 google 子集**
（`train_filelist_google.txt` 980,449 条 / `val_filelist.txt` 50,000 条）。
`--num-classes 50` 即按 `label < 50` 过滤出社区标准的 mini-WebVision；
`--num-classes 0` = 全 1000 类（不推荐，跑不动）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..utils import DATA_SEED, ensure_dir, save_json, set_seed
from .make_lt import _load_folder, lt_class_counts, sample_lt_indices
from .manifest import UNKNOWN, write_manifest

# WebFG-496 的三个子集的**固定顺序**：决定全局类别 id 的排布，改动会让已有 manifest 失效。
WEBFG496_SUBSETS = ("web-bird", "web-aircraft", "web-car")  # 200 + 100 + 196 = 496


# --------------------------------------------------------------------------- #
# 各数据集的读取：统一返回 (train_items, test_items, class_names)
#   item = (相对 data-root 的路径, 全局类别 id)
# --------------------------------------------------------------------------- #
def _load_webfg496(root: Path):
    """WebFG-496 = web-bird(200) + web-aircraft(100) + web-car(196)。

    训练集是网络爬取的（**噪声**）；val 来自原始干净集（CUB / FGVC-Aircraft / Stanford Cars），
    按社区惯例**视作干净测试集**。
    """
    train, test, class_names = [], [], []
    offset = 0
    for sub in WEBFG496_SUBSETS:
        tr_dir, te_dir = root / sub / "train", root / sub / "val"
        for d in (tr_dir, te_dir):
            if not d.is_dir():
                raise RuntimeError(f"WebFG-496 缺少目录: {d}")

        tr_paths, tr_y, names = _load_folder(tr_dir)
        te_paths, te_y, te_names = _load_folder(te_dir)
        if te_names != names:
            raise RuntimeError(f"{sub}: val 类别与 train 不一致（{te_names[:3]} vs {names[:3]}）")

        train += [(f"{sub}/train/{p}", offset + int(y)) for p, y in zip(tr_paths, tr_y)]
        test += [(f"{sub}/val/{p}", offset + int(y)) for p, y in zip(te_paths, te_y)]
        class_names += [f"{sub}/{n}" for n in names]
        offset += len(names)
    return train, test, class_names


def _load_food101n(root: Path):
    """Food-101N：train 天然带噪（310,009）；test = Food-101 干净测试集软链（25,250）。

    测试集必须是 Food-101 的 test split（不是 Food-101N 的 train），否则指标没有意义。
    本机 `test/` 是 25,250 条软链（已核验 0 条断链）。
    """
    tr_dir, te_dir = root / "train", root / "test"
    for d in (tr_dir, te_dir):
        if not d.is_dir():
            raise RuntimeError(f"Food-101N 缺少目录: {d}")

    tr_paths, tr_y, names = _load_folder(tr_dir)
    te_paths, te_y, te_names = _load_folder(te_dir)
    if te_names != names:
        raise RuntimeError(f"Food-101N: test 类别与 train 不一致（{te_names[:3]} vs {names[:3]}）")

    train = [(f"train/{p}", int(y)) for p, y in zip(tr_paths, tr_y)]
    test = [(f"test/{p}", int(y)) for p, y in zip(te_paths, te_y)]
    return train, test, names


def _read_filelist(path: Path, prefix: str, num_classes: int):
    """读 WebVision 的 `info/*_filelist.txt`（每行 `<rel_path> <label>`）。

    Args:
        prefix: 加到路径前的目录前缀（train 图在 `train/`，val 图在 `val/`），
            使 manifest 里的路径相对**同一个** `root`。
        num_classes: >0 时只保留 `label < num_classes`（取前 N 类 = mini 版）。
    """
    if not path.is_file():
        raise RuntimeError(f"WebVision filelist 不存在: {path}")
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            rel, y = parts[0], int(parts[1])
            if num_classes and y >= num_classes:
                continue
            items.append((prefix + rel, y))
    return items


def _load_webvision(root: Path, num_classes: int):
    """(mini-)WebVision：google 子集 train + val。

    本机 `Mini-WebVision/` 实测为 **1000 类**完整 google 子集：
    `train_filelist_google.txt` 980,449 条、`val_filelist.txt` 50,000 条（每类 50 张）。
    `num_classes=50` → 过滤出社区标准的 mini-WebVision（WebVision-50）。
    """
    train = _read_filelist(root / "info" / "train_filelist_google.txt", "train/", num_classes)
    test = _read_filelist(root / "info" / "val_filelist.txt", "val/", num_classes)
    if not train or not test:
        raise RuntimeError(f"WebVision filelist 过滤后为空（num_classes={num_classes}）")

    n_cls = num_classes if num_classes else max(y for _, y in train) + 1
    names: list[str] = []
    syn = root / "info" / "synsets.txt"
    if syn.is_file():
        names = [ln.strip().split()[0] for ln in syn.open("r", encoding="utf-8") if ln.strip()]
        names = names[:n_cls]
    if len(names) != n_cls:  # 兜底：synsets 缺失或数量对不上就用索引
        names = [str(i) for i in range(n_cls)]
    return train, test, names


CLOTHING1M_CLASSES = [
    "T-shirt", "Shirt", "Knitwear", "Chiffon", "Trousers", "Skirt", "Dress",
    "Suit", "Down_coat", "Jacket", "Wind_breaker", "Shorts", "Scarf", "Hoodie",
]


def _load_clothing1m(root: Path):
    """Clothing-1M：noisy_train 天然带噪（1,000,000）；test = clean_test（干净，10,526）。

    标签即目录名（0..13），目录本身就是 noisy/clean 标签；noisy 标签直接读
    `annotations/noisy_label_kv.txt`（比扫 1M 次盘快）。clean_test 用目录名当标签。
    val 不进训练：由 pipeline 的 `--val-ratio` 从 train 切 10% 作带噪验证集。
    """
    tr_root, te_root = root / "noisy_train", root / "clean_test"
    for d in (tr_root, te_root):
        if not d.is_dir():
            raise RuntimeError(f"Clothing-1M 缺少目录: {d}")

    train = []
    kv = root / "annotations" / "noisy_label_kv.txt"
    if not kv.is_file():
        raise RuntimeError(f"Clothing-1M 缺少 {kv}")
    with kv.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p, y = line.rsplit(" ", 1)  # 路径无空格，标签在末位
            train.append((p, int(y)))

    test = []
    for sub in sorted(te_root.iterdir()):
        if not sub.is_dir():
            continue
        y = int(sub.name)
        for f in sub.iterdir():
            test.append((f"clean_test/{sub.name}/{f.name}", y))

    if len(CLOTHING1M_CLASSES) != 14:
        raise RuntimeError("Clothing-1M 类别数应为 14")
    return train, test, list(CLOTHING1M_CLASSES)


LOADERS = {
    "webfg496": lambda root, args: _load_webfg496(root),
    "food101n": lambda root, args: _load_food101n(root),
    "webvision": lambda root, args: _load_webvision(root, args.num_classes),
    "clothing1m": lambda root, args: _load_clothing1m(root),
}


# --------------------------------------------------------------------------- #
# 通用后处理
# --------------------------------------------------------------------------- #
def _cap_per_class(items, limit: int, rng: np.random.Generator):
    """每类最多保留 `limit` 条（冒烟用；按类分组后随机抽）。"""
    by_class: dict[int, list] = {}
    for p, y in items:
        by_class.setdefault(y, []).append((p, y))
    out = []
    for y in sorted(by_class):
        pool = by_class[y]
        if len(pool) > limit:
            pick = rng.choice(len(pool), size=limit, replace=False)
            pool = [pool[i] for i in pick]
        out.extend(pool)
    return out


def _filter_existing(root: Path, items, tag: str):
    """丢掉磁盘上不存在的路径（网络集常见漏下载 / 坏文件）。"""
    kept, missing = [], 0
    for p, y in items:
        if (root / p).exists():
            kept.append((p, y))
        else:
            missing += 1
    if missing:
        print(f"[build_real] ⚠️ {tag}: 丢弃 {missing} 条不存在的路径（{len(kept)} 保留）")
    return kept


def _shuffle(items, rng: np.random.Generator):
    order = np.arange(len(items))
    rng.shuffle(order)
    return [items[i] for i in order]


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def build(args) -> Path:
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    root = Path(args.data_root).expanduser().resolve()
    out_dir = ensure_dir(args.out_dir)

    train, test, class_names = LOADERS[args.dataset](root, args)
    num_classes = len(class_names)
    print(f"[build_real] {args.dataset}: train={len(train)} test={len(test)} C={num_classes}")

    if args.limit_per_class > 0:
        train = _cap_per_class(train, args.limit_per_class, rng)
        test = _cap_per_class(test, args.limit_per_class, rng)
        print(f"[build_real] 每类上限 {args.limit_per_class} → train={len(train)} test={len(test)}")

    # 长尾重采样（Food-101N-LT 等）；IF<=1 = 保留天然分布
    if args.imbalance_factor and args.imbalance_factor > 1:
        y = np.asarray([yy for _, yy in train], dtype=np.int64)
        avail = int(np.bincount(y, minlength=num_classes).min())
        n_max = min(args.n_max if args.n_max > 0 else avail, avail)
        counts = lt_class_counts(num_classes, args.imbalance_factor, n_max)
        train = [train[i] for i in sample_lt_indices(y, counts, rng)]
        print(
            f"[build_real] 长尾重采样 IF={args.imbalance_factor} n_max={n_max} → "
            f"train={len(train)} (max {counts.max()} / min {counts.min()})"
        )
    elif args.n_max > 0:
        train = _cap_per_class(train, args.n_max, rng)
        print(f"[build_real] 每类上限 n_max={args.n_max} → train={len(train)}")

    if args.subsample_frac and 0.0 < args.subsample_frac < 1.0:
        by_class: dict[int, list] = {}
        for i, (_, y) in enumerate(train):
            by_class.setdefault(int(y), []).append(i)
        kept: list[int] = []
        for y, idxs in by_class.items():
            k = max(1, int(round(len(idxs) * args.subsample_frac)))
            pick = rng.choice(len(idxs), size=k, replace=False)
            kept.extend(int(idxs[j]) for j in pick)
        kept.sort()
        train = [train[i] for i in kept]
        print(f"[build_real] 训练集降采样 frac={args.subsample_frac} → train={len(train)}")

    if args.verify:
        train = _filter_existing(root, train, "train")
        test = _filter_existing(root, test, "test")
    if not train or not test:
        raise RuntimeError("过滤后 train/test 为空，检查 --data-root 与 --num-classes")

    # ⚠️ 必须打乱：folder 读取是按类字典序的，不打乱的话 `--limit-train` 冒烟只会见到第 0 类
    train = _shuffle(train, rng)
    test = _shuffle(test, rng)

    train_records = [
        {"path": p, "label": int(y), "clean_label": UNKNOWN, "is_noisy": UNKNOWN}
        for p, y in train
    ]
    test_records = [
        {"path": p, "label": int(y), "clean_label": int(y), "is_noisy": 0}
        for p, y in test
    ]

    write_manifest(out_dir / "train.jsonl", train_records)
    write_manifest(out_dir / "test.jsonl", test_records)

    y_tr = np.asarray([y for _, y in train], dtype=np.int64)
    counts_tr = np.bincount(y_tr, minlength=num_classes)
    save_json(
        out_dir / "meta.json",
        {
            "dataset": args.dataset,
            "root": str(root),
            "num_classes": num_classes,
            "class_names": class_names,
            "imbalance_factor": float(args.imbalance_factor) if args.imbalance_factor else None,
            "n_max": int(args.n_max),
            "train_class_counts": [int(c) for c in counts_tr],
            "test_size": len(test_records),
            "noise": {"type": "real", "target_rate": None},
            "real_noise": True,
            "seed": int(args.seed),
        },
    )

    print(
        f"[build_real] ✅ {args.dataset} → {out_dir}\n"
        f"             train={len(train_records)} (max {counts_tr.max()} / min {counts_tr.min()} "
        f"per class, IF={counts_tr.max() / max(counts_tr.min(), 1):.1f})\n"
        f"             test ={len(test_records)} | train 的 clean_label/is_noisy = {UNKNOWN}（D7 -1 契约）"
    )
    return out_dir


def parse_args():
    p = argparse.ArgumentParser(
        description="真实噪声数据集 → LTNLL manifest（G1 扩展）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dataset",
        required=True,
        choices=sorted(LOADERS),
        help="webfg496 / food101n / webvision",
    )
    p.add_argument("--data-root", required=True, help="数据集根目录")
    p.add_argument("--out-dir", required=True, help="manifest 输出目录")
    p.add_argument(
        "--num-classes",
        type=int,
        default=50,
        help="仅 webvision：只取前 N 类（50 = 社区标准的 mini-WebVision；0 = 全部 1000 类）",
    )
    p.add_argument(
        "--imbalance-factor",
        type=float,
        default=0,
        help=">1 时按指数衰减重采样成长尾（Food-101N-LT 等）；0/1 = 保留天然分布",
    )
    p.add_argument("--n-max", type=int, default=0, help="长尾重采样时的头部类样本数；0 = 取每类可用最小数")
    p.add_argument("--limit-per-class", type=int, default=0, help=">0 每类最多 N 条（冒烟用，train+test 同时限）")
    p.add_argument(
        "--subsample-frac",
        type=float,
        default=0.0,
        help="(0,1) 时对**训练集**按类比例随机降采样（WebVision-50 太慢时的快速探针，保留天然长尾）",
    )
    p.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        default=True,
        help="跳过逐条 os.path.exists 检查（大集上省几十秒，但会留下坏路径）",
    )
    p.add_argument("--seed", type=int, default=DATA_SEED, help="划分 / 打乱种子（D3：数据 seed 固定）")
    return p.parse_args()


def main():
    build(parse_args())


if __name__ == "__main__":
    main()
