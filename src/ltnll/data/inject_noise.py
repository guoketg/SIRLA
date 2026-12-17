"""inject_noise.py —— 向长尾训练集注入标签噪声（G1 第 2 步）。

职责：读 `make_lt.py` 产出的 `train_clean.jsonl`（干净长尾集），
注入指定类型与比例的标签噪声，产出训练用 manifest。

三种噪声（对齐 `prd/paper/03-datasets.md` §2.1）：

| 类型 | 含义 | 常用比例 |
|------|------|---------|
| `sym` | **对称噪声**：均匀随机翻到任意其它类 | NR ∈ {0.2, 0.4, 0.6} |
| `asym` | **非对称噪声**：按固定类对翻转（默认环形 next-class） | NR ∈ {0.3, 0.4} |
| `joint` | **实例相关噪声**：翻转目标由**样本自身的视觉特征**决定 | NR = 0.5 |
| `t2h` | **尾→头单向噪声**（DULL Alg.3）：只把非最大类样本翻向更头的类 | NR ∈ {0.1..0.4} |

⚠️ **`joint` 已弃用（2026-09-10，决定 D11）**：一手 PDF 全文核查表明
"joint noise" **只在 CARE（ICML 2026）一篇里作为噪声类型出现**，RoLT / RCAL 全文都没有这个词
（RCAL / DULL / IBC 里的 `Joint [xx] 72.23` 是 Tanaka et al. CVPR 2018 的 baseline **方法名**）；
IBC 官方代码只支持 sym / asym。
本实现的 `--type joint` 实质是 **instance-dependent noise**，但生成方式与社区标准
（Cheng et al. ICML 2020 / Xia et al. NeurIPS 2020）不一致 → 两头不靠，易被质疑。
**代码保留但不再排进任何网格**；若将来要补这一类，优先用 DULL 的 T2H 噪声。
见 `PROGRESS.md` §7.6、`prd/paper/03-datasets.md` §2.1.1。

⚠️ asym 默认实现是**环形 next-class** `(y+1) % C`。这对 CIFAR-10 是标准做法；
对 CIFAR-100，社区常用"超类内翻转"，需要 `--asym-pairs` 提供映射文件
（JSON：`{"0": 1, "1": 2, ...}`）。**在写进主表前请确认用的是哪一种。**

用法：

```bash
cd /root/code/NLPrompt

# 对称 60%
PYTHONPATH=. ./.venv/bin/python -m src.ltnll.data.inject_noise \
    --manifest /root/datasets/ltnll/cifar100/IF100/train_clean.jsonl \
    --type sym --rate 0.6 --seed 0

# 实例相关 50%（需 CLIP 图像特征；只用 image encoder，不依赖类别名）
PYTHONPATH=. ./.venv/bin/python -m src.ltnll.data.inject_noise \
    --manifest /root/datasets/ltnll/cifar100/IF100/train_clean.jsonl \
    --type joint --rate 0.5 --backbone ViT-B/16 --seed 0
```

产出：训练 manifest（`label` = noisy，`clean_label` 保留，`is_noisy` ∈ {0,1}）
+ `noise_meta.json`（实际噪声率、头/中/尾分组噪声率）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..utils import DATA_SEED, load_json, save_json, set_seed, setup_runtime
from .manifest import class_counts, group_masks, read_manifest, write_manifest


# --------------------------------------------------------------------------- #
# 噪声目标生成
# --------------------------------------------------------------------------- #
def sym_targets(y: np.ndarray, num_classes: int, rng: np.random.Generator) -> np.ndarray:
    """**Uniform** 翻转：均匀翻到任意其它类（偏移 1..C-1 后取模）。

    ⚠️ 这不是社区主表口径。CARE 把 Uniform 明确列为 **Appendix J「two additional noise
    types」（补充实验）**；RCAL / RoLT 的主协议用 `size_targets`（按类频加权）。
    Uniform 会把头部样本均匀灌进尾部类，见 `size_targets` 的说明。
    """
    return (y + rng.integers(1, num_classes, size=y.shape)) % num_classes


def size_targets(y: np.ndarray, num_classes: int, rng: np.random.Generator) -> np.ndarray:
    """**Size-proportional** 翻转（**RCAL / RoLT 主协议**，2026-09-09 按一手 PDF 核实）。

    RCAL 原文（§4.2，"follow the setting of RoLT"）：

        T_ij = P[Ỹ=j | Y=i] = 1−η                (i = j)
                            = η · n_j / (n − n_i) (i ≠ j)

    并解释："the label flipping probability is assumed to be **proportional to the
    sample size** … people are more likely to misclassify labels into classes with
    **larger** sample size"。

    与 Uniform 的关键差别（**这是 Few 组会不会崩的决定因素**）：

    | 口径 | 尾部类收到多少"翻转进来"的样本 | IF100/η=0.6 下 Few 组实际噪声率 |
    |------|------------------------------|------------------------------|
    | Uniform `η/(C−1)` | ≈ η·N/C（与自身规模无关，**尾部被灌水**） | **93.8%** → Few 精度恒为 0 |
    | Size-prop `η·n_j/(n−n_i)` | ≈ η·n_j（C 大时；绝对量小，但组内噪声率≈η） | ≈ η（**不灌水**） |

    ⚠️ 上表的 "≈" 是近似：size-proportional 不保证逐类计数精确守恒；
    精确条件是 A_j = Σ_{i≠j} n_i/(n−n_i) = 1（均衡类频时成立，C 大且无单类主导时近似成立）。
    另外，此处沿用 RCAL/RoLT 的**行随机**记号 T_ij = P(Ỹ=j | Y=i)；
    本项目 `crbs.py` 用**列随机** T[obs, clean]，两者互为转置。

    Args:
        y: 干净标签。
        num_classes: 类别数。
        rng: 随机源。

    Returns:
        翻转目标类（**只对被选中要污染的样本生效**；调用方决定哪些样本被翻）。
    """
    n = y.size
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    total = float(n)
    out = np.empty(n, dtype=np.int64)

    for c in range(num_classes):
        idx = np.flatnonzero(y == c)
        if idx.size == 0:
            continue
        # 行概率：p_j = n_j / (n - n_c)，j != c；自身置 0 后归一化（数值上更稳）
        p = counts.copy()
        p[c] = 0.0
        denom = total - counts[c]
        if denom <= 0:
            # 全数据集只剩这一类，无处可翻 → 退化为 uniform（理论上不会走到）
            out[idx] = (c + 1) % num_classes
            continue
        p /= denom
        p = np.clip(p, 0.0, None)
        s = p.sum()
        if s <= 0:  # pragma: no cover - 兜底
            out[idx] = (c + 1) % num_classes
            continue
        p /= s
        out[idx] = rng.choice(num_classes, size=idx.size, p=p)
    return out


def asym_targets(y: np.ndarray, num_classes: int, pairs=None) -> np.ndarray:
    """按固定类对翻转；`pairs` 为 None 时用环形 next-class。"""
    if pairs is None:
        return (y + 1) % num_classes
    lut = np.arange(num_classes, dtype=np.int64)
    for src, dst in pairs.items():
        lut[int(src)] = int(dst)
    return lut[y]


# --------------------------------------------------------------------------- #
# T2H（tail-to-head，DULL Alg.3）
# --------------------------------------------------------------------------- #
def frequency_rank(y: np.ndarray, num_classes: int) -> np.ndarray:
    """类频降序秩：`rank[c]=0` 表示 c 是最大类（Cmax）。类频相同按类号小者在前。"""
    counts = np.bincount(y, minlength=num_classes)
    order = np.lexsort((np.arange(num_classes), -counts))
    rank = np.empty(num_classes, dtype=np.int64)
    rank[order] = np.arange(num_classes)
    return rank


def t2h_split(
    y: np.ndarray, rate: float, num_classes: int, rng: np.random.Generator
) -> tuple[np.ndarray, int]:
    """DULL Alg.3 第 1–3 行：把数据集切成 `S0 = {ỹ = Cmax}` 与 `S`，
    再从 `S` 里**均匀抽 `rate` 比例**的子集 `S'`。

    ⚠️ `rate` 的分母是 **|S|（可转移集）**，不是全数据集——这是 DULL 原文
    Algorithm 3 的口径（"uniformly select a subset S' according to noisy ratio r"）。
    换算到全数据集：`actual_rate = rate · |S|/N`。

    Returns:
        (被选中要污染的下标, 头类 Cmax 的类号)
    """
    counts = np.bincount(y, minlength=num_classes)
    head = int(np.argmax(counts))
    S = np.flatnonzero(y != head)
    n_sel = int(round(rate * S.size))
    sel = rng.choice(S, size=n_sel, replace=False)
    return np.sort(sel), head


def t2h_targets(
    y: np.ndarray, num_classes: int, rank: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """DULL Alg.3 第 5 行：`y_i ← uniform[0, ỹ_i − 1]`（只翻向**更头**的类）。

    原文的 `[0, ỹ_i−1]` 隐含"类号按类频降序排列"这一前提（DULL 的数据就是这样排的）。
    本实现不依赖类号排序：候选集 = 所有 rank 严格小于当前类的类，等价于原文区间。
    """
    targets = np.empty(y.size, dtype=np.int64)
    r_of = rank[y]
    for r in np.unique(r_of):
        sel = r_of == r
        if r == 0:  # 已是最大类（正常不会走到：它在 S0 里）
            targets[sel] = y[sel]
            continue
        cand = np.flatnonzero(rank < r)  # 更靠头部的类
        targets[sel] = cand[rng.integers(0, cand.size, size=int(sel.sum()))]
    return targets


def joint_targets(
    y: np.ndarray,
    feats: np.ndarray,
    num_classes: int,
    rng: np.random.Generator,
    norm_std: float = 0.5,
) -> np.ndarray:
    """实例相关（instance-dependent）噪声目标。

    做法：为每个真实类 c 采样一个随机投影 `W[c] ∈ R^{D×C}`，
    把样本的视觉特征映射成"翻到各类的分数"，屏蔽自身后取 argmax。
    因为分数由**样本自身特征**决定，不同样本的翻转目标不同
    ——这正是"小损失准则会失效"的成因（噪声不是随机的，而是与样本难度耦合）。

    `norm_std` 越小，噪声越"确定性地依赖实例"；越大越接近随机。
    """
    n, d = feats.shape
    W = rng.standard_normal((num_classes, d, num_classes)).astype(np.float32)
    W /= np.sqrt(d)  # 让分数尺度 ~ N(0,1)，与 norm_std 可比

    targets = np.empty(n, dtype=np.int64)
    for c in range(num_classes):
        idx = np.flatnonzero(y == c)
        if idx.size == 0:
            continue
        scores = feats[idx] @ W[c]  # [n_c, C]
        scores[:, c] = -np.inf  # 不允许翻回自己
        scores = scores + norm_std * rng.standard_normal(scores.shape).astype(np.float32)
        targets[idx] = np.argmax(scores, axis=1)
    return targets


# --------------------------------------------------------------------------- #
# 特征提取（仅 joint 需要）
# --------------------------------------------------------------------------- #
def extract_clip_features(
    records,
    root: str,
    indices: np.ndarray,
    backbone: str = "ViT-B/16",
    batch_size: int = 256,
    device: str | None = None,
) -> np.ndarray:
    """用 CLIP **图像编码器**抽取 L2 归一化特征。

    本函数只调用 `encode_image`，**绝不触碰 text encoder**，
    与论文设定一致（我们的方法与数据构造都不依赖类别名）。

    Args:
        records: manifest 记录列表。
        root: manifest 中 `path` 的相对根目录。
        indices: 只抽取这些下标（joint 只需被翻转样本的特征）。
        backbone: CLIP 骨干名，默认 ViT-B/16（决策 D2：与训练骨干一致）。
        batch_size: 批大小。
        device: 默认 cuda（不可用时回退 cpu）。

    Returns:
        [len(indices), D] float32 特征。
    """
    import torch
    from PIL import Image as PILImage

    from ..models.backbone import load_image_encoder

    # 注意：CLI 默认 --device 是空字符串，必须用 `not device` 兜底（不是 `is None`）
    if not device:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # 只加载 image encoder（text 分支被物理删除）——注意本地 clip 是 fork，
    # 官方 clip.load() 已失效，必须用 models.backbone 的封装。
    model, preprocess = load_image_encoder(backbone, device=device)
    model.eval()

    root_p = Path(root)
    feats = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            imgs = []
            for i in batch_idx:
                p = Path(records[i]["path"])
                if not p.is_absolute():
                    p = root_p / p
                imgs.append(preprocess(PILImage.open(p).convert("RGB")))
            x = torch.stack(imgs).to(device)
            f = model(x)
            f = f / f.norm(dim=-1, keepdim=True)
            feats.append(f.float().cpu().numpy())
    return np.concatenate(feats, axis=0)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def inject(args) -> Path:
    setup_runtime(args.threads)  # 本机 192 核，必须限线程，否则慢 ~700×（见 utils.setup_runtime）
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    manifest = Path(args.manifest)
    records = read_manifest(manifest)
    meta_path = manifest.parent / "meta.json"
    meta = load_json(meta_path) if meta_path.exists() else {}
    num_classes = int(meta.get("num_classes") or args.num_classes)
    if not num_classes:
        raise RuntimeError("无法确定类别数：请提供同目录 meta.json 或 --num-classes")

    root = args.root or meta.get("root") or str(manifest.parent)
    y = np.asarray([r["clean_label"] for r in records], dtype=np.int64)
    if (y < 0).any():
        raise RuntimeError(
            "输入 manifest 的 clean_label 含 -1（真实噪声集）。"
            "合成噪声只能注入到**已知干净标签**的数据集上。"
        )

    n = len(y)
    t2h_info = None
    if args.type == "t2h":
        # ⚠️ DULL Alg.3：rate 的分母是**可转移集 S**（全类 - Cmax），不是 N
        flip_idx, head_class = t2h_split(y, args.rate, num_classes, rng)
        t2h_info = {
            "head_class": int(head_class),
            "n_transferable": int(n - np.bincount(y, minlength=num_classes)[head_class]),
            "rate_on": "transferable_set",  # DULL Alg.3 口径
        }
    else:
        n_flip = int(round(args.rate * n))
        flip_idx = rng.choice(n, size=n_flip, replace=False)

    # 只为"要被翻转"的样本生成目标（joint 可省下大量特征抽取）
    if args.type == "sym":
        targets = (
            size_targets(y[flip_idx], num_classes, rng)
            if args.flip == "size"
            else sym_targets(y[flip_idx], num_classes, rng)
        )
    elif args.type == "asym":
        pairs = load_json(args.asym_pairs) if args.asym_pairs else None
        targets = asym_targets(y[flip_idx], num_classes, pairs)
    elif args.type == "joint":
        print(
            f"[inject] extracting CLIP {args.backbone} features for "
            f"{len(flip_idx)} samples (joint noise)..."
        )
        feats = extract_clip_features(
            records,
            root,
            flip_idx,
            backbone=args.backbone,
            batch_size=args.batch_size,
            device=args.device,
        )
        targets = joint_targets(y[flip_idx], feats, num_classes, rng, args.norm_std)
    elif args.type == "t2h":
        rank = frequency_rank(y, num_classes)
        targets = t2h_targets(y[flip_idx], num_classes, rank, rng)
    else:  # pragma: no cover - argparse 已限定
        raise ValueError(args.type)

    noisy_y = y.copy()
    noisy_y[flip_idx] = targets
    is_noisy = np.zeros(n, dtype=np.int64)
    is_noisy[flip_idx] = 1

    # 极端情况下目标可能等于原标签（asym 的 pairs 自环或 sym 的 C==1），剔除掉
    same = noisy_y[flip_idx] == y[flip_idx]
    if same.any():
        print(f"[inject] ⚠️ {int(same.sum())} 个样本翻转目标 == 原标签，已从噪声集剔除")
        is_noisy[flip_idx[same]] = 0

    out_records = [
        {
            "path": r["path"],
            "label": int(noisy_y[i]),
            "clean_label": int(y[i]),
            "is_noisy": int(is_noisy[i]),
        }
        for i, r in enumerate(records)
    ]

    # ⚠️ size / uniform 是**两种不同的噪声口径**，必须落不同文件，否则同名覆盖后
    # 分不清这份 manifest 是灌水版（尾部 93.8% 噪声）还是社区标准版。
    if args.out:
        out_path = Path(args.out)
    else:
        suffix = "_size" if (args.type == "sym" and args.flip == "size") else ""
        out_path = manifest.parent / f"train_{args.type}{int(round(args.rate * 100))}{suffix}.jsonl"
    write_manifest(out_path, out_records)

    # 分组噪声率（尾部类的噪声率是"去噪误杀"诊断的关键指标）
    cnt = class_counts(out_records, num_classes, key="clean_label")
    groups = group_masks(cnt, args.many, args.med)
    is_noisy_arr = is_noisy.astype(bool)
    y_arr = y
    group_stats = {}
    for gname, mask in groups.items():
        sel = mask[y_arr]
        if sel.any():
            group_stats[gname] = {
                "n_classes": int(mask.sum()),
                "n_samples": int(sel.sum()),
                "noise_rate": float(is_noisy_arr[sel].mean()),
            }

    noise_meta = {
        "type": args.type,
        "flip": args.flip if args.type == "sym" else None,  # uniform / size（RCAL·RoLT 口径）
        "target_rate": args.rate,
        "actual_rate": float(is_noisy_arr.mean()),
        "n_total": n,
        "n_noisy": int(is_noisy_arr.sum()),
        "seed": args.seed,
        "backbone_for_joint": args.backbone if args.type == "joint" else None,
        "norm_std": args.norm_std if args.type == "joint" else None,
        "asym_pairs": args.asym_pairs if args.type == "asym" else None,
        "group_noise_rate": group_stats,
        "source_manifest": str(manifest),
        # 注入前后观测类频（T2H 的作用就是"恶化"长尾，必须留证据）
        "ir_before": float(np.bincount(y, minlength=num_classes).max()
                           / max(np.bincount(y, minlength=num_classes).min(), 1)),
        "ir_after": float(np.bincount(noisy_y, minlength=num_classes).max()
                          / max(np.bincount(noisy_y, minlength=num_classes).min(), 1)),
    }
    if t2h_info:
        noise_meta["t2h"] = t2h_info
    # ⚠️ 按 manifest 名字存，不能共用目录级的 noise_meta.json：
    # 同一目录里 sym60 / asym40 会互相覆盖，导致 stats.py 打印出**上一个**噪声设定的 meta
    # （实测：train_sym60.jsonl 曾打印 type=asym target=0.4）。
    save_json(out_path.parent / f"{out_path.stem}.noise_meta.json", noise_meta)

    # 回写 meta.json，方便训练脚本一次性拿到全部设定
    if meta:
        meta["noise"] = noise_meta
        meta["root"] = root
        save_json(meta_path, meta)

    print(
        f"[inject] ✅ {args.type} NR={args.rate} (actual {is_noisy_arr.mean():.4f}) "
        f"seed={args.seed}\n"
        f"          {int(is_noisy_arr.sum())}/{n} 被污染 -> {out_path}"
    )
    for g, s in group_stats.items():
        print(f"          {g:>6}: {s['n_classes']:>3} 类 / {s['n_samples']:>6} 样本, 噪声率 {s['noise_rate']:.4f}")
    return out_path


def parse_args():
    p = argparse.ArgumentParser(
        description="注入标签噪声（sym / asym / joint / t2h）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--manifest", required=True, help="make_lt.py 产出的 train_clean.jsonl")
    p.add_argument("--out", default="", help="输出 manifest；默认 train_<type><nr>.jsonl")
    p.add_argument("--type", default="sym", choices=["sym", "asym", "joint", "t2h"],
                   help="t2h = DULL(Alg.3) 的 tail-to-head 单向噪声（只翻向更头的类）")
    p.add_argument(
        "--flip",
        default="uniform",
        choices=["uniform", "size"],
        help=(
            "仅 --type sym 生效。"
            "uniform = η/(C-1)（现默认；CARE 把它列为 Appendix J 的补充实验）；"
            "size = η·n_j/(n-n_i)（**RCAL / RoLT 主协议**，越大类越容易被翻进去，不会灌水尾部）"
        ),
    )
    p.add_argument("--rate", type=float, default=0.6, help="噪声率 NR")
    p.add_argument("--seed", type=int, default=DATA_SEED, help="噪声注入随机种子（D3：固定，不随实验 seed 变）")
    p.add_argument("--root", default="", help="覆盖 meta.json 里的 root")
    p.add_argument("--num-classes", type=int, default=0, help="无 meta.json 时手动指定")

    p.add_argument("--asym-pairs", default="", help="asym 类对映射 JSON 文件路径")
    p.add_argument("--backbone", default="ViT-B/16", help="joint 噪声用 CLIP 骨干（仅 image encoder）")
    p.add_argument("--norm-std", type=float, default=0.5, help="joint 噪声的随机项强度")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="", help="cuda / cpu；留空自动选择")

    p.add_argument(
        "--threads",
        type=int,
        default=4,
        help="torch CPU 线程数。本机 192 核默认开 96 线程，小 tensor 上会慢 ~700×，务必限制",
    )
    p.add_argument("--many", type=int, default=100, help="Many 组样本数阈值")
    p.add_argument("--med", type=int, default=20, help="Medium 组下界")
    return p.parse_args()


def main():
    inject(parse_args())


if __name__ == "__main__":
    main()
