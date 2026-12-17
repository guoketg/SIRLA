"""datasets.py —— 统一的 LTNLL Dataset（G2）。

职责：把 G1 产出的 manifest（JSONL）包装成 PyTorch Dataset，
使**合成长尾集（CIFAR-100-LT 等）与真实噪声集（Food-101N / WebFG-496 /
mini-WebVision）共用同一套接口** —— 训练、评估、方法代码都不需要知道
样本来自哪个数据集，换数据集 = 换一行 manifest 路径。

"统一接口"具体指三件事：

1. **只读 manifest**，不认识任何数据集的目录结构（`make_lt.py` 负责转换）；
2. 样本一律返回 **dict**，键固定（见 `LTNLLDataset.__getitem__`）；
3. ⚠️ **clean 标签可能不可知**：真实噪声集的 `clean_label` 与 `is_noisy`
   一律为 `manifest.UNKNOWN == -1`。下游**必须先判 -1 再使用**，
   **绝不能把 -1 当类别索引**（会静默取到最后一类）。
   → 判空统一用 `dataset.has_clean`，不要自己比较。

自检（G2 验收）：

```bash
cd /root/code/NLPrompt
PYTHONPATH=. ./.venv/bin/python -m src.ltnll.data.datasets \
    --train-manifest /root/datasets/ltnll/cifar100/IF100/train_sym60.jsonl \
    --test-manifest  /root/datasets/ltnll/cifar100/IF100/test.jsonl
```
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

from ..utils import (
    DEFAULT_NUM_WORKERS,
    DEFAULT_PREFETCH_FACTOR,
    DEFAULT_SEED,
    load_json,
    setup_runtime,
)
from .manifest import UNKNOWN, read_manifest
from .transforms import CLIP_SIZE, build_transform

# 网络图常见 truncated / 大图，放宽 PIL 限制，避免读图阶段无谓报错
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

# ⚡ 2026-09-22：JPEG 解码降采样目标尺寸。`0` = 关闭。
#
# 大尺寸网络图上「open() + convert("RGB")」本身就要 ~100ms/张，是原始 750 类数据单轮 3.4h 的**主因**
# （单轮 3 趟数据 205min vs GPU 合计 11.5min，见 utils.py 的 D6b 修正）。
# `Image.draft()` 让 libjpeg **按 1/2 或 1/4 的 scale 直接解出**，跳过全分辨率解码的内存搬运。
#
# 实测（r2 原始数据，40 张随机抽样，deterministic eval 管线）：
#   baseline 99.4 ms/张 | draft224 52.3ms(1.90x, MAE .0366) | draft320 60.0ms(1.66x, MAE .0092)
# 归一化张量上「不同干净图之间」的 MAE = 1.014 ⇒ draft320 的扰动 <1%，基本无损；
# 而 draft 目标取得太小（224）会让 RandomResizedCrop(scale=0.6) 走到「上采样」路径，故取 320。
# 非 JPEG 格式 draft 是无害空操作；损坏文件仍走 max_retry 重试。
DRAFT_SIZE = 320

# ⚡ 2026-10-07：预解码缓存（`0` = 关，默认）。打开后在**主进程、DataLoader fork 之前**
# 把全量 train 的 draft 解码结果常驻内存（uint8 ndarray，draft448 线约 ≤0.6MB/张），
# worker 轮内只做随机增强 —— 消掉 20 epoch × 2 趟的重复 JPEG 解码。
# 用法：工具入口 `data.datasets.PREDECODE_CACHE = 1`（同 DRAFT_SIZE 的 monkeypatch 法）。
# ⚠️ 前提 DRAFT_SIZE>0（否则全分辨率解码内存无上界，见 `_build_predecode_cache` 的拦截）；
# ⚠️ 像素来源变 ⇒ 与旧 run 不可逐位比对（同 §15.4 规则），须开新 run 名。
# 🆕 2026-10-07 用户拍板「把 decode 缓存加上」⇒ 默认打开；bench 16 张像素逐位一致 PASS
#   （`scripts/predecode_bench.py`）⇒ 与旧 run 实际可比；代价 = 每 run 起跑前建库
#   （r2 全量 18371 张 ~229s/20.8GB RAM，workers=8，主进程串行、不与训练 worker 叠加）。
PREDECODE_CACHE = 1


# --------------------------------------------------------------------------- #
# meta
# --------------------------------------------------------------------------- #
@dataclass
class DatasetMeta:
    """manifest 附带信息（`meta.json`），缺失字段有安全兜底。"""

    root: str
    num_classes: int
    class_names: list = field(default_factory=list)
    source: str = ""
    imbalance_factor: float | None = None
    train_class_counts: list = field(default_factory=list)
    noise: dict | None = None
    raw: dict = field(default_factory=dict)

    @classmethod
    def load(cls, manifest_path, root=None, num_classes=None) -> "DatasetMeta":
        """从 manifest 同级（或父级）的 `meta.json` 读 meta。

        Args:
            root: 覆盖 `meta["root"]`（图片目录换了位置时用）。
            num_classes: 覆盖类别数（无 meta.json 时必须给）。
        """
        mpath = Path(manifest_path)
        meta = {}
        for cand in (mpath.parent / "meta.json", mpath.parent.parent / "meta.json"):
            if cand.is_file():
                meta = load_json(cand)
                break

        n_cls = num_classes or meta.get("num_classes") or 0
        return cls(
            root=str(root or meta.get("root") or mpath.parent),
            num_classes=int(n_cls),
            class_names=meta.get("class_names", []),
            source=meta.get("dataset", ""),
            imbalance_factor=meta.get("imbalance_factor"),
            train_class_counts=meta.get("train_class_counts", []),
            noise=meta.get("noise"),
            raw=meta,
        )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class LTNLLDataset(Dataset):
    """读 manifest 的统一数据集。

    `__getitem__` 返回 dict：

    | 键 | 类型 | 说明 |
    |----|------|------|
    | `image` | `Tensor[3,H,W]` | 已过 transform（含 CLIP 归一化） |
    | `label` | `int` | **训练用标签** = noisy label |
    | `clean_label` | `int` | 干净标签；真实噪声集为 `-1` |
    | `is_noisy` | `int` | 1 = 标签错；真实噪声集为 `-1` |
    | `index` | `int` | 样本在 manifest 中的下标（默认开；方法机制写 per-sample 状态要用） |
    | `path` | `str` | 相对路径（默认关，调试用） |

    Args:
        manifest: JSONL 路径。
        root: 图片根目录；留空则取 `meta.json` 的 `root`。
        num_classes: 覆盖类别数（无 meta.json 时必填）。
        transform: 图像管线；留空则由 `split` 自动生成。
        split: `train` / `test`，只在 `transform=None` 时用于选默认管线。
        size: 分辨率（CLIP 固定 224，铁律 1 不得提高）。
        augment: `default` / `strong` / `none`。
        return_index: 是否返回样本下标（方法机制需要，默认开）。
        return_path: 是否返回相对路径（调试用，默认关）。
        max_retry: 读图失败时向后重试的样本数（网络图有损坏文件）。
        predecode: 是否预解码全量到内存缓存（None=跟随全局 PREDECODE_CACHE）。
            ⚠️ 单趟前向的推理/诊断工具（OOD 筛选等）应显式传 False：
            预解码是为多 epoch 训练复用设计的，单趟工具用它会把全量图（如 31 万张≈88GB）
            常驻内存却只遍历一次，纯属浪费；关掉后逐 batch 从磁盘读，内存 O(1)。
            训练入口不要动这个参数（默认 None 保持原行为）。
    """

    def __init__(
        self,
        manifest,
        root: str | None = None,
        num_classes: int | None = None,
        transform=None,
        split: str = "train",
        size: int = CLIP_SIZE,
        augment: str | None = None,
        scale: tuple = (0.6, 1.0),
        randaugment: str = "",
        return_index: bool = True,
        return_path: bool = False,
        max_retry: int = 3,
        predecode: bool | None = None,
    ):
        self.manifest_path = Path(manifest)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"manifest 不存在: {self.manifest_path}")

        self.records = read_manifest(self.manifest_path)
        if not self.records:
            raise RuntimeError(f"manifest 为空: {self.manifest_path}")

        self.meta = DatasetMeta.load(self.manifest_path, root=root, num_classes=num_classes)
        self.root = Path(self.meta.root)
        self.split = split
        self.return_index = return_index
        self.return_path = return_path
        self.max_retry = max(1, int(max_retry))
        self.transform = (
            transform
            if transform is not None
            else build_transform(
                split == "train", size=size, augment=augment, scale=scale, randaugment=randaugment
            )
        )

        # 预先摊平成数组：训练循环里反复取 label 时避免逐条 dict 查询
        self._label = np.asarray([r["label"] for r in self.records], dtype=np.int64)
        self._clean = np.asarray(
            [r.get("clean_label", UNKNOWN) for r in self.records], dtype=np.int64
        )
        self._noisy = np.asarray(
            [r.get("is_noisy", UNKNOWN) for r in self.records], dtype=np.int64
        )
        self._ood = np.asarray(
            [r.get("is_ood", 0) for r in self.records], dtype=np.int64
        )
        # ⚠️ 真实噪声集没有干净标签真值 → 任何依赖 clean 的代码必须先看这个开关
        self.has_clean = bool((self._clean >= 0).all() and (self._noisy >= 0).all())
        # 开放集里 OOD 行的 clean_label/is_noisy 都是 -1，导致 has_clean=False。
        # 但只要 ID 行的 clean_label 都有效，就仍可用它做类频/分层/原型分组，OOD 行排除。
        self._id_mask = self._ood == 0
        self.has_clean_id = bool(
            self._id_mask.any() and (self._clean[self._id_mask] >= 0).all()
        )

        if self.meta.num_classes <= 0:
            self.meta.num_classes = int(self._label.max()) + 1
        self._check_labels()

        self.broken_paths: list[str] = []

        # 预解码缓存：必须在主进程建好再 fork（worker 内懒建会随 fork 每人一份，16× 膨胀）。
        # predecode=False 供单趟前向的推理/诊断工具关闭（避免全量常驻内存却只遍历一次）。
        self._predecode: list | None = None
        use_predecode = PREDECODE_CACHE if predecode is None else bool(predecode)
        if use_predecode:
            if not DRAFT_SIZE:
                raise RuntimeError("PREDECODE_CACHE 需要 DRAFT_SIZE>0，全分辨率解码全量缓存内存无上界")
            self._predecode = self._build_predecode_cache()

        # P4（2026-09-24）饥饿类类内强增广：集合与管线由 set_tail_transform() 填
        self.tail_classes: set[int] = set()
        self.tail_transform = None

    # ---------------- 校验 ---------------- #
    def _check_labels(self) -> None:
        """label 越界或全为 -1 会在训练后期变成难查的 bug，这里提前拦下。"""
        if (self._label < 0).any():
            bad = int((self._label < 0).sum())
            raise ValueError(f"{bad} 条样本的 label < 0（label 是训练标签，不能为 -1）")
        if self._label.max() >= self.meta.num_classes:
            raise ValueError(
                f"label 最大值 {self._label.max()} >= num_classes {self.meta.num_classes}；"
                f"检查 meta.json 或传 --num-classes"
            )

    # ---------------- 基本协议 ---------------- #
    def __len__(self) -> int:
        return len(self.records)

    def _abs_path(self, idx: int) -> Path:
        p = self.records[idx]["path"]
        return Path(p) if Path(p).is_absolute() else self.root / p

    def _load_image(self, idx: int) -> Image.Image:
        """读图；损坏文件向后重试 `max_retry` 次（网络图不可避免有坏档）。

        2026-09-22：先 `draft()` 再 `convert()` —— JPEG 在解码阶段就降到 `DRAFT_SIZE`，
        省掉全分辨率解码。详见文件头 `DRAFT_SIZE` 的实测表。
        2026-10-07：命中预解码缓存（`_predecode`）则直接绕过解码；
        `.copy()` 是防线 —— 防止某天有 transform 原地改写像素而污染整份缓存。
        """
        cache = self._predecode
        for k in range(self.max_retry):
            j = (idx + k) % len(self)
            if cache is not None:
                px = cache[j]
                if px is not None:
                    return Image.fromarray(px.copy())
            p = self._abs_path(j)
            try:
                with Image.open(p) as im:
                    if DRAFT_SIZE:
                        im.draft("RGB", (DRAFT_SIZE, DRAFT_SIZE))
                    return im.convert("RGB")
            except Exception:
                if k == self.max_retry - 1:
                    raise
                self.broken_paths.append(str(p))
        raise RuntimeError("unreachable")  # pragma: no cover

    def _build_predecode_cache(self, workers: int = 8) -> list:
        """把全量 `_load_image` 的解码结果预存为 uint8 ndarray（线程池并行）。

        须在主进程调用（`__init__` 内，DataLoader fork 之前）—— 见文件头 `PREDECODE_CACHE`。
        单张解码失败则该格留 `None`，运行时 `_load_image` 自动回退磁盘重试。

        `workers=8` 是 P2a 实测最优（GIL 竞争：1/8/32 线程 = 62.4/130.4/97.0 img/s）。
        """
        from concurrent.futures import ThreadPoolExecutor

        t0, n = perf_counter(), len(self)
        cache: list = [None] * n

        def _dec(i: int) -> None:
            try:
                cache[i] = np.asarray(self._load_image(i))
            except Exception:
                pass  # 坏图兜底：运行时走磁盘重试

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_dec, range(n)))
        hit = sum(v is not None for v in cache)
        gb = sum(v.nbytes for v in cache if v is not None) / 1e9
        print(
            f"[predecode] {n} 张 解码完成 hit={hit} 缓存={gb:.1f}GB "
            f"workers={workers} 耗时={perf_counter() - t0:.1f}s",
            flush=True,
        )
        return cache

    def set_tail_transform(self, min_count: int, transform) -> None:
        """P4（2026-09-24）：饥饿类（样本数 < `min_count`）单独换**类内强增广**。

        动机：r2 类频 5~248、13 类 <100、2 类 <20（0000=5 张 / 0001=13 张），极端饥饿类
        单类多样性不足、过拟合最重。只动增广、不动采样/损失 ⇒ 单变量可归因（P4）。尾类集合按 train manifest 的**标签**自动判定。
        """
        counts = self.class_counts()
        self.tail_classes = set(np.where(counts < int(min_count))[0].tolist())
        self.tail_transform = transform

    def __getitem__(self, index: int) -> dict:
        idx = int(index)
        tf = (
            self.tail_transform
            if self.tail_transform is not None and int(self._label[idx]) in self.tail_classes
            else self.transform
        )
        out = {
            "image": tf(self._load_image(idx)),
            "label": int(self._label[idx]),
            # 真实噪声集这里就是 -1，下游必须先判 self.has_clean
            "clean_label": int(self._clean[idx]),
            "is_noisy": int(self._noisy[idx]),
        }
        if self.return_index:
            out["index"] = idx
        if self.return_path:
            out["path"] = str(self.records[idx]["path"])
        return out

    # ---------------- 供 trainer / methods 使用 ---------------- #
    @property
    def labels(self) -> np.ndarray:
        """noisy label（训练标签），`[N]`。"""
        return self._label

    @property
    def clean_labels(self) -> np.ndarray:
        """clean label；真实噪声集为 -1 数组（先查 `has_clean`）。"""
        return self._clean

    @property
    def is_noisy(self) -> np.ndarray:
        """1 = 该样本标签错；真实噪声集为 -1。"""
        return self._noisy

    @property
    def is_ood(self) -> np.ndarray:
        """OOD 标记 `[N]`；1 = 开放集样本，训练时不能进 clean 类频/原型。"""
        return self._ood

    @property
    def id_mask(self) -> np.ndarray:
        """ID 样本布尔掩码 `[N]`，即 `is_ood == 0`。"""
        return self._id_mask

    @property
    def grouping_labels(self) -> np.ndarray:
        """类频/分层/原型用的标签 `[N]`：ID 优先 clean，OOD 统一置 -1。

        真实噪声集（clean 全 -1）回落 noisy label；开放集里 OOD 的假标签不参与
        长尾分组，否则均匀假标签会把每个类都冲成 Many。
        """
        y = self._clean.copy() if self.has_clean_id else self._label.copy()
        y[~self._id_mask] = UNKNOWN
        return y

    def class_counts(self, key: str = "auto") -> np.ndarray:
        """每类样本数 `[C]`。

        Args:
            key: `label` / `clean_label` / `auto`。
                ⚠️ `auto` 用 `grouping_labels`：有 clean 就用 clean，OOD 行排除；
                对称噪声会把 noisy 分布"抹平"（尾部类被翻成头部的量远大于反向），
                按 noisy label 分组会得到假的 Few 组（详见 `stats.py`）。
                `label` 仍统计全部训练标签（含 OOD 假标签），用于 LA-obs 观测。
        """
        if key == "auto":
            y = self.grouping_labels
        elif key == "clean_label":
            if not (self.has_clean or self.has_clean_id):
                raise ValueError("真实噪声集无 clean 标签，无法按 clean_label 统计")
            y = self._clean.copy()
            y[~self._id_mask] = UNKNOWN
        elif key == "label":
            y = self._label
        else:
            raise ValueError(f"unknown key: {key}")
        valid = (y >= 0) & (y < self.meta.num_classes)
        return np.bincount(y[valid], minlength=self.meta.num_classes)

    def group_masks(self, many: int = 100, med: int = 20, key: str = "auto") -> dict:
        """Many / Medium / Few 类掩码，各为 `[C]` 布尔数组。

        阈值取社区惯例（>100 / 20~100 / <20）。⚠️ Food-101N-LT 这类 n_max 很大的集
        应相应放大阈值，否则全落进 Many 组。
        """
        counts = self.class_counts(key)
        return {
            "many": counts > many,
            "medium": (counts >= med) & (counts <= many),
            "few": counts < med,
        }

    def class_indices(self) -> list[np.ndarray]:
        """每类的样本下标列表（ID 优先 clean，OOD 排除），供原型/类平衡采样使用。"""
        y = self.grouping_labels
        return [np.flatnonzero(y == c) for c in range(self.meta.num_classes)]

    def imbalance_factor(self, key: str = "auto") -> float:
        counts = self.class_counts(key).astype(np.float64)
        return float(counts.max() / max(counts.min(), 1.0))


# --------------------------------------------------------------------------- #
# 便捷构造
# --------------------------------------------------------------------------- #
def build_dataset(
    manifest,
    split: str = "train",
    root: str | None = None,
    num_classes: int | None = None,
    size: int = CLIP_SIZE,
    augment: str | None = None,
    scale: tuple = (0.6, 1.0),
    randaugment: str = "",
    transform=None,
    return_index: bool = True,
    return_path: bool = False,
    predecode: bool | None = None,
) -> LTNLLDataset:
    """一行构造 `LTNLLDataset`（默认管线按 split 自动选）。

    predecode=None 跟随全局 PREDECODE_CACHE（训练行为不变）；
    单趟前向的推理/诊断工具请传 predecode=False 以免全量图常驻内存。
    """
    return LTNLLDataset(
        manifest,
        root=root,
        num_classes=num_classes,
        transform=transform,
        split=split,
        size=size,
        augment=augment,
        scale=scale,
        randaugment=randaugment,
        return_index=return_index,
        return_path=return_path,
        predecode=predecode,
    )


def build_loader(
    dataset: LTNLLDataset,
    batch_size: int = 64,
    shuffle: bool | None = None,
    num_workers: int = DEFAULT_NUM_WORKERS,
    drop_last: bool = False,
    pin_memory: bool = True,
    seed: int = DEFAULT_SEED,
    prefetch_factor: int = DEFAULT_PREFETCH_FACTOR,
) -> DataLoader:
    """构造 DataLoader。

    `seed` 只喂给 DataLoader 的 shuffle generator（D3：默认 `DEFAULT_SEED`）；
    训练入口应把 `init_run(seed=...)` 用的同一个 seed 传进来。

    注意（D6）：本机 192 核，堆 torch **线程**会更慢，并行要用**多进程 worker**；
    入口处仍应调 `setup_runtime(threads=4)`。

    性能（D6b，2026-09-22 复核）：`num_workers` 默认 16（唯一真源在 utils.py），
    `prefetch_factor=2`。原因是**瓶颈在数据管线而非 GPU**——ViT-B/32 + bs64 实测
    前向+反传 158 ms/步、仅前向 70 ms/步（合计 11.5 min/轮），而数据管线单趟就要 68.3min：
      · r2 原始数据（大图）nw=4 只有 36.3 img/s；nw=16 → 72.0；再加 JPEG draft → 148.4
      · wv50（小图）nw=4 就有 ~337 img/s，**故"4 最优"的旧结论只对小图成立**
    本机 RAM 1TB，在途批次（16 × 2 × 64 × 3×224×224×4B ≈ 1.2GB）完全吃得下。
    """
    if shuffle is None:
        shuffle = dataset.split == "train"
    g = torch.Generator()
    g.manual_seed(seed)
    _kw = {}
    if num_workers > 0:
        # ⚠️ prefetch_factor / persistent_workers 在 num_workers=0 时传会报错
        _kw["persistent_workers"] = True
        _kw["prefetch_factor"] = max(1, int(prefetch_factor))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
        generator=g if shuffle else None,
        **_kw,
    )


# --------------------------------------------------------------------------- #
# 自检（G2 验收）
# --------------------------------------------------------------------------- #
def _check_one(name: str, ds: LTNLLDataset, batch_size: int, num_workers: int) -> None:
    print(f"\n=== {name}: {ds.manifest_path.name} ===")
    print(f"samples     : {len(ds)}")
    print(f"num_classes : {ds.meta.num_classes}   source={ds.meta.source or 'n/a'}  split={ds.split}")
    print(f"root        : {ds.root}")
    print(f"has_clean   : {ds.has_clean}" + ("" if ds.has_clean else "  ← 真实噪声集，clean/is_noisy = -1"))
    print(f"label range : [{ds.labels.min()}, {ds.labels.max()}]")
    print(
        f"clean range : [{ds.clean_labels.min()}, {ds.clean_labels.max()}]"
        + ("" if ds.has_clean else "   ← 必须全为 -1")
    )
    if not ds.has_clean:
        assert (ds.clean_labels == UNKNOWN).all(), "真实噪声集的 clean_label 必须全为 -1"
    print(f"per-class   : max={ds.class_counts().max()}  min={ds.class_counts().min()}  IF={ds.imbalance_factor():.2f}")

    groups = ds.group_masks()
    print(
        "[Many/Med/Few] "
        + "  ".join(f"{g}={int(m.sum())}类" for g, m in groups.items())
    )

    loader = build_loader(ds, batch_size=batch_size, num_workers=num_workers)
    t0 = perf_counter()
    batch = next(iter(loader))
    dt = perf_counter() - t0
    print(f"batch keys  : {sorted(batch.keys())}")
    print(f"image       : {tuple(batch['image'].shape)}  dtype={batch['image'].dtype}")
    print(f"label       : {batch['label'][:8].tolist()}")
    print(f"clean_label : {batch['clean_label'][:8].tolist()}")
    print(f"index       : {batch['index'][:8].tolist()}")
    print(f"首个 batch  : {dt:.3f}s（含 worker 启动）")


def _check_real_noise_branch(ds: LTNLLDataset, n: int = 200) -> None:
    """冒烟：真实噪声集分支（`clean_label == is_noisy == -1`）。

    Food-101N / WebFG-496 / mini-WebVision 都**没有干净标签真值**，
    G2 的验收要求之一就是这条路径可用。但它们的 manifest 还没构造（G1 只做了
    CIFAR-LT），所以这里**现造一份 -1 的 mini manifest** 走完整流程，
    保证真实集到货时不需要改代码。

    顺带覆盖"没有 meta.json 也能工作"的情形（临时目录里没有 meta）。
    """
    import tempfile

    from .manifest import write_manifest

    recs = [
        {
            "path": r["path"],
            "label": r["label"],
            "clean_label": UNKNOWN,
            "is_noisy": UNKNOWN,
        }
        for r in ds.records[:n]
    ]

    with tempfile.TemporaryDirectory() as td:
        mpath = write_manifest(Path(td) / "real_noise.jsonl", recs)
        # 故意不给 meta.json：验证 root / num_classes 显式传入的兜底路径
        rds = LTNLLDataset(
            mpath, root=str(ds.root), num_classes=ds.meta.num_classes, split="train"
        )

        assert not rds.has_clean, "clean_label 全为 -1 时 has_clean 必须为 False"
        assert (rds.clean_labels == UNKNOWN).all(), "clean_label 必须原样保留 -1"
        assert (rds.is_noisy == UNKNOWN).all(), "is_noisy 必须原样保留 -1"

        batch = next(iter(build_loader(rds, batch_size=8, num_workers=0)))
        assert (batch["clean_label"] == UNKNOWN).all(), "batch 里 -1 不能被改写成类别索引"
        assert tuple(batch["image"].shape)[1:] == (3, CLIP_SIZE, CLIP_SIZE)

        # auto 分组应静默回落到 noisy label，而不是崩
        assert rds.class_counts("auto").sum() == n, "auto 应回落到按 label 统计"
        try:
            rds.class_counts("clean_label")
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("真实噪声集按 clean_label 统计必须报错，不能静默返回")

    print(
        f"\n=== 真实噪声集分支（现造 {n} 条 clean_label=-1） ===\n"
        f"has_clean    : {rds.has_clean}  ← 正确识别为不可知\n"
        f"batch clean  : {batch['clean_label'].tolist()}  ← -1 未被当作类别索引\n"
        f"auto 分组    : 回落到 noisy label（无 clean 时不崩）\n"
        f"无 meta.json : 用 --root / --num-classes 兜底成功"
    )


def parse_args():
    p = argparse.ArgumentParser(
        description="G2 自检：验证 LTNLLDataset 能统一读取 train / test manifest",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--train-manifest", required=True, help="训练集 manifest（含噪）")
    p.add_argument("--test-manifest", default="", help="测试集 manifest（均衡干净）")
    p.add_argument("--root", default="", help="覆盖 meta.json 的 root（图片目录）")
    p.add_argument("--num-classes", type=int, default=0, help="覆盖类别数")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=4, help="torch CPU 线程数（D6）")
    return p.parse_args()


def main():
    args = parse_args()
    setup_runtime(args.threads)

    common = dict(
        root=args.root or None,
        num_classes=args.num_classes or None,
        return_index=True,
    )
    train_ds = build_dataset(args.train_manifest, split="train", **common)
    _check_one("train", train_ds, args.batch_size, args.workers)

    if args.test_manifest:
        test_ds = build_dataset(args.test_manifest, split="test", **common)
        _check_one("test", test_ds, args.batch_size, args.workers)

    _check_real_noise_branch(train_ds)

    print("\n✅ G2 自检通过：train / test / 真实噪声集三条路径统一")


if __name__ == "__main__":
    main()
