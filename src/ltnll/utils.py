"""通用工具：随机种子、目录、JSON。

职责：被 data / engine / methods 共用的无副作用小工具。
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch

# 决策 D3（先跑 1 个 seed）的两个常量 = seed 的**唯一真源**，各入口一律引用，不要写字面量。
DEFAULT_SEED = 0   # 实验 seed：训练 / 评估 / 初始化。补 seed 时只变这一个。
DATA_SEED = 0      # 数据 seed：长尾划分 + 噪声注入。**固定不变**，否则换 seed = 换数据集，std 无意义。


def set_seed(seed: int, deterministic: bool = True) -> None:
    """固定全部随机源。

    决策 D3：先跑 1 个 seed —— 因此**可复现性是硬要求**，
    每次实验必须调用本函数并记下 seed。

    Args:
        seed: 全局种子。
        deterministic: 是否强制 cuDNN 确定性（更慢但可复现）。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# 本机（192 核）上 torch 默认会开 96 个 OpenMP 线程，见 setup_runtime 的说明
DEFAULT_CPU_THREADS = 4

# 决策 D6b（2026-09-14）：DataLoader 并行度 = num_workers 的**唯一真源**。
#
# ⚠️ 实测结论（2026-09-14，wv50 · ViT-B/32 · bs64 · 464 batch/epoch）：
#    把 worker 从 4 提到 8/16/32 **并没有**提速，甚至更慢（同机噪声大，但 4 从不落后）。
#      · 纯数据管线（不喂 GPU）：nw=4 → 184ms/batch，nw=16 → 50ms/batch
#      · 真实训练循环：nw=4 → 104~139ms/batch，nw=16 → 118~250ms/batch
#    原因：GPU 单步只要 ~61ms（bf16），worker 一多反而与主进程抢 CPU/OMP 线程，
#    把异步流水线搅乱。⇒ **保持 4**，不要盲目加。
#
# ⚠️ 另一个理由：改 num_workers 会改变每个样本拿到的随机增强（worker 侧 RNG 种子
#    与 worker_id 相关）⇒ **与已有 run 的数字不再逐位可比**。主表/复现要保持口径一致。
#
# 真正与"GPU 利用率低"相关的结论见 engine/train.py 的 D6b 注释（per-step 同步）。
#
# 🔴 2026-09-22 修正：上面「保持 4」**只在"小图数据集"上成立**（wv50 每张 ~3ms 解码，
#    瓶颈不是解码而是多 worker 抢 CPU）⇒ **不可外推到 r2 这类大尺寸网络图**。
#    实测（r2 · 148,695 张 · bs64 · 纯数据管线 · 样本量按 8×nw 批取值以避开预取队列假象）：
#      · nw=4  →  36.3 img/s（110 ms/张/进程）  ← r2 之前实际在用的配置
#      · nw=16 →  72.0 img/s（2.0x，未饱和）
#      · nw=16 + JPEG draft → 148.4 img/s；nw=32 反降到 138.4（饱和点 16~24）
#    r2 图 median 0.30 Mpx / p90 1.60 Mpx / max 21 Mpx，**解码本身就很贵**，
#    多 worker 是在吃满 192 核，不是抢主进程的 OMP 线程。⇒ **默认改 16**。
DEFAULT_NUM_WORKERS = 16
DEFAULT_PREFETCH_FACTOR = 2  # PyTorch 默认值；留成参数只为方便手调


def setup_runtime(threads: int = DEFAULT_CPU_THREADS) -> int:
    """限制 torch 的 CPU 线程数。**在本机跑任何脚本前都应该调用**，否则慢两个数量级。

    根因（2026-09-08 实测）：本机 `nproc=192`，torch 默认 `get_num_threads() == 96`。
    对 **逐张小 tensor** 的操作（CLIP preprocess、DataLoader 的 collate 等），
    OpenMP 的线程同步开销远大于计算本身：

    | 线程数 | CLIP preprocess 单张耗时 |
    |--------|------------------------|
    | 96（默认） | **1.14 s** |
    | 4 | 0.0014 s |
    | 1 | 0.0016 s |

    同一原因也让 `torch.jit.load`（335 MB CLIP 权重）耗时 63 s。
    参考：本机 load average 常年 30–60，线程争用进一步放大该开销。

    GPU 上的矩阵运算不受影响，所以 4~8 是安全的通用值。
    真正需要并行时应该用 **DataLoader 多进程 worker**，而不是堆 CPU 线程。

    Returns:
        实际生效的线程数。
    """
    torch.set_num_threads(max(1, int(threads)))
    return torch.get_num_threads()


def ensure_dir(path) -> Path:
    """创建目录（已存在则忽略），返回 Path。"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path, obj, indent: int = 2) -> Path:
    """写 JSON（父目录自动创建）。"""
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
    return path


def load_json(path):
    """读 JSON。"""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
