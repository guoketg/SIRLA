"""实验档案：seed 台账 + 每个 run 一个独立目录（决策 D3 的工程落地）。

职责：把「先跑 1 个 seed，全部走通后再补主表关键行」变成代码约束，而不是口头约定。

1. **一 run 一目录**：`<base>/<name>/s<seed>/`。换 seed 不会覆盖上一次结果；
   收尾补 seed 只是多几个兄弟目录，交给 [aggregate.py](aggregate.py) 汇总。
2. **run.json 必写**：seed / data_seed / 时间 / argv / git commit / torch 版本 ——
   事后能回答"这个数字是哪个 seed、哪份代码跑出来的"。
3. **数据 seed 与实验 seed 分离**（D3 补充约定）：
   长尾划分与噪声注入用固定 `DATA_SEED`，**不随实验 seed 变**。
   否则"换 seed"等于"换数据集"，多 seed 的 std 里混进数据划分方差，数字没有意义。

典型用法（engine 入口）：

```python
run_dir = init_run(base="output/ltnll", name="vanilla_ft", seed=args.seed)   # 内部已 set_seed
...
save_metrics(run_dir, {"overall": 0.71, "many": 0.80, "med": 0.70, "few": 0.45})
```
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

from ..utils import (
    DATA_SEED,
    DEFAULT_SEED,
    ensure_dir,
    load_json,
    save_json,
    set_seed,
)

__all__ = [
    "seed_tag",
    "git_commit",
    "init_run",
    "save_metrics",
    "append_history",
    "load_run",
    "iter_runs",
]


def seed_tag(seed: int) -> str:
    """seed → 目录名片段（`0` → `s0`）。"""
    return f"s{seed}"


def git_commit(cwd: str | None = None, timeout: float = 3.0) -> str:
    """当前 HEAD 的短 hash；拿不到就返回 `"unknown"`（不因此中断实验）。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:  # 没有 git / 不是仓库 / 超时 —— 都算未知
        pass
    return "unknown"


def init_run(
    base,
    name: str,
    seed: int = DEFAULT_SEED,
    data_seed: int = DATA_SEED,
    extra: dict | None = None,
    deterministic: bool = True,
    do_set_seed: bool = True,
) -> Path:
    """建 run 目录、写 `run.json`、固定随机源，返回 run 目录。

    Args:
        base: 结果根目录（如 `output/ltnll`）。
        name: 实验名（如 `vanilla_ft`），对应主表/消融里的一行。
        seed: **实验 seed**（训练/评估）。D3：默认单 seed `DEFAULT_SEED`。
        data_seed: **数据 seed**（长尾划分/噪声注入），仅作记录，固定不变。
        extra: 额外写进 run.json 的字段（config 路径、数据集、噪声率等）。
        deterministic: 是否强制 cuDNN 确定性（见 `utils.set_seed`）。
        do_set_seed: 默认 True —— 建档即固定随机源，避免"跑了却忘了设 seed"。
    """
    run_dir = Path(base) / name / seed_tag(seed)
    # 守卫：已有 metrics.json 的目录视为"已完成结果"，绝不静默覆盖。
    # 覆盖事故：2026-11-07 因重复 --seed 让 s1/s2 都写进 s0，把 9 月的读数盖掉且无法找回。
    # 正常重跑由批处理先把目录挪成 .bad（那时这里已无 metrics.json），不会误伤；
    # 手工重跑确需覆盖时显式设 LTNLL_ALLOW_OVERWRITE=1。
    if (run_dir / "metrics.json").exists() and os.environ.get("LTNLL_ALLOW_OVERWRITE") != "1":
        raise SystemExit(
            f"[FATAL] {run_dir} 已有 metrics.json（视为已完成）；拒绝覆盖。"
            f"确需重跑：先移走该目录（如 mv 成 .bad），或设 LTNLL_ALLOW_OVERWRITE=1。"
        )
    run_dir = ensure_dir(run_dir)
    meta = {
        "name": name,
        "seed": int(seed),
        "data_seed": int(data_seed),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": sys.argv,
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "deterministic": bool(deterministic),
    }
    if extra:
        meta.update(extra)
    save_json(run_dir / "run.json", meta)

    if do_set_seed:
        set_seed(seed, deterministic=deterministic)
    return run_dir


def save_metrics(run_dir, metrics: dict, filename: str = "metrics.json") -> Path:
    """把指标**按 key 合并**写进 `<run_dir>/<filename>`（不清空已有 key）。"""
    path = Path(run_dir) / filename
    merged = load_json(path) if path.exists() else {}
    merged.update(metrics)
    return save_json(path, merged)


def append_history(run_dir, row: dict, filename: str = "history.jsonl") -> Path:
    """追加一行训练历史（epoch 级），供 G5 出图。"""
    path = Path(run_dir) / filename
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_run(run_dir) -> dict:
    """读回 `(meta, metrics)`；缺文件返回空 dict，不抛异常。"""
    run_dir = Path(run_dir)
    rj, mj = run_dir / "run.json", run_dir / "metrics.json"
    return {
        "meta": load_json(rj) if rj.exists() else {},
        "metrics": load_json(mj) if mj.exists() else {},
    }


def iter_runs(base, name: str | None = None, metrics_name: str = "metrics.json"):
    """遍历 `base[/name]/s*`，只返回**已有 run.json + 指标文件**的 run。

    Returns:
        `[(run_dir, meta, metrics), ...]`，按 实验名 / seed 排序。
    """
    base = Path(base)
    if not base.exists():
        return []
    names = [name] if name else sorted(p.name for p in base.iterdir() if p.is_dir())
    out = []
    for n in names:
        for d in sorted((base / n).glob("s*")):
            rj, mj = d / "run.json", d / metrics_name
            if rj.exists() and mj.exists():
                out.append((d, load_json(rj), load_json(mj)))
    return out


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="建一个 run 目录（D3 台账）。冒烟 / 手动建档用。",
        epilog="例：python -m src.ltnll.tools.runs --base /tmp/ltnll --name demo --seed 0",
    )
    p.add_argument("--base", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--data-seed", type=int, default=DATA_SEED)
    args = p.parse_args(argv)

    run_dir = init_run(args.base, args.name, seed=args.seed, data_seed=args.data_seed)
    print(f"[runs] run_dir = {run_dir}")
    print(f"[runs] run.json = {json.dumps(load_run(run_dir)['meta'], ensure_ascii=False, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
