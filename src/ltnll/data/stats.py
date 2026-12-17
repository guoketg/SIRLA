"""stats.py —— 打印并核对 manifest 的类频分布与噪声率（G1 验收工具）。

职责：G1 的验收标准是"**类频分布与噪声率可打印核对**"，本脚本就是那个核对工具。
跑完 `make_lt.py` / `inject_noise.py` 后先跑它，确认数字符合预期再进 G2/G3。

用法：

```bash
PYTHONPATH=. ./.venv/bin/python -m src.ltnll.data.stats \
    --manifest /root/datasets/ltnll/cifar100/IF100/train_sym60.jsonl
```

会打印：样本数 / 类别数 / 实际 IF、Many-Medium-Few 分组、整体与分组噪声率、
以及类频直方图。⚠️ **重点看 Few 组噪声率** —— 尾部类若噪声率异常，
说明注入过程有问题，后面的"尾部被误杀"实验结论就不可信。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..utils import load_json
from .manifest import class_counts, group_masks, imbalance_factor, read_manifest


def summarize(path, many=100, med=20, top_k=5, num_classes=None) -> None:
    path = Path(path)
    records = read_manifest(path)

    meta_path = path.parent / "meta.json"
    meta = load_json(meta_path) if meta_path.exists() else {}
    n_cls = num_classes or meta.get("num_classes") or (max(r["label"] for r in records) + 1)
    n_cls = int(n_cls)

    # ⚠️ 分组口径必须是 **clean 类频**：对称噪声会把 noisy label 分布"抹平"
    # （尾部类被翻成头部的量远大于反向），用 label 分组会得到假的 Few 组。
    clean = np.asarray([r.get("clean_label", -1) for r in records], dtype=np.int64)
    has_clean = bool((clean >= 0).all())
    group_key = "clean_label" if has_clean else "label"

    y = np.asarray([r["label"] for r in records], dtype=np.int64)
    cnt = class_counts(records, n_cls, key=group_key)
    cnt_label = class_counts(records, n_cls, key="label")

    print(f"=== {path} ===")
    print(f"samples      : {len(records)}")
    print(f"num_classes  : {n_cls}")
    print(f"grouping by  : {group_key}" + ("" if has_clean else "  (真实噪声集，无 clean 标签)"))
    print(f"per-class    : max={cnt.max()}  min={cnt.min()}  mean={cnt.mean():.1f}  median={int(np.median(cnt))}")
    print(f"actual IF    : {imbalance_factor(cnt):.2f}   (meta: {meta.get('imbalance_factor', 'n/a')})")
    if has_clean:
        print(
            f"noisy-label  : max={cnt_label.max()}  min={cnt_label.min()}  "
            f"IF={imbalance_factor(cnt_label):.2f}   ← sym 会明显抹平分布（IF↓），"
            f"asym 通常不会；由翻转目标决定，非 bug"
        )

    # 分组
    groups = group_masks(cnt, many, med)
    print(f"\n[Many/Medium/Few]  阈值: >{many} / {med}~{many} / <{med}")
    for g, mask in groups.items():
        if mask.any():
            print(
                f"  {g:<7}: {int(mask.sum()):>4} 类, {int(cnt[mask].sum()):>7} 样本, "
                f"每类均值 {cnt[mask].mean():.1f}"
            )

    # 噪声
    is_noisy = np.asarray([r.get("is_noisy", -1) for r in records], dtype=np.int64)
    if (is_noisy >= 0).all():
        print(f"\n[噪声]  整体噪声率 = {is_noisy.mean():.4f}  ({int(is_noisy.sum())}/{len(records)})")

        # 视角 A：按 **clean 类频** 分组（"本组的样本被翻转出去多少"）
        print("  A) 按 clean 类频分组 —— 本组样本被污染的比例：")
        for g, mask in groups.items():
            sel = mask[clean] if (clean >= 0).all() else mask[y]
            if sel.any():
                print(
                    f"     {g:<7}: {is_noisy[sel].mean():.4f}  "
                    f"({int(is_noisy[sel].sum())}/{int(sel.sum())})  样本数 {int(sel.sum())}"
                )

        # 视角 B：**按 noisy label 分组**（"标签写着本组的样本里，有多少其实是别类混进来的"）
        # ⚠️ 这才是决定"模型为该类学到什么"的口径。sym 噪声会把尾部类**灌水**：
        # 头部样本被均匀翻转进来后，标签=few 类的样本可能 90%+ 都是错的，
        # 而视角 A 显示的仍是 ~NR，看上去一切正常 —— Few 组精度为 0 就藏在这里。
        print("  B) 按 noisy label 分组 —— 标签落在本组的样本中，真值≠标签的比例（**组内实际噪声率**）：")
        for g, mask in groups.items():
            sel = mask[y]
            if sel.any():
                print(
                    f"     {g:<7}: {is_noisy[sel].mean():.4f}  "
                    f"({int(is_noisy[sel].sum())}/{int(sel.sum())})  "
                    f"标签数 {int(sel.sum())}  vs 该类真样本 {int(cnt[mask].sum())}"
                )
        flooded = [g for g, m in groups.items() if m[y].sum() > 2 * max(cnt[m].sum(), 1)]
        if flooded:
            print(
                f"     ⚠️ {', '.join(flooded)} 组的标签数 > 真样本数 2 倍：sym 噪声把头部样本"
                f"均匀翻转进了尾部类（灌水），组内实际噪声率远高于名义 NR。\n"
                f"        这是 sym+长尾的固有性质，不是注入 bug；但它决定了 Few 组几乎不可学，"
                f"论文里必须显式报这个数。"
            )

        nm_path = path.parent / f"{path.stem}.noise_meta.json"
        if not nm_path.exists():  # 兼容旧产物（目录级同名文件）
            nm_path = path.parent / "noise_meta.json"
        if nm_path.exists():
            nm = load_json(nm_path)
            print(f"  meta: type={nm.get('type')} target={nm.get('target_rate')}")
    else:
        print("\n[噪声]  真实噪声集（is_noisy = -1，无干净标签真值）")

    # 直方图
    print(f"\n[类频直方图]  按降序每 {max(1, n_cls // 20)} 类取一个")
    order = np.argsort(-cnt)
    step = max(1, n_cls // 20)
    for i in range(0, n_cls, step):
        c = int(cnt[order[i]])
        print(f"  rank {i:>4} (class {order[i]:>4}): {c:>6}  {'#' * min(60, c * 60 // max(cnt.max(), 1))}")

    print(f"\n[前 {top_k} 大类] {[(int(order[i]), int(cnt[order[i]])) for i in range(min(top_k, n_cls))]}")
    print(f"[后 {top_k} 小类] {[(int(order[-i - 1]), int(cnt[order[-i - 1]])) for i in range(min(top_k, n_cls))]}")


def parse_args():
    p = argparse.ArgumentParser(description="打印 manifest 的类频与噪声统计")
    p.add_argument("--manifest", required=True)
    p.add_argument("--many", type=int, default=100)
    p.add_argument("--med", type=int, default=20)
    p.add_argument("--num-classes", type=int, default=0)
    return p.parse_args()


def main():
    a = parse_args()
    summarize(a.manifest, a.many, a.med, num_classes=a.num_classes or None)


if __name__ == "__main__":
    main()
