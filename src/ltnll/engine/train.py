"""SIRLA 训练入口：冻结 CLIP ViT-B/16 + AdapterFormer + 线性头。

完整方法一行命令：`--hooks m1_m2_rha`（M1 判噪翻新 + M2 净化类频长尾校正 + R-AHA 头锚定）。
机制的可替换注册见 methods/hooks.py；本文件只负责数据、模型、优化与训练循环。

仓库根运行（需 PYTHONPATH=.）：
    PYTHONPATH=. ./.venv/bin/python -m src.ltnll.engine.train \
        --train-manifest train.jsonl --test-manifest test.jsonl \
        --hooks m1_m2_rha --out-dir output
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, SubsetRandomSampler

from ..data.datasets import CLIP_SIZE, build_dataset, build_loader
from ..methods.hooks import get_hooks
from ..models.adapter import inject_adapterformer
from ..models.backbone import assert_no_text_branch, load_image_encoder
from ..models.classifier import CLIPLoRAClassifier
from ..models.lora import (
    DEFAULT_TARGETS,
    count_trainable,
    freeze_all,
    inject_lora,
    lora_state_dict,
    mark_trainable,
)
from ..tools.runs import append_history, init_run, save_metrics
from ..utils import (
    DEFAULT_NUM_WORKERS,
    DEFAULT_PREFETCH_FACTOR,
    DEFAULT_SEED,
    set_seed,
    setup_runtime,
)
from .evaluate import evaluate

__all__ = ["parse_args", "build_model", "train_one_epoch", "main"]


def parse_args(argv=None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    # 拒绝同一开关给出不同取值：argparse 的 last-wins 会让批处理「改第一个 --seed」静默失效。
    seen: dict[str, object] = {}
    for i, tok in enumerate(argv):
        if not tok.startswith("--"):
            continue
        val = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else True
        if tok in seen and seen[tok] != val:
            raise SystemExit(
                f"[FATAL] 开关 {tok} 重复且取值不同（{seen[tok]} vs {val}）：\n  " + " ".join(argv)
            )
        seen.setdefault(tok, val)

    p = argparse.ArgumentParser(description="SIRLA: CLIP + AdapterFormer + M1/M2/R-AHA")
    # 数据
    p.add_argument("--train-manifest", required=True)
    p.add_argument("--test-manifest", required=True)
    p.add_argument("--root", default="", help="覆盖 meta.json 里的 root")
    p.add_argument("--num-classes", type=int, default=0, help="0 = 用 meta.json")
    p.add_argument("--augment", default="default", choices=["none", "default", "strong"])
    p.add_argument("--randaugment", default="", help="RandAugment 参数 'N,M'；留空=不启用")
    p.add_argument("--rrc-scale-min", type=float, default=0.6)
    p.add_argument("--rrc-scale-max", type=float, default=1.0)
    p.add_argument("--tail-aug-min", type=int, default=0, help="样本数 < N 的饥饿类用强增广（0=关）")
    # 模型 / tuner
    p.add_argument("--backbone", default="ViT-B/16")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", default=",".join(DEFAULT_TARGETS))
    p.add_argument("--no-feature-norm", action="store_true", help="关掉 L2 归一化（cosine 头 → 线性头）")
    p.add_argument("--logit-scale", type=float, default=1.0, help="cosine 头 logits 缩放")
    p.add_argument("--tuner", choices=["lora", "adapter", "full", "head"], default="lora")
    p.add_argument("--adapter-dim", type=int, default=64)
    p.add_argument("--adapter-scale", type=float, default=0.1)
    # 优化
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    p.add_argument("--lora-lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    # 机制
    p.add_argument("--hooks", default="vanilla", help="methods/hooks.py 里注册的名字")
    # M1：逐类 GMM 判噪 + 软标签翻新
    p.add_argument("--m1-warmup-ratio", type=float, default=0.4)
    p.add_argument("--m1-min-gmm", type=int, default=20, help="n_k < 该值不做逐类 GMM（尾类保护）")
    p.add_argument("--m1-temp-alpha", type=float, default=0.9, help="temporal ensembling 动量")
    p.add_argument("--m1-prior-erm", type=float, default=0.0)
    p.add_argument("--m1-prior-ncm", type=float, default=0.6)
    p.add_argument("--m1-prior-label", type=float, default=0.2)
    p.add_argument("--m1-tail-policy", default="keep", choices=["keep", "noisy"],
                   help="n_k<min_gmm 的类：keep=不动标签 / noisy=整类进噪声集")
    p.add_argument("--m1-evidence", default="proto", choices=["proto", "loss", "anchor"],
                   help="判净证据源：proto=到类原型距离 / loss=逐样本 CE / anchor=到图文相似度 T 的距离")
    p.add_argument("--m1-target-source", default="rolt", choices=["rolt", "text"],
                   help="判脏样本目标：rolt=旧 NCM/标签软标 / text=冻结图文相似度 softmax(f·Tᵀ)")
    p.add_argument("--m1-text-beta", type=float, default=1.0)
    p.add_argument("--m1-text-tau", type=float, default=1.0)
    p.add_argument("--m1-no-relabel", dest="m1_relabel", action="store_false",
                   help="保留判噪但关掉软标签翻新，训练目标退回 hard label")
    p.add_argument("--no-m1-verbose", dest="m1_verbose", action="store_false")
    p.add_argument("--m1-dir", action="store_true", help="开 NDAD 方向感知判噪")
    p.add_argument("--m1-dir-alpha", type=float, default=0.0)
    p.add_argument("--m1-dir-eval", action="store_true")
    # M2：类平衡 + logit adjustment，频率经 M1 净化
    p.add_argument("--m2-mode", default="both", choices=["none", "cb", "la", "both"])
    p.add_argument("--m2-beta", type=float, default=0.999, help="CB 的 effective-number 系数")
    p.add_argument("--m2-tau", type=float, default=1.0, help="LA 强度")
    p.add_argument("--m2-drw", type=int, default=0, help="Deferred Re-Weighting 起始轮；0=从头开")
    p.add_argument("--no-m2-purified", dest="m2_purified", action="store_false",
                   help="关掉净化类频（改用 noisy 类频）")
    p.add_argument("--m2-prior-mode", default="count", choices=["count", "ncp"],
                   help="count=只数判净样本 / ncp=判脏样本按 NCM 归位后再统计")
    p.add_argument("--m2-ncp-alpha", type=float, default=1.0)
    p.add_argument("--m2-tau-adapt", default="none", choices=["none", "size", "inv_size"])
    p.add_argument("--m2-tau-adapt-floor", type=float, default=0.3)
    # RACT：稀有度自适应头锚定（SIRLA 用 R-AHA 轴，C-GBANC 默认关）
    p.add_argument("--ract-aha-lambda", type=float, default=0.0)
    p.add_argument("--ract-aha-alpha", type=float, default=0.5)
    p.add_argument("--ract-aha-wmin", type=float, default=0.0)
    p.add_argument("--ract-banc-weight", type=float, default=0.0)
    p.add_argument("--ract-banc-c", type=float, default=6.0)
    p.add_argument("--ract-banc-gate", choices=["soft", "hard", "none"], default="soft")
    p.add_argument("--ract-banc-tau", type=float, default=0.5)
    p.add_argument("--ract-warmup-ratio", type=float, default=0.4)
    # 评估
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--group-many", type=int, default=100, help="Many 阈值：>100 张/类")
    p.add_argument("--group-med", type=int, default=20, help="Few 阈值：<20 张/类")
    p.add_argument("--val-ratio", type=float, default=0.0, help=">0 时按类分层切出该比例作带噪验证集")
    p.add_argument("--select-by", default="last", choices=["last", "val", "test"],
                   help="last=最后一轮 / val=按带噪验证集挑轮 / test=按测试集挑轮（仅诊断）")
    # 运行
    p.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    p.add_argument("--compile", dest="compile", action="store_true", default=False)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    p.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16"])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out-dir", default="output/ltnll")
    p.add_argument("--name", default="vanilla_ft")
    p.add_argument("--limit-train", type=int, default=0, help=">0 只取前 N 条（冒烟用）")
    p.add_argument("--limit-test", type=int, default=0, help=">0 只取前 N 条（冒烟用）")
    p.add_argument("--save-full", action="store_true", help="存完整权重（默认只存 tuner+head）")
    return p.parse_args(argv)


def build_model(args, num_classes: int, device: str) -> CLIPLoRAClassifier:
    """建骨干 → 冻结 → 注入 tuner → 套单线性头；结构性保证无文本分支。"""
    encoder, _ = load_image_encoder(args.backbone, device="cpu")
    model = CLIPLoRAClassifier(
        encoder, num_classes,
        normalize=not args.no_feature_norm,
        logit_scale=args.logit_scale,
    )
    freeze_all(model.encoder)
    if args.tuner == "full":
        mark_trainable(model, ("",))
        replaced = []
    elif args.tuner == "head":
        mark_trainable(model, ("head.",))
        replaced = []
    elif args.tuner == "adapter":
        replaced = inject_adapterformer(
            model.encoder.visual, bottleneck=args.adapter_dim, scale=args.adapter_scale
        )
        mark_trainable(model, ("adapter.", "head."))
    else:
        targets = [t.strip() for t in args.lora_targets.split(",") if t.strip()]
        replaced = inject_lora(
            model.encoder.visual, targets, rank=args.lora_rank,
            alpha=args.lora_alpha, dropout=args.lora_dropout,
        )
        mark_trainable(model, ("lora_", "head."))
    assert_no_text_branch(model)
    model.to(device)
    return model, replaced


def _lr_lambda(step: int, warmup: int, total: int) -> float:
    if warmup > 0 and step < warmup:
        return step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _unwrap(model: nn.Module) -> nn.Module:
    """解包 torch.compile 的 OptimizedModule（state_dict 的 _orig_mod. 前缀）。"""
    return getattr(model, "_orig_mod", model)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, hooks, ctx_base, args, device) -> dict:
    """跑一轮：单骨干单头一次前向 → Hooks 回调 → CE(+aux) → 反传。返回 loss/lr。"""
    _debug_grad = os.environ.get("LIOND_DEBUG_GRAD", "0") == "1"
    model.train()
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    dev_type = str(device).split(":")[0]
    # 在 GPU 上累加，一个 epoch 只同步一次（每步 float(loss) 会打空异步流水线）。
    running = torch.zeros((), device=device)
    n_batches = 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        param_before = [p.detach().clone() for p in model.parameters() if p.requires_grad] \
            if _debug_grad and n_batches < 2 else None

        # 混增钩子须在前向前调用（它可能改输入）；SIRLA 下恒等。
        x_in, _, _ = hooks.mixup(x, y, {**ctx_base, "labels": y, "index": batch["index"], "step": n_batches})
        with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=args.amp):
            logits, feat = model(x_in, return_features=True)
        logits_raw = logits.float()
        logits = hooks.logit_adjust(logits_raw, {
            **ctx_base, "labels": y, "index": batch["index"], "step": n_batches,
        })
        ce = loss_fn(logits, y)
        ctx = {
            **ctx_base,
            "losses": ce.detach(), "logits": logits.detach(), "labels": y,
            "index": batch["index"], "step": n_batches,
            "features": feat, "logits_grad": logits, "logits_raw": logits_raw,
            "_m1": getattr(hooks, "_m1", None),  # RACT C-GBANC 读 M1 的 anchor_ev/clean
        }
        w_sel = hooks.sample_selection(ctx).to(ce.dtype)
        w_lw = hooks.loss_weight(ctx).to(ce.dtype)
        tgt = hooks.target(ctx)
        if tgt is None:
            ce_train = ce
        else:
            ce_train = -(tgt.to(logits.dtype) * F.log_softmax(logits, dim=1)).sum(1)
        loss = (ce_train * w_sel * w_lw).clamp_min(0.0).mean()
        aux = hooks.aux_loss(ctx)
        if aux is not None:
            loss = loss + aux

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if args.max_grad_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.max_grad_norm
            )
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if _debug_grad and param_before is not None:
            with torch.no_grad():
                gnorm = torch.sqrt(sum(
                    (p.grad.detach().float().pow(2).sum() if p.grad is not None else p.new_tensor(0.0))
                    for p in model.parameters() if p.requires_grad
                )).item()
                delta = torch.sqrt(sum(
                    (p.detach().float() - b.float()).pow(2).sum()
                    for p, b in zip((p for p in model.parameters() if p.requires_grad), param_before)
                )).item()
            print(f"[GRAD] ep={ctx_base.get('epoch')} step={n_batches} gnorm={gnorm:.6f} "
                  f"delta={delta:.6f} loss={float(loss.detach()):.4f}", flush=True)
        running += loss.detach()
        n_batches += 1
    return {"loss": float(running / max(1, n_batches)), "lr": float(scheduler.get_last_lr()[0])}


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.4f}"


def _stratified_split(ds, ratio: float, seed: int, limit: int = 0):
    """按类分层把训练索引切成 (train_idx, val_idx)，两边都不空。"""
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"--val-ratio 必须落在 (0,1)：{ratio}")
    n = limit if limit else len(ds)
    y = np.asarray(ds.grouping_labels)[:n]
    rng = np.random.default_rng(seed)
    tr_idx: list[int] = []
    va_idx: list[int] = []
    for c in np.unique(y):
        if c < 0:
            tr_idx.extend(np.flatnonzero(y == c).tolist())
            continue
        pool = np.flatnonzero(y == c)
        rng.shuffle(pool)
        if len(pool) < 2:
            tr_idx.extend(pool.tolist())
            continue
        k = min(max(int(round(len(pool) * ratio)), 1), len(pool) - 1)
        va_idx.extend(pool[:k].tolist())
        tr_idx.extend(pool[k:].tolist())
    return sorted(tr_idx), sorted(va_idx)


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_runtime(threads=4)
    set_seed(args.seed)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = args.amp and str(device).startswith("cuda")
    args.amp = amp

    run_dir = init_run(
        args.out_dir, args.name, seed=args.seed,
        extra={"hooks": args.hooks, "backbone": args.backbone,
               "train_manifest": str(args.train_manifest)},
    )
    hooks = get_hooks(args.hooks, vars(args))

    # ---------------- 数据 ---------------- #
    train_ds = build_dataset(
        args.train_manifest, split="train", root=args.root or None,
        num_classes=args.num_classes or None, augment=args.augment, size=CLIP_SIZE,
        scale=(args.rrc_scale_min, args.rrc_scale_max), randaugment=args.randaugment,
    )
    test_ds = build_dataset(
        args.test_manifest, split="test", root=args.root or None,
        num_classes=args.num_classes or None, size=CLIP_SIZE,
    )
    num_classes = int(train_ds.meta.num_classes)
    if int(test_ds.meta.num_classes) != num_classes:
        raise ValueError(f"num_classes 不一致：train={num_classes} test={test_ds.meta.num_classes}")

    if args.tail_aug_min > 0:
        from ..data.transforms import train_transform
        train_ds.set_tail_transform(
            args.tail_aug_min, train_transform(CLIP_SIZE, "strong", scale=(0.5, 1.0))
        )

    train_set = Subset(train_ds, range(min(args.limit_train, len(train_ds)))) if args.limit_train else train_ds
    test_set = Subset(test_ds, range(min(args.limit_test, len(test_ds)))) if args.limit_test else test_ds

    # 带噪验证集：只从训练集切，测试集永不参与挑轮。保持 dataset 完整、只用 sampler 排除，
    # 以维持 M1 依赖的全局 index（套 Subset 会让全局/局部索引分裂 → IndexError）。
    val_loader = None
    _train_idx = None
    best_val = {"overall": -1.0, "epoch": -1}
    if args.val_ratio > 0:
        idx_tr, idx_val = _stratified_split(
            train_ds, args.val_ratio, args.seed,
            limit=min(args.limit_train, len(train_ds)) if args.limit_train else 0,
        )
        _train_idx = idx_tr
        val_ds = build_dataset(
            args.train_manifest, split="train", root=args.root or None,
            num_classes=args.num_classes or None, augment="none", size=CLIP_SIZE,
        )
        val_loader = build_loader(
            Subset(val_ds, idx_val), batch_size=args.eval_batch_size,
            num_workers=args.num_workers, seed=args.seed, shuffle=False,
        )
        print(f"[data] 切出带噪验证集 {len(idx_val)} 条（ratio={args.val_ratio}）"
              f" → 实际参与训练 {len(idx_tr)} 条", flush=True)
        if args.select_by == "val" and args.epochs <= 1:
            raise ValueError("--select-by val 需要 epochs>1 才有得挑")

    if _train_idx is not None:
        _g = torch.Generator()
        _g.manual_seed(args.seed)
        _kw = ({"persistent_workers": True, "prefetch_factor": DEFAULT_PREFETCH_FACTOR}
               if args.num_workers > 0 else {})
        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, sampler=SubsetRandomSampler(_train_idx),
            num_workers=args.num_workers, pin_memory=True, drop_last=False, generator=_g, **_kw,
        )
    else:
        train_loader = build_loader(train_set, batch_size=args.batch_size, num_workers=args.num_workers,
                                    seed=args.seed, shuffle=True, drop_last=False)
    test_loader = build_loader(test_set, batch_size=args.eval_batch_size, num_workers=args.num_workers,
                               seed=args.seed, shuffle=False)

    group_masks = train_ds.group_masks(many=args.group_many, med=args.group_med)
    counts = train_ds.class_counts()
    print(f"[data] train={len(train_set)} test={len(test_set)} C={num_classes} "
          f"IF={train_ds.imbalance_factor():.1f} | many/medium/few = "
          f"{int(group_masks['many'].sum())}/{int(group_masks['medium'].sum())}/"
          f"{int(group_masks['few'].sum())}", flush=True)

    # ---------------- 模型 ---------------- #
    t0 = time.perf_counter()
    model, replaced = build_model(args, num_classes, device)
    tuner_tag = (
        f"AdapterFormer(d={args.adapter_dim}, s={args.adapter_scale})" if args.tuner == "adapter"
        else f"LoRA(r={args.lora_rank})" if args.tuner == "lora"
        else ("只训线性头（骨干冻死）" if args.tuner == "head" else "全参微调")
    )
    print(f"[model] {args.backbone} + {tuner_tag} → {len(replaced)} 个模块；"
          f"trainable={count_trainable(model):,} | load {time.perf_counter() - t0:.1f}s", flush=True)

    # anchor/text 证据需要图文相似度 T；M1._anchor_T 只认 model._pala_T。
    if (args.m1_evidence == "anchor" or args.m1_target_source == "text") and not hasattr(model, "_pala_T"):
        from ..data.names_meta import resolve_names_meta
        from ..methods.pala import load_text_prototypes

        names_meta = resolve_names_meta(
            str(args.train_manifest), num_classes, explicit=os.environ.get("M1_NAMES_META")
        )
        model._pala_T = load_text_prototypes(
            args.backbone, num_classes, str(device), names_meta=names_meta,
            manifest=str(args.train_manifest),
        )
        print("[m1] evidence=anchor：已独立加载文本原型 T（仅供判噪打分）", flush=True)

    tuner_named = [
        (n, p) for n, p in model.named_parameters()
        if p.requires_grad and "head." not in n
    ]
    head_ps = list(model.head.parameters())
    param_groups = [
        {"params": [p for _, p in tuner_named], "lr": args.lora_lr},
        {"params": head_ps, "lr": args.head_lr},
    ]
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(param_groups, momentum=0.9, weight_decay=args.wd)
    else:
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.wd)
    print(f"[optim] {args.optimizer} lora_lr={args.lora_lr} head_lr={args.head_lr} "
          f"wd={args.wd} bs={args.batch_size}", flush=True)

    if args.compile:
        torch._dynamo.config.suppress_errors = True
        try:
            model = torch.compile(model)
            print("[compile] torch.compile 已启用", flush=True)
        except Exception as e:  # 环境不支持时回退 eager
            print(f"[compile] 启用失败，回退 eager：{e}", flush=True)

    steps_per_epoch = max(1, math.ceil(len(train_loader)))
    total_steps = steps_per_epoch * args.epochs
    warmup = int(total_steps * args.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: _lr_lambda(s, warmup, total_steps)
    )
    scaler = torch.amp.GradScaler(str(device).split(":")[0], enabled=amp)
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    ctx_base = {
        "epoch": 0,
        "epochs": args.epochs,
        "class_counts": torch.as_tensor(counts, device=device),
        "model": model,
        "num_classes": num_classes,
        "num_samples": len(train_set),
        "train_manifest": str(args.train_manifest),
        "loader": train_loader,
        "device": device,
        "amp": amp,
        "amp_dtype": amp_dtype,
        "out_dir": str(run_dir),
        "logit_scale": float(getattr(model, "logit_scale", 1.0) or 1.0),
    }

    # ---------------- 循环 ---------------- #
    best = {"overall": -1.0, "epoch": -1}
    last_metrics: dict = {}
    for epoch in range(1, args.epochs + 1):
        ctx_base["epoch"] = epoch
        t_ep = time.perf_counter()
        hooks.prepare_epoch(ctx_base)  # M1：扫特征 → 原型 → GMM 判噪；M2：刷新净化类频
        tr = train_one_epoch(model, train_loader, optimizer, scheduler, scaler,
                             hooks, ctx_base, args, device)
        row = {"epoch": epoch, **tr}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            ev = evaluate(model, test_loader, device=device, group_masks=group_masks,
                          amp=amp, amp_dtype=amp_dtype, predict_adjust=hooks.predict_adjust)
            last_metrics = ev
            row.update({f"test_{k}": v for k, v in ev.items() if v is not None})

            ckpt = {"epoch": epoch, "metrics": ev, "args": vars(args)}
            extra = ("head.", "adapter.") if args.tuner == "adapter" else ("head.",)
            ckpt["state"] = (
                _unwrap(model).state_dict()
                if args.save_full or args.tuner == "full"
                else lora_state_dict(_unwrap(model), extra_prefixes=extra)
            )
            torch.save(ckpt, run_dir / "last.pt")
            if ev["overall"] > best["overall"]:
                best = {"overall": ev["overall"], "epoch": epoch}
                torch.save(ckpt, run_dir / "best.pt")

            val_tag = ""
            if val_loader is not None:
                vv = evaluate(model, val_loader, device=device, group_masks=group_masks,
                              amp=amp, amp_dtype=amp_dtype, predict_adjust=hooks.predict_adjust)
                row.update({f"val_{k}": v for k, v in vv.items() if v is not None})
                if vv["overall"] > best_val["overall"]:
                    best_val = {"overall": vv["overall"], "epoch": epoch}
                    torch.save(ckpt, run_dir / "val_best.pt")
                val_tag = f" | val={vv['overall']:.4f}"

            print(f"[epoch {epoch}/{args.epochs}] loss={tr['loss']:.4f} lr={tr['lr']:.2e} "
                  f"| overall={ev['overall']:.4f} many={_fmt(ev['many'])} "
                  f"med={_fmt(ev['medium'])} few={_fmt(ev['few'])}{val_tag} "
                  f"| {time.perf_counter() - t_ep:.0f}s", flush=True)
        else:
            print(f"[epoch {epoch}/{args.epochs}] loss={tr['loss']:.4f} "
                  f"| {time.perf_counter() - t_ep:.0f}s", flush=True)
        row["time_sec"] = round(time.perf_counter() - t_ep, 2)
        append_history(run_dir, row)

    hooks.finalize(ctx_base)

    # ---------------- 收尾：按 select-by 选定 checkpoint → 指标落盘 ---------------- #
    chosen_epoch = args.epochs
    if args.select_by == "test" and best["epoch"] not in (-1, args.epochs):
        ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
        missing, unexpected = _unwrap(model).load_state_dict(ckpt["state"], strict=False)
        if unexpected:
            raise RuntimeError(f"best.pt 存在未预期的键：{unexpected[:5]}")
        last_metrics = evaluate(model, test_loader, device=device, group_masks=group_masks,
                                amp=amp, amp_dtype=amp_dtype, predict_adjust=hooks.predict_adjust)
        chosen_epoch = best["epoch"]
    elif args.select_by == "val":
        if val_loader is None:
            raise ValueError("--select-by val 必须配合 --val-ratio > 0")
        if best_val["epoch"] not in (-1, args.epochs):
            ckpt = torch.load(run_dir / "val_best.pt", map_location=device, weights_only=False)
            missing, unexpected = _unwrap(model).load_state_dict(ckpt["state"], strict=False)
            if unexpected:
                raise RuntimeError(f"val_best.pt 存在未预期的键：{unexpected[:5]}")
            last_metrics = evaluate(model, test_loader, device=device, group_masks=group_masks,
                                    amp=amp, amp_dtype=amp_dtype, predict_adjust=hooks.predict_adjust)
            chosen_epoch = best_val["epoch"]
            print(f"[select] 按带噪验证集回载 val_best.pt（epoch {chosen_epoch}）", flush=True)

    final = {k: v for k, v in last_metrics.items() if v is not None}
    save_metrics(run_dir, {
        **{k: v for k, v in final.items() if k in ("overall", "many", "medium", "few")},
        "best_overall": best["overall"],
        "best_epoch": best["epoch"],
        "best_val_overall": best_val["overall"],
        "best_val_epoch": best_val["epoch"],
        "val_ratio": args.val_ratio,
        "epochs": args.epochs,
        "chosen_epoch": chosen_epoch,
        "train_size": len(train_set),
        "select_by": args.select_by,
    })
    print(f"\n[done] run_dir={run_dir}\n[done] final={final}\n[done] best overall={best['overall']:.4f} "
          f"(epoch {best['epoch']})；主表用 selected_by={args.select_by} → epoch {chosen_epoch}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
