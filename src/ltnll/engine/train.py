"""train.py —— G3 训练骨架：CLIP ViT-B/16 + LoRA + 线性头（vanilla fine-tune）。

职责：把"能跑起来、能出数、能复现"这件事做实，方法机制留成钩子（决策 D4）：

- **vanilla baseline**：`--hooks vanilla`（默认）= 三个钩子全恒等，就是普通微调；
  它同时是主表里的"VLM 基线"和消融的对照点。
- **机制接入**：M1/M2 以后只改 `methods/hooks.py` 的注册表，`--hooks <name>` 切换。

已落实的项目硬规则：
- **D2** 骨干默认 `ViT-B/16`；`--backbone ViT-B/32` 只在 ViT-B/32 线对照时用。
- **D3** 走 `tools/runs.py`：一 seed 一目录 + run.json + 指标落盘（`--seed` 默认 `DEFAULT_SEED`）。
- **D6** 入口先 `setup_runtime(threads=4)`。
- 默认只加载 image encoder，并在建模型后断言没有文本分支。
- **铁律 1**：单骨干单头一次前向；M3 的权重平均以后叠加在 checkpoint 上。

跑法（仓库根，必须带 `PYTHONPATH=.`）：

```bash
# 冒烟（几百张、1 轮，几十秒）
PYTHONPATH=. ./.venv/bin/python -m src.ltnll.engine.train \
    --train-manifest /root/datasets/ltnll/cifar100/IF100/train_sym60.jsonl \
    --test-manifest  /root/datasets/ltnll/cifar100/IF100/test.jsonl \
    --limit-train 512 --limit-test 512 --epochs 1 --batch-size 32 \
    --out-dir /tmp/ltnll_smoke --name smoke

# 正式（CIFAR-100-LT IF100 sym60，20 轮）
PYTHONPATH=. ./.venv/bin/python -m src.ltnll.engine.train \
    --train-manifest /root/datasets/ltnll/cifar100/IF100/train_sym60.jsonl \
    --test-manifest  /root/datasets/ltnll/cifar100/IF100/test.jsonl \
    --epochs 20 --out-dir output/ltnll --name vanilla_ft_IF100_sym60
```
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, SubsetRandomSampler

from ..data.datasets import CLIP_SIZE, build_dataset, build_loader
from ..data.transforms import strong_view
from ..methods.hooks import get_hooks
from ..models.adapter import inject_adapterformer
from ..models.backbone import apply_vit_mod, assert_no_text_branch, load_image_encoder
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


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
def parse_args(argv=None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    # 守卫：同一开关重复出现且取值不同时，argparse 只取最后一个（last-wins），
    # 会让批处理「改第一个 --seed」的写法静默失效（2026-11-08 覆盖事故）。直接拒绝启动。
    # 同值的重复（如 store_true 的 --no-compile）无歧义，放行。
    seen: dict[str, object] = {}
    for i, tok in enumerate(argv):
        if not tok.startswith("--"):
            continue
        val = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else True
        if tok in seen and seen[tok] != val:
            raise SystemExit(
                f"[FATAL] 开关 {tok} 重复且取值不同（{seen[tok]} vs {val}）；argparse 只取最后一个，"
                f"拒绝启动以避免跑错种子/写错目录：\n  " + " ".join(argv)
            )
        seen.setdefault(tok, val)
    p = argparse.ArgumentParser(
        description="G3 训练骨架：CLIP ViT-B/16 + LoRA（LTNLL 论文线）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # 数据
    p.add_argument("--train-manifest", required=True)
    p.add_argument("--test-manifest", required=True)
    p.add_argument("--root", default="", help="覆盖 meta.json 里的 root")
    p.add_argument("--num-classes", type=int, default=0, help="0 = 用 meta.json")
    p.add_argument("--augment", default="default", choices=["none", "default", "strong"])
    p.add_argument(
        "--randaugment", default="",
        help="RandAugment 参数 'N,M'（如 '2,9'）；留空=不启用。只作用于训练集（val/test 不受影响）",
    )
    # ⚠️ 默认 (0.6, 1.0) = 旧行为（旧数字全部可复现）；改它=实验变量（细粒度下裁掉判别部位的风险）
    p.add_argument("--rrc-scale-min", type=float, default=0.6,
                   help="RandomResizedCrop 裁剪面积比下限（默认 0.6，见 transforms.py：细粒度不能裁掉判别部位）")
    p.add_argument("--rrc-scale-max", type=float, default=1.0,
                   help="RandomResizedCrop 裁剪面积比上限（默认 1.0）")
    p.add_argument("--tail-aug-min", type=int, default=0,
                   help="P4：样本数 < N 的饥饿类单独用强增广（0=关闭）；尾类集合按 train 标签自动判定")

    # 模型 / LoRA
    p.add_argument("--backbone", default="ViT-B/16", help="D2：论文线默认 B/16")
    # Stage-2 从这里加载 **Stage-1 自监督对比预训练**的编码器权重
    # （由 engine/pretrain.py 产出）。空 = 不加载（旧行为，原样可复现）。
    p.add_argument("--init-encoder", default="",
                   help="Stage-1 预训练编码器权重路径（engine/pretrain.py 产出）；空 = 不加载")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", default=",".join(DEFAULT_TARGETS))
    p.add_argument("--no-feature-norm", action="store_true", help="关掉 L2 归一化（cosine 头 → 线性头）")
    # ⚠️ 默认 1.0 = 旧行为（旧数字全部可复现）；改它会显著改变训练动力学，属"实验变量"而非默认值
    p.add_argument("--logit-scale", type=float, default=1.0,
                   help="cosine 头 logits 缩放。CLIP zero-shot 原生用 100；社区 cosine 头常用 1/τ=14.3(τ=0.07)")
    # 微调范式：lora = 现状（默认，旧数字不受影响）／adapter = AdapterFormer（CARE 口径）
    p.add_argument("--tuner", choices=["lora", "adapter", "full", "head"], default="lora",
                   help="适配器结构；adapter 与 MLP **并联**且 up 零初始化，抗噪优于改写权重的 LoRA；"
                        "full = 不冻结、不注适配器（**全参微调**，DEFT 阶段二口径）；"
                        "head = **只训线性头**（骨干冻死，E 轴极限下界；等价于 adapter s=0 但无冗余参数）")
    p.add_argument("--adapter-dim", type=int, default=64, help="AdapterFormer 瓶颈维度（AdaptFormer 默认 64）")
    p.add_argument("--adapter-scale", type=float, default=0.1, help="AdapterFormer 残差缩放 s（默认 0.1）")
    p.add_argument("--vit-mod", default="none",
                   choices=["none", "winattn_r", "zap", "mlpagg", "lastvit"],
                   help="prd/vit.md §一 ViT 结构魔改（零门控并联支路，step0 与基线逐位恒等）；"
                        "winattn_r=后6层窗口注意力并联 zap=后6层零门控 prompt 注意力旁路 "
                        "mlpagg=中后段3层 CLS+GAP 聚合零初始化投影 "
                        "lastvit=LaSt-ViT 频域稳定度选 patch 聚合（A1）；默认 none=不改")

    # 优化
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    # ⚠️ 2026-10-11 修：默认 256 与本项目 R1 红线（nw>8 且 bs>64 禁止）自相矛盾——
    #    DEFAULT_NUM_WORKERS=16 时 16×pf2×256×0.6MB ≈ 4.9GB > /dev/shm 4GB ⇒ 首个 evaluate 必 Bus error
    #    （一手证据：arm_head 2026-10-10_20:40 崩溃）。改 64 对齐口径卡「eval-batch-size 默认=64」；
    #    evaluate 逐样本 argmax、无 BatchNorm ⇒ 改此值不影响任何指标，与旧 run（0.5169）仍可比。
    p.add_argument("--eval-batch-size", type=int, default=64)
    # ⚠️ 默认 adamw：加此参数**不改变任何旧数字**，旧 run 全部可复现。
    # sgd = CARE（ICML26）口径：SGD mom 0.9 / wd 5e-4 / bs 128 / lr 0.01。
    # ⚠️ lr 尺度不跨优化器通用：CARE 的 0.01 是 **SGD** 尺度，AdamW 合理区间是 1e-5~1e-3。
    p.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw",
                   help="sgd 时请按 SGD 尺度重设 --lora-lr/--head-lr（见 scripts/ltnll_hp_probe_r2.sh）")
    p.add_argument("--lora-lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    # A0（10-08 用户裁定）：新模块独立 1e-3 级参数组；否则门控全落 lora_lr 2e-6 等于没训。
    p.add_argument("--vitmod-lr", type=float, default=1e-3,
                   help="--vit-mod 支路新建参数的独立学习率（A0）。1e-3=默认口径；"
                        "0=不拆组（旧行为，支路参数并入 lora_lr 主组）")
    # 10-10：zap 支路容量旋钮（唯一变量可扫）；默认 8 = 既有 zap 配方逐字可复现。
    p.add_argument("--vit-prompt", type=int, default=8,
                   help="--vit-mod zap 的 prompt token 数 P（默认 8）。仅 zap 生效；"
                        "改它 = 只动支路容量，其余配方不变")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--llrd", type=float, default=0.0,
                   help="分层学习率衰减（LLRD）layer_decay；0=关（默认）。>0 且 --tuner full 时生效："
                        "ViT 按深度分组，浅层 lr = --lora-lr × llrd^层深，顶层 block = --lora-lr × llrd"
                        "（BEiT 口径，顶层亦衰减一档；patch_embed/最浅层 = --lora-lr × llrd^n_layers）")
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)

    # 机制
    p.add_argument("--hooks", default="vanilla", help="methods/hooks.py 里注册的名字")

    # DeFT 复现（NeurIPS-24, arXiv:2409.19696）—— 独立基线，默认值 = 官方
    # config/PEFT/cifar100N.yaml。两段式 = 两次 run：--hooks deft（Phase-1）
    # → --hooks deft_phase2 --deft-mask <同路径>（Phase-2，新模型从头训）。











    # DKAF 复现（AAAI-26）—— 独立基线，默认值 = 官方 config/PEFT/cifar100N.yaml
    # （真实人类噪声：warmup=5/10）。三阶段 = 两次 run：
    # --hooks dkaf（Phase 1+2，落盘 --dkaf-refined）→ --hooks dkaf_phase3 --dkaf-refined <pt>。




















    # M1 超参（默认 = prd/paper/archive/10-hyperparam-sourcing.md §6/§7 裁定值）
    p.add_argument("--m1-warmup-ratio", type=float, default=0.4, help="RoLT：warmup 约 总轮数 40%%")
    p.add_argument("--m1-min-gmm", type=int, default=20,
                   help="n_k < 该值不做逐类 GMM（尾类保护）。默认 20=开启（论文主表口径）；仅当显式设 0 才全类拟合")
    p.add_argument("--m1-temp-alpha", type=float, default=0.9, help="temporal ensembling 动量 alpha（RoLT 未给值，需扫）")
    # ⚠️ 默认值必须等于 M1Config 的最优值（handover/08 §2 实测：0.0/0.6/0.2 = overall 0.4745）。
    # 曾在这里留成 RoLT 原文的 0.4/0.2/0.2，导致 `--hooks m1` 悄悄退化成 0.3497（低于 vanilla）。
    # 软标签权重：论文写成 0.6·NCM + 0.2·观测标签 + 0.2·候选外均分；
    # 代码按 [ERM, NCM, 观测标签] 顺序存，ERM=0 不单独分配，余量 0.2 自动均摊给候选外类。
    p.add_argument("--m1-prior-erm", type=float, default=0.0, help="ERM 头预测先验（默认 0，不单独分配；实测头部偏置有害）")
    p.add_argument("--m1-prior-ncm", type=float, default=0.6, help="论文 0.6·NCM 中的 NCM 权重（均衡最近原型猜测）")
    p.add_argument("--m1-prior-label", type=float, default=0.2, help="论文 0.2·观测标签中的权重")
    p.add_argument("--m1-tail-policy", default="keep", choices=["keep", "noisy"], help="n_k<min_gmm 的类：keep=不动标签 / noisy=整类进噪声集")
    p.add_argument("--m1-evidence", default="proto", choices=["proto", "loss", "anchor"],
                   help="判净证据源：proto=到类原型距离（默认）/ loss=逐样本 CE / "
                        "anchor=到**图文相似度** T 的余弦距离（探针实测自有臂最强；打分与 GMM 决策同源）")
    p.add_argument("--m1-target-source", default="rolt", choices=["rolt", "text"],
                   help="M1 判脏样本的训练目标：rolt=旧 NCM/标签软标（默认）；"
                        "text=干净样本 one-hot、判脏样本直接用冻结图文相似度 softmax(f·Tᵀ)")
    p.add_argument("--m1-text-beta", type=float, default=1.0,
                   help="--m1-target-source text 的相似度锐化 β（默认 1，不做 β40 式强锐化）")
    p.add_argument("--m1-text-tau", type=float, default=1.0,
                   help="--m1-target-source text 的相似度温度 τ（默认 1）")
    p.add_argument("--m1-no-relabel", dest="m1_relabel", action="store_false",
                   help="保留 S1 判噪（供 S2 净化类频用），但关掉软伪标签翻新，训练目标退回 hard label。"
                        "与 `--hooks m1_m2 --m2-mode la` 组合 = 只换先验、不换标签的 proto-LA 对照臂")
    p.add_argument("--no-m1-verbose", dest="m1_verbose", action="store_false", help="关掉 M1 每轮打印")
    # NDAD（噪声方向性感知判噪，prd/paper/20 §4.1）—— 补 GMM「只看本类距离、丢掉 T2H 方向」的空白
    p.add_argument("--m1-dir", action="store_true", help="开 NDAD：用 LR=log n_y+log(1−q(y))−log q(y) 调制判噪/重标方向")
    p.add_argument("--m1-dir-alpha", type=float, default=0.0, help="NDAD 的 κ 阈值（越大越保守；配合 --m1-dir-eval 才生效）")
    p.add_argument("--m1-dir-eval", action="store_true",
                   help="NDAD 激进档：dirty AND LR≥κ（默认只改**重标方向**，不改判净/判脏）")

    # M2 超参（类平衡 + logit adjustment；见 methods/m2.py）
    p.add_argument("--m2-mode", default="both", choices=["none", "cb", "la", "both"],
                   help="cb=只类平衡重加权 / la=只 logit adjustment / both=两者")
    p.add_argument("--m2-beta", type=float, default=0.999, help="CB 的 effective-number 系数 beta")
    p.add_argument("--m2-tau", type=float, default=1.0, help="LA 强度 tau（Menon 原文主设定 1.0）")
    p.add_argument("--m2-drw", type=int, default=0, help="Deferred Re-Weighting 起始轮（1-based）；0=从头开")
    p.add_argument("--no-m2-purified", dest="m2_purified", action="store_false",
                   help="关掉净化类频（改用 noisy 类频 = 原版 CB/LA，E5 消融行）")
    p.add_argument("--m2-prior-mode", default="count", choices=["count", "ncp"],
                   help="类先验来源：count=只数 M1 判干净样本（旧行为）；"
                        "ncp=噪声补偿（把判脏样本按 NCM 预测类归位后再统计）")
    p.add_argument("--m2-ncp-alpha", type=float, default=1.0,
                   help="NCP 归位强度；0=退化成 count，1=全量归位")
    p.add_argument("--m2-tau-adapt", default="none", choices=["none", "size", "inv_size"],
                   help="v2 类自适应 LA 强度：none=全局 τ（旧行为）；size=τ_c∝类样本量；"
                        "inv_size=τ_c∝1/类样本量（尾类放大、头类收缩）")
    # RLA 基线复现超参（AAAI-25；见 methods/rla.py）






    # ProtoClean 基线复现超参（TCSVT-25；见 methods/protoclean.py）






























    # ---- OTP（m1_m2_ternary）：开放集三分净化 ----










    p.add_argument("--m2-tau-adapt-floor", type=float, default=0.3,
                   help="v2 的 g_c 下限（最不可靠类仍保留 τ·floor）")

    # ---- LIOND（AAAI-24）：原文五项损失，系数均为 1（Eq.8）----














    # 参照内化 RI（methods/ri.py；hooks m1_m2_ri）
    p.add_argument("--noise-mae", action="store_true",
                   help="E-γ：M1 判噪样本的损失从 CE 换成 MAE（NLPrompt CVPR25 PromptMAE）。默认关，旧 run 逐位一致")
    p.add_argument("--noise-mae-weight", type=float, default=1.0, help="MAE 相对 CE 的缩放系数")
    # 消融：判噪样本完全去掉 CE（含硬标签与软标签翻新），只由 RI 教师监督；干净样本仍用 CE。
    p.add_argument("--ri-only-on-noisy", action="store_true",
                   help="判噪样本的 CE 权重置 0，由 RI 教师单独监督（需 hooks 含 RI 且 M1 判噪就绪）")
    p.add_argument("--ri-teacher", choices=["t", "tac"], default="t",
                   help="RI 教师：t=单类名 f^T·T（默认）；tac=多属性 anchor exp-sum（E-β1）")
    p.add_argument("--ri-anchor-json", default="",
                   help="ri-teacher=tac 时的属性描述 JSON（{class:[desc,...]}）")
    # 显式 Top-K 教师（2026-11-23，TrustCLIP/CARE 式；0=关闭保留原 softmax 软分布）
    p.add_argument("--ri-topk", type=int, default=0,
                   help="RI 教师显式 Top-K：>0 时只保留 teacher 概率 top-K 类并重归一（TrustCLIP 式）")
    p.add_argument("--ri-topk-adapt", type=float, default=0.0,
                   help="class-adaptive Top-K 指数：>0 时 K_c∝(π_c/π̄)^adapt（CARE 式，头类 K 大尾类小）")
    p.add_argument("--ri-topk-kmin", type=int, default=3, help="class-adaptive K_c 下限")
    p.add_argument("--ri-topk-kmax", type=int, default=20, help="class-adaptive K_c 上限")
    p.add_argument("--ri-lambda", type=float, default=1.0, help="RI 蒸馏项权重 λ")
    p.add_argument("--ri-beta", type=float, default=10.0,
                   help="教师 logits = β·fᵀT 的强度（默认 10 = 推理端历史口径）")
    p.add_argument("--ri-beta-mode", default="global", choices=["global", "classfreq", "noiseadaptive"],
                   help="β 自适应模式：global=标量 / classfreq=尾严头宽(β_c∝π^-adapt) / noiseadaptive=β+slope·η̂")
    p.add_argument("--ri-beta-adapt", type=float, default=0.25,
                   help="classfreq 模式指数：β_c=β·(π_c/π̄)^(-adapt)，越大尾类越尖锐")
    p.add_argument("--ri-beta-min", type=float, default=5.0, help="β 自适应下限")
    p.add_argument("--ri-beta-max", type=float, default=80.0, help="β 自适应上限")
    p.add_argument("--ri-beta-noise-slope", type=float, default=30.0,
                   help="noiseadaptive 模式斜率：β=β0+slope·η̂（η̂=1−M1 判净率）")
    p.add_argument("--ri-tau", type=float, default=2.0, help="RI 蒸馏温度 τ_d")
    p.add_argument("--ri-scope", default="all", choices=["all", "clean", "noisy", "batch"],
                   help="参与蒸馏的范围：all=全部 / clean=M1 判净 / noisy=M1 判噪 / batch=WTS 式批级开关")
    p.add_argument("--ri-or-tau", type=float, default=0.5,
                   help="scope=batch 时的重合率阈值：OR≥该值则整批不施加（WTS Eq.5 的 τ）")

    # CPT 式头权重锚定 HA（methods/head_anchor.py；hooks m1_m2_ri_ha）—— 镜像 CPT L_RS
    p.add_argument("--ha-lambda", type=float, default=0.0,
                   help="头权重锚定 L_HA=λ·mean_c(1-cos(W_c,T_c)) 的权重（0=关闭，旧 run 逐位一致）")
    p.add_argument("--ha-mode", choices=["cos", "l1"], default="cos",
                   help="cos=只锚方向（默认，尺度无关）；l1=照搬 CPT L1（W 先归一化）")
    p.add_argument("--ha-warmup-ratio", type=float, default=0.4,
                   help="HA 起始 epoch 比例（头未成形前不施加）")
    # 类间关系保持探针（CoEG 关系知识蒸馏启示；methods/head_anchor.py，默认关闭）
    p.add_argument("--rel-lambda", type=float, default=0.0,
                   help="头权重的类间关系保持 L_rel=λ·mean(WW^T 与文本类间相似度的差)（0=关闭，旧 run 逐位一致）")
    p.add_argument("--rel-source", choices=["attr", "class", "vision", "pair"], default="attr",
                   help="G 的来源：attr=LLM 属性 bank 类均值（默认）；class=类名嵌入 T；vision=需 _pala_P；"
                        "pair=近邻类成对判别属性（需 --rel-pair-file）")
    p.add_argument("--rel-pair-file", default="",
                   help="--rel-source pair 用的近邻对 bank（含 pairs/A_ck/A_kc）")

    # GSA 式 adapter 锐度探针（GKP-GSA CVPR26 裁剪版；仅作用于 adapter，不动 head）
    p.add_argument("--gsa-rho", type=float, default=0.0,
                   help="GSA 锐度扰动半径 ρ（0=关闭，旧 run 逐位一致）；扰动只加在 adapter 参数")
    p.add_argument("--gsa-gamma", type=float, default=0.5,
                   help="二次前向损失的混合权重 γ：L = L_base + γ·L(θ+ε)")

    # 特征层参照锚定 FAR（methods/fa.py；hooks m1_m2_far）—— 与标签翻新正交的第三方法原型
    p.add_argument("--fa-lambda", type=float, default=0.0, help="FAR 特征锚定项权重 λ（0=关闭）")
    p.add_argument("--fa-warmup-ratio", type=float, default=0.4,
                   help="FAR 起始 epoch 比例（M1 判净尚未可信前不施加）")
    p.add_argument("--ri-student", default="raw", choices=["raw", "adjusted"],
                   help="学生 logits 取 raw（不含 PLA 先验，推荐）或 adjusted（含先验，会与 PLA 对抗）")
    p.add_argument("--ri-warmup-ratio", type=float, default=0.4,
                   help="RI 起始轮占比（之前不做；判净掩码需 M1 稳定）")

    # SoREL 复现超参（CVPR Findings 2026，非顶会正文；仅诊断，不进 ECAI 主表/正文。见 methods/sorel.py）











    # 原创 RACT（methods/ract.py；hooks m1_m2_ract）—— 稀有度自适应锚定 + 置信度门控容错
    p.add_argument("--ract-aha-lambda", type=float, default=0.0, help="R-AHA 头锚定权重（0=关闭）")
    p.add_argument("--ract-aha-alpha", type=float, default=0.5, help="R-AHA 稀有度指数：尾类权重∝π^(-α)")
    p.add_argument("--ract-aha-wmin", type=float, default=0.0,
                   help="R-AHA 头类权重下限（0=无下限，旧行为；>0 防止头类锚定被松绑过头）")
    p.add_argument("--ract-banc-weight", type=float, default=0.0, help="C-GBANC 容错权重（0=关闭）")
    p.add_argument("--ract-banc-c", type=float, default=6.0, help="C-GBANC 的 c（SoREL Eq.3 默认 6）")
    p.add_argument("--ract-banc-gate", choices=["soft", "hard", "none"], default="soft",
                   help="C-GBANC 门控：soft=按M1证据z-score / hard=判净二值 / none=均匀(退化为BANC)")
    p.add_argument("--ract-banc-tau", type=float, default=0.5, help="C-GBANC soft 门控温度")
    p.add_argument("--ract-warmup-ratio", type=float, default=0.4, help="RACT 起始 epoch 比例")

    # 逆问题式逐类损失重加权（methods/inverse_reweight.py；hooks m1_m2_ri_ha_ir，ICML2026 镜像）
    p.add_argument("--ir-alpha", type=float, default=0.0,
                   help="Tikhonov 正则 α（0=关闭该类权重；论文 Eq.13，越大越贴近先验1）")
    p.add_argument("--ir-gamma", type=float, default=0.0,
                   help="macro batch 频率补偿指数 γ（Eq.14，0=关闭）")
    p.add_argument("--ir-warmup-ratio", type=float, default=0.4, help="IR 起始 epoch 比例")

    # TGD 超参（本项目自研：文本几何判噪 + 语义翻新，2026-10-26；见 methods/tgd.py）
    # ⚠️ 全部为"中性默认"，**一次都没有扫过**；做对照时须与基线逐字相同，只差 --hooks。










    # consreg 一致性正则超参（批二，2026-09-20；见 methods/consreg.py）

    # ⚠️ 2026-09-21 修：dest 必须显式写死为 `consreg_lambda_cr`。
    #    原写法 `--consreg-lambda` 推出的 dest=consreg_lambda → 去前缀得 `lambda`，
    #    与 ConsRegConfig 的字段名 `lambda_cr` 对不上 ⇒ **参数被静默丢弃**（恒取默认 1.0），
    #    导致上一轮 λ 扫描（0.5 / 2.0）与 λ=1.0 逐位相同、整条 λ 轴等于没扫。




    # DSS 基线复现超参（CVPR-26；见 methods/dss.py）








    # Unlocker 基线复现超参（NeurIPS-25；见 methods/unlocker.py）














    # 本项目扩展（2026-10-26）：π 外部化 + 平衡边际（仅 --hooks m1_unlocker_ncp / unlocker 生效）



    # DaSC 基线复现超参（ECCV-24；见 methods/dasc.py）











    # Fairness Regularizer 基线复现超参（AAAI-26；见 methods/fairreg.py）







    # CARE 基线复现超参（ICML-26；见 methods/care.py）











































    # 评估
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--group-many", type=int, default=100, help="Many 阈值：>100 张/类")
    p.add_argument("--group-med", type=int, default=20, help="Few 阈值：<20 张/类")
    # P6：**带噪验证集** —— 从训练集按类分层切一部分出来专用于选轮（合规早停，D8）
    p.add_argument(
        "--val-ratio", type=float, default=0.0,
        help=">0 时按类分层切出该比例的训练样本作验证集（**带噪**），训练只在剩余部分做；"
             "0 = 不切（旧行为，全部样本都训练）",
    )
    p.add_argument(
        "--select-by",
        default="last",
        choices=["last", "val", "test", "ema"],
        help="last = 用最后一轮（默认）；val = 按带噪验证集挑最优轮（**合规早停**，需 --val-ratio>0）；"
             "test = 按测试集挑最优轮（泄漏，**仅供诊断**，不得进主表）；"
             "ema = 用 H 轴 EMA 权重平均的模型（需 --ema-decay>0，**合规**）",
    )
    p.add_argument(
        "--ema-decay", type=float, default=0.0,
        help="H 轴：可训参数的 EMA 衰减（>0 才启用，常用 0.99~0.999）。"
             "权重平均 ⇒ 单模型单次推理，只保留单网络内核",
    )
    # 2026-10-04（用户方案）：r2 无标签（--select-by last）时，逐轮另存权重，
    #   出包端用 `predict_csv --ckpt ep{N}` 载入，靠官方提交额度当验证信号挑轮。
    p.add_argument(
        "--save-epoch-ckpts", action="store_true",
        help="每个 eval 轮另存 ep{N}.pt（供逐轮出包/挑轮；默认关）",
    )

    # 运行
    # D6b（2026-09-14）：worker 数**保持 4**（唯一真源见 utils.DEFAULT_NUM_WORKERS）。
    # 实测提到 8/16/32 不提速甚至更慢，且会改变增强随机流、破坏与已有 run 的可比性。
    p.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    # D6c（2026-09-14）：torch.compile，原默认开（当时基准 2.1×）。
    # 10-09 A/B 复盘（本机 H200 MIG 2g.35gb，web-bird full 5ep，唯一变量=compile）：
    #   稳态中位轮耗 **compiled 215.7s vs eager 214.0s（开反慢 0.8%，无加速）**，
    #   且首轮多付 ~134s 编译开销（380.2s vs 245.8s）⇒ 10-10 用户拍板改**默认关**。
    p.add_argument("--compile", dest="compile", action="store_true", default=False,
                   help="用 torch.compile 融合前向（本机 MIG 无实测加速，默认关）")
    p.add_argument("--no-compile", dest="compile", action="store_false",
                   help="显式关掉 torch.compile（现为默认；兼容旧链保留）")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    p.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16"])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out-dir", default="output/ltnll")
    p.add_argument("--name", default="vanilla_ft")
    p.add_argument("--limit-train", type=int, default=0, help=">0 只取前 N 条（冒烟用）")
    p.add_argument("--limit-test", type=int, default=0, help=">0 只取前 N 条（冒烟用）")
    p.add_argument("--save-full", action="store_true", help="存完整权重（默认只存 LoRA+head）")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
def build_model(args, num_classes: int, device: str, num_heads: int = 1) -> CLIPLoRAClassifier:
    """建骨干 → 冻结 → 注入 LoRA → 套分类头。

    "图像专用"在这里被**结构性保证**：`load_image_encoder` 返回的只有视觉分支，
    随后 `assert_no_text_branch` 再兜一次底。

    `num_heads > 1` = shot 多专家（IBC Eq.10–12 / SoREL Eq.8–10）：共享骨干 + H 个分类头，
    仍是一次前向（头对同一份特征各自线性），符合铁律 1 的"单骨干单头"计数口径
    （多专家是本方法内部结构，不是跨模型集成）。默认 1 头 ⇒ 与旧行为逐位一致。
    """
    encoder, _ = load_image_encoder(args.backbone, device="cpu")
    # Stage-1 自监督对比预训练权重（RCAL/SoREL 的 MoCo 阶段）在**冻结/注 LoRA 之前**灌入，
    # 这样它对 CLIP 路线（骨干被 freeze_all 冻结）与 ResNet 路线（全参）同样生效。
    if getattr(args, "init_encoder", ""):
        _load_encoder_state(encoder, args.init_encoder)
    # prd/vit.md §一：ViT 结构魔改（零门控并联支路，step0 与基线逐位恒等）。
    # 注入须在冻结/注 LoRA 之前：后续 freeze_all → mark_trainable(model, ("",)) 会把
    # 新参数（g_win / zap_* / agg_proj）一并解冻，落 optimizer 的非 head 组（lora_lr）。
    if getattr(args, "vit_mod", "none") not in ("none", ""):
        apply_vit_mod(encoder, args.vit_mod, getattr(args, "vit_prompt", 8))
    # E13：ResNet 从头训 ⇒ **不做** L2 归一、**不用** logit_scale（普通线性头），见 models/resnet.py
    plain = is_resnet_backbone(args.backbone)
    model = CLIPLoRAClassifier(
        encoder, num_classes,
        normalize=(not args.no_feature_norm) and not plain,
        logit_scale=args.logit_scale,
        num_heads=num_heads,
    )

    if plain:
        # 全参数训练：不冻结、不注入 LoRA/Adapter ⇒ 与 RoLT/HAR/DULL 的 ResNet 口径对齐
        assert_no_text_branch(model)
        model.to(device)
        print(
            f"[model] ResNet(depth={getattr(encoder, 'depth', '?')}) 从头训 → "
            f"trainable={count_trainable(model):,}（全参数）｜无 L2 归一、无 logit_scale、输入 32×32",
            flush=True,
        )
        return model, []  # replaced 保持 list 类型：调用方会 `len(replaced)`

    freeze_all(model.encoder)
    if args.tuner == "full":
        # DEFT 阶段二口径：**全参微调**（VLM 去噪微调，arXiv 2407.14498 Fig.3「FFT 适配 > PEFT 适配」）。
        # ⚠️ 只应用在**已判净的子集**上（`--train-manifest` 指向筛净清单）；在带噪全集上裸跑会记忆噪声。
        mark_trainable(model, ("",))  # 空前缀命中所有参数名 ⇒ 全部解冻
        replaced = []
    elif args.tuner == "head":
        # E 轴极限下界：**只训线性头**，骨干完全冻结（= 纯线性探针 linear probe）。
        # 与 `--tuner adapter --adapter-scale 0.0` 数值等价（s=0 时旁路输出恒为 0、且梯度 ∝ s 也为 0），
        # 但不会往模型里塞永不更新的冗余参数。用来判定"E 轴递减到底时是否反而最好"。
        mark_trainable(model, ("head.", "extra_heads."))
        replaced = []
    elif args.tuner == "adapter":
        # AdapterFormer：与 MLP 并联的瓶颈残差（up 零初始化 → 无损害起步）。
        # 注意不能与 LoRA 同时注入：两者都改 block 前向，叠加后归因不清。
        replaced = inject_adapterformer(
            model.encoder.visual, bottleneck=args.adapter_dim, scale=args.adapter_scale
        )
        mark_trainable(model, ("adapter.", "head.", "extra_heads."))
    else:
        targets = [t.strip() for t in args.lora_targets.split(",") if t.strip()]
        replaced = inject_lora(
            model.encoder.visual, targets, rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout
        )
        mark_trainable(model, ("lora_", "head.", "extra_heads."))

    assert_no_text_branch(model)
    model.to(device)
    return model, replaced


def _load_encoder_state(encoder: nn.Module, path: str) -> None:
    """把 Stage-1（`engine/pretrain.py`）产出的编码器权重灌进 `encoder`。

    两种落盘格式都兼容：`{"encoder": sd, ...}`（pretrain.py 产出）或裸 `state_dict`。
    ⚠️ 用 `strict=False` 加载后**强制检查 missing/unexpected 都为空** —— 否则键名对不上时
    会"静默加载失败"，Stage-1 白跑却看不出来（这是最容易踩的坑）。
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt.get("encoder", ckpt) if isinstance(ckpt, dict) and "encoder" in ckpt else ckpt
    missing, unexpected = encoder.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(f"--init-encoder 存在未预期的键：{unexpected[:5]}（权重格式/骨干不匹配）")
    if missing:
        raise RuntimeError(f"--init-encoder 缺少 {len(missing)} 个键：{missing[:5]}（骨干结构不匹配）")
    tag = ckpt.get("ssl_method", "?") if isinstance(ckpt, dict) else "?"
    ep = ckpt.get("ssl_epochs", "?") if isinstance(ckpt, dict) else "?"
    print(f"[init] 已加载 Stage-1 编码器：{path}（ssl={tag}, epochs={ep}）", flush=True)


@torch.no_grad()
def _compute_z0_ref(
    model: nn.Module,
    loader,
    device: str,
    num_samples: int,
    amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """用**训练开始前**的编码器扫一遍训练集，得到冻结参考表征 `z0 [N,d]`（CPU）。

    这是 RCAL Eq.2 `Lreg(x) = ‖f(x) − z0‖²` 里 `z0` 的**正确来源**：原文的 `z0`
    是 **Stage-1 对比学习学到的表征**，是一组**固定不动**的参考点。

    ⚠️ 为什么不能拿 Stage-2 中途某个 epoch 的快照当 `z0`（我们此前的做法）：
    那个快照自身在随训练漂移，`Lreg` 就退化成"别离我自己太远"的自洽约束，
    而非"别丢掉 Stage-1 的对比表征"，与 Eq.2 的动机（抵御噪声导致的表征漂移）不符。
    """
    unwrapped = _unwrap(model)  # compile 后 module 名多一层前缀，必须解包
    was_training = unwrapped.training
    unwrapped.eval()
    dev_type = str(device).split(":")[0]
    ref: torch.Tensor | None = None
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        idx = batch["index"].to(device, non_blocking=True).long()
        with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp):
            _, feat = unwrapped(x, return_features=True)
        feat = feat.float().cpu()
        if ref is None:
            ref = torch.zeros(int(num_samples), feat.shape[1])
        ref[idx.cpu()] = feat
    if was_training:
        unwrapped.train()
    if ref is None:
        raise RuntimeError("--z0 参考表征计算失败：训练集为空")
    return ref


# --------------------------------------------------------------------------- #
# 训练
# --------------------------------------------------------------------------- #
def _lr_lambda(step: int, warmup: int, total: int) -> float:
    if warmup > 0 and step < warmup:
        return step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _unwrap(model: nn.Module) -> nn.Module:
    """解包 `torch.compile` 的 `OptimizedModule`。

    ⚠️ D6c：compile 后 `model.state_dict()` 的 key 会多一层 `_orig_mod.` 前缀，
    直接存 checkpoint 会让 `--select-by test` 回载时报 "未预期的键"（见 main 收尾处）。
    所以**一切存取 state_dict 的地方都必须先经本函数**。
    """
    return getattr(model, "_orig_mod", model)


class _EMA:
    """**可训参数**的指数滑动平均（H 轴：权重平均）。

    论文铁律 1：EMA 平均后**只剩一份权重、跑一次推理**
    ⇒ 是"权重平均"而非"概率平均"；与多检查点集成有本质区别。

    只在**可训**参数（`lora_` / `adapter.` / `head.`）上平均：base CLIP 被冻结、全程不变，
    平均它没有意义。`eff = min(decay, (1+n)/(10+n))` 是标准的暖启动修正（前几十步从
    "接近当前值"起步，避免 EMA 从随机初值缓慢爬升而偏低）。
    """

    def __init__(self, model, decay: float):
        self.decay = float(decay)
        self.n = 0
        self.shadow = {
            k: v.detach().clone().float()
            for k, v in model.named_parameters() if v.requires_grad
        }

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        eff = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        for k, v in model.named_parameters():
            s = self.shadow.get(k)
            if s is not None:
                s.mul_(eff).add_(v.detach().float(), alpha=1.0 - eff)

    @torch.no_grad()
    def state(self, model) -> dict:
        """EMA 权重（dtype 对齐原参数），可直接进 checkpoint。"""
        out = {}
        for k, v in model.named_parameters():
            if k in self.shadow:
                out[k] = self.shadow[k].to(v.dtype).clone()
        return out

    @torch.no_grad()
    def swap_in(self, model) -> dict:
        """把 EMA 权重灌进模型，返回**原始权重**备份（评估完必须 `swap_back`）。"""
        backup = {}
        for k, v in model.named_parameters():
            if k in self.shadow:
                backup[k] = v.detach().clone()
                v.copy_(self.shadow[k].to(v.dtype))
        return backup

    @staticmethod
    @torch.no_grad()
    def swap_back(model, backup: dict):
        for k, v in model.named_parameters():
            if k in backup:
                v.copy_(backup[k])


def train_one_epoch(model, loader, optimizer, scheduler, scaler, hooks, ctx_base, args, device, ema=None) -> dict:
    """跑一轮，返回 `{"loss": ..., "lr": ...}`。"""
    _debug_grad = os.environ.get("LIOND_DEBUG_GRAD", "0") == "1"
    _debug_steps = 2
    model.train()
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    dev_type = str(device).split(":")[0]

    # ⚠️ D6b（2026-09-14）：**不要**在 step 里写 `running += float(loss.detach())`。
    #    那会在每个 step 触发一次 CPU↔GPU 同步，强制把异步流水线打空（GPU 只能
    #    "算一步、等一步"），实测是本机 GPU 利用率低（SM util 10~17%）的主因之一。
    #    改成在 GPU 上累加，一个 epoch 只同步一次。
    running = torch.zeros((), device=device)
    n_batches = 0
    n_heads = int(getattr(model, "num_heads", 1) or 1)
    multi = n_heads > 1  # shot 多专家（IBC Eq.10–12 / SoREL Eq.8–10）：逐头算损失
    # consreg：强增强视图管线（needs_strong=False 时恒不开，零开销）
    _strong = strong_view() if hooks.needs_strong else None
    _gsa = float(getattr(args, "gsa_rho", 0.0) or 0.0)
    _adap = [p for n, p in model.named_parameters() if ".adapter." in n and p.requires_grad] if _gsa > 0 else []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        param_before = None
        if _debug_grad and n_batches < _debug_steps:
            param_before = [p.detach().clone() for p in model.parameters() if p.requires_grad]

        # 一次 batch 的完整前向 + loss 计算（GSA 时调用两次：原始参数 + 扰动参数）
        def compute_loss():
            # RCAL Eq.2 的 mixup：改输入 + 目标/权重按同一 λ 插值。vanilla 恒等（perm=None）。
            # ⚠️ 该钩子必须在**前向之前**调用（它改的是输入）。
            x_in, mix_perm, mix_lam = hooks.mixup(x, y, {**ctx_base, "labels": y, "index": batch["index"], "step": n_batches})
            x_s = _strong(x) if _strong is not None else None

            head_logits = None
            logits_s = None
            feat_s = None
            with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=args.amp):
                if multi:
                    head_logits, feat = model(x_in, return_features=True, return_heads=True)
                elif hooks.needs_features:
                    logits, feat = model(x_in, return_features=True)
                else:
                    logits, feat = model(x_in), None
                if x_s is not None:
                    logits_s, feat_s = (
                        model(x_s, return_features=True) if hooks.needs_features else (model(x_s), None)
                    )
            if multi:
                head_logits = [h.float() for h in head_logits]
                logits = torch.stack(head_logits, 0).mean(0)
            logits_raw = logits.float()
            logits = hooks.logit_adjust(logits_raw, {**ctx_base, "labels": y, "index": batch["index"], "step": n_batches})

            ce = loss_fn(logits, y)
            ctx = {
                **ctx_base,
                "losses": ce.detach(), "logits": logits.detach(), "labels": y,
                "index": batch["index"], "step": n_batches,
                "features": feat, "logits_grad": logits, "logits_raw": logits_raw,
                "logits_strong": logits_s.float() if x_s is not None else None,
                "features_strong": feat_s.float() if feat_s is not None else None,
                "mix_perm": mix_perm, "mix_lam": mix_lam, "inputs": x_in,
                "_m1": getattr(hooks, "_m1", None),  # RACT C-GBANC 要读 M1 的 anchor_ev/clean
            }
            w_sel = hooks.sample_selection(ctx).to(ce.dtype)
            w_lw = hooks.loss_weight(ctx).to(ce.dtype)

            if multi:
                if mix_perm is not None:
                    raise RuntimeError("多专家损失与 mixup 的组合尚未实现")
                tg_s = hooks.head_targets(ctx)
                hb = hooks.head_biases(ctx)
                if tg_s is None:
                    tg_s = [None] * n_heads
                per_head = []
                for h in range(n_heads):
                    lg = head_logits[h]
                    if hb is not None:
                        lg = lg + hb[h].to(device=lg.device, dtype=lg.dtype).unsqueeze(0)
                    base = (
                        F.one_hot(y, lg.shape[1]).to(lg.dtype) if tg_s[h] is None
                        else tg_s[h].to(device=lg.device, dtype=lg.dtype)
                    )
                    per_head.append(-(base * F.log_softmax(lg, dim=1)).sum(1))
                ce_train = torch.stack(per_head, 0).mean(0)
            else:
                tgt = hooks.target(ctx)
                if tgt is None and mix_perm is None:
                    ce_train = ce
                else:
                    base = (
                        F.one_hot(y, logits.shape[1]).to(logits.dtype)
                        if tgt is None else tgt.to(logits.dtype)
                    )
                    if mix_perm is not None:
                        lam = float(mix_lam)
                        base = lam * base + (1.0 - lam) * base[mix_perm]
                        w_sel = lam * w_sel + (1.0 - lam) * w_sel[mix_perm]
                        w_lw = lam * w_lw + (1.0 - lam) * w_lw[mix_perm]
                    ce_train = -(base * F.log_softmax(logits, dim=1)).sum(1)
            if getattr(args, "noise_mae", False) and not multi:
                _m1 = getattr(hooks, "_m1", None)
                _clean = getattr(_m1, "clean", None) if _m1 is not None else None
                if _clean is not None:
                    noisy_mask = ~_clean[batch["index"].long()].to(ce_train.device)
                    if bool(noisy_mask.any()):
                        probs = F.softmax(logits, dim=1)
                        mae_base = (
                            F.one_hot(y, logits.shape[1]).to(logits.dtype)
                            if tgt is None else tgt.to(logits.dtype)
                        )
                        mae = (probs - mae_base).abs().mean(dim=1)
                        ce_train = torch.where(noisy_mask, mae * float(args.noise_mae_weight), ce_train)

            if getattr(args, "ri_only_on_noisy", False) and not multi:
                _m1 = getattr(hooks, "_m1", None)
                _clean = getattr(_m1, "clean", None) if _m1 is not None else None
                _ready = getattr(_m1, "ready", False) if _m1 is not None else False
                if _clean is not None and _ready:
                    noisy_mask = ~_clean[batch["index"].long()].to(ce_train.device)
                    w_sel = torch.where(noisy_mask, torch.zeros_like(w_sel), w_sel)

            loss = (ce_train * w_sel * w_lw).clamp_min(0.0).mean()
            aux = hooks.aux_loss(ctx)
            if aux is not None:
                loss = loss + aux
            return loss

        loss = compute_loss()

        # GSA（GKP-GSA CVPR26 裁剪版）：标准 SAM 两步，扰动只加在 adapter 参数。
        # L = L(θ) + γ·L(θ+ε)，ε = ρ·ĝ/||ĝ||；ĝ 可做"去 head 方向投影"（debias）。
        if _gsa > 0 and _adap:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()  # 第一步：拿 adapter 梯度方向
            with torch.no_grad():
                g = torch.cat([p.grad.detach().reshape(-1) for p in _adap if p.grad is not None])
                g_norm = g.norm().clamp_min(1e-12)
                eps_vec = _gsa * g / g_norm
                backup = [p.detach().clone() for p in _adap]
                off = 0
                for p in _adap:
                    if p.grad is None:
                        continue
                    n = p.numel()
                    p.add_(eps_vec[off:off + n].reshape_as(p))
                    off += n
            loss_pert = compute_loss()  # 第二步：扰动参数下的损失
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(float(getattr(args, "gsa_gamma", 0.5)) * loss_pert).backward()
            with torch.no_grad():
                for p, b in zip(_adap, backup):
                    p.copy_(b)
            loss = loss.detach() + float(getattr(args, "gsa_gamma", 0.5)) * loss_pert.detach()
        else:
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
            print(
                f"[GRAD] ep={ctx_base.get('epoch')} step={n_batches} "
                f"gnorm={gnorm:.6f} delta={delta:.6f} scale={scaler.get_scale():.1f} "
                f"loss={float(loss.detach()):.4f}",
                flush=True,
            )
        if ema is not None:
            ema.update(model)

        running += loss.detach()
        n_batches += 1

    return {"loss": float(running / max(1, n_batches)), "lr": float(scheduler.get_last_lr()[0])}


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    args = parse_args(argv)
    setup_runtime(threads=4)  # D6：192 核机器必须限制线程
    set_seed(args.seed)  # D3：固定全局随机源（初始化/增广/采样），同 seed 可复现

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = args.amp and str(device).startswith("cuda")
    args.amp = amp

    # D3：建档 + 固定随机源 + run.json
    run_dir = init_run(
        args.out_dir,
        args.name,
        seed=args.seed,
        extra={"hooks": args.hooks, "backbone": args.backbone, "train_manifest": str(args.train_manifest)},
    )

    # 有状态机制（M1）会惰性初始化：这里只装配钩子，真正的状态要等拿到 num_samples 才建
    hooks = get_hooks(args.hooks, vars(args))

    # ---------------- 数据 ---------------- #
    ds_size = input_size_for(args.backbone)  # ResNet→32×32（CIFAR 口径）；CLIP→224×224
    train_ds = build_dataset(
        args.train_manifest, split="train", root=args.root or None,
        num_classes=args.num_classes or None, augment=args.augment, size=ds_size,
        scale=(args.rrc_scale_min, args.rrc_scale_max),
        randaugment=args.randaugment,
    )
    test_ds = build_dataset(
        args.test_manifest, split="test", root=args.root or None,
        num_classes=args.num_classes or None, size=ds_size,
    )
    num_classes = int(train_ds.meta.num_classes)
    if int(test_ds.meta.num_classes) != num_classes:
        raise ValueError(f"num_classes 不一致：train={num_classes} test={test_ds.meta.num_classes}")

    # P4（2026-09-24）饥饿类类内强增广：只动增广、不动采样/损失（单变量可归因）
    if args.tail_aug_min > 0:
        from ..data.transforms import train_transform

        train_ds.set_tail_transform(
            args.tail_aug_min,
            train_transform(ds_size, "strong", scale=(0.5, 1.0)),
        )
        print(
            f"[data] P4 饥饿类强增广：< {args.tail_aug_min} 张的 "
            f"{len(train_ds.tail_classes)} 类 {sorted(train_ds.tail_classes)} → strong+scale(0.5,1.0)",
            flush=True,
        )

    train_set = Subset(train_ds, range(min(args.limit_train, len(train_ds)))) if args.limit_train else train_ds
    test_set = Subset(test_ds, range(min(args.limit_test, len(test_ds)))) if args.limit_test else test_ds

    # ---------------- P6：带噪验证集（合规早停用） ---------------- #
    # 只从**训练集**里切；测试集永远不参与任何形式的挑轮（D8）。
    val_loader = None
    _train_idx = None  # P6：只用 sampler 排除验证集时，参与训练的下标（见下方 train_loader 注释）
    best_val = {"overall": -1.0, "epoch": -1}
    if args.val_ratio > 0:
        idx_tr, idx_val = _stratified_split(
            train_ds, args.val_ratio, args.seed,
            limit=min(args.limit_train, len(train_ds)) if args.limit_train else 0,
        )
        # ⚠️ **刻意不把 train_set 换成 Subset**：methods/m1.py 混用两套索引 ——
        #    `self.labels[idx]` 用 loader 返回的**全局** index，`Subset(base.dataset, sel)` 又按
        #    loader.dataset 的**局部位置**索引。旧行为里两者恰好重合，一旦套 Subset 就分裂
        #    （2026-09-12 线上 IndexError）。⇒ 保持 dataset 完整，只用 sampler 限制训练样本。
        _train_idx = idx_tr
        # ⚠️ 验证集必须关掉增强（augment="none"），否则评估结果会随随机裁剪抖动
        val_ds = build_dataset(
            args.train_manifest, split="train", root=args.root or None,
            num_classes=args.num_classes or None, augment="none", size=ds_size,
        )
        val_loader = build_loader(
            Subset(val_ds, idx_val), batch_size=args.eval_batch_size,
            num_workers=args.num_workers, seed=args.seed, shuffle=False,
        )
        print(
            f"[data] 切出带噪验证集 {len(idx_val)} 条（ratio={args.val_ratio}，按类分层）"
            f" → 实际参与训练 {len(idx_tr)} 条"
            + (f"；select_by={args.select_by}" if args.select_by == "val" else ""),
            flush=True,
        )
        if args.select_by == "val" and args.epochs <= 1:
            raise ValueError("--select-by val 需要 epochs>1 才有得挑")

    # ⚠️ shuffle 必须显式传：`Subset` 没有 `.split` 属性，交给 build_loader 推断会 AttributeError
    if _train_idx is not None:
        # P6：用 sampler（而非 Subset）排除验证集 ⇒ dataset 保持完整、index 维持全局编号，
        #     与 M1/M2 的索引假设天然一致，methods 侧一行都不用改。
        _g = torch.Generator()
        _g.manual_seed(args.seed)
        # D6b：与 build_loader 保持同一套并行口径（num_workers>0 时才允许传 prefetch/persistent）
        _kw = (
            {"persistent_workers": True, "prefetch_factor": DEFAULT_PREFETCH_FACTOR}
            if args.num_workers > 0
            else {}
        )
        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, sampler=SubsetRandomSampler(_train_idx),
            num_workers=args.num_workers, pin_memory=True, drop_last=False, generator=_g,
            **_kw,
        )
    else:
        train_loader = build_loader(train_set, batch_size=args.batch_size, num_workers=args.num_workers,
                                    seed=args.seed, shuffle=True, drop_last=False)
    test_loader = build_loader(test_set, batch_size=args.eval_batch_size, num_workers=args.num_workers,
                               seed=args.seed, shuffle=False)

    # ⚠️ 分组掩码取自**训练集**类频（测试集是均衡的，在上面分组会得到假结果）
    group_masks = train_ds.group_masks(many=args.group_many, med=args.group_med)
    counts = train_ds.class_counts()
    print(
        f"[data] train={len(train_set)} test={len(test_set)} C={num_classes} "
        f"IF={train_ds.imbalance_factor():.1f} | many/medium/few = "
        f"{int(group_masks['many'].sum())}/{int(group_masks['medium'].sum())}/{int(group_masks['few'].sum())}",
        flush=True,
    )

    # ---------------- 模型 ---------------- #
    t0 = time.perf_counter()
    # 多专家头数由机制声明（IBC Eq.10–12 / SoREL Eq.8–10 要 3 头；其余一律 1 头）
    num_heads = max(1, int(getattr(hooks, "needs_heads", 0) or 1))
    model, replaced = build_model(args, num_classes, device, num_heads=num_heads)
    if num_heads > 1:
        print(f"[model] 多专家：共享骨干 + {num_heads} 个分类头（{hooks.name}），推理期 raw-logit 均值", flush=True)
    tuner_tag = (
        f"LoRA(r={args.lora_rank})" if args.tuner == "lora"
        else (f"AdapterFormer(d={args.adapter_dim}, s={args.adapter_scale})"
              if args.tuner == "adapter"
              else ("**只训线性头（骨干冻死）**" if args.tuner == "head" else "**全参微调（无 tuner）**"))
    )
    print(
        f"[model] {args.backbone} "
        + ("（全参数微调，无 tuner）" if is_resnet_backbone(args.backbone)
           else f"+ {tuner_tag} → {len(replaced)} 个模块")
        + f"；trainable={count_trainable(model):,} | load {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # --m1-evidence anchor / --m1-target-source text 的图文相似度 T：PALA 补丁已在 build_model 里设
    # model._pala_T（判噪打分、脏样本目标与锚定 logits 用**同一份** T）；无补丁的 plain 臂在此
    # 按同口径预加载，M1._anchor_T 只认 _pala_T 一条路径（det_quality_probe 也能读 plain 权重）。
    if (args.m1_evidence == "anchor" or args.m1_target_source == "text") and not hasattr(model, "_pala_T"):
        import os as _os

        from ..data.names_meta import resolve_names_meta
        from ..methods.pala import load_text_prototypes

        # 统一 resolver：manifest 映射优先于历史环境变量，彻底避免跨 run 串用 50/100/101 类 meta。
        _names_meta = resolve_names_meta(
            str(args.train_manifest), num_classes, explicit=_os.environ.get("M1_NAMES_META")
        )
        model._pala_T = load_text_prototypes(
            args.backbone, num_classes, str(device), names_meta=_names_meta,
            manifest=str(args.train_manifest),
        )
        print("[m1] evidence=anchor：无 PALA 前向补丁，已独立加载文本原型 T（仅供判噪打分）", flush=True)

    # ⚠️ 两种 tuner 的前缀都要认：LoRA 参数名含 "lora_"，AdapterFormer 含 "adapter."
    # ⚠️ ResNet 从头训时骨干参数全部可训、且名字里没有 lora_/adapter.，
    #    所以统一取"非 head 的可训参数" —— CLIP 路线下与旧逻辑完全等价（冻结后只剩 lora_/adapter.）
    tuner_named = [
        (n, p) for n, p in model.named_parameters()
        if p.requires_grad and "head." not in n and "extra_heads." not in n
    ]
    head_ps = [p for p in model.head.parameters()] + [p for p in model.extra_heads.parameters()]
    # A0（10-08 裁定）：--vit-mod 支路新建参数拆独立参数组（--vitmod-lr 默认 1e-3）。
    #   门控/零初始化投影若落在 lora_lr=2e-6 主组下只训到 ~1e-3 ⇒ 等于没训（三臂教训）。
    vitmod_ps = []
    if getattr(args, "vitmod_lr", 1e-3) > 0:
        _vis = getattr(model.encoder, "visual", None)
        if _vis is not None and hasattr(_vis, "_vitmod_params"):
            vitmod_ps = [p for p in _vis._vitmod_params if p.requires_grad]
    if vitmod_ps:
        _vids = {id(p) for p in vitmod_ps}
        tuner_named = [(n, p) for n, p in tuner_named if id(p) not in _vids]
    if args.llrd > 0.0 and args.tuner == "full":
        # LLRD（BEiT 口径）：layer_id 对 patch_embed/其他=0、resblocks.i=i+1；
        #   缩放 = llrd ** (n_layers + 1 - layer_id) ⇒ 顶层 block ×llrd、越浅越小。
        # ⚠️ LambdaLR 按各组 initial_lr 等比缩放，故只改 param_groups 即天然兼容 LLRD。
        def _layer_id(nm):
            m = re.search(r"resblocks\.(\d+)\.", nm)
            return int(m.group(1)) + 1 if m else 0
        n_layers = max((_layer_id(nm) for nm, _ in tuner_named), default=0)
        grouped = {}
        for nm, p in tuner_named:
            grouped.setdefault(n_layers + 1 - _layer_id(nm), []).append(p)
        param_groups = [{"params": ps, "lr": args.lora_lr * (args.llrd ** k)}
                        for k, ps in sorted(grouped.items())]
        param_groups.append({"params": head_ps, "lr": args.head_lr})
        if vitmod_ps:
            param_groups.append({"params": vitmod_ps, "lr": args.vitmod_lr})
        print(
            f"[llrd] layer_decay={args.llrd} n_layers={n_layers} "
            + " ".join(f"g{k}={args.lora_lr * args.llrd ** k:.2e}" for k in sorted(grouped)),
            flush=True,
        )
    else:
        param_groups = [
            {"params": [p for _, p in tuner_named], "lr": args.lora_lr},
            {"params": head_ps, "lr": args.head_lr},
        ]
        if vitmod_ps:
            param_groups.append({"params": vitmod_ps, "lr": args.vitmod_lr})
    if args.optimizer == "sgd":
        # CARE 口径：SGD mom 0.9；lr 由 --lora-lr/--head-lr 按 SGD 尺度给出
        optimizer = torch.optim.SGD(param_groups, momentum=0.9, weight_decay=args.wd, nesterov=False)
    else:
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.wd)
    print(
        f"[optim] {args.optimizer} lora_lr={args.lora_lr} head_lr={args.head_lr} wd={args.wd} "
        f"bs={args.batch_size}"
        + (f" | vitmod_lr={args.vitmod_lr} ({len(vitmod_ps)}p)" if vitmod_ps else ""),
        flush=True,
    )
    # ---------------- D6c：torch.compile（默认关） ---------------- #
    # 10-09 复测（web-bird full @448 5ep，本机 H200 MIG 2g.35gb）：稳态轮耗 compiled 215.7s
    #   vs eager 214.0s（无加速），首轮 compiled 380.2s vs eager 245.8s（多付 ~134s 编译开销）
    #   ⇒ 默认关；需要时显式 --compile。
    # 历史动机（2026-09-14 实测，wv50 · ViT-B/32 · bs64 · 同一时刻同机对比）：
    #   eager 215.9 ms/step vs **compiled 104.1 ms/step（2.1×）**。
    #   根因：LoRA 注入在骨干**内部**，主干全程需要 autograd 图，forward 是几百个
    #   极小的 kernel（LayerNorm/GELU/attention）⇒ **kernel launch 开销主导**，
    #   SM 计算管线大量空闲（`nvidia-smi dmon` smutil 仅 10~30%）。融合后显著缓解。
    # 放在 optimizer 之后：此前所有按参数名过滤的逻辑（tuner_ps/head_ps）都在原始模块上做。
    # `suppress_errors` 让个别 graph break 退化成 eager 子图，而不是直接把训练打挂。
    if args.compile:
        torch._dynamo.config.suppress_errors = True
        try:
            model = torch.compile(model)
            print("[compile] torch.compile 已启用（首轮含编译开销）", flush=True)
        except Exception as e:  # noqa: BLE001 - 环境不支持时必须能继续跑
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
        # cosine 头的 logits 缩放（ELR 用单位温度算正则项，避免 softmax 饱和）
        "logit_scale": float(getattr(model, "logit_scale", 1.0) or 1.0),
        # TGD 末轮判噪落盘用（只被 --hooks tgd 读；其他 hook 忽略此键）。用 run_dir
        # 而非 args.out_dir：后者是基目录，多 run 会互相覆盖掩码文件。
        "out_dir": str(run_dir),
        "amp_dtype": amp_dtype,
    }

    # RCAL Eq.2 的 z0：**训练开始前**用当前编码器（即 `--init-encoder` 灌好的 Stage-1 权重）
    # 扫一遍训练集存下来，全程固定。见 _compute_z0_ref 的说明。
    if hooks.needs_z0:
        t0 = time.perf_counter()
        ctx_base["z0_ref"] = _compute_z0_ref(
            model, train_loader, device, len(train_set), amp=amp, amp_dtype=amp_dtype
        )
        print(
            f"[z0] 冻结参考表征已生成：shape={tuple(ctx_base['z0_ref'].shape)}"
            f"｜{time.perf_counter() - t0:.1f}s"
            f"｜来源={'--init-encoder（Stage-1 自监督）' if getattr(args, 'init_encoder', '') else '当前编码器初始权重（CLIP 预训练 / ResNet 随机初始化）'}",
            flush=True,
        )

    # ---------------- 循环 ---------------- #
    best = {"overall": -1.0, "epoch": -1}
    best_ema = {"overall": -1.0, "epoch": -1}
    ema = _EMA(_unwrap(model), args.ema_decay) if args.ema_decay > 0 else None
    if ema is not None:
        print(f"[ema] 已启用：decay={args.ema_decay}（可训参数={len(ema.shadow)} 张量，权重平均 ⇒ 合规）",
              flush=True)
    last_metrics: dict = {}
    for epoch in range(1, args.epochs + 1):
        ctx_base["epoch"] = epoch
        t_ep = time.perf_counter()
        hooks.prepare_epoch(ctx_base)  # M1：扫特征 → 更新原型 → GMM 判噪
        tr = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, hooks, ctx_base, args, device, ema)

        row = {"epoch": epoch, **tr}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            ev = evaluate(
                model, test_loader, device=device, group_masks=group_masks,
                amp=amp, amp_dtype=torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16,
                predict_adjust=hooks.predict_adjust,
            )
            last_metrics = ev
            row.update({f"test_{k}": v for k, v in ev.items() if v is not None})

            ckpt = {"epoch": epoch, "metrics": ev, "args": vars(args)}
            # AdapterFormer 的可训参数也要进 checkpoint（默认只收 lora_ + head.）
            extra = ("head.", "extra_heads.", "adapter.") if args.tuner == "adapter" else ("head.", "extra_heads.")
            # ⚠️ 2026-09-15 修：**ResNet 全参**路线若仍走 `lora_state_dict`，只会存下 `head.`
            #    ⇒ `--select-by test` 回载时骨干被丢、等于"最后一轮的骨干 + 最优轮的头"，
            #    指标失真且不报错。全参模型直接存完整 state_dict（其可训集就是全集）。
            full_param = (
                args.save_full or is_resnet_backbone(args.backbone) or args.tuner == "full"
            )
            ckpt["state"] = (
                _unwrap(model).state_dict()
                if full_param
                else lora_state_dict(_unwrap(model), extra_prefixes=extra)
            )
            torch.save(ckpt, run_dir / "last.pt")
            # 逐轮另存（--save-epoch-ckpts）：出包端 `predict_csv --ckpt ep{N}` 直接载入，无需改码
            if args.save_epoch_ckpts:
                torch.save(ckpt, run_dir / f"ep{epoch}.pt")
            if ev["overall"] > best["overall"]:
                best = {"overall": ev["overall"], "epoch": epoch}
                torch.save(ckpt, run_dir / "best.pt")

            # ---- H 轴：EMA 权重平均（评估时临时换权重，评完立刻还原）----
            if ema is not None:
                backup = ema.swap_in(_unwrap(model))
                try:
                    ev_e = evaluate(
                        model, test_loader, device=device, group_masks=group_masks,
                        amp=amp, amp_dtype=torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16,
                        predict_adjust=hooks.predict_adjust,
                    )
                finally:
                    _EMA.swap_back(_unwrap(model), backup)
                row.update({f"ema_test_{k}": v for k, v in ev_e.items() if v is not None})
                if ev_e["overall"] > best_ema["overall"]:
                    best_ema = {"overall": ev_e["overall"], "epoch": epoch}
                    ckpt_e = {"epoch": epoch, "metrics": ev_e, "args": vars(args),
                              "ema_decay": args.ema_decay, "state": ema.state(_unwrap(model))}
                    torch.save(ckpt_e, run_dir / "ema.pt")
                print(f"[epoch {epoch}/{args.epochs}] EMA overall={ev_e['overall']:.4f} "
                      f"many={_fmt(ev_e['many'])} med={_fmt(ev_e['medium'])} few={_fmt(ev_e['few'])}"
                      f"（raw {ev['overall']:.4f}）", flush=True)

            # P6：验证集评估（这是**唯一**用来挑轮的合法信号；test 只做监控，不参与选择）
            val_tag = ""
            if val_loader is not None:
                vv = evaluate(
                    model, val_loader, device=device, group_masks=group_masks,
                    amp=amp, amp_dtype=torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16,
                    predict_adjust=hooks.predict_adjust,
                )
                row.update({f"val_{k}": v for k, v in vv.items() if v is not None})
                if vv["overall"] > best_val["overall"]:
                    best_val = {"overall": vv["overall"], "epoch": epoch}
                    torch.save(ckpt, run_dir / "val_best.pt")
                val_tag = f" | val={vv['overall']:.4f}"

            print(
                f"[epoch {epoch}/{args.epochs}] loss={tr['loss']:.4f} lr={tr['lr']:.2e} "
                f"| overall={ev['overall']:.4f} many={_fmt(ev['many'])} med={_fmt(ev['medium'])} "
                f"few={_fmt(ev['few'])}{val_tag} | {time.perf_counter() - t_ep:.0f}s",
                flush=True,
            )
        else:
            print(f"[epoch {epoch}/{args.epochs}] loss={tr['loss']:.4f} | {time.perf_counter() - t_ep:.0f}s",
                  flush=True)

        row["time_sec"] = round(time.perf_counter() - t_ep, 2)
        append_history(run_dir, row)

    # 训练结束后的收尾（DKAF Phase-2：最后一轮判净 → 软标精炼 → 落盘；vanilla 空操作）
    hooks.finalize(ctx_base)

    # ---------------- 收尾：选定 checkpoint → 指标落盘（D3 / D8） ---------------- #
    chosen_epoch = args.epochs
    if args.select_by == "test" and best["epoch"] not in (-1, args.epochs):
        # ckpt 默认只有 trainable 参数 → strict=False 时 missing 是 base 权重，属正常
        ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
        missing, unexpected = _unwrap(model).load_state_dict(ckpt["state"], strict=False)
        if unexpected:
            raise RuntimeError(f"best.pt 存在未预期的键（是否混用了 --save-full？）：{unexpected[:5]}")
        print(f"[select] 回载 best.pt（epoch {best['epoch']}）；missing={len(missing)}（base 权重不进 ckpt，正常）",
              flush=True)
        last_metrics = evaluate(
            model, test_loader, device=device, group_masks=group_masks, amp=amp, amp_dtype=amp_dtype,
            predict_adjust=hooks.predict_adjust,
        )
        chosen_epoch = best["epoch"]

    if args.select_by == "val":
        if val_loader is None:
            raise ValueError("--select-by val 必须配合 --val-ratio > 0")
        if best_val["epoch"] not in (-1, args.epochs):
            ckpt = torch.load(run_dir / "val_best.pt", map_location=device, weights_only=False)
            missing, unexpected = _unwrap(model).load_state_dict(ckpt["state"], strict=False)
            if unexpected:
                raise RuntimeError(f"val_best.pt 存在未预期的键：{unexpected[:5]}")
            # ⚠️ 回载后再跑一次测试集 —— 这才是进主表的数；挑轮依据是 val，不是 test（D8 合规）
            last_metrics = evaluate(
                model, test_loader, device=device, group_masks=group_masks, amp=amp, amp_dtype=amp_dtype,
                predict_adjust=hooks.predict_adjust,
            )
            chosen_epoch = best_val["epoch"]
            print(
                f"[select] 按带噪验证集回载 val_best.pt（epoch {chosen_epoch}，val best="
                f"{best_val['overall']:.4f}）；missing={len(missing)}（base 权重不进 ckpt，正常）",
                flush=True,
            )

    if args.select_by == "ema":
        if ema is None:
            raise ValueError("--select-by ema 必须配合 --ema-decay > 0")
        ckpt = torch.load(run_dir / "ema.pt", map_location=device, weights_only=False)
        missing, unexpected = _unwrap(model).load_state_dict(ckpt["state"], strict=False)
        if unexpected:
            raise RuntimeError(f"ema.pt 存在未预期的键：{unexpected[:5]}")
        last_metrics = evaluate(
            model, test_loader, device=device, group_masks=group_masks, amp=amp, amp_dtype=amp_dtype,
            predict_adjust=hooks.predict_adjust,
        )
        chosen_epoch = best_ema["epoch"]
        print(f"[select] 回载 ema.pt（epoch {chosen_epoch}，EMA best={best_ema['overall']:.4f}，"
              f"raw best={best['overall']:.4f}）；missing={len(missing)}（base 权重不进 ckpt，正常）",
              flush=True)

    final = {k: v for k, v in last_metrics.items() if v is not None}
    save_metrics(
        run_dir,
        {
            **{k: v for k, v in final.items() if k in ("overall", "many", "medium", "few")},
            "best_overall": best["overall"],
            "best_epoch": best["epoch"],
            "best_ema_overall": best_ema["overall"],
            "best_ema_epoch": best_ema["epoch"],
            "ema_decay": args.ema_decay,
            "best_val_overall": best_val["overall"],
            "best_val_epoch": best_val["epoch"],
            "val_ratio": args.val_ratio,
            "epochs": args.epochs,
            "chosen_epoch": chosen_epoch,
            "train_size": len(train_set),
            "select_by": args.select_by,
        },
    )
    print(f"\n[done] run_dir={run_dir}\n[done] final={final}\n[done] best overall={best['overall']:.4f} "
          f"(epoch {best['epoch']})；主表用 selected_by={args.select_by} → epoch {chosen_epoch}", flush=True)
    return 0


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.4f}"


class RemappedSubset(torch.utils.data.Dataset):
    """把 Subset 返回的**全局** index 改成 Subset 内的**局部连续** index。

    ⚠️ 为什么必须做（2026-09-12 线上 bug）：`--val-ratio` 切走验证集后
    `loader.dataset` 是一个 `Subset`，但底层 `LTNLLDataset(return_index=True)`
    仍然返回 manifest 的全局索引；而 `methods/m1.py` **混用了两套索引**：

    - `self.labels[idx_cpu] = y_cpu`：用 loader 给的 idx 索引它自己分配的数组（大小 = `num_samples`）
    - `Subset(base.dataset, sel)`：按 `loader.dataset` 的**局部位置**索引

    旧行为里 train_set 就是完整 dataset，两者恰好等价；一旦套了 Subset 就分裂，
    直接 `IndexError: index 10222 is out of bounds for dimension 0 with size 9804`。
    ⇒ 统一在这里把 index 重映射回 `[0, len(subset))`，**M1/M2 一行都不用改**。
    """

    def __init__(self, subset):
        self.subset = subset

    def __len__(self) -> int:
        return len(self.subset)

    def __getattr__(self, name):
        # 转发 `.split` 等属性到底层 dataset（`Subset` 没有这些属性会让 build_loader 推断失败）
        return getattr(self.subset, name)

    def __getitem__(self, i):
        item = self.subset[i]
        if isinstance(item, dict) and "index" in item:
            item = dict(item)
            item["index"] = int(i)
        return item


def is_resnet_backbone(name: str) -> bool:
    """True = **E13 骨干对照模式**（ResNet 从头训）；三条差异见 `models/resnet.py` 顶部。"""
    return str(name).lower().startswith("resnet")


def input_size_for(name: str) -> int:
    """ResNet 走 CIFAR 口径 32×32；CLIP 走 224×224。"""
    return 32 if is_resnet_backbone(name) else CLIP_SIZE


def _stratified_split(ds, ratio: float, seed: int, limit: int = 0):
    """按类分层把训练索引切成 `(train_idx, val_idx)`（P6 合规早停用）。

    ⚠️ 分组用 `ds.grouping_labels`：ID 优先 **clean_label**，OOD 置 -1 并排除；
    口径与 `datasets.class_counts("auto")` 一致。

    约束：两边都不空（每类 val 至少 1 条、train 至少 1 条），尾部类因此不会因抽样消失。
    """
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
            # 极端尾部类（含 limit-train 截断造成的 1 条类）：全留给训练，不能被抽空
            tr_idx.extend(pool.tolist())
            continue
        k = int(round(len(pool) * ratio))
        k = min(max(k, 1), len(pool) - 1)  # 两边都不空
        va_idx.extend(pool[:k].tolist())
        tr_idx.extend(pool[k:].tolist())
    return sorted(tr_idx), sorted(va_idx)


if __name__ == "__main__":
    raise SystemExit(main())
