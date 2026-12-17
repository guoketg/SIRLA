"""hooks.py —— 方法机制接入训练骨架的**可替换钩子**（决策 D4）。

设计意图（见 `prd/paper/08-implementation-plan.md` §3）：
机制（去噪 / 长尾）**不阻塞**实验基座。机制全部收敛到钩子上，
换机制 = 换一个 `Hooks` 实例，训练循环一行不改。

| 钩子 | 签名 | 作用 | 对应候选机制 | vanilla 默认 |
|------|------|------|-------------|-------------|
| `prepare_epoch` | `(ctx) -> None` | **轮次开始前的准备**（扫特征、更新原型/统计量、定时剪枝） | **M1**（`methods/m1.py`） | 空操作 |
| `sample_selection` | `(ctx) -> Tensor[B]` | 逐样本权重（去噪：压低疑似噪声样本） | M1a（恒 1，不丢样本） | 全 1 |
| `loss_weight` | `(ctx) -> Tensor[B]` | 额外的样本/类级重加权（类平衡、难例加权） | **M2** 类平衡 | 全 1 |
| `logit_adjust` | `(logits, ctx) -> Tensor` | 改 logits（logit adjustment / 先验校正） | **M2** 长尾鲁棒分类 | 恒等 |
| `target` | `(ctx) -> Tensor[B,C]` 或 `None` | **替换训练目标**（软伪标签 / 标签平滑）；`None` = 用原 hard label | **M1a** RoLT 软伪标签 | `None` |
| `mixup` | `(x, y, ctx) -> (x', perm, λ)` | **改输入/标签**（输入插值 + 目标按同一 λ 插值）；`perm=None` = 不改 | **RCAL** Eq.2 的 mixup（`methods/rcal.py`） | 恒等（`perm=None`） |
| `aux_loss` | `(ctx) -> Tensor` 或 `None` | **追加额外损失项**（正则 / 对齐 / 一致性）；`None` = 不加 | **RCAL** Eq.2 的 `β·Lreg`（`methods/rcal.py`） | `None` |

- `needs_features=True` 时训练循环改用 `model(x, return_features=True)` 并把 `feat` 放进 `ctx["features"]`
  （`aux_loss` 需要对**当前表征**求梯度时用，如 RCAL 的 `Lreg`）。
- `mixup` 返回的 `perm/λ` 会被训练循环用来**同步插值** `target` 与两个 per-sample 权重，
  并把 `mix_perm/mix_lam` 写回 `ctx`（`aux_loss` 里对参考表征做同样插值）。

M3（抗遗忘）不占钩子：它是**权重空间的后处理**（WiSE-FT 插值 / EMA / SWA），
落在 engine 的 checkpoint 处理里。

钩子统一收到一个 `ctx` dict，字段：

| 键 | 含义 |
|----|------|
| `losses` | 当前 batch 的逐样本 CE（`[B]`，未加权、**用原 hard label 算的**，供筛选器诊断用） |
| `logits` | 当前 batch 的 logits（`[B,C]`，float，已过 `logit_adjust`；M1 的 ERM 预测/置信度用） |
| `labels` | noisy label（`[B]`） |
| `index` | 样本在 dataset 中的下标（`[B]`，方法要存 per-sample 状态时用） |
| `epoch` / `step` | 训练进度 |
| `class_counts` | 训练集每类样本数（`[C]`，尾部自适应阈值用） |
| `num_classes` / `num_samples` | M1 惰性初始化状态用 |
| `model` / `loader` / `device` / `amp` / `amp_dtype` | `prepare_epoch` 扫训练集用 |

约定：钩子**不得**修改 ctx；返回值只用于计算 loss。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

__all__ = [
    "identity_sample_selection",
    "identity_loss_weight",
    "identity_logit_adjust",
    "identity_target",
    "identity_prepare_epoch",
    "Hooks",
    "REGISTRY",
    "get_hooks",
    "scan_forward",
]


def identity_sample_selection(ctx: dict) -> torch.Tensor:
    """vanilla：不做筛选，所有样本权重 1。"""
    return torch.ones_like(ctx["losses"])


def identity_loss_weight(ctx: dict) -> torch.Tensor:
    """vanilla：不做重加权。"""
    return torch.ones_like(ctx["losses"])


def identity_logit_adjust(logits: torch.Tensor, ctx: dict) -> torch.Tensor:
    """vanilla：不改 logits。"""
    return logits


def identity_predict_adjust(logits: torch.Tensor) -> torch.Tensor:
    """vanilla：**测试期**不改 logits。

    与 `logit_adjust`（训练期、可回传梯度）分开：本钩子只在 `engine/evaluate.py` 的
    `argmax` 之前调用，用来实现"训练用 θ、预测用 θ′"这一类方法的 Eq.5。
    """
    return logits


def identity_target(ctx: dict) -> Optional[torch.Tensor]:
    """vanilla：不替换训练目标（用原 hard label）。"""
    return None


def identity_prepare_epoch(ctx: dict) -> None:
    """vanilla：轮次前不做任何准备。"""
    return None


def identity_mixup(x: torch.Tensor, y: torch.Tensor, ctx: dict):
    """vanilla：不改输入/标签。返回 `(x, None, 1.0)`（`perm=None` = 无 mixup）。"""
    return x, None, 1.0


def identity_aux_loss(ctx: dict) -> Optional[torch.Tensor]:
    """vanilla：不追加额外损失项。"""
    return None


def identity_finalize(ctx: dict) -> None:
    """vanilla：训练结束后不做任何收尾。"""
    return None


def identity_head_targets(ctx: dict):
    """vanilla：各头共用同一目标（`None` = 走原单头目标路径）。"""
    return None


def identity_head_biases(ctx: dict):
    """vanilla：各头不加 logit 偏置（`None` = 全部为零）。"""
    return None


@dataclass
class Hooks:
    """七个钩子 + 一个名字（写进 run.json，避免事后分不清跑的是哪个机制）。

    有状态的机制（如 M1）把**绑定方法**塞进来即可，训练循环无需知道它内部状态。
    """

    name: str = "vanilla"
    sample_selection: Callable[[dict], torch.Tensor] = field(default_factory=lambda: identity_sample_selection)
    loss_weight: Callable[[dict], torch.Tensor] = field(default_factory=lambda: identity_loss_weight)
    logit_adjust: Callable[[torch.Tensor, dict], torch.Tensor] = field(default_factory=lambda: identity_logit_adjust)
    # **测试期**调整（2026-10-26 加）：`evaluate()` 在 argmax 前调用，签名只吃 logits。
    # 用途：Unlocker 的 Eq.5（训练/选净用 θ，预测用 θ′ = θ − α）。vanilla 恒等。
    predict_adjust: Callable[[torch.Tensor], torch.Tensor] = field(default_factory=lambda: identity_predict_adjust)
    target: Callable[[dict], Optional[torch.Tensor]] = field(default_factory=lambda: identity_target)
    prepare_epoch: Callable[[dict], None] = field(default_factory=lambda: identity_prepare_epoch)
    # 扩展钩子（2026-09-15 加，为补齐 RCAL 的 Eq.2；与旧方法完全兼容：vanilla 恒等）
    mixup: Callable[[torch.Tensor, torch.Tensor, dict], tuple] = field(default_factory=lambda: identity_mixup)
    aux_loss: Callable[[dict], Optional[torch.Tensor]] = field(default_factory=lambda: identity_aux_loss)
    # **训练结束后的收尾**（2026-10-31 加，为 DKAF Phase-2）：epoch 循环跑完后、挑 ckpt 之前调用。
    # vanilla 空操作；DKAF 用它做「最后一轮判净结果 → 软标精炼 → 落盘」。
    finalize: Callable[[dict], None] = field(default_factory=lambda: identity_finalize)
    # **多专家**（2026-10-31 加，为 IBC Eq.10–12 / SoREL Eq.8–10）：
    # `head_targets(ctx) -> list[Tensor] | None`，长度 = 头数；`head_biases(ctx) -> [H,C] | None`
    # （balanced softmax 的 `+log n_k` / `+log n_k²` 偏置，训练期加在 logits 上）。
    head_targets: Callable[[dict], Optional[list]] = field(default_factory=lambda: identity_head_targets)
    head_biases: Callable[[dict], Optional[torch.Tensor]] = field(default_factory=lambda: identity_head_biases)
    # 本机制的**训练损失**需要几个分类头（0/1 = 单头，3 = shot 三专家）。engine 据此建模型。
    needs_heads: int = 0
    # True 时训练循环用 `model(x, return_features=True)` 并把当前表征写进 ctx["features"]
    needs_features: bool = False
    # True 时训练循环对 batch 再做一次**强增强视图** x_s 并前向，把 logits 写进 ctx["logits_strong"]
    # （consreg 一致性正则用：弱视图出伪标、强视图对齐，FixMatch 式）
    needs_strong: bool = False
    # True 时 engine 在**训练开始前**用刚灌好的编码器（`--init-encoder`）扫一遍训练集，
    # 把冻结参考表征写进 ctx["z0_ref"]（RCAL Eq.2 的 z0 用它，见 rcal.py 的说明）。
    needs_z0: bool = False


# --------------------------------------------------------------------------- #
# 共享前向扫描（提速点③，2026-09-23）
# --------------------------------------------------------------------------- #
SCAN_CACHE_KEY = "_scan_cache"


def scan_forward(ctx: dict) -> dict:
    """用**当前模型**对训练集跑**一趟**无梯度前向，结果按 `epoch` 缓存进 `ctx`。

    背景：M1 / MAMP 与 RLA 的 `_scan` 各自把整个 `loader` 走一遍 —— **同一个 loader、
    同一个模型、同一时刻、彼此无依赖**，等于白扔掉一整趟全量解码 + 一次全量前向。
    大图数据集上数据解码是主要开销（r2 原始数据：单轮 3 趟数据 ≈205min vs GPU 合计 ≈11.5min，
    见 `utils.py` 的 D6b 修正）⇒ 把这一趟抽出来共享。

    返回（**全部 CPU / float32**，与 `index` 逐行对齐）：
      `index [N] long` / `label [N] long` / `logits [N,C] float` / `feat [N,D] float`

    ⚠️ 缓存以 `epoch` 为键：模型每轮都在变，**跨轮复用是错的**（首轮模型没判别力）。
    同轮内第二个调用者直接命中，不再前向。
    ⚠️ 恒用 `return_features=True`：`CLIPLoRAClassifier.forward` 里 `logits = head(feat)*scale`，
    `feat` 本来就要算出来，多返回一路**不改变 logits**（见 `models/classifier.py` L59-64）。
    ⚠️ 不假设"每个样本都被访问且 index == 位置"：按 loader **实际返回的 `index`** 对齐，
    因此 `--limit-train` / `--val-ratio`（sampler 子集）下依然正确。
    """
    epoch = int(ctx.get("epoch", 1))
    cache = ctx.get(SCAN_CACHE_KEY)
    if cache is not None and int(cache.get("epoch", -1)) == epoch:
        return cache

    model, loader, device = ctx["model"], ctx["loader"], ctx["device"]
    amp = bool(ctx.get("amp", False))
    amp_dtype = ctx.get("amp_dtype", torch.bfloat16)
    dev_type = str(device).split(":")[0]

    idx_l: list = []
    lab_l: list = []
    log_l: list = []
    feat_l: list = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp):
                logits, feat = model(x, return_features=True)
            idx_l.append(batch["index"].cpu().long())
            lab_l.append(batch["label"].cpu().long())
            log_l.append(logits.float().cpu())
            feat_l.append(feat.float().cpu())

    empty = torch.empty(0)
    cache = {
        "epoch": epoch,
        "index": torch.cat(idx_l) if idx_l else empty.long(),
        "label": torch.cat(lab_l) if lab_l else empty.long(),
        "logits": torch.cat(log_l) if log_l else empty,
        "feat": torch.cat(feat_l) if feat_l else empty,
    }
    ctx[SCAN_CACHE_KEY] = cache
    return cache


def _build_vanilla(cfg=None) -> Hooks:
    return Hooks()


def _build_m1(cfg=None) -> Hooks:
    from .m1 import build_m1_hooks  # 局部导入：m1 也 import 本模块，避免成环

    return build_m1_hooks(cfg, use_gmm=True, name="m1")


def _build_m1a(cfg=None) -> Hooks:
    from .m1 import build_m1_hooks

    return build_m1_hooks(cfg, use_gmm=True, name="m1a")  # 只 RoLT：原型 GMM + 软伪标签


def _build_m2(cfg=None) -> Hooks:
    from .m2 import build_m2_hooks

    return build_m2_hooks(cfg, name="m2")  # 只长尾校正（CB + LA，无 M1 时只能用 noisy 类频）


def _build_rla(cfg=None) -> Hooks:
    """**RLA 复现**（AAAI-25, Robust Logit Adjustment）：软标签翻新 + 在线类频 EMA + LA。
    独立基线（非本项目方法）；见 `methods/rla.py`。"""
    from .rla import build_rla_hooks

    return build_rla_hooks(cfg, name="rla")


def _build_protoclean(cfg=None) -> Hooks:
    """**ProtoClean 复现**（TCSVT-25, Prototype-Oriented Clean Subset Extraction）：
    原型 + 熵正则 OT 伪标 → 取「原标∩伪标」干净子集 → 只在子集上算 CE。
    独立基线（非本项目方法）；见 `methods/protoclean.py`。"""
    from .protoclean import build_protoclean_hooks

    return build_protoclean_hooks(cfg, name="protoclean")


def _build_rcal(cfg=None) -> Hooks:
    """**RCAL 复现**（ICCV-23, Representation Calibration）：逐类 LOF 去离群 → 稳健高斯估计
    → 尾类借用头类统计 → 恢复分布教师 → **Eq.2 的 `β·Lreg` + §3.4 mixup**。
    独立基线（非本项目方法）；见 `methods/rcal.py`。"""
    from .rcal import build_rcal_hooks

    return build_rcal_hooks(cfg, name="rcal")


def _build_sorel(cfg=None) -> Hooks:
    """**SoREL 复现（全量）**（CVPR Findings 2026，非顶会正文，仅诊断/附录候选）：

    BANC 容错损失（Stage-1）+ 置信度×稀有度软标签翻新 + 三专家（Eq.8–10，共享骨干 + 3 头）；
    `--no-sorel-experts` 退回单头 lite。**不进 ECAI 2027 正文主表**。见 `methods/sorel.py`。"""
    from .sorel import build_sorel_hooks

    return build_sorel_hooks(cfg, name="sorel")


def _build_dss(cfg=None) -> Hooks:
    """**DSS 复现**（CVPR-26）：MDA 去偏选择（治类级确认偏差）+ CCS 候选类剔除（治实例级）。
    ⛔ DSS+ 的双网络/双视图未复现，本实现只保留单网络内核。见 `methods/dss.py`。"""
    from .dss import build_dss_hooks

    return build_dss_hooks(cfg, name="dss")


def _build_unlocker(cfg=None) -> Hooks:
    """**Unlocker 复现（lite）**（NeurIPS-25）：post-hoc logit 调整选净/修标 -> 估 pi(y)
    -> tau 的标量 SGD（bilevel 外层，theta 冻结）-> alpha 的 EMA。
    DivideMix 双网络 / MixMatch 未复现。见 methods/unlocker.py。"""
    from .unlocker import build_unlocker_hooks

    return build_unlocker_hooks(cfg, name="unlocker")


def _build_m1_unlocker_ncp(cfg=None) -> Hooks:
    """**π 外部化（本项目扩展，2026-10-26）**：Unlocker 外层的 π 换成「M1 判净计数 + NCP 归位」。

    与 `_build_unlocker` 的**唯一变量** = π 的来源（自身估计 → 我们的净化先验）。
    动机：Unlocker §3.2.1 要求一个平衡干净验证子集 $D_{bc}$，它同时承担「估 π」与
    「式 (6) 的平均域」；LTNLL 下这个集合不存在，我们用 M1 判净 + NCP 归位替代。
    ⚠️ 这里只用 M1 的判净状态，**不改 Unlocker 的 target / predict_adjust**，避免引入第二个变量。
    """
    from .m1 import build_m1_hooks
    from .unlocker import build_unlocker_hooks

    h1 = build_m1_hooks(cfg, use_gmm=True, name="m1a")
    m1 = h1._m1

    def prior_fn():
        """π⁺ ∝ 判净计数 + 脏样本按 NCM 预测归位（与 M2 的 ncp 口径一致）。"""
        if not m1.ready:
            return None
        lab = m1.labels.clamp(min=0)
        c = int(m1.c)
        clean_cnt = torch.bincount(lab[m1.clean], minlength=c).float()
        flagged = (~m1.clean) & (m1.labels >= 0)
        if bool(flagged.any()):
            idx = flagged.nonzero(as_tuple=True)[0]
            rec = torch.bincount(m1.q_ncm[idx].argmax(1), minlength=c).float()
        else:
            rec = torch.zeros(c)
        return clean_cnt + rec

    hu = build_unlocker_hooks(cfg, name="m1_unlocker_ncp", prior_fn=prior_fn)

    def prepare_epoch(ctx):
        h1.prepare_epoch(ctx)  # 先：M1 判净
        hu.prepare_epoch(ctx)  # 后：Unlocker 外层（此时读到 π⁺）

    h = Hooks(
        name="m1_unlocker_ncp",
        prepare_epoch=prepare_epoch,
        predict_adjust=hu.predict_adjust,  # 测试期 θ′ = θ − α（Eq.5）
        sample_selection=hu.sample_selection,
        target=hu.target,
    )
    h._m1 = m1
    h._unlocker = hu._unlocker  # 诊断 τ / π / α
    return h


def _build_dasc(cfg=None) -> Hooks:
    """**DaSC 复现（lite）**（ECCV-24）：DaCC 温度缩放加权质心 + D_I 渐进阈值 + 逐类二分量 GMM
    -> clean/noisy 权重 + 锐化伪标签 + Balanced Softmax(log n_k)。
    SSL(MixMatch)/对比学习(SBCL/MIDL)/co-training 未复现。见 methods/dasc.py。"""
    from .dasc import build_dasc_hooks

    return build_dasc_hooks(cfg, name="dasc")


def _build_care(cfg=None) -> Hooks:
    """**CARE 复现**（ICML-26）：TE/IE/BE 三专家 class-aware Top-K 共识累积 + 类自适应 K
    + 修正标签重算类频 + LA（Eq.9）。独立基线（主对手 + 协议地主）；见 `methods/care.py`。"""
    from .care import build_care_hooks

    return build_care_hooks(cfg, name="care")


def _build_sfa(cfg=None) -> Hooks:
    """**SFA 复现（lite）**（IJCAI-23）：cl2n 质心 EMA + 对角高斯采样质心 + 逐类 GMM 判选
    + 平衡分类器（log n_k）。见 `methods/sfa.py` 与 `tools/run_sfa.py`。"""
    from .sfa import build_sfa_hooks

    return build_sfa_hooks(cfg, name="sfa")


def _build_ibc(cfg=None) -> Hooks:
    """**IBC 复现（全量）**：EMA 视觉类原型 + 逐类 GMM 判选 + shot 专属软标 + 三专家
    （Eq.3–13）；`--no-ibc-experts` 退回 lite（单头）。见 `methods/ibc.py`。"""
    from .ibc import build_ibc_hooks

    return build_ibc_hooks(cfg, name="ibc")


def _build_m1_m2_care(cfg=None) -> Hooks:
    """**m1_m2 × CARE**：CARE 主表口径（CLIP+LA → +CARE）。

    组合点（最小改动）：
    - `prepare_epoch`：**串联且有序** M1 → M2 → CARE（CARE 的 `scan_forward` 命中前两者的同轮缓存）；
    - `target` / `logit_adjust`：CARE warmup 前回退 `m1_m2`；CARE active 后**由 CARE 接管**
      （避免 M2 的 LA 与 CARE Eq.9 双重叠加）；
    - `sample_selection` / `loss_weight`：取 `m1_m2`（CARE 原文不做样本剔除）。
    """
    from .care import build_care_hooks

    base = _build_m1_m2(cfg)
    care = build_care_hooks(cfg, name="care")

    def prepare_epoch(ctx):
        base.prepare_epoch(ctx)  # M1 → M2
        care.prepare_epoch(ctx)  # CARE（复用 scan_forward 缓存）

    def target(ctx):
        out = care.target(ctx)
        return base.target(ctx) if out is None else out

    def logit_adjust(logits, ctx):
        return care.logit_adjust(logits, ctx) if care._care.active else base.logit_adjust(logits, ctx)

    return Hooks(
        name="m1_m2_care",
        sample_selection=base.sample_selection,
        loss_weight=base.loss_weight,
        logit_adjust=logit_adjust,
        target=target,
        prepare_epoch=prepare_epoch,
    )


def _build_m2_care(cfg=None) -> Hooks:
    """**m2 × CARE**：CARE 论文 headline 口径（CLIP+LA → +CARE），**不含本文 M1 选择器**。

    与 `m1_m2_care` 的唯一差别是去掉 M1（冻结图文相似度选样 + 软标），只保留 M2 的长尾校正
    （LA，观测类频先验）与 CARE 模块。用途：把 CARE 的"标准版"从本文栈里剥出来，
    使"CARE 单独 / CARE+LA / 本文 / 本文+CARE"四行可在同一骨干上严格分层对照。
    """
    from .care import build_care_hooks

    base = _build_m2(cfg)
    care = build_care_hooks(cfg, name="care")

    def prepare_epoch(ctx):
        base.prepare_epoch(ctx)
        care.prepare_epoch(ctx)  # CARE（复用同轮 scan_forward 缓存）

    def target(ctx):
        out = care.target(ctx)
        return base.target(ctx) if out is None else out

    def logit_adjust(logits, ctx):
        return care.logit_adjust(logits, ctx) if care._care.active else base.logit_adjust(logits, ctx)

    return Hooks(
        name="m2_care",
        sample_selection=base.sample_selection,
        loss_weight=base.loss_weight,
        logit_adjust=logit_adjust,
        target=target,
        prepare_epoch=prepare_epoch,
    )


def _build_m2_ri(cfg=None) -> Hooks:
    """**m2 × RI（无 M1）**：判别实验 A —— RI 能否**替换**标签翻新（M1）。

    去掉 M1 的软标签改写与判噪掩码，只保留 M2 长尾校正 + RI 分布级监督。
    RI 无判净掩码可用 ⇒ scope 固定 all（对所有样本蒸馏冻结参照）。
    与实验 B（m2 无 RI）对照，检验 RI 单独是否能撑起监督信号。
    """
    from .ri import build_ri_hooks

    cfg = dict(cfg or {})
    cfg["ri_scope"] = "all"          # 无 M1 掩码，只能全量
    base = _build_m2(cfg)
    rh = build_ri_hooks(cfg, name="m2_ri")
    rh._ri.mask_fn = None            # scope=all 不需要掩码

    def prepare_epoch(ctx):
        base.prepare_epoch(ctx)
        rh.prepare_epoch(ctx)

    return Hooks(
        name="m2_ri",
        sample_selection=base.sample_selection,
        loss_weight=base.loss_weight,
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=prepare_epoch,
        aux_loss=rh.aux_loss,
        needs_features=True,
    )


def _build_fairreg(cfg=None) -> Hooks:
    """**Fairness Regularizer 复现**（AAAI-26）：子群体公平正则 theta*sum_i Dist_i（Eq.3，
    batch 内估计），只占 aux_loss 一个钩子。见 methods/fairreg.py。"""
    from .fairreg import build_fairreg_hooks

    return build_fairreg_hooks(cfg, name="fairreg")


def _build_m1_m2(cfg=None) -> Hooks:
    """M1 + M2 组合（论文 Full 的骨架）：M1 判噪 / 软标 → M2 用**净化后**的类频做长尾校正。

    组合点只有一个：M2 的类频来源从 noisy 计数换成 M1 的 `clean` 掩码计数 —— 这正是本文
    相对原版 CB / LA 的差异点，也是 E5 的消融行。
    ⚠️ `prepare_epoch` 必须**串联且有序**：M1 先更新干净判定，M2 再刷新净化频率。
    """
    from .m1 import build_m1_hooks
    from .m2 import build_m2_hooks

    h1 = build_m1_hooks(cfg, use_gmm=True, name="m1a")
    m1 = h1._m1

    def clean_counts():
        if not m1.ready:
            return None
        lab = m1.labels.clamp(min=0)
        keep = m1.clean
        return torch.bincount(lab[keep], minlength=int(m1.c)).float()

    def noise_stats():
        """给 M2 的类先验估计提供两项计数（供 `--m2-prior-mode ncp` 用）：

        - `clean`：M1 判干净的样本，按**给定标签**计数（旧"净化频率"）；
        - `recovered`：M1 判脏的样本，按 **NCM 预测类** `argmax q_ncm` 计数
          —— 它们是"被误标走"的样本，NCP 把它们加回其**估计的真实类**，
          从而抵消 T2H 噪声造成的"尾类低估 / 头类相对高估"。
        """
        if not m1.ready:
            return None
        lab = m1.labels.clamp(min=0)
        c = int(m1.c)
        keep = m1.clean
        clean_cnt = torch.bincount(lab[keep], minlength=c).float()
        flagged = (~m1.clean) & (m1.labels >= 0)
        if bool(flagged.any()):
            idx = flagged.nonzero(as_tuple=True)[0]
            y_hat = m1.q_ncm[idx].argmax(1)
            rec = torch.bincount(y_hat, minlength=c).float()
        else:
            rec = torch.zeros(c)
        return {"clean": clean_cnt, "recovered": rec}

    h2 = build_m2_hooks(cfg, clean_counts_fn=clean_counts, noise_stats_fn=noise_stats, name="m1_m2")

    def prepare_epoch(ctx):
        h1.prepare_epoch(ctx)  # 先：M1 扫特征 → 更新 clean
        h2.prepare_epoch(ctx)  # 后：M2 用新 clean 刷新净化频率

    h = Hooks(
        name="m1_m2",
        sample_selection=h1.sample_selection,
        loss_weight=h2.loss_weight,
        logit_adjust=h2.logit_adjust,
        target=h1.target,
        prepare_epoch=prepare_epoch,
    )
    h._m1 = m1  # 暴露 M1 状态机：CR-BS 的 --crbs-eta-mode estimate 读 clean 比例
    return h


def _build_m1_m2_ri(cfg=None) -> Hooks:
    """M1 + M2 + **参照内化（RI）**：训练期把冻结图文参照蒸馏进分类头。

    与 SLA 的区别：推理端**不含** β·fᵀT，只有 s·h(f)；参照只在训练回路里作为教师。
    判净掩码取自 M1 状态机（`--ri-scope clean|noisy|all`），RI 自己不重算判噪。
    """
    from .ri import build_ri_hooks

    base = _build_m1_m2(cfg)
    m1 = base._m1
    rh = build_ri_hooks(cfg, name="m1_m2_ri")
    rh._ri.mask_fn = lambda idx: m1.clean[torch.as_tensor(idx).long()]

    def prepare_epoch(ctx):
        base.prepare_epoch(ctx)
        rh.prepare_epoch(ctx)

    h = Hooks(
        name="m1_m2_ri",
        sample_selection=base.sample_selection,
        loss_weight=base.loss_weight,
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=prepare_epoch,
        aux_loss=rh.aux_loss,
        needs_features=True,
    )
    h._m1 = m1  # 暴露 M1 状态机：--noise-mae 与上层组合（m1_m2_ri_ha）需要
    return h


def _build_m1_m2_ri_ha(cfg=None) -> Hooks:
    """M1 + M2 + RI（教师 t/tac）+ **CPT 式头权重锚定 HA**（2026-11-20）。

    在最强单设定（RI TAC 教师，mean 78.64）之上叠加 HA：把分类头权重 W_c 锚回冻结
    文本原型 T_c，镜像 CPT L_RS，抑制 joint 噪声把头的绝对朝向拉偏。
    - RI 与 HA 都占 aux_loss，此处求和；两者都 warmup 后才生效；
    - HA 梯度只到 head（不动 adapter），与 RI 的"蒸馏进头/特征"互补；
    - 透传 _m1，便于 --noise-mae 或上层再组合。
    """
    from .ri import build_ri_hooks
    from .head_anchor import build_ha_hooks

    base = _build_m1_m2(cfg)
    m1 = base._m1
    rh = build_ri_hooks(cfg, name="m1_m2_ri_ha")
    rh._ri.mask_fn = lambda idx: m1.clean[torch.as_tensor(idx).long()]
    hh = build_ha_hooks(cfg, name="m1_m2_ri_ha")
    hh._ha._ri = rh._ri  # 关系保持探针的 attr 源需要 RI 已编码的 LLM 属性 bank

    def prepare_epoch(ctx):
        base.prepare_epoch(ctx)
        rh.prepare_epoch(ctx)
        hh.prepare_epoch(ctx)

    def aux_loss(ctx):
        total = None
        for part in (rh.aux_loss, hh.aux_loss):
            v = part(ctx)
            if v is not None:
                total = v if total is None else total + v
        return total

    h = Hooks(
        name="m1_m2_ri_ha",
        sample_selection=base.sample_selection,
        loss_weight=base.loss_weight,
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=prepare_epoch,
        aux_loss=aux_loss,
        needs_features=True,
    )
    h._m1 = m1
    h._ri = rh._ri
    h._ha = hh._ha
    return h


def _build_m1_m2_ri_ha_banc(cfg=None) -> Hooks:
    """M1 + M2 + RI(TAC) + HA + **BANC 容错损失**（SoREL Eq.3，2026-11-22）。

    在最强栈 m1_m2_ri_ha 之上叠加 SoREL 的 BANC 正则 `c·mean(1−p̂_ȳ)`（作用于原始噪声标签）：
    - RI 蒸馏（向教师学）+ HA（头锚定）+ BANC（别把概率压在噪声标签上）三者正交，aux_loss 求和；
    - 与 MAE 不同：MAE 改判噪样本的 CE 目标、与 RI 梯度冲突；BANC 是额外正则、不改目标 ⇒ 可共存；
    - 超参走 --sorel-banc-c / --sorel-banc-weight（复用已有 sorel CLI）；
    - 不取 SoREL 的软标翻新/三专家（与我们的 M1/M2 冲突），只用它的 BANC 损失项。
    """
    from .sorel import SoRELConfig, SoREL

    base = _build_m1_m2_ri_ha(cfg)
    sorel_params = {
        k[len("sorel_"):]: v for k, v in (cfg or {}).items()
        if k.startswith("sorel_") and k[len("sorel_"):] in SoRELConfig.__dataclass_fields__
    }
    # 只用 BANC：关掉软标翻新/专家（本栈的 M1/M2 已覆盖）
    sorel_params.setdefault("use_refurbish", False)
    sorel_params["experts"] = False
    sorel = SoREL(SoRELConfig(**sorel_params))

    def aux_loss(ctx):
        total = base.aux_loss(ctx)  # RI + HA
        v = sorel.aux_loss(ctx)     # BANC
        if v is not None:
            total = v if total is None else total + v
        return total

    h = Hooks(
        name="m1_m2_ri_ha_banc",
        sample_selection=base.sample_selection,
        loss_weight=base.loss_weight,
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=base.prepare_epoch,
        aux_loss=aux_loss,
        needs_features=True,
    )
    h._m1 = base._m1
    h._ri = base._ri
    h._ha = base._ha
    h._banc = sorel
    return h


def _build_m1_m2_banc(cfg=None) -> Hooks:
    """诊断用：M1 + M2 + BANC（无 RI/HA），隔离验证 BANC 本身是否有增益。2026-11-22。"""
    from .sorel import SoRELConfig, SoREL

    base = _build_m1_m2(cfg)
    sorel_params = {
        k[len("sorel_"):]: v for k, v in (cfg or {}).items()
        if k.startswith("sorel_") and k[len("sorel_"):] in SoRELConfig.__dataclass_fields__
    }
    sorel_params.setdefault("use_refurbish", False)
    sorel_params["experts"] = False
    sorel = SoREL(SoRELConfig(**sorel_params))
    h = Hooks(
        name="m1_m2_banc",
        sample_selection=base.sample_selection,
        loss_weight=base.loss_weight,
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=base.prepare_epoch,
        aux_loss=sorel.aux_loss,
        needs_features=True,
    )
    h._m1 = base._m1
    h._banc = sorel
    return h


def _build_m1_m2_ha_banc(cfg=None) -> Hooks:
    """诊断：M1 + M2 + HA + BANC（无 RI），验证 HA 与 BANC 是否正交。2026-11-22。"""
    from .head_anchor import build_ha_hooks
    from .sorel import SoRELConfig, SoREL

    base = _build_m1_m2(cfg)
    m1 = base._m1
    hh = build_ha_hooks(cfg, name="m1_m2_ha_banc")
    sorel_params = {
        k[len("sorel_"):]: v for k, v in (cfg or {}).items()
        if k.startswith("sorel_") and k[len("sorel_"):] in SoRELConfig.__dataclass_fields__
    }
    sorel_params.setdefault("use_refurbish", False)
    sorel_params["experts"] = False
    sorel = SoREL(SoRELConfig(**sorel_params))

    def prepare_epoch(ctx):
        base.prepare_epoch(ctx)
        hh.prepare_epoch(ctx)

    def aux_loss(ctx):
        total = hh.aux_loss(ctx)
        v = sorel.aux_loss(ctx)
        if v is not None:
            total = v if total is None else total + v
        return total

    h = Hooks(
        name="m1_m2_ha_banc",
        sample_selection=base.sample_selection,
        loss_weight=base.loss_weight,
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=prepare_epoch,
        aux_loss=aux_loss,
        needs_features=True,
    )
    h._m1 = m1
    h._ha = hh._ha
    h._banc = sorel
    return h


def _build_m1_m2_ract(cfg=None) -> Hooks:
    """**原创 RACT**：M1 + M2 + 稀有度自适应锚定(R-AHA) + 置信度门控容错(C-GBANC)。

    两个自适应轴替代均匀的 HA+BANC：尾类强锚、头类弱锚；噪声样本强容错、干净样本弱容错。
    无 RI（RI 的 KL 蒸馏与 BANC 梯度冲突）。默认参数全关，逐位等价 m1_m2。
    """
    from .ract import build_ract_hooks

    base = _build_m1_m2(cfg)
    rh = build_ract_hooks(cfg, name="m1_m2_ract")

    h = Hooks(
        name="m1_m2_ract",
        sample_selection=base.sample_selection,
        loss_weight=base.loss_weight,
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=lambda ctx: (base.prepare_epoch(ctx), rh.prepare_epoch(ctx)),
        aux_loss=rh.aux_loss,
        needs_features=True,
    )
    h._m1 = base._m1
    h._ract = rh._ract
    return h


def _build_m1_m2_ract_pair(cfg=None) -> Hooks:
    """RACT + Text Pair（2026-11-28 用户要求验证叠加）。

    只做两件事：RACT 的 R-AHA/C-GBANC + HeadAnchoring 的 pair 关系保持。
    **不含 RI，也不含均匀 HA**：强制 `ha_lambda=0`、`rel_source=pair`，
    因此 `rel_lambda` 就是 Text Pair 的净增量，不会被旧 λ0.3 HA 或 RI 稀释。
    两者都走 head 权重、都由 aux_loss 相加，prepare_epoch 串联。

    IF 是 imbalance factor（IF10/IF100 都是 CIFAR-100，C=100），pair bank 固定用
    `third_party/llm_cupl/cifar100_pair_bank.pt`；bank 类索引在 aux_loss 里按 W 行数校验。
    """
    from .head_anchor import build_ha_hooks

    cfg2 = dict(cfg or {})
    cfg2["ha_lambda"] = 0.0
    cfg2["rel_source"] = "pair"
    cfg2.setdefault("rel_lambda", 1.0)

    base = _build_m1_m2_ract(cfg)
    hh = build_ha_hooks(cfg2, name="m1_m2_ract_pair")

    def prepare_epoch(ctx):
        base.prepare_epoch(ctx)
        hh.prepare_epoch(ctx)

    def aux_loss(ctx):
        total = base.aux_loss(ctx)
        v = hh.aux_loss(ctx)
        if v is not None:
            total = v if total is None else total + v
        return total

    h = Hooks(
        name="m1_m2_ract_pair",
        sample_selection=base.sample_selection,
        loss_weight=base.loss_weight,
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=prepare_epoch,
        aux_loss=aux_loss,
        needs_features=True,
    )
    h._m1 = base._m1
    h._ract = base._ract
    h._ha = hh._ha
    return h


def _build_m1_m2_rha(cfg=None) -> Hooks:
    """R-AHA only：BANC 判死后的干净对照，强制 `ract_banc_weight=0`。"""
    cfg2 = dict(cfg or {})
    cfg2["ract_banc_weight"] = 0.0
    h = _build_m1_m2_ract(cfg2)
    h.name = "m1_m2_rha"
    return h


def _build_m1_m2_rha_pair(cfg=None) -> Hooks:
    """R-AHA + Text Pair：BANC 消融判死后从 RACT+Pair 中删去 C-GBANC 的正式口径。

    只强制 `ract_banc_weight=0`，其余（R-AHA λ/α、pair λ、HA=0、M1 rolt 软标）
    与 `m1_m2_ract_pair` 逐字相同；用独立 hook 名写进 run.json，避免事后混淆。
    """
    cfg2 = dict(cfg or {})
    cfg2["ract_banc_weight"] = 0.0
    h = _build_m1_m2_ract_pair(cfg2)
    h.name = "m1_m2_rha_pair"
    return h


def _build_m1_m2_ri_ha_ir(cfg=None) -> Hooks:
    """当前主线 m1_m2_ri_ha + **逆问题式逐类损失重加权**（ICML2026 镜像，单模型）。

    只替换 loss_weight（乘在 M2 的有效类频权重之后），RI/HA/prepare 全部复用主线，
    因此与 42-run 基线的唯一差异是 loss 层的动态逐类权重。默认 alpha=gamma=0 关闭。
    """
    from .inverse_reweight import InverseReweight

    base = _build_m1_m2_ri_ha(cfg)
    ir = InverseReweight(cfg or {})

    def loss_weight(ctx):
        w = base.loss_weight(ctx)
        if ir.enabled and ir._ready:
            return w * ir.loss_weight(ctx)
        return w

    def prepare_epoch(ctx):
        base.prepare_epoch(ctx)
        ir.prepare_epoch(ctx)

    h = Hooks(
        name="m1_m2_ri_ha_ir",
        sample_selection=base.sample_selection,
        loss_weight=loss_weight,
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=prepare_epoch,
        aux_loss=base.aux_loss,
        needs_features=True,
    )
    h._m1 = base._m1
    h._ir = ir
    return h


def _build_m1_m2_far(cfg=None) -> Hooks:
    """M1 + M2 + **特征层参照锚定（FAR）**：与标签翻新正交的第三方法原型。

    FA 把 cos(f, T_y) 作为作用在特征上的梯度约束（不是软标签、不是 logits 蒸馏），
    只在 M1 判净样本上施加，避免用错标观测类的文本锚强化噪声。推理端无额外项。
    """
    from .fa import build_fa_hooks

    base = _build_m1_m2(cfg)
    m1 = base._m1
    fh = build_fa_hooks(cfg, name="m1_m2_far")
    fh._fa.mask_fn = lambda idx: m1.clean[torch.as_tensor(idx).long()]

    def prepare_epoch(ctx):
        base.prepare_epoch(ctx)
        fh.prepare_epoch(ctx)

    return Hooks(
        name="m1_m2_far",
        sample_selection=base.sample_selection,
        loss_weight=base.loss_weight,
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=prepare_epoch,
        aux_loss=fh.aux_loss,
        needs_features=True,
    )


def _build_m1_rla(cfg=None) -> Hooks:
    """**m1 × rla 正交组合**（综合方法，2026-09-18）。

    动机：M1a 与 RLA 的**判噪信号正交** —— M1a 用**逐类原型距离 GMM**（特征空间），
    RLA 用**全局 loss-GMM（类频倒数重加权）**（损失分布）⇒ 二者互补，可叠加。

    组合点（最小改动）：
    - `prepare_epoch`：**串联且有序**（M1 先 → RLA 后），各自独立扫特征/扫 loss；
    - `target`：**M1a 的软伪标签**（特征距离 GMM + ERM/NCM/原标融合），此处不混 RLA 软标；
    - `logit_adjust`：**RLA 的 Eq.7 在线类频 LA**（`logits += τ·log p⁺`），p⁺ 每 batch EMA 更新；
    - `sample_selection`：M1a（一致权重，不丢样本）。

    即：**判噪用特征距离，长尾校正用在线类频** —— 把两个最强的单项分别取最强的横轴。
    """
    from .m1 import build_m1_hooks  # noqa: F401
    from .rla import RLAConfig, RLA

    # --- M1a（判噪/软标） ---
    h1 = build_m1_hooks(cfg, use_gmm=True, name="m1a")
    if not hasattr(h1, "_m1"):
        # 保险：build_m1_hooks 应已暴露 _m1（见 m1.py build_m1_hooks 末行）
        raise RuntimeError("m1 hooks 未暴露 _m1 状态机，无法组合")

    # --- RLA（仅取 logit_adjust + 在线类频 EMA；软标不用 RLA 的） ---
    rla_params = {
        k[4:]: v for k, v in (cfg or {}).items()
        if k.startswith("rla_") and k[4:] in RLAConfig.__dataclass_fields__
    }
    rla = RLA(RLAConfig(**rla_params))

    def prepare_epoch(ctx):
        h1.prepare_epoch(ctx)   # 先：M1 扫特征 → GMM 判噪 → 软标
        rla.prepare_epoch(ctx)  # 后：RLA 扫 loss → 估 w → 初始化 p⁺（Eq.5/6 需整 epoch 扫完才稳）

    def target(ctx):
        """用 M1a 的软伪标签；RLA 只驱动 p⁺ 的 batch EMA（用它自己的 y*，不覆盖 soft）。"""
        out = h1.target(ctx)    # M1a 软标（warmup 前 None）
        # 每 batch 用 RLA 自己的 y* 更新 p⁺（即便 M1a warmup，RLA 也要先 bootstrap p⁺）
        if rla.ready and rla.active:
            rla.update_prior(ctx)
        return out

    def logit_adjust(logits, ctx):
        return rla.logit_adjust(logits, ctx)  # Eq.7：logits += τ·log p⁺

    h = Hooks(
        name="m1_rla",
        sample_selection=h1.sample_selection,
        logit_adjust=logit_adjust,
        target=target,
        prepare_epoch=prepare_epoch,
    )
    h._m1 = h1._m1  # 挂 M1 状态机：上层组合（m1_rla_banc_consreg）要读 use_soft/q_ncm
    return h


def _build_m1_rla_banc(cfg=None) -> Hooks:
    """**m1_rla × BANC 三层正交组合**（提分候选，2026-09-18）。

    动机：m1_rla 已把「实例级判噪（M1a 特征 GMM）+ 类级长尾补偿（RLA 在线类频 LA）」
    正交叠加（c100n 0.7008，few 0.607→0.671）。BANC 是**损失级容错**（SoREL Eq.3）：
    `L_BANC = CE + c·mean(1−p̂_ȳ)`，惩罚模型把概率压在（噪声）标签上 ⇒ 对 **M1 判漏的
    噪声样本**提供兜底，与判噪 / 类频两个横轴正交。三者 = 判噪 × 类频 × 损失的完整叠加。

    组合点（最小改动，全部复用现有实现）：
    - `sample_selection` / `target` / `prepare_epoch`：取 m1_rla（M1a 特征 GMM 判噪软标）；
    - `logit_adjust`：取 m1_rla（RLA Eq.7 在线类频 LA）；
    - `aux_loss`：SoREL 的 BANC 项（Eq.3），超参走 `--sorel-banc-*`（c / weight）；
    - ⚠️ **不取** SoREL 的软标翻新 `target`（与 M1a 软标冲突；只取它的损失项）。
    - ⚠️ BANC 作用于**原始噪声标签** ȳ（sorel.aux_loss 读 `ctx["labels"]`），
      与 m1_rla 的软伪标签训练目标并存：软标负责"学什么"，BANC 负责"别信错标"。
    """
    base = _build_m1_rla(cfg)
    from .sorel import SoRELConfig, SoREL  # noqa: F401

    sorel_params = {
        k[len("sorel_"):]: v for k, v in (cfg or {}).items()
        if k.startswith("sorel_") and k[len("sorel_"):] in SoRELConfig.__dataclass_fields__
    }
    sorel = SoREL(SoRELConfig(**sorel_params))

    h = Hooks(
        name="m1_rla_banc",
        sample_selection=base.sample_selection,
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=base.prepare_epoch,
        aux_loss=sorel.aux_loss,
    )
    h._m1 = base._m1  # 透传 M1 状态机（上层组合 / 诊断用）
    return h


def _build_m1_rla_banc_consreg(cfg=None) -> Hooks:
    """**m1_rla_banc × consreg 四层正交组合**（提分候选，2026-09-20，批二）。

    在 m1_rla_banc（判噪 × 类频 × 损失）之上，对 **M1a 判噪且 NCM 低置信**的样本
    **弃标 + 强视图一致性正则**（FixMatch 式，见 `methods/consreg.py`）：
    半监督与前三轴正交（B 轴同槽替换）。

    组合点（全部复用现有实现）：
    - `prepare_epoch` / `target` / `logit_adjust`：取 m1_rla（M1a 判噪软标 + RLA 在线类频 LA）；
    - `sample_selection`：**consreg**（弃标集权重 0；base 的 M1a 恒 1）；
    - `aux_loss`：**BANC + consreg 求和**（BANC=损失容错对全 batch，consreg=视图一致性仅弃标集）；
    - `needs_strong=True`：engine 对 batch 再前向一次强增强视图（见 train.py）。
    """
    base = _build_m1_rla(cfg)
    m1 = base._m1
    from .sorel import SoRELConfig, SoREL  # noqa: F401
    from .consreg import ConsRegConfig, ConsReg  # noqa: F401

    sorel_params = {
        k[len("sorel_"):]: v for k, v in (cfg or {}).items()
        if k.startswith("sorel_") and k[len("sorel_"):] in SoRELConfig.__dataclass_fields__
    }
    sorel = SoREL(SoRELConfig(**sorel_params))

    consreg_params = {
        k[len("consreg_"):]: v for k, v in (cfg or {}).items()
        if k.startswith("consreg_") and k[len("consreg_"):] in ConsRegConfig.__dataclass_fields__
    }
    consreg = ConsReg(ConsRegConfig(**consreg_params), m1=m1)

    def aux_loss(ctx):
        """BANC（损失容错，全 batch）+ consreg（视图一致性，仅弃标集）。"""
        total = None
        for part in (sorel.aux_loss, consreg.aux_loss):
            v = part(ctx)
            if v is not None:
                total = v if total is None else total + v
        return total

    h = Hooks(
        name="m1_rla_banc_consreg",
        sample_selection=consreg.sample_selection,  # 弃标集权重 0（base 全 1）
        logit_adjust=base.logit_adjust,
        target=base.target,
        prepare_epoch=base.prepare_epoch,
        aux_loss=aux_loss,
        needs_strong=True,
    )
    h._m1 = m1  # 透传 M1 状态机（诊断 / 上层再组合用）
    h._consreg = consreg  # 透传 consreg 实例（超参可查，见 run.json 对照）
    return h


def _build_mamp(cfg=None) -> Hooks:
    """**判噪升级（N1）**：多原型 + 三档（干净/弱相关/无关），见 `methods/m1mp.py`。"""
    from .m1mp import build_mamp_hooks

    return build_mamp_hooks(cfg)


def _build_mamp_rla_banc(cfg=None) -> Hooks:
    """**判噪升级 × RLA 类频 × BANC**：与 `m1_rla_banc` 的**唯一变量**是判噪器。"""
    from .m1mp import build_mamp_rla_banc_hooks

    return build_mamp_rla_banc_hooks(cfg)


def _build_elr(cfg=None) -> Hooks:
    """**ELR 基线**（NeurIPS-20，早期学习正则）：只占 `aux_loss`，见 `methods/elr.py`。"""
    from .elr import build_elr_hooks

    return build_elr_hooks(cfg)


def _build_m1_rla_banc_elr(cfg=None) -> Hooks:
    """**现最优栈 + ELR（N2）**：与 `m1_rla_banc` 的**唯一变量**是 ELR 项。"""
    from .elr import build_m1_rla_banc_elr_hooks

    return build_m1_rla_banc_elr_hooks(cfg)


def _build_tgd(cfg=None) -> Hooks:
    """**TGD（本项目自研，2026-10-26）**：文本几何判噪（双证据软后验）+ 语义标签翻新。
    依据 = 视觉原型随噪声漂移、图文相似度不动（15 §3.0h）。见 `methods/tgd.py`。"""
    from .tgd import build_tgd_hooks

    return build_tgd_hooks(cfg, name="tgd")


def _build_deft(cfg=None) -> Hooks:
    """**DeFT 复现（Phase-1）**（NeurIPS-24, arXiv:2409.19696）：冻结文本 transformer，
    只学正/负两段可学 context；`p_clean>0.5` 判净，最后一轮按 dataset index 落盘掩码。
    独立基线（非本项目方法）。见 `methods/deft.py`；Phase-2 走 `deft_phase2`。"""
    from .deft import build_deft_hooks

    return build_deft_hooks(cfg, name="deft")


def _build_deft_phase2(cfg=None) -> Hooks:
    """**DeFT 复现（Phase-2）**：新模型从头训，标准 CE 只在 `--deft-mask` 命中样本上取均值。"""
    from .deft import build_deft_phase2_hooks

    return build_deft_phase2_hooks(cfg, name="deft_phase2")


def _build_dkaf(cfg=None) -> Hooks:
    """**DKAF 复现（Phase 1+2, AAAI-26）**：1 正 + N 负提示判净 + 类自适应 margin，
    最后一个 epoch 结束后精炼软标并落盘 `--dkaf-refined`。"""
    from .dkaf import build_dkaf_hooks

    return build_dkaf_hooks(cfg, name="dkaf")


def _build_dkaf_phase3(cfg=None) -> Hooks:
    """**DKAF 复现（Phase-3）**：新模型从头训，判净子集 mixup CE + 精炼软标的对称 KL。"""
    from .dkaf import build_dkaf_phase3_hooks

    return build_dkaf_phase3_hooks(cfg, name="dkaf_phase3")


def _build_m1_m2_ternary(cfg=None) -> Hooks:
    """**OTP**：开放集三元净化（clean / mislabeled-ID / OOD sink）+ M2 净化先验 + 可选 R-AHA。"""
    from .ternary import build_ternary_hooks

    return build_ternary_hooks(cfg, name="m1_m2_ternary")


def _build_liond(cfg=None) -> Hooks:
    """**LIOND / iMRF 复现**（AAAI-24）：类内 iMRF 修正 + 三方一致性选样 + noise-aware balanced CE。

    适配细节写在 `methods/liond.py` 文件头；方法名保持原文名字，不另造别名。
    """
    from .liond import build_liond_hooks

    return build_liond_hooks(cfg, name="liond")


def _build_cdgam(cfg=None) -> Hooks:
    """**CDgAM 复现**（AAAI-26）：文本 commonality/disparity 原型 + clean/IDN/OOD 一致性分诊。

    适配细节写在 `methods/cdgam.py` 文件头；方法名保持原文名字，不另造别名。
    """
    from .cdgam import build_cdgam_hooks

    return build_cdgam_hooks(cfg, name="cdgam")


# 机制注册表：`名字 -> 工厂(cfg)`。cfg = train.py 的 vars(args)，给 m1_*/m2_* 前缀参数用。
REGISTRY: dict[str, Callable[[dict | None], Hooks]] = {
    "vanilla": _build_vanilla,
    "tgd": _build_tgd,  # **本项目自研**：文本几何判噪 + 语义翻新（2026-10-26）
    "m1": _build_m1,  # = M1a（原型 GMM + 软伪标签）
    "m1a": _build_m1a,  # 同 m1（别名，历史脚本用）
    "m2": _build_m2,  # E4/E5：只长尾校正（CB + LA）
    "m2_ri": _build_m2_ri,  # **判别实验 A**：无 M1（标签翻新），只 M2 + RI 分布级监督
    "m1_m2": _build_m1_m2,  # **Full 骨架**：M1 + 净化频率的 M2
    "m1_m2_ri": _build_m1_m2_ri,  # **参照内化**：M1+M2 + 训练期蒸馏冻结图文参照
    "m1_m2_ri_ha": _build_m1_m2_ri_ha,  # **RI + CPT 式头权重锚定 HA**（2026-11-20）
    "m1_m2_ri_ha_banc": _build_m1_m2_ri_ha_banc,  # **最强栈 + SoREL BANC 容错损失**（2026-11-22）
    "m1_m2_banc": _build_m1_m2_banc,  # 诊断：M1+M2+BANC（无 RI/HA），隔离 BANC 本身作用
    "m1_m2_ha_banc": _build_m1_m2_ha_banc,  # 诊断：M1+M2+HA+BANC（无 RI），验证 HA/BANC 正交
    "m1_m2_ract": _build_m1_m2_ract,  # **原创 RACT**：稀有度自适应锚定 + 置信度门控容错（2026-11-22）
    "m1_m2_ternary": _build_m1_m2_ternary,  # **OTP**：clean/IDN/OOD 三分 + 净化先验 + 可选 R-AHA（2026-12-16）
    "m1_m2_rha": _build_m1_m2_rha,  # **R-AHA only**（BANC 判死后的干净对照）
    "m1_m2_ract_pair": _build_m1_m2_ract_pair,  # **RACT + Text Pair**（2026-11-28，含 BANC，仅消融对照）
    "m1_m2_rha_pair": _build_m1_m2_rha_pair,  # **R-AHA + Text Pair**（BANC 判死后的正式口径）
    "m1_m2_ri_ha_ir": _build_m1_m2_ri_ha_ir,  # 主线 + 逆问题逐类损失重加权（ICML2026 镜像，单模型）
    "m1_m2_far": _build_m1_m2_far,  # **特征层参照锚定**：与标签翻新正交的第三方法原型
    "m1_rla": _build_m1_rla,  # **综合**：M1a 判噪/软标 + RLA 在线类频 LA（2026-09-18）
    "m1_rla_banc": _build_m1_rla_banc,  # **综合²**：m1_rla + BANC 容错损失（判噪×类频×损失 三层正交，2026-09-18）
    "m1_rla_banc_consreg": _build_m1_rla_banc_consreg,  # **综合³**：m1_rla_banc + 一致性正则半监督（批二，2026-09-20）
    "rla": _build_rla,  # **基线复现**：RLA（AAAI-25）—— 独立对标，非本项目方法
    "protoclean": _build_protoclean,  # **基线复现**：ProtoClean（TCSVT-25）—— OT 干净子集
    "rcal": _build_rcal,  # **基线复现**：RCAL（ICCV-23）—— 表征分布校准 + Lreg + mixup
    "sorel": _build_sorel,  # **基线复现**：SoREL（CVPR-26）—— BANC + 软标签翻新
    "dss": _build_dss,  # **基线复现**：DSS（CVPR-26）—— MDA 去偏选择 + CCS 候选类剔除
    "unlocker": _build_unlocker,  # **基线复现**：Unlocker（NeurIPS-25）—— tau 双层自适应去死锁
    "m1_unlocker_ncp": _build_m1_unlocker_ncp,  # **π 外部化（自研）**：Unlocker + 我们的净化先验 π⁺（2026-10-26）
    "dasc": _build_dasc,  # **基线复现**：DaSC（ECCV-24）—— DaCC 分布感知质心 + 平衡 logit 调整
    "care": _build_care,  # **基线复现**：CARE（ICML-26）—— 三专家共识 + 类自适应 K + LA
    "sfa": _build_sfa,  # **基线复现**：SFA（IJCAI-23）—— 质心 EMA + 高斯采样 + GMM 判选 + 平衡头
    "ibc": _build_ibc,  # **基线复现（全量）**：IBC —— 原型 EMA + GMM 判选 + shot 软标 + 三专家（Eq.3–13）
    "m1_m2_care": _build_m1_m2_care,  # 本文栈 + CARE 模块
    "m2_care": _build_m2_care,  # **CARE 标准版**：CLIP+LA → +CARE（不含 M1）
    "fairreg": _build_fairreg,  # **基线复现**：Fairness Regularizer（AAAI-26）—— 子群体公平正则
    "mamp": _build_mamp,  # **判噪升级 N1**：多原型 + 三档（2026-09-21）
    "mamp_rla_banc": _build_mamp_rla_banc,  # 判噪升级 × RLA 类频 × BANC（单变量对照 m1_rla_banc）
    "elr": _build_elr,  # **基线复现**：ELR（NeurIPS-20）—— 早期学习正则
    "m1_rla_banc_elr": _build_m1_rla_banc_elr,  # **N2**：现最优栈 + ELR
    "deft": _build_deft,  # **基线复现**：DeFT Phase-1（NeurIPS-24）—— 正/负提示判净
    "deft_phase2": _build_deft_phase2,  # **基线复现**：DeFT Phase-2 —— 只在判净子集上重训
    "dkaf": _build_dkaf,  # **基线复现**：DKAF Phase 1+2（AAAI-26）—— 多负提示判净 + 类自适应 margin
    "dkaf_phase3": _build_dkaf_phase3,  # **基线复现**：DKAF Phase-3 —— 判净子集 mixup + 精炼软标对称 KL
    "liond": _build_liond,  # **直接竞品复现**：LIOND / iMRF（AAAI-24）—— 开放世界类不平衡噪声
    "cdgam": _build_cdgam,  # **直接竞品复现**：CDgAM（AAAI-26）—— 文本引导的 open-set 噪声分诊
}


def get_hooks(name: str, cfg: dict | None = None) -> Hooks:
    """按名字取钩子；未知名字直接报错（防止拼错后静默退化成 vanilla）。"""
    if name not in REGISTRY:
        raise KeyError(f"未知 hooks: {name}；已注册: {sorted(REGISTRY)}")
    return REGISTRY[name](cfg)
