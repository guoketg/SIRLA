"""m1.py —— M1：tail-aware 噪声处理（论文方法第一块）。

子机制（可独立开关，E4/E5 消融用）：

| 子机制 | 来源 | 判据 | 判脏之后 |
|--------|------|------|---------|
| **M1a** | RoLT（FCS 2026） | 到**类原型**的欧氏距离 + **逐类二分量 GMM** | **不删**，给软伪标签（ERM / NCM / 原标签 = 0.4 / 0.2 / 0.2） |

**尾类保护（2026-11-15 回滚默认开启）**：`min_gmm` 默认 20，即 `n_k < 20` 的类不拟合
GMM、保守判干净。2026-11-14 曾把默认改为 0 并试跑 m=0 全量重跑，11-15 撤销：
论文主表继续复用 m=20 口径的读数，m=0 的 23 个 run 只留作尾类保护的消融证据
（joint NR60 −0.63 / uniform NR60 +5.65）。

> ⚠️ 噪声率口径（`prd/paper/20` §0 澄清）：主表用 **joint（size-proportional）** 噪声，
> CIFAR-100-LT IF100 的 Few 组**组内实际噪声率 ≈ 60%**（不是旧文里的 93.8%，那是 `uniform` 口径）。
> （VSC 视觉超类借统计已于 2026-10-27 移除：IF100 下 n_k<min_gmm 的类极少，收益面窄。）

接入训练循环的方式见 `methods/hooks.py`：占 `prepare_epoch`（每轮扫一遍特征）
+ `sample_selection`（恒为 1，不丢样本）+ `target`（M1a 的软伪标签）三个钩子。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

__all__ = ["M1Config", "M1", "fit_gmm_1d", "build_m1_hooks"]


@dataclass
class M1Config:
    """M1 的全部超参。默认值即 `prd/paper/archive/10-hyperparam-sourcing.md §6/§7` 的裁定值。"""

    # --- 调度 ---
    warmup_ratio: float = 0.4  # RoLT：CIFAR 80/200、WebVision 40/100，都是 40%
    verbose: bool = True

    # --- M1a：原型 + GMM ---
    use_gmm: bool = True
    min_gmm: int = 20  # 尾类保护默认**开**：n_k < 该值的类不拟合 GMM（论文主表口径）。
    #   2026-11-15 回滚：11-14 曾设 0 试跑 m=0 全量重跑，因 joint 高噪档反而掉 0.63pt 且
    #   主表可完全复用 m=20 数据而撤销；m=0 读数留作尾类保护消融（见 doubao.md §7.10）。
    evidence: str = "proto"  # 判净证据源："proto"=到类原型距离（默认）/"loss"=逐样本 CE
    #                             /"anchor"=到**图文相似度 T_y** 的余弦距离 1−cos(f,T_y)
    # 论文消融用（2026-10-26）：把默认的几何证据换成经典"小损失=干净"证据，其余全部不动
    # （软标签仍用 NCM、尾类保护、S2/S3 不变）⇒ 单变量隔离"证据源"本身的影响。
    # loss 在 scan logits 上计算（含锚 patch、不含 hook 层 LA —— LA 是逐类常数偏置，
    # 对类内 GMM 的相对排序影响为二阶，作为对照臂可接受）。
    # anchor（2026-10-27，det_quality_probe 实测自有臂最强：AUC 0.846、类内 sep 0.877）：
    #   T 取 model._pala_T（PALA 补丁设；无补丁由 train.py 同口径预加载）——
    #   判噪打分与锚定 logits 用**同一份** T，与 GMM 决策同源。
    em_iters: int = 30
    var_floor: float = 1e-4  # σ 下限（相对极差），防 EM 奇异
    # 软标签权重（论文 §3.3：0.6·NCM + 0.2·观测标签 + 0.2·候选集外均分）
    # 注意顺序是 [ERM, NCM, 观测标签]，不是 [NCM, 标签, ERM]：
    #   ERM 头预测权重 0.0（不单独分配，避免头部偏置）；余量 1−(0+0.6+0.2)=0.2 均摊到候选外类。
    prior_erm: float = 0.0  # RoLT 附录 A 原值 0.4；实测（handover/08）ERM 头部偏置会带崩中尾类 → 直接去掉
    prior_ncm: float = 0.6  # NCM（最近原型、类别均衡）是本设定下唯一可靠的猜测源；实测 0.2->0.4->0.6 单调变好，0.8 略降
    prior_label: float = 0.2  # 观测标签保留的权重
    tail_policy: str = "keep"  # n_k<min_gmm 的类怎么办：keep=不动标签 / noisy=整类进噪声集走软标签
    temp_alpha: float = 0.9  # temporal ensembling `q=αq+(1−α)z`；RoLT 未给值 → 需扫
    # 关掉标签翻新（仍判噪、仍给 S2 净化类频，只把训练目标退回 hard label）。
    # 用途：`m1_m2 --m1-no-relabel` = 只有"净化先验的 LA"，与观测类频 LA 公平对照，
    # 不把 S1 的软伪标签混进增益里。
    relabel: bool = True

    # --- 训练目标来源（2026-11-28，用户裁定）---
    # rolt = 旧行为：判脏样本用 NCM/观测标签混合软标；
    # text = 干净样本保持 one-hot，判脏样本的 CE 目标直接取冻结图文相似度 softmax。
    # 目的：避免 β=40 的 RI 锐化把其他机制性模块的梯度盖掉；实验显式配 --ri-beta 1。
    target_source: str = "rolt"
    text_beta: float = 1.0  # softmax(beta · f·Tᵀ / tau)；默认不做 β40 式锐化
    text_tau: float = 1.0

    # --- NDAD：噪声方向性感知判噪（prd/paper/20 §4.1）---
    # 动机：逐类 GMM 只用 `d(f, p_y)`（到**本类**原型），对「尾→头」与「头→尾」给同样的分。
    #       在 size-proportional 噪声下 `T_{c→y} ∝ n_y` ⇒ 尾类被翻进头类远多于反向。
    #       本开关把该方向性作为**调制项**叠在 GMM 之上，零新统计量（只用 n_c 与 q_ncm）。
    dir: bool = False  # 开关；关掉时行为与旧 run 完全一致
    dir_alpha: float = 0.0  # κ：LR 阈值，越大越保守；→−∞ 退化成原 GMM（向后兼容）
    dir_eval: bool = False  # True=连"干净/噪声"判定一起调（激进）；False=只调**重标方向**（保守，先验证这个）


# --------------------------------------------------------------------------- #
# 一维 GMM（RoLT §3.2 式(2)(3)）
# --------------------------------------------------------------------------- #
def _normal_pdf(d: torch.Tensor, mu: float, sigma: float) -> torch.Tensor:
    """一维高斯密度（只要相对大小，常数项可省，但保留以便与原文对齐）。"""
    return torch.exp(-0.5 * ((d - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def fit_gmm_1d_params(d: torch.Tensor, iters: int = 30, var_floor: float = 1e-4):
    """对一维距离 `d` 拟合二分量 GMM，返回 `(m1, s1, m2, s2)`（μ₁<μ₂）；失败返回 `None`。

    逐类判噪用（`fit_gmm_1d`）。
    """
    d = d.detach().float()
    if d.numel() < 5:
        return None
    lo, hi = float(d.min()), float(d.max())
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi - lo < 1e-8:
        return None  # 距离无区分度 → 无法分两坨

    floor = max(var_floor * (hi - lo), 1e-6)
    med = float(d.median())
    low, high = d[d <= med], d[d > med]
    if low.numel() < 2 or high.numel() < 2:
        return None

    m1, m2 = float(low.mean()), float(high.mean())
    s1, s2 = max(float(low.std()), floor), max(float(high.std()), floor)
    phi = 0.5

    for _ in range(iters):
        p1 = phi * _normal_pdf(d, m1, s1)
        p2 = (1.0 - phi) * _normal_pdf(d, m2, s2)
        r1 = p1 / (p1 + p2).clamp_min(1e-12)
        phi = float(r1.mean().clamp(1e-3, 1 - 1e-3))
        w1 = r1.clamp_min(1e-6)
        w2 = (1.0 - r1).clamp_min(1e-6)
        m1 = float((w1 * d).sum() / w1.sum())
        m2 = float((w2 * d).sum() / w2.sum())
        s1 = max(math.sqrt(float((w1 * (d - m1) ** 2).sum() / w1.sum())), floor)
        s2 = max(math.sqrt(float((w2 * (d - m2) ** 2).sum() / w2.sum())), floor)

    if m2 < m1:  # 强制 μ₁<μ₂：近的一坨才是"干净"
        m1, m2, s1, s2 = m2, m1, s2, s1
    return m1, s1, m2, s2


def fit_gmm_1d(d: torch.Tensor, iters: int = 30, var_floor: float = 1e-4):
    """对一维距离 `d` 拟合二分量 GMM，返回"判干净"的布尔掩码；拟合失败返回 `None`。

    判定规则（RoLT）：设 μ₁<μ₂，判干净 ⟺ `P(d|μ₁,σ₁) > P(d|μ₂,σ₂)`。
    数值兜底（§7.1 的 20≤n_k<50 档）：σ 有下限、φ 被夹在 [1e-3, 1−1e-3]、
    分量权重过小则天然由 clamp 拉回，避免 EM 出空分量/奇异协方差。
    """
    prm = fit_gmm_1d_params(d, iters=iters, var_floor=var_floor)
    if prm is None:
        return None
    m1, s1, m2, s2 = prm
    d = d.detach().float()
    return _normal_pdf(d, m1, s1) > _normal_pdf(d, m2, s2)


# --------------------------------------------------------------------------- #
# 带权 KMeans（纯 torch，避免额外依赖）；也供 pala_anchor_v2 / m1mp / snla_probe 复用
# --------------------------------------------------------------------------- #
def kmeans_groups(
    x: torch.Tensor,
    k: int,
    weights: torch.Tensor | None = None,
    iters: int = 25,
    seed: int = 0,
) -> torch.Tensor:
    """对 `[N,D]` 的类原型做带权 KMeans，返回每类的簇号 `[N]`。

    - **KMeans++** 初始化（按权重的多项式采样）→ Lloyd 迭代；
    - `weights` 用类样本量：大类原型更可信，主导聚类中心（尾类噪声原型不致带偏）；
    - **不用类名**：仅凭特征空间几何，符合本文 `ltnll-cv` 阵营；
    - 空簇无害：没有类映射到它即可（不会崩）。
    """
    x = x.detach().float().cpu()
    n = int(x.shape[0])
    if n == 0:
        return torch.zeros(0, dtype=torch.long)
    k = max(1, min(int(k), n))
    w = torch.ones(n) if weights is None else weights.detach().float().cpu().clamp_min(1e-6)
    gen = torch.Generator().manual_seed(seed)

    # KMeans++ 初始化
    centers = [x[int(torch.multinomial(w / w.sum(), 1, generator=gen))]]
    d2 = (x - centers[0]).pow(2).sum(1)
    for _ in range(k - 1):
        p = d2.clamp_min(0) * w
        if float(p.sum()) <= 0:
            p = torch.ones(n)
        centers.append(x[int(torch.multinomial(p / p.sum(), 1, generator=gen))])
        d2 = torch.minimum(d2, (x - centers[-1]).pow(2).sum(1))
    cent = torch.stack(centers, 0)  # [k, D]

    assign = torch.zeros(n, dtype=torch.long)
    for _ in range(max(1, int(iters))):
        new = torch.cdist(x, cent).pow(2).argmin(1)
        if bool((new == assign).all()):
            break
        assign = new
        for j in range(k):
            m = assign == j
            if bool(m.any()):
                wj = w[m]
                cent[j] = (x[m] * wj.unsqueeze(1)).sum(0) / wj.sum().clamp_min(1e-8)
    return assign


# --------------------------------------------------------------------------- #
# M1
# --------------------------------------------------------------------------- #
class M1:
    """M1 状态机：每轮扫一遍训练集 → 更新原型/动量 logits → GMM 判噪 → 软伪标签。

    全部 per-sample 状态放 **CPU**（N×C 的动量 logits 在 Food-101N 上也才几十 MB），
    避免和 GPU 上的 batch 抢显存。
    """

    def __init__(self, cfg: M1Config | None = None):
        self.cfg = cfg or M1Config()
        self.ready = False

    # ---------------- 初始化 ---------------- #
    def _ensure(self, ctx: dict) -> None:
        if self.ready:
            return
        n = int(ctx["num_samples"])
        c = int(ctx["num_classes"])
        self.n, self.c = n, c
        self.labels = torch.full((n,), -1, dtype=torch.long)  # 训练标签（noisy）
        self.dist = torch.zeros(n)  # 到本类原型的距离²
        self.loss_ev = torch.zeros(n)  # evidence="loss" 时的逐样本 CE（判净证据源）
        self.anchor_ev = torch.zeros(n)  # evidence="anchor" 时 1−cos(f, T_y)（判净证据源）
        self.q_erm = torch.zeros(n, c)  # temporal ensembling：ERM logits
        self.q_ncm = torch.zeros(n, c)  # temporal ensembling：NCM logits
        self.clean = torch.ones(n, dtype=torch.bool)  # M1a 判定：干净？
        self.soft = torch.zeros(n, c)  # M1a 的软伪标签
        self.text_target = torch.zeros(n, c)  # target_source="text"：逐样本图文相似度目标
        self.use_soft = torch.zeros(n, dtype=torch.bool)  # 本轮哪些样本用软标签
        self.seen = torch.zeros(n, dtype=torch.bool)  # 动量 logits 是否已初始化
        self.proto = None  # [C, D] 类原型（上一轮）
        self._log_counts = torch.zeros(c)  # [C] log n_c（NDAD 的 `--m1-dir` 用）
        self.dim = 0
        self.ready = True

    def _ev(self) -> torch.Tensor:
        """当前配置下的判净证据（一维、长 n）。

        "proto"（默认）= 到本类原型的距离²；"loss" = 逐样本 CE（小损失 = 干净，经典证据源）；
        "anchor" = 到**图文相似度**的余弦距离 1−cos(f, T_y)（越小越干净，探针实测自有臂最强）。
        论文消融只换这一个量，其余（软标签、尾类保护、S2/S3）保持不动 ⇒ 单变量隔离证据源。
        """
        if self.cfg.evidence == "loss":
            return self.loss_ev
        if self.cfg.evidence == "anchor":
            return self.anchor_ev
        return self.dist

    def _anchor_T(self, ctx: dict) -> torch.Tensor:
        """图文相似度原型 T [c, d]（L2 归一、CPU，惰性缓存）；evidence="anchor" 打分用。

        - PALA 补丁挂过的模型自带 `_pala_T`（与锚定 logits **同一份** T，打分与决策同源）；
        - 无补丁的 plain 臂由 train.py 按同口径预加载同名属性（见 `--m1-evidence anchor`）。
        """
        T = getattr(self, "_T", None)
        if T is None:
            raw = getattr(ctx["model"], "_pala_T", None)
            if raw is None:
                raise RuntimeError(
                    "图文相似度 T（model._pala_T）缺失："
                    "需 --m1-evidence anchor 或 --m1-target-source text"
                )
            T = F.normalize(raw.detach().float().cpu(), dim=-1)
            self._T = T
        c = int(ctx.get("num_classes", T.shape[0]))
        if int(T.shape[0]) != c:
            raise ValueError(
                f"图文原型类数 {int(T.shape[0])} != num_classes {c}；"
                "检查集中式 names-meta resolver / manifest 映射"
            )
        return T

    # ---------------- 每轮入口（prepare_epoch 钩子） ---------------- #
    def prepare_epoch(self, ctx: dict) -> None:
        self._ensure(ctx)
        epoch = int(ctx.get("epoch", 1))
        epochs = int(ctx.get("epochs", 1))
        warmup = max(1, int(round(self.cfg.warmup_ratio * max(1, epochs))))
        self.warmup = warmup

        self._scan(ctx)  # 扫一遍：距离 / logits / 原型累加

        if self.cfg.use_gmm and epoch > warmup and self.proto is not None:
            self._detect_and_relabel(ctx)
        else:
            self.clean.fill_(True)
            self.use_soft.fill_(False)

        if self.cfg.verbose and self.cfg.use_gmm and epoch > warmup:
            n_gmm_cls = int((torch.as_tensor(ctx["class_counts"]).cpu() >= self.cfg.min_gmm).sum())
            print(
                f"[M1a] epoch {epoch}｜GMM 覆盖 {n_gmm_cls}/{self.c} 类（n_k≥{self.cfg.min_gmm}）"
                f"｜判干净 {self.clean.float().mean():.3f}｜软标签 {int(self.use_soft.sum())} 条",
                flush=True,
            )

    # ---------------- 扫描：特征 / logits / 原型 ---------------- #
    @torch.no_grad()
    def _scan(self, ctx: dict) -> None:
        """用**当前模型**无梯度扫一遍训练集，更新 3 样东西：

        1. `dist`：到**上一轮**原型的距离²（判噪用，与 RoLT"先检测再精炼"同序）
        2. `q_erm` / `q_ncm`：temporal ensembling 的动量 logits（RoLT 式(5)）
        3. `proto`：用**上一轮判为干净的样本**重算原型（RoLT 算法1 L13-14）
        """
        from .hooks import scan_forward  # 局部导入：hooks 也 import 本模块，避免成环

        cache = scan_forward(ctx)
        index_all, label_all = cache["index"], cache["label"]
        logits_all, feat_all = cache["logits"], cache["feat"]
        if index_all.numel() == 0:  # loader 为空
            return

        self.dim = int(feat_all.shape[1])
        c, dim = self.c, self.dim
        a = self.cfg.temp_alpha
        proto = self.proto  # 上一轮原型（本方法在本函数末尾才覆盖它）
        # evidence="anchor"：图文相似度 T（常数，取一次）；块内打分 1−cos(f, T_y)
        # target_source="text"：同一份 T 用来生成脏样本的 CE 目标分布（干净样本仍 one-hot）。
        need_T = (self.cfg.evidence == "anchor" or self.cfg.target_source == "text")
        T_anc = self._anchor_T(ctx) if need_T else None

        sum_all = torch.zeros(c, dim)
        cnt_all = torch.zeros(c)
        sum_clean = torch.zeros(c, dim)
        cnt_clean = torch.zeros(c)

        # 分块后处理：N×D / N×C 的中间量不整块展开（原始数据 N=148,695 时单块就几百 MB）。
        # 分块**保持 loader 顺序** ⇒ `index_add_` 的累加顺序与旧实现逐批累加完全一致。
        chunk = 4096
        for s in range(0, index_all.numel(), chunk):
            e = min(s + chunk, index_all.numel())
            idx = index_all[s:e]
            y = label_all[s:e]
            feat = feat_all[s:e]
            logits = logits_all[s:e]

            self.labels[idx] = y

            # ① 距离 + NCM logits（特征已 L2 归一化 → ‖c−f‖² = 2−2c·f）
            if proto is not None:
                proto_y = proto[y]
                self.dist[idx] = (proto_y - feat).pow(2).sum(1)
                ncm = 2.0 * (feat @ proto.T) - 2.0
            else:
                ncm = None
            if self.cfg.evidence == "loss":
                # 逐样本 CE（evidence="loss" 消融臂用；其余模式不算，避免白花 log_softmax）
                self.loss_ev[idx] = F.cross_entropy(logits, y, reduction="none")
            elif T_anc is not None:
                # 到图文相似度的余弦距离（feat 与 T 都 L2 归一 → 1−cos ∈ [0,2]，小=干净）
                self.anchor_ev[idx] = 1.0 - (feat * T_anc[y]).sum(1)

            # ①b 目标_source="text"：冻结文本相似度 → 脏样本的软目标。
            # feat 已是 L2 归一（CLIP 分类头口径），T 在 _anchor_T 里归一；β/τ 默认 1。
            if self.cfg.target_source == "text":
                f = F.normalize(feat, dim=-1)
                sim = f @ T_anc.t()
                self.text_target[idx] = F.softmax(
                    sim * (float(self.cfg.text_beta) / max(float(self.cfg.text_tau), 1e-6)),
                    dim=1,
                )

            # ② temporal ensembling（RoLT 式(5)）：首次观测直接赋值，不从 0 起算 EMA（否则 q 停在近 0 logits，argmax 退化成同一类）
            unseen = (~self.seen[idx]).unsqueeze(1)
            self.q_erm[idx] = torch.where(unseen, logits, a * self.q_erm[idx] + (1 - a) * logits)
            if ncm is not None:
                self.q_ncm[idx] = torch.where(unseen, ncm, a * self.q_ncm[idx] + (1 - a) * ncm)

            self.seen[idx] = True

            # ③ 原型累加
            sum_all.index_add_(0, y, feat)
            cnt_all.index_add_(0, y, torch.ones_like(y, dtype=cnt_all.dtype))
            cl = self.clean[idx]
            if bool(cl.any()):
                sum_clean.index_add_(0, y[cl], feat[cl])
                cnt_clean.index_add_(0, y[cl], torch.ones_like(y[cl], dtype=cnt_clean.dtype))

        # ⑤ 新原型：优先用"干净子集"均值（RoLT 的 refine），缺了再退回全类均值
        proto = torch.zeros(self.c, self.dim)
        have_clean = cnt_clean >= 1
        have_any = cnt_all >= 1
        if bool(have_clean.any()):
            proto[have_clean] = F.normalize(sum_clean[have_clean] / cnt_clean[have_clean].unsqueeze(1), dim=-1)
        fallback = (~have_clean) & have_any
        if bool(fallback.any()):
            proto[fallback] = F.normalize(sum_all[fallback] / cnt_all[fallback].unsqueeze(1), dim=-1)
        if self.proto is not None:
            rest = ~(have_clean | have_any)
            if bool(rest.any()):
                proto[rest] = self.proto[rest]
        self.proto = proto

    def _direction_lr(self, counts: torch.Tensor) -> torch.Tensor:
        """NDAD 的对数似然比（prd/paper/20 §4.1.2–4.1.3）。

        `LR(i) = log n_{y_i} + log(1 − q_i(y_i)) − log q_i(y_i)`，其中 `q_i = softmax(q_ncm)`
        （原型 softmax，现成）。推导：size-proportional 噪声下 `P(label=y|true=c) ∝ n_y`，
        故 `Σ_{c≠y} q(c)·n_y = n_y·(1−q(y))` ⇒ 只需 `n_c` 与 `q_ncm`，**零新统计量**。

        `LR` 大 = "它像别类" 且 "翻成本类很常见"（典型 T2H，尾→头）⇒ 该判脏；
        `LR` 小 = 更像"本类难样本" ⇒ 保守判净。
        """
        q = self.q_ncm.softmax(1)
        y = self.labels.clamp(min=0)
        qy = q.gather(1, y.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0 - 1e-6)
        ny = counts.to(qy.dtype)[y].clamp(min=1.0)
        return torch.log(ny) + torch.log1p(-qy) - torch.log(qy)

    # ---------------- M1a：GMM 判噪 + 软伪标签 ---------------- #
    def _detect_and_relabel(self, ctx: dict) -> None:
        counts = torch.as_tensor(ctx["class_counts"]).cpu().long()
        self._log_counts = torch.log(counts.clamp(min=1).float())  # NDAD 用（dir 关时无副作用）
        clean = torch.ones(self.n, dtype=torch.bool)
        n_small = 0

        for k in range(self.c):
            nk = int(counts[k]) if k < counts.numel() else 0
            sel = self.labels == k
            if int(sel.sum()) == 0:
                continue
            if nk < self.cfg.min_gmm:
                # §7.1：n_k<min_gmm 的类**不单独拟合 GMM**（n 太小、5 参数病态）。
                #   keep（默认）= 原标签不动、不重标；noisy = 整类进噪声集走软伪标签。
                if self.cfg.tail_policy == "noisy":
                    clean[sel] = False
                n_small += 1
                continue
            mask = fit_gmm_1d(self._ev()[sel], iters=self.cfg.em_iters, var_floor=self.cfg.var_floor)
            if mask is None:
                continue  # 拟合失败 → 保守判干净（不误删）
            clean[sel] = mask

        # ---- NDAD：噪声方向性调制（prd/paper/20 §4.1）----
        # `dir_eval=False`（默认，保守）：只改**重置标签的方向**，判净/判脏仍由 GMM 决定。
        # `dir_eval=True`（激进）：额外的 `dirty AND LR≥κ` 门，`κ→−∞` 时退化成原 GMM。
        if self.cfg.dir:
            lr = self._direction_lr(counts)  # [n]
            ev = counts[self.labels.clamp(min=0)] >= self.cfg.min_gmm  # 只调 GMM 评估过的类
            if self.cfg.dir_eval:
                clean = torch.where(ev, clean & (lr >= float(self.cfg.dir_alpha)), clean)
            if self.cfg.verbose:
                d = (~clean) & ev & self.seen
                n_d = int(d.sum())
                if n_d:
                    cnt = counts[self.labels[d].clamp(min=0)]
                    n_small = int((counts[self.q_ncm[d].argmax(1)] < cnt).sum())
                    print(
                        f"[M1a·NDAD] 判脏 {n_d} 条｜NCM 猜向**更小类** {n_small} 条"
                        f"（{n_small / n_d:.1%}；T2H 假说成立时应 ≫50%）｜κ={self.cfg.dir_alpha}",
                        flush=True,
                    )

        self.clean = clean
        if self.cfg.relabel:
            self._build_soft_targets()

    def _build_soft_targets(self) -> None:
        """RoLT §3.3 式(4)：`G = {ŷ_erm, ŷ_ncm, y}`，先验 0.4 / 0.2 / 0.2，余量均分给其余类。"""
        noisy = ~self.clean
        self.use_soft.fill_(False)
        if not bool(noisy.any()):
            return

        idx = noisy.nonzero(as_tuple=True)[0]
        c = self.c

        if self.cfg.target_source == "text":
            # 用户 2026-11-28 裁定：干净样本 one-hot、噪声样本直接用图文相似度分布；
            # β/τ 默认 1，避免 β40 把其他判别式机制的梯度盖掉。
            self.soft[idx] = self.text_target[idx]
            self.use_soft[idx] = True
            return

        y_erm = self.q_erm[idx].argmax(1)
        if self.cfg.dir:
            # NDAD §4.1.4：软标里的"像谁"改为**去方向偏置**的猜测 `q(c)/n_c`
            # （因为 `P(label=y|true=c) ∝ n_c`，除以 n_c 才还原"真属哪类"）。
            y_ncm = (self.q_ncm[idx] - self._log_counts.unsqueeze(0)).argmax(1)
        else:
            y_ncm = self.q_ncm[idx].argmax(1)
        y_lab = self.labels[idx].clamp(min=0)
        guesses = torch.stack([y_erm, y_ncm, y_lab], dim=1)  # [M, 3]

        priors = torch.tensor(
            [self.cfg.prior_erm, self.cfg.prior_ncm, self.cfg.prior_label], dtype=torch.float32
        ).expand(guesses.shape[0], 3)

        t = torch.zeros(idx.numel(), c).scatter_add_(1, guesses, priors)
        in_g = torch.zeros(idx.numel(), c).scatter_(1, guesses, 1.0).bool()
        n_g = in_g.sum(1, keepdim=True).clamp(max=c - 1)  # 防 C≤3 时除零
        rest = (1.0 - float(priors[0].sum())) / (c - n_g)
        t = t + (~in_g) * rest

        self.soft[idx] = t
        self.use_soft[idx] = True

    # ---------------- 钩子：sample_selection / target ---------------- #
    def sample_selection(self, ctx: dict) -> torch.Tensor:
        """不丢样本：权重恒为 1（M1a 只改软标，不做硬删）。"""
        return torch.ones_like(ctx["losses"])

    def target(self, ctx: dict):
        """M1a：判干净的用原标签（one-hot），判噪声的用 RoLT 软伪标签；warmup 前返回 None。"""
        if not self.ready or not self.cfg.use_gmm or not self.cfg.relabel:
            return None
        idx = ctx["index"]
        use = self.use_soft[idx]
        if not bool(use.any()):
            return None
        y = ctx["labels"]
        dev = y.device
        hard = F.one_hot(y, self.c).float()
        soft = self.soft[idx].to(dev)
        return torch.where(use.to(dev).unsqueeze(1), soft, hard)


# --------------------------------------------------------------------------- #
# 装配成 Hooks
# --------------------------------------------------------------------------- #
def build_m1_hooks(cfg: dict | None = None, use_gmm: bool = True, name: str = ""):
    """把 M1 装成 `Hooks`（`--hooks m1`）。

    `cfg` 直接吃 `train.py` 的 `vars(args)`，只挑 `m1_` 前缀的字段。
    """
    from .hooks import Hooks  # 局部导入：避免与 hooks 的注册表工厂互相 import 成环

    cfg = cfg or {}
    params = {
        k[3:]: v
        for k, v in cfg.items()
        if k.startswith("m1_") and k[3:] in M1Config.__dataclass_fields__
    }
    params["use_gmm"] = use_gmm
    m1 = M1(M1Config(**params))
    if not name:
        name = "m1"
    hooks = Hooks(
        name=name,
        sample_selection=m1.sample_selection,
        target=m1.target,
        prepare_epoch=m1.prepare_epoch,
    )
    hooks._m1 = m1  # 组合钩子（m1_m2）要靠它拿 M1 的干净判定 → 净化类频
    return hooks
