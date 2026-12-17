"""m2.py —— M2：长尾鲁棒分类（论文方法第二块）。

两块互补的长尾校正，都**只用训练集的类别频率**，不碰文本：

| 子机制 | 来源 | 作用位置 | 公式 |
|--------|------|---------|------|
| **M2a 类平衡重加权（CB）** | Cui et al. CVPR 2019「effective number」 | `loss_weight` | `w_y = (1−β)/(1−β^{n_y})`，再除以均值保持 loss 尺度 |
| **M2b Logit Adjustment（LA）** | Menon et al. ICLR 2021 | `logit_adjust` | `logits += τ·log π_y`（π = 类先验） |

**本文与两者的差异点 = 「净化频率」**：
在 LTNLL 下，训练集的类频 `n_y` 是**被噪声污染过的** —— 60% 对称噪声会把头部样本灌进
尾部类，于是尾部类的 `n_y` 被高估 2~3 倍，CB / LA 拿到的先验本身就是错的。
M2 因此支持两种频率来源：

- `purified=True`（默认，**仅在与 M1 组合时生效**）：用 **M1 判为干净的样本数**
  （`M1.clean`）按类统计，缺类时退回原始计数；
- `purified=False`：直接用 noisy 类频（= 复现原版 CB / LA）。

E5 消融就是这两行的对比（04 §1 E5："M2：LA 用原始频率 vs 净化频率 vs 不用 LA"）。

**DRW（Deferred Re-Weighting）**：`drw>0` 时前 `drw−1` 轮不加权（先学通用特征），
第 `drw` 轮起才开 CB/LA（Cao et al. NeurIPS 2019 / 长尾基线常用）。默认 0 = 从头开。

接入方式见 `methods/hooks.py`：占 `loss_weight` + `logit_adjust` 两个钩子；
单独使用时（`--hooks m2`）不需要 `prepare_epoch`。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch

__all__ = ["M2Config", "M2", "build_m2_hooks"]


@dataclass
class M2Config:
    """M2 的全部超参。默认值 = `prd/paper/archive/10-hyperparam-sourcing.md` 的裁定值。"""

    mode: str = "both"  # none / cb（只类平衡）/ la（只 LA）/ both
    beta: float = 0.999  # CB 的 effective number 系数；CIFAR-100-LT IF100 常用 0.999
    tau: float = 1.0  # LA 强度 τ；Menon 原文主设定 τ=1
    drw: int = 0  # Deferred Re-Weighting 起始轮（1-based）；0 = 从头开
    purified: bool = True  # 用 M1 的净化类频（True）还是 noisy 类频（False）
    # ---- 类先验来源（2026-09-12 新增）----
    # count = 只数「M1 判干净的样本」（旧行为，= RLA 式"修正类频"的硬计数版）
    # ncp   = Noise-Compensated Prior：在 count 基础上，把**被判脏样本按 NCM 预测归位**
    #         加回它们真正的类（`n_c = n_clean_c + α·#(判脏且 ŷ=c)`）。
    #         动机：T2H 噪声下尾类样本被误标成头类并被判脏 → 净化计数把尾类**系统性低估**、
    #         头类相对高估；把"判脏样本的归属"补回去即完成一步逆向去污染。
    prior_mode: str = "count"  # count / ncp
    ncp_alpha: float = 1.0  # 归位强度；0 退化成 count，1 = 全量归位
    # ---- v2：类自适应 LA 强度 τ_c（2026-09-13 新增）----
    # none     = 全局统一 τ（旧行为，向后兼容）
    # size     = τ_c ∝ 类样本量（大类放大、小类收缩）
    # inv_size = τ_c ∝ 1/类样本量（小类放大、大类收缩）
    # 依据（§6）：LA 仅在先验准确时 Fisher-consistent；噪声下先验误差是**类相关**的，
    # 用全局 τ 会把误差一起放大 ⇒ 让 τ 随「该类先验的可靠度」自适应。
    tau_adapt: str = "none"  # none / size / inv_size
    tau_adapt_floor: float = 0.3  # g_c 的下限（最不可靠类仍保留 τ·floor）
    verbose: bool = True


class M2:
    """M2 状态机：按（净化后的）类频算 CB 权重与 LA 先验。

    状态只有两个 `[C]` 向量，CPU 上算、用时搬到 device，开销可忽略。
    """

    def __init__(
        self,
        cfg: M2Config | None = None,
        clean_counts_fn: Optional[Callable[[], Optional[torch.Tensor]]] = None,
        noise_stats_fn: Optional[Callable[[], Optional[dict]]] = None,
    ):
        self.cfg = cfg or M2Config()
        self.clean_counts_fn = clean_counts_fn
        self.noise_stats_fn = noise_stats_fn
        self.ready = False
        self.w = None  # [C] CB 权重（已归一化）
        self.logprior = None  # [C] log π
        self.tau_c = None  # [C] v2：逐类 LA 强度（None = 用全局 cfg.tau）
        self._printed = False

    # ---------------- 初始化 / 刷新 ---------------- #
    def _ensure(self, ctx: dict) -> None:
        if self.ready:
            return
        self.c = int(ctx["num_classes"])
        self.raw_counts = torch.as_tensor(ctx["class_counts"]).clone().float().cpu()
        self.ready = True
        self.refresh(ctx)

    def _purified_counts(self) -> torch.Tensor:
        """类先验的计数估计（净化 + 可选 NCP 归位）。

        - 无 M1 / `purified=False` → 直接用 noisy 计数（= 复现原版 CB/LA）；
        - `prior_mode="count"` → 只数 M1 判干净的样本（旧行为）；
        - `prior_mode="ncp"` → 再加回「被判脏样本按其 **NCM 预测类**」的计数（一步逆向去污染）。
        任何来源缺失（M1 未就绪 / 维度不符）或某类计数 <1 时，一律退回 noisy 计数，
        避免 `log 0` 与除零。
        """
        raw = self.raw_counts
        if not self.cfg.purified:
            return raw

        cnt = None
        stats = None
        if self.noise_stats_fn is not None:
            try:
                stats = self.noise_stats_fn()
            except Exception:  # 兜底：M1 未就绪时不要打断训练
                stats = None
        if stats is not None:
            cnt = torch.as_tensor(stats["clean"]).float().cpu()
            rec = stats.get("recovered")
            if self.cfg.prior_mode == "ncp" and rec is not None:
                rec = torch.as_tensor(rec).float().cpu()
                if rec.numel() == cnt.numel():
                    cnt = cnt + float(self.cfg.ncp_alpha) * rec
        elif self.clean_counts_fn is not None:  # 兼容未传 noise_stats_fn 的旧调用
            try:
                got = self.clean_counts_fn()
            except Exception:
                got = None
            if got is not None:
                cnt = torch.as_tensor(got).float().cpu()

        if cnt is None or cnt.numel() != raw.numel():
            return raw
        return torch.where(cnt >= 1.0, cnt, raw)

    def _tau_scale(self, n: torch.Tensor) -> Optional[torch.Tensor]:
        """v2：逐类 LA 强度系数 `g_c ∈ [floor, 1]`（`τ_c = τ · g_c`）。

        以**估计的先验计数** `n_c`（NCP 之后）作为"可靠度"代理：样本越多、先验越可信。
        令 `u_c = (log n_c − log n_min)/(log n_max − log n_min) ∈ [0,1]`（对数刻度，避免 IF100
        下头尾相差~100× 时线性刻度把尾类全压成 0），再映射到 `[floor, 1]`：

        - `size`：`g = floor + (1−floor)·u` → 大类 τ 大（少收缩）；
        - `inv_size`：`g = floor + (1−floor)·(1−u)` → 小类 τ 大（尾部放开、头部收缩）。
        """
        mode = self.cfg.tau_adapt
        if mode == "none":
            return None
        floor = float(min(max(self.cfg.tau_adapt_floor, 0.0), 1.0))
        ln = torch.log(n.clamp_min(1.0))
        lo, hi = float(ln.min()), float(ln.max())
        if hi - lo < 1e-8:  # 类频无区分度（如 C 很小或均衡）→ 退化成全局 τ
            return None
        u = (ln - lo) / (hi - lo)
        if mode == "inv_size":
            u = 1.0 - u
        g = floor + (1.0 - floor) * u
        return g.clamp(0.0, 1.0)

    def refresh(self, ctx: dict | None = None) -> None:
        """重算 CB 权重与 LA 先验（M1 每轮更新干净判定后调用）。"""
        if not self.ready:
            return
        n = self._purified_counts().clamp_min(1.0)
        mode = self.cfg.mode

        if mode in ("cb", "both"):
            beta = float(self.cfg.beta)
            if beta <= 0:  # beta=0 → w≡1（等价不加权）
                w = torch.ones_like(n)
            else:
                # effective number: (1−β^n)/(1−β)；用 log1p/expm1 提高 β→1 时的数值稳定
                eff = -torch.expm1(n * torch.log(torch.tensor(beta))) / (1.0 - beta)
                w = 1.0 / eff.clamp_min(1e-8)
            # 归一化：保持 loss 的整体尺度，避免与 lr/wd 耦合
            self.w = (w / w.mean()).clamp_max(1e4)
        else:
            self.w = torch.ones_like(n)

        if mode in ("la", "both"):
            self.logprior = torch.log((n / n.sum()).clamp_min(1e-12))
        else:
            self.logprior = torch.zeros_like(n)

        # v2：逐类 LA 强度（tau_adapt=none 时为 None → logit_adjust 用全局 cfg.tau）
        self.tau_c = self._tau_scale(n) if mode in ("la", "both") else None

        if self.cfg.verbose and not self._printed:
            self._printed = True
            hooked = (self.cfg.purified and (self.noise_stats_fn is not None or self.clean_counts_fn is not None))
            src = ("净化" if self.cfg.prior_mode == "count" else f"净化+NCP(α={self.cfg.ncp_alpha})") if hooked else "原始"
            tau_desc = f"tau={self.cfg.tau}"
            if self.tau_c is not None:
                tau_desc = (
                    f"tau={self.cfg.tau} adapt={self.cfg.tau_adapt}(floor={self.cfg.tau_adapt_floor}) "
                    f"tau_c[min,max]=[{(self.cfg.tau * self.tau_c).min():.3f},{(self.cfg.tau * self.tau_c).max():.3f}]"
                )
            print(
                f"[M2] mode={mode} beta={self.cfg.beta} {tau_desc} drw={self.cfg.drw} "
                f"频率={src} | w[min,max]=[{self.w.min():.3f},{self.w.max():.3f}] "
                f"logprior[min,max]=[{self.logprior.min():.3f},{self.logprior.max():.3f}]",
                flush=True,
            )

    # ---------------- 钩子 ---------------- #
    def _active(self, ctx: dict) -> bool:
        if self.cfg.mode == "none":
            return False
        if self.cfg.drw and self.cfg.drw > 0:
            return int(ctx.get("epoch", 1)) >= int(self.cfg.drw)
        return True

    def loss_weight(self, ctx: dict) -> torch.Tensor:
        """M2a：逐样本 CB 权重 `w_{y_i}`。"""
        self._ensure(ctx)
        ones = torch.ones_like(ctx["losses"])
        if not self._active(ctx) or self.cfg.mode not in ("cb", "both"):
            return ones
        y = ctx["labels"].long()
        w = self.w.to(ones.device)
        return w[y.clamp(min=0, max=w.numel() - 1)].to(ones.dtype)

    def logit_adjust(self, logits: torch.Tensor, ctx: dict) -> torch.Tensor:
        """M2b：`logits += τ·log π`（对所有类加，softmax 里等价于 LA loss）。

        v2：`tau_adapt≠none` 时改用逐类强度 `τ_c = τ·g_c`（`g_c` 见 `_tau_scale`）。
        """
        self._ensure(ctx)
        if not self._active(ctx) or self.cfg.mode not in ("la", "both"):
            return logits
        lp = self.logprior.to(logits.device).unsqueeze(0)
        if self.tau_c is not None:
            scale = (float(self.cfg.tau) * self.tau_c).to(logits.device).unsqueeze(0)
        else:
            scale = float(self.cfg.tau)
        return logits + scale * lp

    def prepare_epoch(self, ctx: dict) -> None:
        """与 M1 组合时：M1 更新完干净判定后刷新净化频率。"""
        self._ensure(ctx)
        self.refresh(ctx)


# --------------------------------------------------------------------------- #
# 装配成 Hooks
# --------------------------------------------------------------------------- #
def build_m2_hooks(
    cfg: dict | None = None,
    clean_counts_fn: Optional[Callable[[], Optional[torch.Tensor]]] = None,
    noise_stats_fn: Optional[Callable[[], Optional[dict]]] = None,
    name: str = "m2",
):
    """把 M2 装成 `Hooks`（`--hooks m2`）。

    `cfg` 直接吃 `train.py` 的 `vars(args)`，只挑 `m2_` 前缀的字段。
    `noise_stats_fn` 仅在组合钩子（`m1_m2`，即 `--m2-prior-mode ncp`）里传。
    """
    from .hooks import Hooks  # 局部导入：避免与注册表工厂成环

    cfg = cfg or {}
    params = {
        k[3:]: v
        for k, v in cfg.items()
        if k.startswith("m2_") and k[3:] in M2Config.__dataclass_fields__
    }
    m2 = M2(M2Config(**params), clean_counts_fn=clean_counts_fn, noise_stats_fn=noise_stats_fn)
    hooks = Hooks(
        name=name,
        loss_weight=m2.loss_weight,
        logit_adjust=m2.logit_adjust,
        prepare_epoch=m2.prepare_epoch,
    )
    hooks._m2 = m2  # 组合钩子（m1_m2）要拿到 M2 实例；不进 dataclass 字段，避免污染默认值
    return hooks
