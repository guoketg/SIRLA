"""M2: long-tail robust classification via class-balanced weighting (CB) and
logit adjustment (LA), both driven by the (purified) training class frequency.

Key idea of SIRLA: the frequency LA uses is purified by M1's clean/noisy split
via ``noise_stats_fn`` (clean observed labels + NCM recovery of noisy samples).
Hooks used: loss_weight (CB) and logit_adjust (LA).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch

__all__ = ["M2Config", "M2", "build_m2_hooks"]


@dataclass
class M2Config:
    mode: str = "both"  # none / cb / la / both
    beta: float = 0.999  # effective-number coefficient for CB
    tau: float = 1.0  # LA strength
    drw: int = 0  # deferred re-weighting start epoch (0 = from start)
    purified: bool = True  # use purified (True) or noisy (False) class frequency
    prior_mode: str = "count"  # count / ncp
    ncp_alpha: float = 1.0  # NCM-recovery strength; 0 reduces to count
    tau_adapt: str = "none"  # none / size / inv_size
    tau_adapt_floor: float = 0.3
    verbose: bool = True


class M2:
    """State machine computing CB weights and LA log-prior from purified counts."""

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
        self.w = None
        self.logprior = None
        self.tau_c = None
        self._printed = False

    def _ensure(self, ctx: dict) -> None:
        if self.ready:
            return
        self.c = int(ctx["num_classes"])
        self.raw_counts = torch.as_tensor(ctx["class_counts"]).clone().float().cpu()
        self.ready = True
        self.refresh(ctx)

    def _purified_counts(self) -> torch.Tensor:
        """Clean observed counts (+ NCM recovery of flagged samples under ncp)."""
        raw = self.raw_counts
        if not self.cfg.purified:
            return raw

        cnt = None
        stats = None
        if self.noise_stats_fn is not None:
            try:
                stats = self.noise_stats_fn()
            except Exception:
                stats = None
        if stats is not None:
            cnt = torch.as_tensor(stats["clean"]).float().cpu()
            rec = stats.get("recovered")
            if self.cfg.prior_mode == "ncp" and rec is not None:
                rec = torch.as_tensor(rec).float().cpu()
                if rec.numel() == cnt.numel():
                    cnt = cnt + float(self.cfg.ncp_alpha) * rec
        elif self.clean_counts_fn is not None:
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
        """Per-class LA strength multiplier g_c in [floor, 1], or None."""
        mode = self.cfg.tau_adapt
        if mode == "none":
            return None
        floor = float(min(max(self.cfg.tau_adapt_floor, 0.0), 1.0))
        ln = torch.log(n.clamp_min(1.0))
        lo, hi = float(ln.min()), float(ln.max())
        if hi - lo < 1e-8:
            return None
        u = (ln - lo) / (hi - lo)
        if mode == "inv_size":
            u = 1.0 - u
        g = floor + (1.0 - floor) * u
        return g.clamp(0.0, 1.0)

    def refresh(self, ctx: dict | None = None) -> None:
        """Recompute CB weights and LA log-prior (called after M1 updates each epoch)."""
        if not self.ready:
            return
        n = self._purified_counts().clamp_min(1.0)
        mode = self.cfg.mode

        if mode in ("cb", "both"):
            beta = float(self.cfg.beta)
            if beta <= 0:
                w = torch.ones_like(n)
            else:
                eff = -torch.expm1(n * torch.log(torch.tensor(beta))) / (1.0 - beta)
                w = 1.0 / eff.clamp_min(1e-8)
            self.w = (w / w.mean()).clamp_max(1e4)
        else:
            self.w = torch.ones_like(n)

        if mode in ("la", "both"):
            self.logprior = torch.log((n / n.sum()).clamp_min(1e-12))
        else:
            self.logprior = torch.zeros_like(n)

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

    def _active(self, ctx: dict) -> bool:
        if self.cfg.mode == "none":
            return False
        if self.cfg.drw and self.cfg.drw > 0:
            return int(ctx.get("epoch", 1)) >= int(self.cfg.drw)
        return True

    def loss_weight(self, ctx: dict) -> torch.Tensor:
        self._ensure(ctx)
        ones = torch.ones_like(ctx["losses"])
        if not self._active(ctx) or self.cfg.mode not in ("cb", "both"):
            return ones
        y = ctx["labels"].long()
        w = self.w.to(ones.device)
        return w[y.clamp(min=0, max=w.numel() - 1)].to(ones.dtype)

    def logit_adjust(self, logits: torch.Tensor, ctx: dict) -> torch.Tensor:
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
        self._ensure(ctx)
        self.refresh(ctx)


def build_m2_hooks(
    cfg: dict | None = None,
    clean_counts_fn: Optional[Callable[[], Optional[torch.Tensor]]] = None,
    noise_stats_fn: Optional[Callable[[], Optional[dict]]] = None,
    name: str = "m2",
):
    """Assemble M2 into Hooks; `cfg` = train.py vars(args), picks m2_ fields."""
    from .hooks import Hooks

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
    hooks._m2 = m2
    return hooks
