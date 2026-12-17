"""M1: label refurbishment — per-class GMM noise detection on image--text
similarity, plus soft target refurbishment (RoLT-style) for flagged samples.

Hooks used: prepare_epoch (one scan per epoch), target (soft labels),
sample_selection (identity; no samples are dropped).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

__all__ = ["M1Config", "M1", "fit_gmm_1d", "build_m1_hooks"]


@dataclass
class M1Config:
    warmup_ratio: float = 0.4
    verbose: bool = True
    use_gmm: bool = True
    min_gmm: int = 20  # classes with n_k < min_gmm skip GMM (tail protection)
    evidence: str = "proto"  # proto / loss / anchor
    em_iters: int = 30
    var_floor: float = 1e-4
    # soft-target weights over [ERM, NCM, observed label]; remainder split over other classes
    prior_erm: float = 0.0
    prior_ncm: float = 0.6
    prior_label: float = 0.2
    tail_policy: str = "keep"  # keep / noisy
    temp_alpha: float = 0.9  # temporal ensembling momentum
    relabel: bool = True
    # target source for flagged samples
    target_source: str = "rolt"  # rolt / text
    text_beta: float = 1.0
    text_tau: float = 1.0
    # NDAD: direction-aware noise detection (off by default)
    dir: bool = False
    dir_alpha: float = 0.0
    dir_eval: bool = False


# --- 1D two-component GMM (RoLT) ---
def _normal_pdf(d: torch.Tensor, mu: float, sigma: float) -> torch.Tensor:
    return torch.exp(-0.5 * ((d - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def fit_gmm_1d_params(d: torch.Tensor, iters: int = 30, var_floor: float = 1e-4):
    """Fit a 1D two-component GMM to distances d; return (m1,s1,m2,s2), m1<m2, or None."""
    d = d.detach().float()
    if d.numel() < 5:
        return None
    lo, hi = float(d.min()), float(d.max())
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi - lo < 1e-8:
        return None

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

    if m2 < m1:
        m1, m2, s1, s2 = m2, m1, s2, s1
    return m1, s1, m2, s2


def fit_gmm_1d(d: torch.Tensor, iters: int = 30, var_floor: float = 1e-4):
    """Return a bool mask marking the near component (clean), or None on failure."""
    prm = fit_gmm_1d_params(d, iters=iters, var_floor=var_floor)
    if prm is None:
        return None
    m1, s1, m2, s2 = prm
    d = d.detach().float()
    return _normal_pdf(d, m1, s1) > _normal_pdf(d, m2, s2)


# --- M1 state machine ---
class M1:
    """Per-epoch scan -> prototypes/momentum logits -> GMM detection -> soft targets.
    All per-sample state lives on CPU.
    """

    def __init__(self, cfg: M1Config | None = None):
        self.cfg = cfg or M1Config()
        self.ready = False

    def _ensure(self, ctx: dict) -> None:
        if self.ready:
            return
        n, c = int(ctx["num_samples"]), int(ctx["num_classes"])
        self.n, self.c = n, c
        self.labels = torch.full((n,), -1, dtype=torch.long)
        self.dist = torch.zeros(n)
        self.loss_ev = torch.zeros(n)
        self.anchor_ev = torch.zeros(n)
        self.q_erm = torch.zeros(n, c)
        self.q_ncm = torch.zeros(n, c)
        self.clean = torch.ones(n, dtype=torch.bool)
        self.soft = torch.zeros(n, c)
        self.text_target = torch.zeros(n, c)
        self.use_soft = torch.zeros(n, dtype=torch.bool)
        self.seen = torch.zeros(n, dtype=torch.bool)
        self.proto = None
        self._log_counts = torch.zeros(c)
        self.dim = 0
        self.ready = True

    def _ev(self) -> torch.Tensor:
        if self.cfg.evidence == "loss":
            return self.loss_ev
        if self.cfg.evidence == "anchor":
            return self.anchor_ev
        return self.dist

    def _anchor_T(self, ctx: dict) -> torch.Tensor:
        """L2-normalized text prototypes T [C, d] on CPU, cached lazily."""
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

    def prepare_epoch(self, ctx: dict) -> None:
        self._ensure(ctx)
        epoch, epochs = int(ctx.get("epoch", 1)), int(ctx.get("epochs", 1))
        warmup = max(1, int(round(self.cfg.warmup_ratio * max(1, epochs))))
        self.warmup = warmup

        self._scan(ctx)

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

    @torch.no_grad()
    def _scan(self, ctx: dict) -> None:
        """No-grad scan: distance to old prototypes, momentum logits, refined prototypes."""
        from .hooks import scan_forward

        cache = scan_forward(ctx)
        index_all, label_all = cache["index"], cache["label"]
        logits_all, feat_all = cache["logits"], cache["feat"]
        if index_all.numel() == 0:
            return

        self.dim = int(feat_all.shape[1])
        c, dim = self.c, self.dim
        a = self.cfg.temp_alpha
        proto = self.proto
        need_T = (self.cfg.evidence == "anchor" or self.cfg.target_source == "text")
        T_anc = self._anchor_T(ctx) if need_T else None

        sum_all = torch.zeros(c, dim)
        cnt_all = torch.zeros(c)
        sum_clean = torch.zeros(c, dim)
        cnt_clean = torch.zeros(c)

        chunk = 4096
        for s in range(0, index_all.numel(), chunk):
            e = min(s + chunk, index_all.numel())
            idx = index_all[s:e]
            y = label_all[s:e]
            feat = feat_all[s:e]
            logits = logits_all[s:e]

            self.labels[idx] = y

            if proto is not None:
                proto_y = proto[y]
                self.dist[idx] = (proto_y - feat).pow(2).sum(1)
                ncm = 2.0 * (feat @ proto.T) - 2.0
            else:
                ncm = None
            if self.cfg.evidence == "loss":
                self.loss_ev[idx] = F.cross_entropy(logits, y, reduction="none")
            elif T_anc is not None:
                self.anchor_ev[idx] = 1.0 - (feat * T_anc[y]).sum(1)

            if self.cfg.target_source == "text":
                f = F.normalize(feat, dim=-1)
                sim = f @ T_anc.t()
                self.text_target[idx] = F.softmax(
                    sim * (float(self.cfg.text_beta) / max(float(self.cfg.text_tau), 1e-6)),
                    dim=1,
                )

            unseen = (~self.seen[idx]).unsqueeze(1)
            self.q_erm[idx] = torch.where(unseen, logits, a * self.q_erm[idx] + (1 - a) * logits)
            if ncm is not None:
                self.q_ncm[idx] = torch.where(unseen, ncm, a * self.q_ncm[idx] + (1 - a) * ncm)

            self.seen[idx] = True

            sum_all.index_add_(0, y, feat)
            cnt_all.index_add_(0, y, torch.ones_like(y, dtype=cnt_all.dtype))
            cl = self.clean[idx]
            if bool(cl.any()):
                sum_clean.index_add_(0, y[cl], feat[cl])
                cnt_clean.index_add_(0, y[cl], torch.ones_like(y[cl], dtype=cnt_clean.dtype))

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
        q = self.q_ncm.softmax(1)
        y = self.labels.clamp(min=0)
        qy = q.gather(1, y.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0 - 1e-6)
        ny = counts.to(qy.dtype)[y].clamp(min=1.0)
        return torch.log(ny) + torch.log1p(-qy) - torch.log(qy)

    def _detect_and_relabel(self, ctx: dict) -> None:
        counts = torch.as_tensor(ctx["class_counts"]).cpu().long()
        self._log_counts = torch.log(counts.clamp(min=1).float())
        clean = torch.ones(self.n, dtype=torch.bool)
        n_small = 0

        for k in range(self.c):
            nk = int(counts[k]) if k < counts.numel() else 0
            sel = self.labels == k
            if int(sel.sum()) == 0:
                continue
            if nk < self.cfg.min_gmm:
                if self.cfg.tail_policy == "noisy":
                    clean[sel] = False
                n_small += 1
                continue
            mask = fit_gmm_1d(self._ev()[sel], iters=self.cfg.em_iters, var_floor=self.cfg.var_floor)
            if mask is None:
                continue
            clean[sel] = mask

        if self.cfg.dir:
            lr = self._direction_lr(counts)
            ev = counts[self.labels.clamp(min=0)] >= self.cfg.min_gmm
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
        """G = {ERM, NCM, observed label}; weights prior_erm/ncm/label, remainder split."""
        noisy = ~self.clean
        self.use_soft.fill_(False)
        if not bool(noisy.any()):
            return

        idx = noisy.nonzero(as_tuple=True)[0]
        c = self.c

        if self.cfg.target_source == "text":
            self.soft[idx] = self.text_target[idx]
            self.use_soft[idx] = True
            return

        y_erm = self.q_erm[idx].argmax(1)
        if self.cfg.dir:
            y_ncm = (self.q_ncm[idx] - self._log_counts.unsqueeze(0)).argmax(1)
        else:
            y_ncm = self.q_ncm[idx].argmax(1)
        y_lab = self.labels[idx].clamp(min=0)
        guesses = torch.stack([y_erm, y_ncm, y_lab], dim=1)

        priors = torch.tensor(
            [self.cfg.prior_erm, self.cfg.prior_ncm, self.cfg.prior_label], dtype=torch.float32
        ).expand(guesses.shape[0], 3)

        t = torch.zeros(idx.numel(), c).scatter_add_(1, guesses, priors)
        in_g = torch.zeros(idx.numel(), c).scatter_(1, guesses, 1.0).bool()
        n_g = in_g.sum(1, keepdim=True).clamp(max=c - 1)
        rest = (1.0 - float(priors[0].sum())) / (c - n_g)
        t = t + (~in_g) * rest

        self.soft[idx] = t
        self.use_soft[idx] = True

    def sample_selection(self, ctx: dict) -> torch.Tensor:
        return torch.ones_like(ctx["losses"])

    def target(self, ctx: dict):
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


def build_m1_hooks(cfg: dict | None = None, use_gmm: bool = True, name: str = ""):
    """Assemble M1 into Hooks; `cfg` = train.py vars(args), picks m1_ fields."""
    from .hooks import Hooks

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
    hooks._m1 = m1
    return hooks
