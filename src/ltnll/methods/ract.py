"""RACT：稀有度自适应头锚定（R-AHA）+ 置信度门控容错（C-GBANC）。

- R-AHA: L = λ·Σ_c w_c·(1−cos(W_c,T_c)), w_c=(π̂_c)^(−α)/Σ(π̂)^(−α)，π̂ 取净化类频；
  α>0 尾类权重大，α=0 退化为均匀 HA。SIRLA 采用此轴（ract_banc_weight=0）。
- C-GBANC: L = c·w·mean_i g_i·(1−p̂_ȳ)，门控 g_i 由 M1 的 anchor_ev 给出，噪声样本强容错；
  gate=none 退化为原 BANC。默认关闭。

两者仅在 warmup 后施加。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .hooks import Hooks

__all__ = ["RACT", "build_ract_hooks"]


class RACT:
    def __init__(self, cfg=None, name="ract"):
        cfg = cfg or {}
        self.name = name
        # R-AHA
        self.aha_lambda = float(cfg.get("ract_aha_lambda", 0.0))
        self.aha_alpha = float(cfg.get("ract_aha_alpha", 0.5))
        self.aha_wmin = float(cfg.get("ract_aha_wmin", 0.0))  # 头类权重下限（0=无下限，旧行为）
        # C-GBANC
        self.banc_c = float(cfg.get("ract_banc_c", 6.0))
        self.banc_w = float(cfg.get("ract_banc_weight", 0.2))
        self.banc_gate = str(cfg.get("ract_banc_gate", "soft"))  # soft | hard | none
        self.banc_tau = float(cfg.get("ract_banc_tau", 0.5))
        self.warmup_ratio = float(cfg.get("ract_warmup_ratio", 0.4))
        self._ready = False
        self._warned = False
        self._last = {}

    def prepare_epoch(self, ctx):
        epoch = int(ctx.get("epoch", 1)); epochs = int(ctx.get("epochs", 1))
        self._ready = epoch > max(0, int(round(self.warmup_ratio * max(1, epochs))))
        if self._ready and (self.aha_lambda > 0 or self.banc_w > 0):
            print(f"[RACT] epoch {epoch}｜AHA λ={self.aha_lambda:g} α={self.aha_alpha:g} "
                  f"| GBANC c={self.banc_c:g} w={self.banc_w:g} gate={self.banc_gate}", flush=True)

    def aux_loss(self, ctx):
        if not self._ready:
            return None
        total = None

        # ---------- R-AHA ----------
        if self.aha_lambda > 0:
            model = ctx.get("model")
            T = getattr(model, "_pala_T", None) if model is not None else None
            W = model.head.weight if model is not None and hasattr(model, "head") else None
            counts = ctx.get("class_counts")
            if T is not None and W is not None and counts is not None:
                Wn = F.normalize(W.float(), dim=-1)
                Tn = F.normalize(T.float(), dim=-1)
                per = 1.0 - (Wn * Tn).sum(1)  # [C]
                pi = counts.float().clamp_min(1.0)
                pi = pi / pi.sum()
                w = pi.pow(-self.aha_alpha)
                w = w / w.mean()  # 归一化：均值 1，保持与均匀 HA 可比量级
                if self.aha_wmin > 0:
                    # 头类权重下限：避免真长尾 uniform 下头类锚定被松绑过头（u60 many −6.58 的修法）
                    w = w.clamp_min(self.aha_wmin)
                    w = w / w.mean()
                v = self.aha_lambda * (w * per).mean()
                total = v if total is None else total + v
                self._last["raha"] = float(v.detach())
            elif not self._warned:
                print("[RACT·AHA] 跳过：需 _pala_T / head / class_counts", flush=True)
                self._warned = True

        # ---------- C-GBANC ----------
        if self.banc_w > 0:
            logits = ctx.get("logits_grad")
            y = ctx.get("labels")
            m1 = ctx.get("_m1")
            idx = ctx.get("index")
            if logits is not None and y is not None and m1 is not None and idx is not None:
                p = F.softmax(logits.float(), dim=1)
                onehot = F.one_hot(y.long(), p.shape[1]).to(p.dtype)
                nt = ((1.0 - onehot) * p).sum(1)  # 1 − p̂_ȳ
                ev = m1.anchor_ev[torch.as_tensor(idx).long()].to(nt.device).float()  # [B]
                if self.banc_gate == "none":
                    g = torch.ones_like(nt)
                elif self.banc_gate == "hard":
                    clean = m1.clean[torch.as_tensor(idx).long()].to(nt.device)
                    g = (~clean).float()
                else:  # soft：按 batch 内 ev 的 z-score 过 sigmoid，再缩放使均值≈1
                    mu, sd = ev.mean(), ev.std().clamp_min(1e-6)
                    z = torch.sigmoid((ev - mu) / max(self.banc_tau * sd.item(), 1e-6))
                    g = z / z.mean().clamp_min(1e-6)
                v = self.banc_c * self.banc_w * (g * nt).mean()
                total = v if total is None else total + v
                self._last["cgbanc"] = float(v.detach())

        return total


def build_ract_hooks(cfg=None, name="ract") -> Hooks:
    ract = RACT(cfg, name=name)
    h = Hooks(name=name, aux_loss=ract.aux_loss, prepare_epoch=ract.prepare_epoch)
    h._ract = ract
    return h
