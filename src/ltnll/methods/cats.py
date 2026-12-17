"""cats.py —— CATS：跨模态成因归因（Cross-modal Attribution for Low-confidence Samples）。

论文线**门槛2（差异化处方必要性）**的候选主方法。核心思想：把 M1 的**二分**判噪
（净 / 噪）细化为**三成因归因**，并据此给**差异化处方**（而不是对所有可疑样本用同一个动作）：

| 成因 | 判据（在可疑集 S 内） | 处方 |
|------|----------------------|------|
| ① 频率性困难（干净尾类） | CLIP 文本 top-1 == 给定标签 y | **保留**（hard label，权重 1，不降权） |
| ② 标签污染 | CLIP 文本 top-1 != y **且** 文本置信 ≥ `text_thresh` | **改标签**（one-hot 文本预测，权重 1） |
| ③ 固有歧义 | 其余（文本自己也不确定） | **软标签 + 降权**（softmax 视觉分布，权重 `soft_weight`） |

共享检测前端（**所有臂逐字相同**）：先用视觉置信圈可疑集
`S = {conf_vis < vis_thresh}`，再在 S 内用「视觉低置信 × CLIP zero-shot 文本置信」判成因。
**臂之间的唯一变量 = 成因→动作的映射**（`mode`），见 `build_cats_hooks`。

设计与判据出处：[`prd/paper/23-a-tier-upgrade-plan.md`](../../../../prd/paper/23-a-tier-upgrade-plan.md) §3 门槛2。

⛔ 本文件为**新增**（不动正在跑 / 被 import 的 `hooks.py`、`m1.py`、`train.py`）。
接入方式：`tools/run_cats.py` 在运行期把本模块的 `REGISTRY_ENTRIES` 合并进
`methods.hooks.REGISTRY`（`get_hooks` 调用时才读全局字典 ⇒ monkeypatch 可行），
这样无需改动 hooks.py。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..data.names_meta import checked_names_meta, read_class_names

__all__ = [
    "CatsConfig",
    "CATS",
    "build_cats_hooks",
    "configure_from_env",
    "REGISTRY_ENTRIES",
]

# 动作码（全臂统一编码）
A_KEEP = 0     # 保留：原 hard label，权重 1
A_RELABEL = 1  # 改标签：one-hot 文本预测，权重 1
A_SOFT = 2     # 软化：视觉 softmax 软标签，权重 soft_weight
A_DROP = 3     # 丢弃：权重 0

_DEFAULT_NAMES_META = "/root/datasets/cifar/cifar-100-python/meta"
_DEFAULT_PROMPT = "a photo of a {}."


@dataclass
class CatsConfig:
    """CATS 全部超参。阈值默认**全局固定**（不逐类自适应）——全臂共享同一前端 ⇒ 不影响消融隔离性。"""

    vis_thresh: float = 0.5   # 视觉置信阈值：conf_vis < 此值 ⇒ 进可疑集 S
    text_thresh: float = 0.5  # 文本置信阈值：S 内 ② 需 zs_conf ≥ 此值（否则归 ③）
    soft_weight: float = 0.5  # ③ 软化动作的样本权重（①② 与 keep 恒为 1）
    warmup_ratio: float = 0.4  # 同 M1：warmup 前不动（全 keep）
    names_meta: str = _DEFAULT_NAMES_META
    prompt: str = _DEFAULT_PROMPT
    verbose: bool = True


# 环境变量覆盖（供 run_cats.py 从 env 注入；避免污染 run.json 的 argv）
_CFG_OVERRIDES: dict = {}


def configure_from_env() -> None:
    """从环境变量读取 CATS 超参覆盖（未设的保持默认）。"""
    global _CFG_OVERRIDES
    ov: dict = {}
    _float_envs = {
        "CATS_VIS_THRESH": "vis_thresh",
        "CATS_TEXT_THRESH": "text_thresh",
        "CATS_SOFT_WEIGHT": "soft_weight",
        "CATS_WARMUP_RATIO": "warmup_ratio",
    }
    for env, key in _float_envs.items():
        v = os.environ.get(env)
        if v not in (None, ""):
            ov[key] = float(v)
    for env, key in {"CATS_NAMES_META": "names_meta", "CATS_PROMPT": "prompt"}.items():
        v = os.environ.get(env)
        if v:
            ov[key] = v
    _CFG_OVERRIDES = ov


def load_class_names(meta_path: str, num_classes: int, *, manifest: str | None = None) -> list[str]:
    """统一走 names_meta resolver；meta 类数不符时按 manifest/类数自动纠正并提示。

    保留原函数签名（多一个可选 manifest），旧调用方零改动；类数不符不再是训练中途崩溃。
    """
    path = checked_names_meta(meta_path, num_classes, manifest=manifest)
    names = read_class_names(path)
    if len(names) != int(num_classes):
        raise RuntimeError(f"类名数 {len(names)} != num_classes {num_classes}（{path}）")
    return names


class CATS:
    """CATS 状态机：每轮扫一遍训练集 → 共享前端圈可疑集 → 三成因归因 → 按 `mode` 映射到动作码。

    per-sample 状态（动作码 / 软标签）放 **CPU**，与 M1 相同理由（不与 GPU batch 抢显存）。
    """

    def __init__(self, cfg: CatsConfig, mode: str, backbone: str, seed: int = 0):
        self.cfg = cfg
        self.mode = mode
        self.backbone = backbone
        self.seed = int(seed)
        self.ready = False

    # ---------------- 初始化 ---------------- #
    def _ensure(self, ctx: dict) -> None:
        if self.ready:
            return
        n = int(ctx["num_samples"])
        c = int(ctx["num_classes"])
        self.n, self.c = n, c
        self.action = torch.zeros(n, dtype=torch.long)  # 动作码，默认 keep
        self.soft = torch.zeros(n, c)  # ③ 用的视觉软标签（CPU）
        self.zs_pred = torch.zeros(n, dtype=torch.long)  # CLIP 文本 top-1（供 relabel 用）

        # 文本侧：类名 → CLIP 文本嵌入（一次性，之后删除 clip 模型释放显存）
        names = load_class_names(self.cfg.names_meta, c)
        from clip import clip as clipmod

        from ..models.backbone import load_clip

        device = ctx["device"]
        clip_model, _ = load_clip(self.backbone, device=device)
        clip_model.eval()
        prompts = [self.cfg.prompt.format(nm.replace("_", " ")) for nm in names]
        tokens = clipmod.tokenize(prompts, truncate=True).to(device)
        with torch.no_grad():
            tf = clip_model.encode_text(tokens).float()
            tf = F.normalize(tf, dim=-1)
            self.logit_scale = float(clip_model.logit_scale.exp())
        self.text_feat = tf.cpu()
        del clip_model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        if self.cfg.verbose:
            print(
                f"[CATS] 文本嵌入就绪：{c} 条 prompt｜prompt='{self.cfg.prompt}'"
                f"｜logit_scale={self.logit_scale:.1f}｜mode={self.mode}",
                flush=True,
            )
        self.ready = True

    # ---------------- 每轮入口 ---------------- #
    @torch.no_grad()
    def prepare_epoch(self, ctx: dict) -> None:
        self._ensure(ctx)
        epoch = int(ctx.get("epoch", 1))
        epochs = int(ctx.get("epochs", 1))
        warmup = max(1, int(round(self.cfg.warmup_ratio * max(1, epochs))))

        # warmup 前：全 keep（与 M1 同节奏；保证前端统计可比）
        if epoch <= warmup:
            self.action.zero_()
            if self.cfg.verbose:
                print(f"[CATS] epoch {epoch}｜warmup（≤{warmup}）→ 全 keep", flush=True)
            return

        self._attribute_and_route(ctx)

        if self.cfg.verbose:
            a = self.action
            print(
                f"[CATS] epoch {epoch}｜可疑 {int((a > 0).sum())} 条"
                f"｜keep {int((a == A_KEEP).sum())}｜relabel {int((a == A_RELABEL).sum())}"
                f"｜soft {int((a == A_SOFT).sum())}｜drop {int((a == A_DROP).sum())}"
                f"｜mode={self.mode}",
                flush=True,
            )

    # ---------------- 共享前端 + 归因 + 动作映射 ---------------- #
    @torch.no_grad()
    def _attribute_and_route(self, ctx: dict) -> None:
        from .hooks import scan_forward

        epoch = int(ctx.get("epoch", 1))
        cache = scan_forward(ctx)
        index, label = cache["index"], cache["label"]
        logits, feat = cache["logits"], cache["feat"]
        self.action.zero_()
        if index.numel() == 0:
            return

        # ① 视觉置信（对**给定标签**的 softmax 概率）→ 圈可疑集 S
        conf_vis = F.softmax(logits, dim=1).gather(1, label.view(-1, 1)).squeeze(1)
        suspicious = conf_vis < self.cfg.vis_thresh

        # ② 跨模态文本预测（zero-shot）：feat 与 text_feat 同为 L2 归一化 CLIP 投影空间
        zs = feat @ self.text_feat.t() * self.logit_scale
        zs_pred_all = zs.argmax(1)
        zs_conf_all = F.softmax(zs, dim=1).max(1).values

        # 成因码（全臂共享）：① keep / ② relabel / ③ soft
        cause = torch.full_like(label, A_KEEP)
        text_confirms = zs_pred_all == label  # 文本确认标签 → 频率性困难
        text_confident = zs_conf_all >= self.cfg.text_thresh  # 文本有把握但指别的类 → 标签污染
        c_label = suspicious & (~text_confirms) & text_confident
        c_ambig = suspicious & (~text_confirms) & (~text_confident)
        cause[c_label] = A_RELABEL
        cause[c_ambig] = A_SOFT
        # (①: suspicious & text_confirms 保持 A_KEEP；非可疑样本也恒保持 A_KEEP)

        # 按 mode 映射到动作
        act = cause.clone()
        if self.mode == "full":
            pass  # 逐成因差异化：① keep / ② relabel / ③ soft
        elif self.mode == "labelonly":
            act[suspicious] = A_RELABEL  # S 内统一改标签
        elif self.mode == "softonly":
            act[suspicious] = A_SOFT  # S 内统一软化
        elif self.mode == "drop":
            act[suspicious] = A_DROP  # S 内统一丢弃
        elif self.mode == "random":
            # 路由消融：在 S 内**置换成因标签**（精确保留 ①②③ 计数，销毁「样本↔动作」对应）
            s_idx = torch.nonzero(suspicious, as_tuple=False).squeeze(1)
            if s_idx.numel() > 1:
                g = torch.Generator().manual_seed(self.seed * 100003 + epoch)
                perm = torch.randperm(s_idx.numel(), generator=g)
                act[s_idx] = cause[s_idx][perm]
        else:
            raise ValueError(f"未知 CATS mode: {self.mode}")

        self.action[index] = act
        self.soft[index] = F.softmax(logits, dim=1)
        self.zs_pred[index] = zs_pred_all

    # ---------------- 钩子：sample_selection / target ---------------- #
    def sample_selection(self, ctx: dict) -> torch.Tensor:
        """逐样本权重：drop → 0；soft → soft_weight；其余 → 1。"""
        w = torch.ones_like(ctx["losses"])
        if not self.ready:
            return w
        a = self.action[ctx["index"]].to(w.device)
        w = torch.where(a == A_DROP, torch.zeros_like(w), w)
        w = torch.where(a == A_SOFT, torch.full_like(w, self.cfg.soft_weight), w)
        return w

    def target(self, ctx: dict):
        """relabel → one-hot(文本预测)；soft → 视觉软分布；keep/drop → 原 hard（None=快路径）。"""
        if not self.ready:
            return None
        idx = ctx["index"]
        a = self.action[idx]
        use = (a == A_RELABEL) | (a == A_SOFT)
        if not bool(use.any()):
            return None
        y = ctx["labels"]
        dev = y.device
        base = F.one_hot(y, self.c).float()
        rel = a == A_RELABEL
        if bool(rel.any()):
            rp = self.zs_pred[idx].to(dev)
            base[rel.to(dev)] = F.one_hot(rp[rel.to(dev)], self.c).float()
        sm = a == A_SOFT
        if bool(sm.any()):
            base[sm.to(dev)] = self.soft[idx][sm].to(dev)
        return base


# --------------------------------------------------------------------------- #
# 装配成 Hooks + 注册表条目
# --------------------------------------------------------------------------- #
def build_cats_hooks(cfg: dict | None = None, mode: str = "full", name: str = ""):
    """把 CATS 装成 `Hooks`。`cfg` = `train.py` 的 `vars(args)`（取 `backbone`/`seed`）。"""
    from .hooks import Hooks

    cfg = cfg or {}
    params = dict(_CFG_OVERRIDES)
    cats_cfg = CatsConfig(**params)
    cats = CATS(
        cats_cfg,
        mode=mode,
        backbone=str(cfg.get("backbone", "ViT-B/16")),
        seed=int(cfg.get("seed", 0)),
    )
    hooks = Hooks(
        name=name or f"cats_{mode}",
        sample_selection=cats.sample_selection,
        target=cats.target,
        prepare_epoch=cats.prepare_epoch,
    )
    hooks._cats = cats  # 便于事后取状态（诊断用）
    return hooks


REGISTRY_ENTRIES = {
    "cats_full": lambda cfg=None: build_cats_hooks(cfg, mode="full", name="cats_full"),
    "cats_labelonly": lambda cfg=None: build_cats_hooks(cfg, mode="labelonly", name="cats_labelonly"),
    "cats_softonly": lambda cfg=None: build_cats_hooks(cfg, mode="softonly", name="cats_softonly"),
    "cats_drop": lambda cfg=None: build_cats_hooks(cfg, mode="drop", name="cats_drop"),
    "cats_random": lambda cfg=None: build_cats_hooks(cfg, mode="random", name="cats_random"),
}
