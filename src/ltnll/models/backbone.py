"""backbone.py —— CLIP 视觉骨干加载（论文线，G3 前置；G1 的 joint 噪声也复用）。

⚠️ **本地 `clip/` 是 NLPrompt / CoOp 的 fork，官方 `clip.load()` 已失效**：
`clip.model.build_model(state_dict, design_details)` 多了一个必填参数，
而 `clip.clip.load()` 仍在按老签名调用，会抛
`TypeError: build_model() missing 1 required positional argument: 'design_details'`。
正确写法见 `src/contest_clip.py::load_clip_to_cpu`：手动读 state_dict → `build_model` → `_transform`。
本模块把它封装成论文线唯一入口，**不要再去调 `clip.load()`**。

本模块默认只返回**图像编码器**（需要文本分支时另用 `load_clip`）。
text encoder、token_embedding 在返回前被显式删除 —— 物理上保证
"论文主方法不可能用到类别名"，而不是靠自觉。

骨干决策 D2：论文用 **CLIP ViT-B/16**（ViT-B/32 线用 ViT-B/32，两者 checkpoint 不互通）。
"""

from __future__ import annotations

from pathlib import Path
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

DESIGN_DETAILS_DEFAULT = {
    "trainer": "NLPrompt",
    "vision_depth": 0,
    "language_depth": 0,
    "vision_ctx": 0,
    "language_ctx": 0,
}


class CLIPImageEncoder(nn.Module):
    """只保留 CLIP 的视觉分支。

    `forward` 返回**未归一化**的视觉特征（形状 `[B, D]`）；
    需要度量相似度时请自行 L2 归一化。
    """

    def __init__(self, clip_model: nn.Module):
        super().__init__()
        self.visual = clip_model.visual
        self.dtype = getattr(clip_model, "dtype", torch.float32)
        self.feature_dim = int(self.visual.output_dim) if hasattr(self.visual, "output_dim") else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向。**不加** `@torch.no_grad()`：微调需要回传梯度。

        （初版写了 no_grad，只适用于 G1 抽特征；G3 训练必须去掉。）
        """
        return self.visual(x.type(self.dtype)).float()


# 只有文本分支才有的属性（注意：视觉分支里也有 `transformer`，不能拿它判断）
TEXT_ONLY_ATTRS = ("token_embedding", "text_projection", "ln_final", "encode_text")


def assert_no_text_branch(model: nn.Module) -> None:
    """断言模型里**没有** CLIP 文本分支 —— 图像专用配置的兜底检查。

    G3 训练骨架在建模型后调用一次；一旦有人偷偷把 text encoder 接回来，
    训练会当场失败，而不是"跑完了才发现用了类名"。
    """
    hits = [n for n, _ in model.named_modules() if n.split(".")[-1] in TEXT_ONLY_ATTRS]
    hits += [a for a in TEXT_ONLY_ATTRS if hasattr(model, a)]
    if hits:
        raise AssertionError(f"检测到 CLIP 文本分支（图像专用配置违规）：{sorted(set(hits))}")


def resolve_weight_path(backbone: str) -> str:
    """把骨干名解析为本地权重路径；缺失则下载到 `~/.cache/clip`。"""
    from clip import clip as clipmod

    url_or_path = clipmod._MODELS.get(backbone, backbone)
    if url_or_path.startswith("http"):
        return clipmod._download(url_or_path)
    if not Path(url_or_path).is_file():
        raise FileNotFoundError(f"CLIP 权重不存在: {url_or_path}")
    return url_or_path


def load_clip(
    backbone: str = "ViT-B/16",
    device: str | None = None,
    design_details: dict | None = None,
):
    """加载完整 CLIP 模型（含 text 分支），返回 `(model, preprocess)`。

    仅在你**明确需要 text 分支**时调用（例如做 E8 类名退化的对照变体）。
    论文主方法请一律用 `load_image_encoder`。
    """
    from clip import clip as clipmod

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_path = resolve_weight_path(backbone)

    try:
        jit_model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = jit_model.state_dict()
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu", weights_only=False)

    model = clipmod.build_model(state_dict, design_details or DESIGN_DETAILS_DEFAULT)
    model = model.to(device)
    if str(device) == "cpu":
        model.float()
    return model, clipmod._transform(model.visual.input_resolution)


def load_image_encoder(
    backbone: str = "ViT-B/16",
    device: str | None = None,
    design_details: dict | None = None,
):
    """加载**只含视觉分支**的 CLIP 编码器，返回 `(encoder, preprocess)`。

    text 分支在返回前被删除，因此"图像专用"是**结构性保证**而非约定。
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # **E13 骨干对照**：LTNLL 主流（RoLT/HAR/DULL/RCAL）全是 ResNet 家族从头训。
    # 这里返回兼容接口的 ResNet（feature_dim + forward→[B,D]），preprocess 用不到故返回 None。
    if str(backbone).lower().startswith("resnet"):
        from .resnet import build_resnet_cifar
        return build_resnet_cifar(backbone, device=device), None

    model, preprocess = load_clip(backbone, device=device, design_details=design_details)

    encoder = CLIPImageEncoder(model).to(device).eval()

    # 物理删除文本分支：任何试图用文本的代码都会立刻 AttributeError
    for attr in ("transformer", "token_embedding", "text_projection", "positional_embedding"):
        if hasattr(model, attr):
            try:
                delattr(model, attr)
            except AttributeError:
                pass
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return encoder, preprocess


# ============================================================================
# prd/vit.md §一 ViT 结构魔改：零初始化门控并联支路
#
# 三原则（§三）：
#   1. 支路只有「门控=0」一处零初始化；输出投影若零初始化则**不再叠加门控**
#      （双零死锁：g=0 且 W=0 ⇒ dL/dg=W·c=0、dL/dW∝g=0，整轮训不动）。
#   2. 只并联不替换：原全局注意力的权重与计算路径逐位不动。
#   3. 支路内部非零初始化（复用预训练 QKV / 随机初始化 MHA），保证
#      step0 的 dL/dg ≠ 0，门控先动、内层随后解锁。
#   附：AMP 下 `(g*支路)` 可能被提升为 fp32，加回残差流前必须 `.to(x.dtype)`，
#   否则残差流类型改变、与基线在后续 op 上舍入分歧（破坏 step0 逐位恒等）。
# ============================================================================

_VIT_MODS = ("none", "winattn_r", "zap", "mlpagg", "lastvit")


def _sdpa_fp32(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """单头缩放点积注意力；softmax 在 fp32 下计算（防 bf16 溢出），返回 `q.dtype`。"""
    d = q.shape[-1]
    att = torch.softmax((q.float() @ k.float().transpose(-2, -1)) * (d**-0.5), dim=-1)
    return (att @ v.float()).to(q.dtype)


def _window_attn_reuse_qkv(attn: nn.MultiheadAttention, h: torch.Tensor) -> torch.Tensor:
    """窗口注意力支路：复用该块**预训练** in_proj/out_proj（非零 ⇒ dL/dg ≠ 0）。

    `h`: (L, B, D)，与 CLIP 残差块一致的 LND 布局，token0 是 CLS。
    - CLS 不进窗口（该位输出补 0，由零门控吸收）。
    - @448 → 14×14 网格（偶）→ 2×2 个 7×7 窗；奇数网格兜底退化为全图窗。
    """
    L, B, D = h.shape
    H = attn.num_heads
    d = D // H
    qkv = F.linear(h, attn.in_proj_weight, attn.in_proj_bias)  # (L, B, 3D)
    q, k, v = (t.reshape(L, B, H, d).permute(1, 2, 0, 3) for t in qkv.chunk(3, dim=-1))  # (B,H,L,d)
    qp, kp, vp = q[:, :, 1:], k[:, :, 1:], v[:, :, 1:]  # 去掉 CLS
    n = qp.shape[2]
    side = int(round(n**0.5))
    if side * side == n and side >= 2 and side % 2 == 0:
        w = side // 2
        nw = side // w  # side=14 ⇒ w=7, nw=2（2×2 个窗）

        def _win(t: torch.Tensor) -> torch.Tensor:
            # (B,H,n,d) → 按 w×w 行主序切窗 → (B*H*nw*nw, w*w, d)
            return (
                t.reshape(B, H, nw, w, nw, w, d)
                .permute(0, 1, 2, 4, 3, 5, 6)
                .reshape(B * H * nw * nw, w * w, d)
            )

        ow = _sdpa_fp32(_win(qp), _win(kp), _win(vp))
        ow = (
            ow.reshape(B, H, nw, nw, w, w, d)
            .permute(0, 1, 2, 4, 3, 5, 6)
            .reshape(B, H, n, d)
        )
    else:
        ow = _sdpa_fp32(qp, kp, vp)  # 奇数网格兜底：全图窗（仍受零门控）
    out = torch.cat([ow.new_zeros(B, H, 1, d), ow], dim=2)  # CLS 位补 0
    out = out.permute(2, 0, 1, 3).reshape(L, B, D)  # → LND
    return F.linear(out, attn.out_proj.weight, attn.out_proj.bias)


def _block_forward_winattn(self, x: torch.Tensor) -> torch.Tensor:
    """块前向 + 窗口注意力并联支路（g_win 零门控）。前两行与原 forward 逐位一致。"""
    h = self.ln_1(x)
    x = x + self.attention(h)
    x = x + (self.g_win * _window_attn_reuse_qkv(self.attn, h)).to(x.dtype)
    return x + self.mlp(self.ln_2(x))


def _block_forward_zap(self, x: torch.Tensor) -> torch.Tensor:
    """LLaMA-Adapter 式零门控 prompt 注意力旁路（P=8，单向注意力）。

    单向性是严格恒等的关键：prompt 读图像、图像读 prompt 的结果经 g=0 融合；
    图像 token 序列本身不变（若 prompt 直拼进序列，softmax 分母多 e^0 项 ⇒ 非恒等）。
    """
    h = self.ln_1(x)
    x = x + self.attention(h)
    B = x.shape[1]
    z = self.zap_prompt.unsqueeze(1).expand(-1, B, -1)  # (P,B,D) 零初始化
    z_kv = torch.cat([h, z], dim=0)
    z = z + self.zap_read(z, z_kv, z_kv, need_weights=False)[0]  # prompt 单向读图像
    ctx = self.zap_cross(h, z, z, need_weights=False)[0]  # 图像读 prompt
    x = x + (self.zap_g * ctx).to(x.dtype)  # 零门控；dL/dzap_g = ctx ≠ 0
    return x + self.mlp(self.ln_2(x))


def _install_mlpagg(visual: nn.Module) -> list[str]:
    """捕获后段 3 层（7/9/11）的 CLS+GAP 特征，经**零初始化**投影并联进输出。

    §一.3 修正：投影层 W 零初始化、**不再叠加门控 g_agg** —— W=0 与 g=0
    同时存在即双零死锁；只留 W=0 时 dL/dW 的外积含 c（特征非零）⇒ 可训，
    且 step0 输出 agg=0·c+0=0 ⇒ 与基线恒等。
    """
    res = getattr(visual, "transformer", None)
    if res is None or not hasattr(res, "resblocks") or len(res.resblocks) < 12:
        raise ValueError("mlpagg 需要 CLIP ViT（visual.transformer.resblocks ≥ 12 层）")
    caps: dict[int, torch.Tensor] = {}

    def _cap(i: int):
        def hook(_mod, _inp, out: torch.Tensor) -> None:
            caps[i] = out  # (L,B,D)；保梯度，grad 经此回传骨干（full 微调全可训）

        return hook

    ids = (7, 9, 11)
    for i in ids:
        res.resblocks[i].register_forward_hook(_cap(i))

    D = int(res.width)
    proj = nn.Linear(6 * D, int(visual.output_dim))
    nn.init.zeros_(proj.weight)
    nn.init.zeros_(proj.bias)
    visual.agg_proj = proj  # 零初始化（双零死锁修正：不加 g_agg）

    orig_forward = visual.forward

    def wrapped(x: torch.Tensor) -> torch.Tensor:
        caps.clear()
        f0 = orig_forward(x)
        parts: list[torch.Tensor] = []
        for i in ids:
            o = caps[i]  # (L,B,D)
            parts.append(o[0])  # CLS → (B,D)
            parts.append(o.mean(dim=0))  # GAP → (B,D)
        c = torch.cat(parts, dim=-1)  # (B, 6D=4608)
        agg = proj(c.to(f0.dtype))
        return f0 + agg.to(f0.dtype)

    visual.forward = wrapped
    return [f"transformer.resblocks.{i}(hook)" for i in ids] + ["agg_proj"]


def _install_lastvit(visual: nn.Module) -> list[str]:
    """A1 LaSt-ViT 训练版（CVPR26 arXiv 2602.22394）：频域稳定度选 patch 聚合 + 零门控并联。

    hook 末层 resblock 输出 [L,B,W] → 切 CLS → `.float()`（**FFT 不支持 bf16**）→
    `lastvit_aggregate`（K=W、σ=√W 官方口径）得 [B,W] → 复用预训练 ln_post/proj
    （非零 ⇒ dL/dg ≠ 0，防 mlpagg 教训的双零死锁）→ `f0 + g*feat`，g=0 保 step0 恒等。
    """
    from ..tools.lastvit_probe import lastvit_aggregate  # 函数内 lazy import（tools 无反向依赖）

    res = getattr(visual, "transformer", None)
    if res is None or not hasattr(res, "resblocks"):
        raise ValueError("lastvit 需要 CLIP ViT（visual.transformer）")
    cap: dict = {}

    def _cap(_mod, _inp, out) -> None:
        cap["tok"] = out  # (L,B,W)；保梯度（full 微调下骨干可训）

    res.register_forward_hook(_cap)
    visual.lastvit_g = nn.Parameter(torch.zeros(1))  # 唯一零初始化点
    orig_forward = visual.forward

    def wrapped(x: torch.Tensor) -> torch.Tensor:
        f0 = orig_forward(x)
        tok = cap["tok"].permute(1, 0, 2)  # → (B,L,W)
        agg = lastvit_aggregate(tok[:, 1:, :].float())  # 切 CLS；[B,W]
        if getattr(visual, "proj", None) is not None:
            feat = visual.ln_post(agg) @ visual.proj
        else:
            feat = visual.ln_post(agg)
        return f0 + (visual.lastvit_g * feat).to(f0.dtype)

    visual.forward = wrapped
    return ["transformer(hook)", "lastvit_g"]


def apply_vit_mod(encoder: nn.Module, mod: str, zap_prompts: int = 8) -> list[str]:
    """按 prd/vit.md §一 注入结构魔改，返回被触碰的子模块名列表。

    `zap_prompts`：仅 `mod="zap"` 生效，prompt token 数 P（默认 8 = 既有配方逐字复现）。

    - `winattn_r` / `zap`：改绑**后 6 层**的 forward（实例级 MethodType，
      类定义与权重文件不动），前 6 层与骨干其余部分逐位不变。
    - `mlpagg`：包一层 `visual.forward`（hook 采特征 + 零初始化投影并联）。
    - `lastvit`：包一层 `visual.forward`（LaSt-ViT 频域选 patch 聚合 + 零门控并联）。
    - `none`：什么都不做（默认，保证与既有配方逐位一致）。

    注入后把**新建参数对象**收进 `visual._vitmod_params`（A0 依据，10-08 裁定）：
    train.py 据此拆独立 1e-3 参数组——新模块全落在 lora_lr 2e-6 下等于没训。
    """
    mod = (mod or "none").strip()
    if mod == "none":
        return []
    if mod not in _VIT_MODS:
        raise ValueError(f"未知 --vit-mod: {mod}（可选 {list(_VIT_MODS)}）")
    visual = getattr(encoder, "visual", encoder)
    prev = getattr(visual, "_vit_mod", "none")
    if prev != "none":  # 防重复注入
        if prev == mod:
            return []
        raise ValueError(f"已注入 --vit-mod {prev}，不能改注 {mod}")
    pre_ids = {id(p) for p in visual.parameters()}  # 注入前快照：差集 = 新建支路参数

    if mod in ("winattn_r", "zap"):
        res = getattr(visual, "transformer", None)
        if res is None or not hasattr(res, "resblocks"):
            raise ValueError(f"{mod} 需要 CLIP ViT（visual.transformer.resblocks）")
        blocks = res.resblocks
        touched: list[str] = []
        for i in range(max(0, len(blocks) - 6), len(blocks)):  # 后 6 层
            blk = blocks[i]
            D = blk.attn.embed_dim
            if mod == "winattn_r":
                blk.g_win = nn.Parameter(torch.zeros(1))  # 唯一零初始化点
                blk.forward = MethodType(_block_forward_winattn, blk)
            else:  # zap
                blk.zap_prompt = nn.Parameter(torch.zeros(int(zap_prompts), D))  # P 可配，默认 8
                blk.zap_read = nn.MultiheadAttention(D, blk.attn.num_heads)  # 随机初始化（活性）
                blk.zap_cross = nn.MultiheadAttention(D, blk.attn.num_heads)
                blk.zap_g = nn.Parameter(torch.zeros(1))  # 唯一门控零初始化点
                blk.forward = MethodType(_block_forward_zap, blk)
            touched.append(f"transformer.resblocks.{i}")
    else:  # mlpagg / lastvit
        touched = (_install_mlpagg(visual) if mod == "mlpagg" else _install_lastvit(visual))

    visual._vit_mod = mod
    # A0：收集新建参数（差集 = 支路门控/投影）供 train.py 拆 --vitmod-lr 独立参数组
    visual._vitmod_params = [p for p in visual.parameters() if id(p) not in pre_ids]
    print(f"[vit-mod] {mod}: 注入 {len(touched)} 处 {touched}（零门控并联，step0 与基线逐位恒等）；"
          f"支路参数 {len(visual._vitmod_params)} 个 → _vitmod_params", flush=True)
    return touched
