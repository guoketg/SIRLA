"""Class-name text prototypes used by M1's anchor evidence.

`load_text_prototypes` encodes each class name with a frozen CLIP text tower into
an L2-normalized embedding matrix T [C, d]. M1 uses T to score image--text
similarity for clean/noisy identification. No forward patch is applied: logits
stay untouched, so the linear head is trained normally.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data.names_meta import checked_names_meta, read_class_names

__all__ = ["load_class_names", "load_text_prototypes"]

_DEFAULT_NAMES_META = "/root/datasets/cifar/cifar-100-python/meta"
_DEFAULT_PROMPT = "a photo of a {}."


def load_class_names(meta_path: str, num_classes: int, *, manifest: str | None = None) -> list[str]:
    """Resolve class names via names_meta; auto-correct a wrong-sized meta."""
    path = checked_names_meta(meta_path, num_classes, manifest=manifest)
    names = read_class_names(path)
    if len(names) != int(num_classes):
        raise RuntimeError(f"类名数 {len(names)} != num_classes {num_classes}（{path}）")
    return names


def load_text_prototypes(
    backbone: str,
    num_classes: int,
    device: str,
    names_meta: str = _DEFAULT_NAMES_META,
    prompt: str = _DEFAULT_PROMPT,
    names: list | None = None,
    manifest: str | None = None,
    text_backbone: str | None = None,
) -> torch.Tensor:
    """Encode class names into L2-normalized text embeddings T [C, d] on `device`.

    The text encoder is freed after one pass. When `names` is empty, names are
    resolved from `names_meta`/`manifest` with class-count validation.
    """
    from clip import clip as clipmod

    from ..models.backbone import load_clip

    if names:
        names = list(names)
    else:
        names = load_class_names(names_meta, num_classes, manifest=manifest)
    text_backbone = str(text_backbone or backbone)
    clip_model, _ = load_clip(text_backbone, device=device)
    clip_model.eval()
    prompts = [prompt.format(n.replace("_", " ")) for n in names]
    tokens = clipmod.tokenize(prompts, truncate=True).to(device)
    with torch.no_grad():
        T = F.normalize(clip_model.encode_text(tokens).float(), dim=-1)
    del clip_model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return T.contiguous()
