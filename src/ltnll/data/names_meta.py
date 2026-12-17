"""类名 meta 的统一解析（根治「类名数 X != num_classes Y」）。

历史上每个工具各自读 M1_NAMES_META / CIFAR-100 默认 meta，单进程连续处理多个
数据集时会串用（例如 WebVision 的 50 类 meta 被 Food-101N 的 101 类复用）。
本模块提供唯一入口：显式路径 → manifest 推断 → 环境变量 → 按类数默认，且每次
都校验类数；不匹配时按正确映射自动纠正并提示，而不是在训练中途崩溃。
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

__all__ = [
    "read_class_names", "resolve_names_meta", "resolve_class_names",
    "checked_names_meta", "DATASET_NAMES_META",
]

REPO_ROOT = Path(__file__).resolve().parents[3]

DATASET_NAMES_META = {
    "cifar100": "/root/datasets/cifar/cifar-100-python/meta",
    "cifar10": "/root/datasets/cifar/cifar-10-batches-py/meta_fine_label_names.pkl",
    "food101n": "output/ltnll/anchors/food101n_meta.pkl",
    "webvision50": "/root/datasets/ltnll/webvision50/names_meta.pkl",
    "mini_imagenet": "/root/datasets/ltnll/mini_imagenet/names_meta.pkl",
}
_BY_CLASS = {10: "cifar10", 50: "webvision50", 100: "cifar100", 101: "food101n"}
_ENV_VARS = ("M1_NAMES_META", "PALA_NAMES_META", "CATS_NAMES_META")
_WARNED: set[tuple[str, str, str]] = set()


def _abspath(path: str) -> str:
    p = Path(path)
    return str(p if p.is_absolute() else (REPO_ROOT / p))


def read_class_names(path: str) -> list[str]:
    """读 pickle / json / 纯文本类名，兼容历史各套解析器的格式。"""
    p = Path(_abspath(path))
    if not p.is_file():
        raise FileNotFoundError(f"类名 meta 不存在：{path}")
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for key in ("fine_label_names", "label_names", "class_names", "names"):
                if key in raw:
                    raw = raw[key]
                    break
        if not isinstance(raw, list):
            raise RuntimeError(f"JSON 里找不到类名列表：{path}")
        return [str(x) for x in raw]
    if p.suffix.lower() in (".txt", ".names", ".list"):
        return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    with open(p, "rb") as f:
        raw = pickle.load(f, encoding="bytes")
    if isinstance(raw, dict):
        for key in ("fine_label_names", b"fine_label_names", "label_names", b"label_names"):
            if key in raw:
                raw = raw[key]
                break
        else:
            raise KeyError(f"{path} 里没有 fine_label_names / label_names")
    return [x.decode() if isinstance(x, bytes) else str(x) for x in raw]


def infer_dataset(manifest: str | None) -> str | None:
    """按 manifest 路径识别数据集；顺序很重要（food101n 也含 cifar100 字样的情况不存在，但保持最特异优先）。"""
    if not manifest:
        return None
    m = str(manifest).lower()
    for key in ("food101n", "webvision50", "mini_imagenet", "cifar100", "cifar-100", "cifar10", "cifar-10"):
        if key in m:
            return "cifar10" if key in ("cifar10", "cifar-10") else (
                "cifar100" if key in ("cifar100", "cifar-100") else key)
    return None


def _names_len(path: str) -> int | None:
    try:
        return len(read_class_names(path))
    except Exception:
        return None


def _warn(bad: str, good: str, why: str) -> None:
    key = (str(bad), str(good), why)
    if key in _WARNED:
        return
    _WARNED.add(key)
    print(f"[names_meta] 类名 meta 不匹配（{why}）：{bad} → 自动改用 {good}",
          file=sys.stderr, flush=True)


def resolve_names_meta(manifest: str | None = None, num_classes: int | None = None,
                       *, explicit: str | None = None, env: dict | None = None) -> str:
    """按优先级选出正确的类名 meta；不做进程级环境写入，避免跨 run 串用。"""
    env = os.environ if env is None else env
    c = int(num_classes) if num_classes is not None else None
    dataset = infer_dataset(manifest)

    candidates: list[tuple[str, str | None]] = []
    if dataset:
        candidates.append(("manifest", DATASET_NAMES_META[dataset]))
    if explicit:
        candidates.append(("explicit", str(explicit)))
    for var in _ENV_VARS:
        v = env.get(var)
        if v:
            candidates.append((var, str(v)))
    if c in _BY_CLASS:
        candidates.append(("class-default", DATASET_NAMES_META[_BY_CLASS[c]]))

    seen: set[str] = set()
    for source, path in candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        n = _names_len(path)
        if n is None or (c is not None and n != c):
            if c is not None and n is not None and source in ("explicit", "manifest"):
                _warn(path, "<按类数重选>", f"{source} 是 {n} 类，期望 {c} 类")
            continue
        return _abspath(path)

    parts = [f"manifest={manifest}", f"num_classes={c}", f"explicit={explicit}",
             f"env={[f'{k}={env.get(k)}' for k in _ENV_VARS if env.get(k)]}"]
    raise RuntimeError("无法解析与类别数匹配的类名 meta（" + ", ".join(parts) + "）")


def resolve_class_names(manifest: str | None = None, num_classes: int | None = None,
                        *, explicit: str | None = None, env: dict | None = None) -> tuple[list[str], str]:
    path = resolve_names_meta(manifest, num_classes, explicit=explicit, env=env)
    return read_class_names(path), path


def checked_names_meta(meta_path: str | None, num_classes: int,
                       *, manifest: str | None = None, explicit: str | None = None) -> str:
    """兼容旧调用方：传入的 meta 若类数不符，按 manifest/类数纠正并提示。"""
    c = int(num_classes)
    dataset = infer_dataset(manifest)
    preferred = DATASET_NAMES_META[dataset] if dataset else None
    if preferred and _names_len(preferred) == c:
        if meta_path and _abspath(meta_path) != _abspath(preferred) and _names_len(meta_path) != c:
            _warn(meta_path, preferred, f"manifest={manifest}")
        return _abspath(preferred)
    if meta_path and _names_len(meta_path) == c:
        return _abspath(meta_path)
    good = resolve_names_meta(manifest, c, explicit=explicit or meta_path)
    if meta_path:
        _warn(meta_path, good, f"num_classes={c}")
    return good
