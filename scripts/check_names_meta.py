"""回归检查：类名 meta 解析不再受陈旧环境变量/跨数据集串用影响。"""
import os
import sys

sys.path.insert(0, os.getcwd())

from src.ltnll.data.names_meta import checked_names_meta, resolve_names_meta
from src.ltnll.methods.cats import load_class_names
from src.ltnll.models.coop import load_class_names_any

WV = "/root/datasets/ltnll/webvision50/names_meta.pkl"
FOOD = "/root/datasets/ltnll/food101n/IF100/train.jsonl"
MINI = "/root/datasets/ltnll/mini_imagenet/IF100/train_sym40_size.jsonl"
C10 = "/root/datasets/ltnll/cifar10/IF100/train.jsonl"
STALE_ENV = {"M1_NAMES_META": WV}


def main() -> None:
    assert "food101n_meta.pkl" in resolve_names_meta(FOOD, 101, env=STALE_ENV)
    assert "food101n_meta.pkl" in checked_names_meta(WV, 101, manifest=FOOD)
    assert len(load_class_names(WV, 101, manifest=FOOD)) == 101
    assert len(load_class_names_any(WV, 101, manifest=FOOD)) == 101
    assert "cifar-10" in resolve_names_meta(C10, 10, env=STALE_ENV)
    assert "mini_imagenet" in resolve_names_meta(MINI, 100, env=STALE_ENV)
    assert "food101n_meta.pkl" in resolve_names_meta(None, 101, env=STALE_ENV)
    print("PASS: names_meta resolver 回归检查通过")


if __name__ == "__main__":
    main()
