# SIRLA: Purified Label-Frequency Correction for Noisy Long-Tailed Multimedia Recognition

Official code for reproducing the main results of SIRLA. SIRLA couples three components on a frozen CLIP ViT-B/16 backbone with an AdapterFormer tuner:

1. **Label Refurbishment (LR)** — per-class two-component GMM on image--text similarity identifies noisy samples, whose targets are softly refurbished towards nearest-class-mean assignments (`src/ltnll/methods/m1.py`).
2. **Purified Logit Adjustment (PLA)** — the class frequency used by logit adjustment is rebuilt by counting observed labels of identified-clean samples plus NCM assignments of identified-noisy samples (`src/ltnll/methods/m2.py`, `m2-mode la --m2-prior-mode ncp`).
3. **Frequency-Aware Anchor Head Alignment (F-AHA)** — head-weight directions are aligned to frozen class-name text embeddings, with stronger alignment on tail classes weighted by the purified frequency (`src/ltnll/methods/ract.py`, R-AHA only).

The complete method is selected with `--hooks m1_m2_rha` (no Text Pair, no consistency regularizer).

## Requirements

```bash
pip install -r requirements.txt
```

Verified with Python 3.12, PyTorch 2.6.0+cu124, torchvision 0.21.0. A CUDA GPU is expected but not required for import-time checks. `clip/` is a local fork of OpenAI CLIP and must remain importable from the repository root; do not replace it with a pip-installed `clip` package.

## Repository layout

```
clip/                       local CLIP fork (image encoder + text encoder)
src/ltnll/data/             long-tail splitting, noise injection, manifest readers
src/ltnll/models/           CLIP image encoder, AdapterFormer tuner, linear head
src/ltnll/methods/          M1 (LR), M2 (PLA), R-AHA (F-AHA), hook registry
src/ltnll/engine/           training and evaluation loops
src/ltnll/tools/runs.py     run bookkeeping and metric logging
scripts/                    full main-table reproduction script + names-meta check
```

All commands run from the repository root with `PYTHONPATH=.` so that `clip/` and `src/` are importable.

## Data preparation

Datasets and manifests are not included. Build manifests with the scripts in `src/ltnll/data/`:

```bash
# long-tail split (CIFAR-100, IF=100)
PYTHONPATH=. python -m src.ltnll.data.make_lt \
    --source cifar100 --data-root /path/to/cifar-100-python \
    --out-dir /path/to/ltnll/cifar100/IF100 \
    --image-dir /path/to/ltnll/cifar100/images \
    --imbalance-factor 100 --seed 0

# uniform noise: --type sym --rate 0.6
# size-proportional ("joint") noise: add --flip size
PYTHONPATH=. python -m src.ltnll.data.inject_noise \
    --manifest /path/to/ltnll/cifar100/IF100/train_clean.jsonl \
    --type sym --rate 0.6 --flip size --seed 0
```

Note on noise naming: the community's `symmetric` noise is `--type sym` (uniform flip); the community's `joint` (size-proportional) noise in the main table is `--type sym --flip size`. The legacy `--type joint` is deprecated.

Class-name metadata is resolved by `src/ltnll/data/names_meta.py` with the priority: manifest inference -> explicit argument -> environment variable (`M1_NAMES_META`, `PALA_NAMES_META`, `CATS_NAMES_META`) -> class-count default. Class count is validated for every candidate. For mini-ImageNet (100 classes, same as CIFAR-100) pass the matching meta explicitly or ensure the manifest path contains `mini_imagenet`. `scripts/check_names_meta.py` is a regression check for stale environment variables; edit its paths before running on a new machine.

## Reproducing a main-table cell

Example: CIFAR-100 IF=100 uniform NR20, seed 0 (Overall 81.86 in the paper):

```bash
PYTHONPATH=. OMP_NUM_THREADS=4 M1_NAMES_META=/path/to/cifar-100-python/meta \
python -u -m src.ltnll.engine.train \
    --train-manifest /path/to/ltnll/cifar100/IF100/train_sym20.jsonl \
    --test-manifest  /path/to/ltnll/cifar100/IF100/test.jsonl \
    --seed 0 --name rha_full_c100u20 \
    --epochs 20 --out-dir output/ltnll \
    --logit-scale 10 --lora-alpha 1.6 --val-ratio 0.1 \
    --tuner adapter --adapter-scale 0.1 --select-by last \
    --num-workers 2 --batch-size 64 \
    --m2-mode la --m2-prior-mode ncp --m2-tau 1.0 \
    --m1-evidence anchor --m1-min-gmm 0 --no-compile \
    --ract-aha-lambda 0.3 --ract-aha-alpha 0.5 \
    --ract-banc-weight 0 --ract-banc-gate soft \
    --hooks m1_m2_rha
```

The full 15-setting, 3-seed sweep is in `scripts/ltnll_rha_only_full_39.sh`; edit its data paths before use. Report the mean over seeds 0/1/2 of the `overall` field in `metrics.json`, using final-epoch weights (`--select-by last`).

## Notes

- CLIP weights (`ViT-B/16`) are downloaded on first use into `~/.cache/clip`; pre-place them for offline reproduction.
- `names_meta.py`, the reproduction script, and `check_names_meta.py` contain absolute paths from the development machine; replace them with local paths.
- This repository contains only the code path for the SIRLA main results. Competitor baselines, diagnostic probes, and the paper's LaTeX source are intentionally excluded.
