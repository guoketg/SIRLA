# SIRLA

Official code for **SIRLA** (ICME 2027): purified label-frequency correction for noisy long-tailed recognition, on a frozen CLIP ViT-B/16 backbone with an AdapterFormer tuner.

## Method

SIRLA fixes two coupled biases — the class frequency fed to logit adjustment, and the classifier head direction — with three components:

- **LR** (`methods/m1.py`): a per-class two-component GMM on image–text similarity flags noisy samples; their targets are softly refurbished toward nearest-class-mean assignments.
- **PLA** (`methods/m2.py`): the frequency for logit adjustment is rebuilt from observed labels of clean-identified samples plus NCM assignments of noisy-identified samples, instead of being read from noisy labels.
- **F-AHA** (`methods/ract.py`): head-weight directions are aligned to frozen class-name text embeddings, with stronger alignment on tail classes weighted by the purified frequency.

The full method is one hook: `--hooks m1_m2_rha` (no Text Pair, no consistency regularizer).

## Install

```bash
pip install -r requirements.txt
```

Tested with Python 3.12 / PyTorch 2.6.0. `clip/` is a local CLIP fork — keep it; do not replace it with a pip package. CLIP ViT-B/16 weights download automatically to `~/.cache/clip` on first run.

## Prepare data

Manifests are JSONL with fields `path`, `label`, `clean_label`, `is_noisy`. Build them with the scripts in `src/ltnll/data/` (see their `--help`):

```bash
PYTHONPATH=. python -m src.ltnll.data.make_lt \
    --source cifar100 --data-root /path/to/cifar-100-python \
    --out-dir /path/to/ltnll/cifar100/IF100 \
    --image-dir /path/to/ltnll/cifar100/images \
    --imbalance-factor 100 --seed 0

PYTHONPATH=. python -m src.ltnll.data.inject_noise \
    --manifest /path/to/ltnll/cifar100/IF100/train_clean.jsonl \
    --type sym --rate 0.6 --flip size --seed 0
```

Naming: `symmetric` = `--type sym`; the paper's `joint` = `--type sym --flip size`.

**Class names.** Create a file with one class name per line (or JSON with a `class_names` list), with exactly as many entries as classes, and pass it as `M1_NAMES_META`. The built-in default paths point to the development machine and will not exist locally — always set this yourself.

## Quick run

From the repo root, a one-epoch smoke run (128 images; ~3 min on CPU). Replace the three paths with your own:

```bash
PYTHONPATH=. M1_NAMES_META=/path/to/class_names.txt \
python -u -m src.ltnll.engine.train \
    --train-manifest /path/to/train.jsonl \
    --test-manifest  /path/to/test.jsonl \
    --name smoke --seed 0 --epochs 1 --batch-size 32 \
    --limit-train 128 --limit-test 128 --device cpu \
    --no-compile --hooks m1_m2_rha \
    --out-dir output
```

Drop `--device cpu` to use a GPU if available. Results land in `output/smoke/s0/metrics.json`. Accuracy at this scale is meaningless — this only verifies the pipeline runs end to end.

## Reproduce the paper

`scripts/ltnll_rha_only_full_39.sh` runs the full 15-setting, 3-seed sweep behind the main tables. Edit the data paths and `M1_NAMES_META` in it first, then run it. Report the mean `overall` from `metrics.json` over seeds 0/1/2, using final-epoch weights.

## Notes

- All commands must run from the repo root with `PYTHONPATH=.` so `clip/` and `src/` import correctly.
- Set `M1_NAMES_META` for every run; a stale or wrong-sized name list is validated and corrected automatically, but must exist.
- This repo contains only the code path for the SIRLA main results; competitor baselines and diagnostic probes are intentionally excluded.
