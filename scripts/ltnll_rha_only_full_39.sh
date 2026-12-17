#!/usr/bin/env bash
# =============================================================================
# R-AHA only（无 Text Pair）广谱补全：13 设定 × 3 seed = 39 runs
#
# 目的：验证“类名文本提供粗粒度语义，但不能显式约束近邻类相对判别方向”。
# 与 scripts/ltnll_rha_pair_full_42.sh（Ours）的唯一差异：
#   --hooks m1_m2_rha，且不加 --ha-lambda / --rel-source / --rel-lambda / --rel-pair-file。
# 其余超参、manifest、meta 与 Ours 逐字一致；单卡串行，不开并发。
#
# 已有：rha_full_c100j60、rha_full_c100a60（各 3 seed）。
# 本脚本补其余 13 个设定，与 Ours 的 15 个设定一一配对。
# 断点续跑：metrics.json 已存在则跳过。
# =============================================================================
set -u
cd /root/code/NLPrompt || exit 1
PY=./.venv/bin/python
L=output/ltnll/_logs
mkdir -p "$L"
exec 9> "$L/.rha_only_full_39.lock"
flock -n 9 || { echo "[rha-only-full] 已有实例在运行，退出"; exit 0; }
LOG="$L/rha_only_full_39.driver.log"
say () { echo "[rha-only-full] $(date '+%F %T %Z') $*" | tee -a "$LOG"; }

C=/root/datasets/ltnll/cifar100/IF100
C10=/root/datasets/ltnll/cifar100/IF10
C100N=/root/datasets/ltnll/cifar100n/IF100
FOOD=/root/datasets/ltnll/food101n/IF100
WV=/root/datasets/ltnll/webvision50/natural
IMG=/root/datasets/ltnll/mini_imagenet/IF100
CIFAR_META=/root/datasets/cifar/cifar-100-python/meta

BASE=(--epochs 20 --out-dir output/ltnll --logit-scale 10 --lora-alpha 1.6
      --val-ratio 0.1 --tuner adapter --adapter-scale 0.1 --select-by last
      --num-workers 2 --batch-size 64 --m2-mode la --m2-prior-mode ncp --m2-tau 1.0
      --m1-evidence anchor --m1-min-gmm 0 --no-compile
      --ract-aha-lambda 0.3 --ract-aha-alpha 0.5
      --ract-banc-weight 0 --ract-banc-gate soft)

run_arm () {
  local name=$1 tr=$2 te=$3 meta=${4:-}
  for s in 0 1 2; do
    local out="output/ltnll/$name/s$s"
    if [ -f "$out/metrics.json" ]; then say "[skip] $name s$s"; continue; fi
    say "start $name s$s"
    local -a envs=(PYTHONPATH=. OMP_NUM_THREADS=4)
    [ -n "$meta" ] && envs+=(M1_NAMES_META="$meta")
    timeout -k 30 43200 env "${envs[@]}" $PY -u -m src.ltnll.engine.train \
      --train-manifest "$tr" --test-manifest "$te" --seed "$s" --name "$name" \
      "${BASE[@]}" --hooks m1_m2_rha \
      > "$L/${name}.s${s}.log" 2>&1 || say "[fail] $name s$s"
    if [ -f "$out/metrics.json" ]; then
      say "done $name s$s -> $($PY -c "import json;d=json.load(open('$out/metrics.json'));print('overall=%.2f many=%.2f tail=%.2f'%(d['overall']*100,d['many']*100,(d.get('few',d.get('medium',d.get('many',0))))*100))" 2>/dev/null)"
    else
      say "[fail-no-metrics] $name s$s"
    fi
  done
}

say "开始 R-AHA-only 广谱补全（13 设定 × 3 seed = 39 runs，单卡串行）"

# ---- 表 2：CIFAR-100 IF100，5 个新设定（j60/a60 已有）----
run_arm rha_full_c100j20 "$C/train_sym20_size.jsonl" "$C/test.jsonl" "$CIFAR_META"
run_arm rha_full_c100j40 "$C/train_sym40_size.jsonl" "$C/test.jsonl" "$CIFAR_META"
run_arm rha_full_c100u20 "$C/train_sym20.jsonl" "$C/test.jsonl" "$CIFAR_META"
run_arm rha_full_c100u40 "$C/train_sym40.jsonl" "$C/test.jsonl" "$CIFAR_META"
run_arm rha_full_c100u60 "$C/train_sym60.jsonl" "$C/test.jsonl" "$CIFAR_META"

# ---- 表 2：CIFAR-100 IF10，4 个设定 ----
run_arm rha_full_if10j40 "$C10/train_sym40_size.jsonl" "$C10/test.jsonl" "$CIFAR_META"
run_arm rha_full_if10u20 "$C10/train_sym20.jsonl" "$C10/test.jsonl" "$CIFAR_META"
run_arm rha_full_if10u40 "$C10/train_sym40.jsonl" "$C10/test.jsonl" "$CIFAR_META"
run_arm rha_full_if10u60 "$C10/train_sym60.jsonl" "$C10/test.jsonl" "$CIFAR_META"

# ---- 表 3：真实集 4 个设定 ----
run_arm rha_full_c100n "$C100N/train.jsonl" "$C100N/test.jsonl" "$CIFAR_META"
run_arm rha_full_food101n "$FOOD/train.jsonl" "$FOOD/test.jsonl" "output/ltnll/anchors/food101n_meta.pkl"
run_arm rha_full_wv50 "$WV/train.jsonl" "$WV/test.jsonl" "/root/datasets/ltnll/webvision50/names_meta.pkl"
run_arm rha_full_imglt "$IMG/train_sym40_size.jsonl" "$IMG/test.jsonl" "/root/datasets/ltnll/mini_imagenet/names_meta.pkl"

$PY - <<'PY'
from pathlib import Path
import json, statistics
root = Path("output/ltnll")
tags = ["c100u20","c100u40","c100u60","if10u20","if10u40","if10u60",
        "c100j20","c100j40","c100j60","if10j40","c100n","food101n","wv50","imglt","c100a60"]
def mean(name):
    ps = sorted((root / name).glob("s[012]/metrics.json"))
    if len(ps) != 3:
        return None
    return statistics.mean(float(json.loads(p.read_text())["overall"]) * 100 for p in ps)
print("[rha-only-full] summary: tag | R-AHA-only | +Text Pair | delta")
for t in tags:
    a = mean("rha_full_" + t)
    b = mean("rha_pair_full_" + t)
    if a is None or b is None:
        print(f"[rha-only-full]   {t:10s} INCOMPLETE (only={a}, pair={b})")
        continue
    print(f"[rha-only-full]   {t:10s} {a:6.2f} {b:6.2f} {b-a:+6.2f}")
PY

say "R-AHA-only 广谱补全结束"
