#!/usr/bin/env bash
# Turnkey 1x H200 (141 GiB) Fast-Signal Canary-75 + Full Stage-1 SFT Launcher
#
# Phase A (~90s): Selective hf_transfer download of Qwen/Qwen3.8-Flash-Next-FP8 text shards
# Phase B (~45s): HBM Prelude (embed + L0..15 + 51.2 GiB FP8 PLE = 95.7 GiB) anchor production
# Phase C (~12m): Canary-75 Gate (steps 0 -> 75, eval every 25 steps: base T=1, T=2, anchor-only, T=3)
#                 Aborts automatically (< $2 total spend) if loop_gain_t2 < 0.01 nats/tok!
# Phase D (~30m): If Canary-75 passes, continues cleanly to step 300 + matched T=1 Control arm.

set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/workspace/loopedqwen-next-run}"
MODEL_DIR="${MODEL_DIR:-/workspace/models/Qwen3.8-Flash-Next-FP8}"
ROWS_JSONL="${1:?Usage: run_h200_canary75.sh <tokenized_rows.jsonl>}"
ANCHOR_DIR="$WORK_ROOT/anchors_wave1"
OUT_SFT="$WORK_ROOT/runs/sft_loop_v1"
OUT_CTL="$WORK_ROOT/runs/sft_ctl_t1"

mkdir -p "$WORK_ROOT" "$MODEL_DIR" "$OUT_SFT" "$OUT_CTL"
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "[h200-check] Verifying GPU HBM & NVMe free space..."
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
FREE_GB=$(df -BG "$WORK_ROOT" | awk 'NR==2 {gsub("G","",$4); print $4}')
if [ "$FREE_GB" -lt 280 ]; then
    echo "ERROR: Need >= 280 GB free on $WORK_ROOT (found ${FREE_GB} GB). Attach >= 350 GB volume!"
    exit 1
fi

if [ -f /sys/fs/cgroup/memory.max ]; then
    echo "[h200-check] Container cgroup memory.max: $(cat /sys/fs/cgroup/memory.max)"
fi

echo "[Phase A] Selective hf_transfer download of Qwen/Qwen3.8-Flash-Next-FP8 (skipping vision & mtp)..."
python -c "
from looped_qwen_next.anchor_store import download_fp8_shards_selective
download_fp8_shards_selective('Qwen/Qwen3.8-Flash-Next-FP8', '$MODEL_DIR', mode='full_text', core_start=16)
"

echo "[Phase B] Producing SHA-256 Boundary-16 FP8 anchors in HBM (L0..15 + 51B PLE)..."
python scripts/produce_fp8_anchors.py \
    --model-path "$MODEL_DIR" \
    --rows-jsonl "$ROWS_JSONL" \
    --anchor-store "$ANCHOR_DIR" \
    --core-start 16 \
    --think-start-id 248068 \
    --think-end-id 248069

echo "[Phase C] Running 5-min H200 Pre-Flight Gate + Canary-75->300 Multi-Depth SFT..."
python scripts/train_fp8_sft.py \
    --model-path "$MODEL_DIR" \
    --anchor-store "$ANCHOR_DIR" \
    --out-dir "$OUT_SFT" \
    --steps 300 \
    --eval-every 25 \
    --abort-check-step 75 \
    --abort-min-loop-gain 0.01 \
    --run-h200-gate \
    --stop-token-ids "248069,248046"

echo "[DONE] Canary-75 & SFT-300 checkpoints + anchor-only/T=1/T=2/T=3 ablations saved in $OUT_SFT"
