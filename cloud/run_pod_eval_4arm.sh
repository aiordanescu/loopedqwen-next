#!/usr/bin/env bash
set -uo pipefail
JOB_DIR="/workspace/eval_job"
MAIN_PID=$$
echo $$ > "$JOB_DIR/PID"
touch "$JOB_DIR/HEARTBEAT"
( while sleep 20; do kill -0 "$MAIN_PID" 2>/dev/null || exit 0; touch "$JOB_DIR/HEARTBEAT" 2>/dev/null || true; done ) & HB_PID=$!
exec >> "$JOB_DIR/eval.log" 2>&1
finish() { rm -f /dev/shm/.hf_tok; kill "$HB_PID" 2>/dev/null || true; echo "[pod-2gpu] Finishing rc=$1 at $(date -u +%FT%TZ)"; echo "$1" > "$JOB_DIR/DONE.tmp" && mv -f "$JOB_DIR/DONE.tmp" "$JOB_DIR/DONE"; exit "$1"; }
trap 'finish $?' EXIT

export PYTHONUNBUFFERED=1
export PIP_BREAK_SYSTEM_PACKAGES=1
export PYTHONPATH="/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:${PYTHONPATH:-}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export EVAL_POD_ID="${EVAL_POD_ID:-pod-redacted-05}"
export EVAL_GPU_SKU="${EVAL_GPU_SKU:-NVIDIA_H100_80GB_HBM3}"
export EVAL_HOURLY_RATE_USD="${EVAL_HOURLY_RATE_USD:-8.78}"
[ -r /dev/shm/.hf_tok ] && export HF_TOKEN="$(cat /dev/shm/.hf_tok)"

# Brief 3s grace so hotswap_to_4arm.py SIGKILLs the prior Python process and frees 100% of VRAM first
sleep 3

echo "=== [RELOAD-4ARM] Launching 2x2 {T=2, T=3} x {LoopCD OFF, LoopCD ON} Eval + GSPO RLVR ($(date -u +%FT%TZ)) ==="
/usr/local/bin/python /workspace/loopedqwen-next/scripts/run_blackwell_eval_and_rlvr_daemon.py \
    --model-path "/workspace/models/Qwen3.8-Flash-Next-FP8" \
    --ckpt-inbox "/workspace/ckpts" \
    --eval-jsonl "/workspace/loopedqwen-next/data/eval_hard_suite_final.jsonl" \
    --prompts-jsonl "/workspace/loopedqwen-next/data/rlvr_hard_prompts.jsonl" \
    --out-dir "$JOB_DIR/results" \
    --rlvr-steps 8 || finish 14

trap - EXIT
finish 0
