#!/usr/bin/env bash
# Pod-side execution script for Stage 1 Looped Qwen3.8-Flash-Next (`Canary-75 -> SFT-300`)
# Runs under setsid/nohup, writes /workspace/sft_job/PID and /workspace/sft_job/DONE (integer exit code).
set -uo pipefail

JOB_DIR="/workspace/sft_job"
REPO_DIR="/workspace/loopedqwen-next"
MODEL_DIR="/workspace/models/Qwen3.8-Flash-Next-FP8"
ANCHOR_DIR="/workspace/anchors_wave12"
OUT_DIR="$JOB_DIR/results"
LOG_FILE="$JOB_DIR/sft.log"

mkdir -p "$JOB_DIR" "$MODEL_DIR" "$ANCHOR_DIR" "$OUT_DIR"
echo $$ > "$JOB_DIR/PID"
exec >> "$LOG_FILE" 2>&1

finish() {
    local rc=$1
    echo "[pod-sft] Finishing with exit code $rc at $(date -u '+%FT%TZ')"
    echo "$rc" > "$JOB_DIR/DONE.tmp" && mv -f "$JOB_DIR/DONE.tmp" "$JOB_DIR/DONE"
    exit "$rc"
}
trap 'finish $?' EXIT

export PYTHONUNBUFFERED=1
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME="/workspace/.hf-cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=== [0/5] H200/Blackwell Hardware, cgroup RAM & Disk Check ($(date -u '+%FT%TZ')) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
df -h /workspace
host_ram_gb=$(free -g | awk '/Mem:/ {print $2}')
cgroup_ram_gb=$host_ram_gb
for cg in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
    if [ -r "$cg" ]; then
        raw=$(cat "$cg" 2>/dev/null || true)
        case "$raw" in ""|max|*[!0-9]*) ;; *) [ "$raw" -lt 1125899906842624 ] && cg_gb=$(( raw / 1073741824 )) && [ "$cg_gb" -gt 0 ] && [ "$cg_gb" -lt "$cgroup_ram_gb" ] && cgroup_ram_gb=$cg_gb ;; esac
    fi
done
echo "[ram] hostRAM=${host_ram_gb}GB cgroupRAM=${cgroup_ram_gb}GB"

echo "=== [1/5] Installing Python dependencies into container env ==="
python3 -m pip install --quiet --upgrade "transformers>=5.24.0" "huggingface_hub[hf_transfer]>=1.0.0" safetensors flash-linear-attention pyarrow || true
python3 -m pip install --quiet --no-deps -e "$REPO_DIR"
python3 -c "import torch, transformers, safetensors; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'transformers:', transformers.__version__)"

echo "=== [2/5] Downloading Prelude + PLE FP8 shards (~95.7 GiB via hf_transfer) ==="
python3 -c "
from looped_qwen_next.anchor_store import download_fp8_shards_selective
download_fp8_shards_selective('Qwen/Qwen3.8-Flash-Next-FP8', '$MODEL_DIR', mode='prelude', core_start=16)
"

echo "=== [3/5] Producing SHA-256 Boundary-16 Anchors in HBM (435 docs, 2.76M tok) ==="
python3 "$REPO_DIR/scripts/produce_fp8_anchors.py" \
    --model-path "$MODEL_DIR" \
    --rows-jsonl "$REPO_DIR/data/train_wave12_tokenized.jsonl" \
    --anchor-store "$ANCHOR_DIR" \
    --core-start 16 \
    --think-start-id 248068 \
    --think-end-id 248069

cp -f "$ANCHOR_DIR/manifest.jsonl" "$OUT_DIR/anchor_manifest.jsonl"

echo "=== [4/5] Reclaiming Prelude/PLE shard disk (~94 GiB) & Downloading Suffix L16..47 shards (~87.9 GiB) ==="
python3 -c "
import json
from pathlib import Path
from looped_qwen_next.anchor_store import download_fp8_shards_selective, select_fp8_shard_filenames

mdir = Path('$MODEL_DIR')
wm = json.loads((mdir / 'model.safetensors.index.json').read_text())['weight_map']
pre_shards = set(select_fp8_shard_filenames(wm, mode='prelude', core_start=16))
suf_shards = set(select_fp8_shard_filenames(wm, mode='suffix', core_start=16))
for fn in sorted(pre_shards - suf_shards):
    p = mdir / fn
    if p.exists():
        p.unlink()
print(f'Unlinked {len(pre_shards - suf_shards)} prelude-only shards; downloading {len(suf_shards)} suffix shards...')
download_fp8_shards_selective('Qwen/Qwen3.8-Flash-Next-FP8', '$MODEL_DIR', mode='suffix', core_start=16)
"
df -h /workspace

echo "=== [5/5] Running H200 Pre-Flight Gate + Canary-75 -> SFT-300 Multi-Depth Training ==="
python3 "$REPO_DIR/scripts/train_fp8_sft.py" \
    --model-path "$MODEL_DIR" \
    --anchor-store "$ANCHOR_DIR" \
    --out-dir "$OUT_DIR" \
    --steps 300 \
    --eval-every 25 \
    --abort-check-step 75 \
    --abort-min-loop-gain 0.01 \
    --run-h200-gate \
    --stop-token-ids "248069,248046"

echo "=== [COMPLETE] Stage 1 SFT-300 finished cleanly! ==="
ls -lh "$OUT_DIR"
trap - EXIT
finish 0
