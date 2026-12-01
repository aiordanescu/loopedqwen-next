#!/usr/bin/env bash
# Supervised Parallel 2x RTX PRO 6000 Blackwell (192 GB VRAM, $5.38/h) Worker Launcher
# Pre-warms 48-layer 2-GPU FP8 pipeline while 1x H200 runs Stage 1 SFT, automatically pushes
# Canary-75 (`ckpt_0075`) & `SFT-300` (`ckpt_0300`) as soon as they sync locally, runs early
# `Direct52` pass/fail proof + `SFT-300` paired eval + Stage 2 GSPO RLVR + Final 222-item scorecard,
# and confirms pod deletion (`GET 404`) on exit!
set -uo pipefail

if [ -z "${_FROZEN:-}" ]; then
    t=$(mktemp -t launch_eval_rlvr)
    cp "$0" "$t"
    _FROZEN=1 exec bash "$t" "$@"
fi

RLVR_STEPS="${1:-6}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
SUP="${SUP:-${REPO}/../cloud_supervisor}"
MY_CLOUD="$REPO/cloud"
SFT_RUN_DIR="$REPO/runs/sft_loop_v1"
LOCAL_OUT="$REPO/runs/blackwell_eval_rlvr"
NAME="eval-qwen4next"
CAP_MIN="${CAP_MIN:-170}"
POLL_S=20
SSH_WAIT_S=360

mkdir -p "$MY_CLOUD/known_hosts.d" "$MY_CLOUD/results" "$LOCAL_OUT" "$SFT_RUN_DIR"
log() { echo "$(date '+%F %T') [qwen4-2gpu] $*"; }

export SUP_DIR="$SUP"
export IMAGE="${IMAGE:-runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404}"
# Prefer 2x H200 (287 GiB total, now unlocked by H200 quota increase!) or 2x RTX PRO 6000 Blackwell (192 GB) / 2x H100 NVL (188 GB)
export GPUS="${GPUS:-NVIDIA RTX PRO 6000 Blackwell Server Edition,NVIDIA RTX PRO 6000 Blackwell Workstation Edition,NVIDIA H100 NVL,NVIDIA H100 80GB HBM3,NVIDIA H100 PCIe,NVIDIA H200}"
export COUNT=2
export DISK="${DISK:-320}"
export VOLUME=0
export MINCUDA=""
# Note: pod_deploy_r5 passes MINRAM as `minRamPerGpu` (64 GB/GPU = 128 GB total host RAM for 51.2 GiB CPU PLE!)
export MINRAM="${MINRAM:-64}"
export CLOUDS="${CLOUDS:-SECURE,COMMUNITY}"

QUEUE_MAX_MIN="${QUEUE_MAX_MIN:-90}"
QUEUE_POLL_S="${QUEUE_POLL_S:-35}"
q_t0=$(date +%s)
while [ ! -s "$SFT_RUN_DIR/ckpt_0050.safetensors" ] && [ ! -s "$SFT_RUN_DIR/ckpt_0075.safetensors" ]; do
    log "Waiting at \$0/h for SFT Step 50 checkpoint ($SFT_RUN_DIR/ckpt_0050.safetensors) so 2x pod has zero idle wait..."
    sleep 20
done
ID=""
while :; do
    log "Requesting 2x GPU pod ($GPUS, COUNT=2, $CLOUDS, DISK=${DISK}GB, MINRAM=${MINRAM}GB, CAP_MIN=${CAP_MIN}m)..."
    out=$(python3 "${POD_DEPLOY_R5:-$SUP/pod_deploy_r5.py}" "$NAME" "${SSH_KEYS_FILE:-$HOME/.ssh/authorized_keys}")
    drc=$?
    read -r ID HOST PORT GPU RATE <<< "$(printf '%s\n' "$out" | tail -1)"
    if [ $drc -eq 0 ] && [ -n "${ID:-}" ]; then
        break
    fi
    if [ $(( $(date +%s) - q_t0 )) -ge $(( QUEUE_MAX_MIN * 60 )) ]; then
        log "Timed out waiting ${QUEUE_MAX_MIN}m for 2x GPU slot (last rc=$drc)"
        exit 80
    fi
    log "2x GPU quota/capacity full (rc=$drc); queued at \$0/h, retrying in ${QUEUE_POLL_S}s..."
    sleep "$QUEUE_POLL_S"
done

T0=$(date +%s)
OUT="$MY_CLOUD/results/$NAME-$ID"
KH="$MY_CLOUD/known_hosts.d"
mkdir -p "$OUT" "$KH"
echo "$NAME $ID $HOST $PORT $GPU $RATE $(date -u '+%FT%TZ')" >> "$MY_CLOUD/pods.txt"
log "2x Pod $ID ($GPU @ \$$RATE/h) live at $HOST:$PORT -> $LOCAL_OUT"

SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KH/$ID"
S="ssh $SSHO -p $PORT root@$HOST"
RS="ssh $SSHO -p $PORT"

collect_live() {
    rsync -a --timeout=90 -e "$RS" "root@$HOST:/workspace/eval_job/results/" "$LOCAL_OUT/" 2>>"$OUT/rsync.err" || true
    rsync -a --timeout=90 -e "$RS" "root@$HOST:/workspace/eval_job/eval.log" "root@$HOST:/workspace/selfdestruct.log" "root@$HOST:/workspace/JOB.json" "$OUT/" 2>>"$OUT/rsync.err" || true
}

end_pod() {
    local rc=$1; shift
    trap '' INT TERM HUP
    log "Ending ($*): syncing results & deleting 2x pod $ID..."
    for try in 1 2 3; do collect_live && break; sleep 5; done
    if python3 "$SUP/pod_deploy.py" --delete "$ID"; then
        log "CONFIRMED DELETED 2x pod $ID ($*); billed $(( ($(date +%s) - T0 + 59) / 60 )) min @ \$$RATE/h"
    else
        log "CRITICAL: DELETE FAILED for 2x pod $ID ($HOST:$PORT)!"
        rc=97
    fi
    exit "$rc"
}

JOB_STARTED=0
trap '[ "$JOB_STARTED" = 1 ] && exit 130 || end_pod 130 "interrupted"' INT TERM HUP

until $S true 2>/dev/null; do
    [ $(( $(date +%s) - T0 )) -lt "$SSH_WAIT_S" ] || end_pod 81 "SSH timeout"
    sleep 8
done

$S 'date +%s > /workspace/SETUP && mkdir -p /workspace/loopedqwen-next/data /workspace/eval_job/results /workspace/ckpts' || end_pod 81 "SETUP failed"

if [ -r "$HOME/.config/hf_r5_cache.token" ]; then
    python3 - <<'PYTOK' | $S 'umask 077 && cat > /dev/shm/.hf_tok' || true
import pathlib
raw = (pathlib.Path.home() / ".config/hf_r5_cache.token").read_text().strip()
tok = raw.split("=", 1)[-1].strip().strip("'").strip('"') if "=" in raw else raw
print(tok, end="")
PYTOK
fi

rsync -a --timeout=120 --exclude '.venv' --exclude '.git' --exclude '__pycache__' --exclude 'data' --exclude 'runs' --exclude 'cloud/results' \
    -e "$RS" "$REPO/" "root@$HOST:/workspace/loopedqwen-next/" || end_pod 81 "repo rsync failed"
rsync -a --timeout=120 -e "$RS" \
    "$REPO/data/eval_hard_suite_final.jsonl" "$REPO/data/rlvr_hard_prompts.jsonl" "root@$HOST:/workspace/loopedqwen-next/data/" || end_pod 81 "data rsync failed"
if [ -s "$LOCAL_OUT/stock_t1_direct52/paired_scorecard.json" ]; then
    log "Uploading existing stock_t1_direct52 scorecard so pod skips redundant 34m Stock T=1 baseline..."
    rsync -a --timeout=90 -e "$RS" "$LOCAL_OUT/stock_t1_direct52" "root@$HOST:/workspace/eval_job/results/" || true
fi

SD_S=$(( (CAP_MIN + 5) * 60 ))
sd=$($S "while IFS= read -r kv; do case \$kv in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export \"\$kv\" ;; esac; done < <(tr '\\0' '\\n' < /proc/1/environ 2>/dev/null)
  if command -v runpodctl >/dev/null && [ -n \"\${RUNPOD_POD_ID:-}\" ]; then
    setsid nohup bash -c 'while IFS= read -r kv; do case \$kv in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export \"\$kv\" ;; esac; done < <(tr \"\\0\" \"\\n\" < /proc/1/environ 2>/dev/null); echo \"\$(date -u +%FT%TZ) [selfdestruct] armed remove in ${SD_S}s for \$RUNPOD_POD_ID\" >> /workspace/selfdestruct.log; sleep $SD_S; runpodctl remove pod \"\$RUNPOD_POD_ID\" >> /workspace/selfdestruct.log 2>&1' >/dev/null 2>&1 </dev/null &
    echo \"armed ok \$RUNPOD_POD_ID\"
  else
    echo \"missing runpodctl\"
  fi")
case "$sd" in *"armed ok"*) log "2x Pod self-destruct armed: $sd" ;; *) end_pod 81 "selfdestruct failed: $sd" ;; esac

read -r -d '' REMOTE_SCRIPT <<EOF
#!/usr/bin/env bash
set -uo pipefail
JOB_DIR="/workspace/eval_job"
MAIN_PID=\$\$
echo \$\$ > "\$JOB_DIR/PID"
touch "\$JOB_DIR/HEARTBEAT"
( while sleep 20; do kill -0 "\$MAIN_PID" 2>/dev/null || exit 0; touch "\$JOB_DIR/HEARTBEAT" 2>/dev/null || true; done ) & HB_PID=\$!
exec >> "\$JOB_DIR/eval.log" 2>&1
finish() { rm -f /dev/shm/.hf_tok; kill "\$HB_PID" 2>/dev/null || true; echo "[pod-2gpu] Finishing rc=\$1 at \$(date -u +%FT%TZ)"; echo "\$1" > "\$JOB_DIR/DONE.tmp" && mv -f "\$JOB_DIR/DONE.tmp" "\$JOB_DIR/DONE"; exit "\$1"; }
trap 'finish \$?' EXIT

export PYTHONUNBUFFERED=1
export PIP_BREAK_SYSTEM_PACKAGES=1
export PYTHONPATH="/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:\${PYTHONPATH:-}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export EVAL_POD_ID="$ID"
export EVAL_GPU_SKU="$GPU"
export EVAL_HOURLY_RATE_USD="$RATE"
[ -r /dev/shm/.hf_tok ] && export HF_TOKEN="\$(cat /dev/shm/.hf_tok)"

echo "=== [0/3] 2-GPU Hardware & RAM Check (\$(date -u +%FT%TZ)) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv || finish 10
free -g
df -h /workspace

PY_BIN=""
for cand in python python3 /opt/conda/bin/python; do
    if command -v "\$cand" >/dev/null 2>&1 && "\$cand" -c "import torch; assert torch.cuda.device_count() >= 2" >/dev/null 2>&1; then
        PY_BIN="\$(command -v "\$cand")"
        break
    fi
done
[ -n "\$PY_BIN" ] || finish 11
echo "[py] Using PY_BIN=\$PY_BIN (\$(\$PY_BIN -V))"

UV_BIN="\$(command -v uv || true)"
if [ -z "\$UV_BIN" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="/workspace/uvbin" UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1 && UV_BIN="/workspace/uvbin/uv" || true
fi
if [ -n "\$UV_BIN" ]; then
    "\$UV_BIN" pip install --python "\$PY_BIN" --system --break-system-packages --quiet \
        "transformers>=5.24.0" "huggingface_hub[hf_transfer,hf_xet]>=1.0.0" safetensors numpy einops || finish 11
    "\$UV_BIN" pip install --python "\$PY_BIN" --system --break-system-packages --no-deps --reinstall --quiet "fla-core==0.4.0" "flash-linear-attention==0.4.0" || true
else
    "\$PY_BIN" -m pip install --break-system-packages --quiet --upgrade \
        "transformers>=5.24.0" "huggingface_hub[hf_transfer,hf_xet]>=1.0.0" safetensors numpy einops || finish 11
    "\$PY_BIN" -m pip install --break-system-packages --no-deps --force-reinstall --quiet "fla-core==0.4.0" "flash-linear-attention==0.4.0" || true
fi

echo "=== [0.5/3] Pre-Download 2-GPU Cached GDN + BatchedLoopedKVGenerator + RLVR Smoke Gate ==="
"\$PY_BIN" -c "
import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedDeltaNet
from looped_qwen_next.anchor_store import ShardedFP8Embedding
from looped_qwen_next.h200_kernels import FP8RoutedExperts, QSASelection, block_sparse_qsa_attention
from looped_qwen_next.infer_cache import _cached_gdn_forward_gva_safe
from looped_qwen_next import model as lq_model
ple_cpu = ShardedFP8Embedding(64, 32, device='cpu')
ple_out = ple_cpu(torch.randint(0, 64, (2, 8)))
assert ple_out.shape == (2, 8, 32) and ple_out.device.type == 'cpu'
cfg = Qwen4ExpTextConfig.from_dict({'hidden_size': 128, 'linear_num_key_heads': 2, 'linear_key_head_dim': 32, 'linear_num_value_heads': 6, 'linear_value_head_dim': 32, 'num_hidden_layers': 1, 'layer_types': ['linear_attention']})
# Explicitly test BOTH cuda:0 AND cuda:1 while current_device == 0 to verify multi-GPU Triton context binding!
torch.cuda.set_device(0)
for dev_i in [0, 1]:
    d = f'cuda:{dev_i}'
    gdn = Qwen4ExpTextGatedDeltaNet(cfg, 0).to(d).bfloat16()
    c = DynamicCache(config=cfg)
    x = torch.randn(2, 16, 128, device=d, dtype=torch.bfloat16)
    y_pre = _cached_gdn_forward_gva_safe(gdn, x, cache=c)
    y_dec = _cached_gdn_forward_gva_safe(gdn, x[:, :1], cache=c)
    # Also test FP8RoutedExperts forward + backward VJP on cuda:1 while current_device == 0!
    exp = FP8RoutedExperts(
        torch.zeros((4, 256, 128), dtype=torch.float8_e4m3fn, device=d),
        torch.zeros((4, 128, 128), dtype=torch.float8_e4m3fn, device=d),
        torch.ones((4, 2, 1), dtype=torch.float32, device=d),
        torch.ones((4, 1, 1), dtype=torch.float32, device=d),
    )
    xm = torch.randn((32, 128), device=d, dtype=torch.bfloat16, requires_grad=True)
    sel_m = torch.randint(0, 4, (32, 2), device=d)
    rw_m = torch.full((32, 2), 0.5, device=d, dtype=torch.bfloat16, requires_grad=True)
    exp(xm, sel_m, rw_m).sum().backward()
    torch.cuda.synchronize(d)
# Verify real-dimension B=26 batched QSA prefill (`Hq=24, Hkv=2, Dh=256, S=2048`) uses < 5 GiB VRAM!
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    qb = torch.randn((26, 24, 2048, 256), device='cuda', dtype=torch.bfloat16)
    kb = torch.randn((26, 2, 2048, 256), device='cuda', dtype=torch.bfloat16)
    vb = torch.randn((26, 2, 2048, 256), device='cuda', dtype=torch.bfloat16)
    sb = QSASelection(selected_blocks=torch.randint(0, 512, (26, 2048, 512), device='cuda'), num_complete_blocks=512, compress_ratio=4)
    ob = block_sparse_qsa_attention(qb, kb, vb, sb, 256**-0.5)
    torch.cuda.synchronize()
    qsa_b26_gib = torch.cuda.max_memory_allocated() / (1024**3)
    assert qsa_b26_gib < 6.0, f'Batched B=26 QSA peak too high: {qsa_b26_gib:.2f} GiB'
    del qb, kb, vb, sb, ob
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    exp_big = FP8RoutedExperts(
        torch.zeros((16, 2048, 2560), dtype=torch.float8_e4m3fn, device='cuda'),
        torch.zeros((16, 2560, 1024), dtype=torch.float8_e4m3fn, device='cuda'),
        torch.ones((16, 16, 20), dtype=torch.float32, device='cuda'),
        torch.ones((16, 20, 8), dtype=torch.float32, device='cuda'),
    )
    xb_moe = torch.randn((33280, 2560), device='cuda', dtype=torch.bfloat16)
    sel_b = torch.randint(0, 16, (33280, 10), device='cuda')
    rw_b = torch.full((33280, 10), 0.1, device='cuda', dtype=torch.bfloat16)
    ob_moe = exp_big(xb_moe, sel_b, rw_b)
    torch.cuda.synchronize()
    moe_b26_gib = torch.cuda.max_memory_allocated() / (1024**3)
    assert moe_b26_gib < 5.0, f'Batched B=26 MoE peak too high: {moe_b26_gib:.2f} GiB'
print(f'2GPU_PREFLIGHT_OK HAS_FLA: {lq_model.HAS_FLA} B26_QSA_PEAK={qsa_b26_gib:.2f}GiB B26_MOE_PEAK={moe_b26_gib:.2f}GiB shapes:', y_pre.shape, y_dec.shape)
" || finish 12

echo "=== [1/3] Downloading Qwen/Qwen3.8-Flash-Next-FP8 (full_text) ==="
MODEL_DIR="/workspace/models/Qwen3.8-Flash-Next-FP8"
"\$PY_BIN" -c "
from looped_qwen_next.anchor_store import download_fp8_shards_selective
download_fp8_shards_selective('Qwen/Qwen3.8-Flash-Next-FP8', '\$MODEL_DIR', mode='full_text', core_start=16)
" || finish 13

echo "=== [2/3] Starting Warm 2-GPU Eval + Co-Resident GSPO RLVR Worker ==="
"\$PY_BIN" /workspace/loopedqwen-next/scripts/run_blackwell_eval_and_rlvr_daemon.py \
    --model-path "\$MODEL_DIR" \
    --ckpt-inbox "/workspace/ckpts" \
    --eval-jsonl "/workspace/loopedqwen-next/data/eval_hard_suite_final.jsonl" \
    --prompts-jsonl "/workspace/loopedqwen-next/data/rlvr_hard_prompts.jsonl" \
    --out-dir "\$JOB_DIR/results" \
    --rlvr-steps "$RLVR_STEPS" || finish 14

trap - EXIT
finish 0
EOF

printf '%s\n' "$REMOTE_SCRIPT" | $S "cat > /workspace/eval_job/run_eval.sh && chmod +x /workspace/eval_job/run_eval.sh" || end_pod 81 "write run_eval.sh failed"
st=$($S "rm -f /workspace/eval_job/DONE /workspace/eval_job/PID
  setsid nohup bash /workspace/eval_job/run_eval.sh >/dev/null 2>&1 </dev/null &
  for i in \$(seq 1 30); do [ -s /workspace/eval_job/PID ] && break; sleep 1; done
  [ -s /workspace/eval_job/PID ] && echo \"started \$(cat /workspace/eval_job/PID) \$(date +%s)\"" 2>/dev/null)
case "$st" in started*) ;; *) end_pod 81 "eval failed to start: $st" ;; esac
read -r _ JPID STARTED <<< "$st"
JOB_STARTED=1

job_json=$(python3 -c 'import json, sys; a=sys.argv[1:]; print(json.dumps({"name":a[0],"pid_file":a[1],"done_file":a[2],"results":a[3],"cap_min":int(a[4]),"started_at":int(a[5]),"progress_file":a[6],"logs":a[7:]}))' \
    "$NAME" "/workspace/eval_job/PID" "/workspace/eval_job/DONE" "/workspace/eval_job/results" "$CAP_MIN" "$STARTED" \
    "/workspace/eval_job/HEARTBEAT" "/workspace/eval_job/eval.log" "/workspace/selfdestruct.log")
printf '%s\n' "$job_json" | $S "cat > /workspace/JOB.json.tmp && mv -f /workspace/JOB.json.tmp /workspace/JOB.json"
log "2x JOB.json registered with supervisor: $job_json"

pushed_75=0
pushed_300=0
last_sync=0

while :; do
    # Automatically push Canary-75 and SFT-300 checkpoints to warm 2-GPU pod as soon as they appear locally!
    if [ "$pushed_75" = 0 ] && [ -s "$SFT_RUN_DIR/ckpt_0075.safetensors" ] && [ -s "$SFT_RUN_DIR/ckpt_0075.json" ]; then
        log "Pushing Canary-75 (ckpt_0075.safetensors) to warm 2x pod $ID..."
        if rsync -a --timeout=90 -e "$RS" "$SFT_RUN_DIR/ckpt_0075.safetensors" "$SFT_RUN_DIR/ckpt_0075.json" "root@$HOST:/workspace/ckpts/" && $S 'touch /workspace/ckpts/READY_0075'; then
            pushed_75=1
            log "ckpt_0075 pushed & READY_0075 signaled on $ID!"
        fi
    fi
    if [ "$pushed_300" = 0 ] && [ -s "$SFT_RUN_DIR/ckpt_0300.safetensors" ] && [ -s "$SFT_RUN_DIR/ckpt_0300.json" ]; then
        log "Pushing SFT-300 (ckpt_0300.safetensors) to warm 2x pod $ID..."
        if rsync -a --timeout=90 -e "$RS" "$SFT_RUN_DIR/ckpt_0300.safetensors" "$SFT_RUN_DIR/ckpt_0300.json" "root@$HOST:/workspace/ckpts/" && $S 'touch /workspace/ckpts/READY_0300'; then
            pushed_300=1
            log "ckpt_0300 pushed & READY_0300 signaled on $ID!"
        fi
    fi

    st=$($S 'if [ -f /workspace/eval_job/DONE ]; then echo "done $(cat /workspace/eval_job/DONE)"; elif kill -0 $(cat /workspace/eval_job/PID 2>/dev/null) 2>/dev/null; then echo alive; else echo dead; fi' 2>/dev/null)
    case "$st" in
        done*) RC=$(echo "${st#done }" | tr -d ' \r\n'); end_pod "${RC:-0}" "finished rc=$RC" ;;
        dead) end_pod 82 "died without DONE" ;;
        alive)
            if [ $(( $(date +%s) - last_sync )) -ge 60 ]; then collect_live; last_sync=$(date +%s); fi ;;
    esac
    [ $(( $(date +%s) - T0 )) -le $(( CAP_MIN * 60 )) ] || end_pod 84 "cap reached"
    sleep "$POLL_S"
done
