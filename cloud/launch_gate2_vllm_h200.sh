#!/usr/bin/env bash
# Supervised 1x H200 / B200 `vLLM 0.34.0` Launcher for Exact `24k` Gate-2 Greedy Eval (`<= $6.80` Hard Cap)
set -uo pipefail

if [ -z "${_FROZEN:-}" ]; then
    export _ORIG_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    t=$(mktemp -t launch_gate2_h200)
    cp "$0" "$t"
    _FROZEN=1 exec bash "$t" "$@"
fi

MAX_BUDGET_USD="${MAX_BUDGET_USD:-5.00}"
SCRIPT_DIR="${_ORIG_SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
SUP="${SUP:-${REPO}/../cloud_supervisor}"
POD_DEPLOY_R5="${POD_DEPLOY_R5:-${SUP}/pod_deploy_r5.py}"
MY_CLOUD="$REPO/cloud"
MERGED_CKPT="$REPO/runs/option2_merge_v31/merged_checkpoints/ckpt_merged_v3.safetensors"
MERGED_META="$REPO/runs/option2_merge_v31/merged_checkpoints/ckpt_merged_v3.json"
LOCAL_OUT="$REPO/runs/option2_merge_v31/eval_vllm_gate2_24k"
NAME="eval-qwen4next-gate2vllm"
POLL_S=25
SSH_WAIT_S=360

mkdir -p "$MY_CLOUD/known_hosts.d" "$MY_CLOUD/results" "$LOCAL_OUT"
log() { echo "$(date '+%F %T') [qwen4-gate2vllm] $*"; }

for req in "$MERGED_CKPT" "$MERGED_META" "$REPO/data/eval_gate2_24k_aligned.jsonl"; do
    [ -s "$req" ] || { log "ERROR: Missing required local artifact $req"; exit 2; }
done

export SUP_DIR="$SUP"
export IMAGE="${IMAGE:-runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404}"
export GPUS="${GPUS:-NVIDIA H200,NVIDIA H200 NVL,NVIDIA B200}"
export COUNT=1
export DISK="${DISK:-320}"
export VOLUME=0
export MINCUDA="${MINCUDA:-13.0}"
export MINRAM="${MINRAM:-135}"
export CLOUDS="${CLOUDS:-SECURE,COMMUNITY}"

QUEUE_MAX_MIN="${QUEUE_MAX_MIN:-180}"
QUEUE_POLL_S="${QUEUE_POLL_S:-35}"
q_t0=$(date +%s)
ID=""
while :; do
    log "Requesting 1x H200/B200 pod ($GPUS, COUNT=1, CLOUDS=$CLOUDS, DISK=${DISK}GB, MINRAM=${MINRAM}GB, MAX_BUDGET=\$${MAX_BUDGET_USD})..."
    out=$(python3 "$POD_DEPLOY_R5" "$NAME" "${SSH_KEYS_FILE:-$HOME/.ssh/authorized_keys}")
    drc=$?
    read -r ID HOST PORT GPU RATE <<< "$(printf '%s\n' "$out" | tail -1)"
    if [ $drc -eq 0 ] && [ -n "${ID:-}" ]; then
        break
    fi
    if [ $(( $(date +%s) - q_t0 )) -ge $(( QUEUE_MAX_MIN * 60 )) ]; then
        log "Timed out waiting ${QUEUE_MAX_MIN}m for 1x H200/B200 slot (last rc=$drc)"
        exit 80
    fi
    log "1x H200/B200 slot busy (rc=$drc); queued at \$0/h, retrying in ${QUEUE_POLL_S}s..."
    sleep "$QUEUE_POLL_S"
done

CAP_MIN=$(python3 -c "rate = max(0.5, float('$RATE')); cap = int((float('$MAX_BUDGET_USD') / rate) * 60.0) - 3; print(max(35, min(140, cap)))")
T0=$(date +%s)
OUT="$MY_CLOUD/results/$NAME-$ID"
KH="$MY_CLOUD/known_hosts.d"
mkdir -p "$OUT" "$KH"
echo "$NAME $ID $HOST $PORT $GPU $RATE $(date -u '+%FT%TZ')" >> "$MY_CLOUD/pods.txt"
log "1x Pod $ID ($GPU @ \$$RATE/h -> dynamic CAP_MIN=${CAP_MIN}m <= \$${MAX_BUDGET_USD}) live at $HOST:$PORT -> $LOCAL_OUT"

SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KH/$ID"
S="ssh $SSHO -p $PORT root@$HOST"
RS="ssh $SSHO -p $PORT"

collect_live() {
    rsync -a --timeout=90 -e "$RS" "root@$HOST:/workspace/gate2_job/results/" "$LOCAL_OUT/" 2>>"$OUT/rsync.err" || true
    rsync -a --timeout=90 -e "$RS" "root@$HOST:/workspace/gate2_job/gate2.log" "root@$HOST:/workspace/selfdestruct.log" "root@$HOST:/workspace/JOB.json" "$OUT/" 2>>"$OUT/rsync.err" || true
}

end_pod() {
    local rc=$1; shift
    trap '' INT TERM HUP
    log "Ending ($*): syncing Gate-2 vLLM scorecards & deleting 1x pod $ID..."
    for try in 1 2 3; do collect_live && break; sleep 5; done
    billed_min=$(( ($(date +%s) - T0 + 59) / 60 ))
    billed_usd=$(python3 -c "print(f'{($billed_min / 60.0) * float(\"$RATE\"):.2f}')")
    if python3 "$SUP/pod_deploy.py" --delete "$ID"; then
        log "CONFIRMED DELETED 1x pod $ID ($*); billed ${billed_min}m @ \$$RATE/h = \$${billed_usd}"
    else
        log "CRITICAL: DELETE FAILED for 1x pod $ID ($HOST:$PORT)!"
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

$S 'date +%s > /workspace/SETUP && mkdir -p /workspace/loopedqwen-next/data /workspace/merged_ckpt /workspace/gate2_job/results' || end_pod 81 "SETUP failed"

if [ -r "$HOME/.config/hf_r5_cache.token" ]; then
    python3 - <<'PYTOK' | $S 'umask 077 && cat > /dev/shm/.hf_tok' || true
import pathlib
raw = (pathlib.Path.home() / ".config/hf_r5_cache.token").read_text().strip()
tok = raw.split("=", 1)[-1].strip().strip("'").strip('"') if "=" in raw else raw
print(tok, end="")
PYTOK
fi

log "Uploading repo source, ckpt_merged_v3.safetensors, and eval_gate2_24k_aligned.jsonl..."
rsync -a --timeout=120 --exclude '.venv' --exclude '.git' --exclude '__pycache__' --exclude 'data' --exclude 'runs' --exclude 'cloud/results' \
    -e "$RS" "$REPO/" "root@$HOST:/workspace/loopedqwen-next/" || end_pod 81 "repo rsync failed"
rsync -a --timeout=180 -e "$RS" \
    "$MERGED_CKPT" "$MERGED_META" "root@$HOST:/workspace/merged_ckpt/" || end_pod 81 "ckpt rsync failed"
rsync -a --timeout=180 -e "$RS" \
    "$REPO/data/eval_gate2_24k_aligned.jsonl" "root@$HOST:/workspace/loopedqwen-next/data/" || end_pod 81 "data rsync failed"

SD_S=$(( (CAP_MIN + 3) * 60 ))
sd=$($S "while IFS= read -r kv; do case \$kv in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export \"\$kv\" ;; esac; done < <(tr '\\0' '\\n' < /proc/1/environ 2>/dev/null)
  if command -v runpodctl >/dev/null && [ -n \"\${RUNPOD_POD_ID:-}\" ]; then
    setsid nohup bash -c 'while IFS= read -r kv; do case \$kv in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export \"\$kv\" ;; esac; done < <(tr \"\\0\" \"\\n\" < /proc/1/environ 2>/dev/null); echo \"\$(date -u +%FT%TZ) [selfdestruct] armed remove in ${SD_S}s for \$RUNPOD_POD_ID\" >> /workspace/selfdestruct.log; sleep $SD_S; runpodctl remove pod \"\$RUNPOD_POD_ID\" >> /workspace/selfdestruct.log 2>&1' >/dev/null 2>&1 </dev/null &
    echo \"armed ok \$RUNPOD_POD_ID\"
  else
    echo \"missing runpodctl\"
  fi")
case "$sd" in *"armed ok"*) log "Pod self-destruct armed (${CAP_MIN}m + 3m): $sd" ;; *) end_pod 81 "selfdestruct failed: $sd" ;; esac

read -r -d '' REMOTE_SCRIPT <<EOF
#!/usr/bin/env bash
set -uo pipefail
JOB_DIR="/workspace/gate2_job"
MAIN_PID=\$\$
echo \$\$ > "\$JOB_DIR/PID"
touch "\$JOB_DIR/HEARTBEAT"
( while sleep 20; do kill -0 "\$MAIN_PID" 2>/dev/null || exit 0; touch "\$JOB_DIR/HEARTBEAT" 2>/dev/null || true; done ) & HB_PID=\$!
exec >> "\$JOB_DIR/gate2.log" 2>&1
finish() { rm -f /dev/shm/.hf_tok; kill "\$HB_PID" 2>/dev/null || true; echo "[pod-gate2] Finishing rc=\$1 at \$(date -u +%FT%TZ)"; echo "\$1" > "\$JOB_DIR/DONE.tmp" && mv -f "\$JOB_DIR/DONE.tmp" "\$JOB_DIR/DONE"; exit "\$1"; }
trap 'finish \$?' EXIT

export PYTHONUNBUFFERED=1
export PIP_BREAK_SYSTEM_PACKAGES=1
export PYTHONPATH="/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:\${PYTHONPATH:-}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export EVAL_POD_ID="$ID"
export EVAL_GPU_SKU="$GPU"
export EVAL_HOURLY_RATE_USD="$RATE"
[ -r /dev/shm/.hf_tok ] && export HF_TOKEN="\$(cat /dev/shm/.hf_tok)"

echo "=== [0/3] 1x H200/B200 Hardware, Host RAM & Disk Check (\$(date -u +%FT%TZ)) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv || finish 10
free -g
df -h /workspace

PY_BIN=""
for cand in python python3 /opt/conda/bin/python; do
    if command -v "\$cand" >/dev/null 2>&1 && "\$cand" -c "import torch; assert torch.cuda.device_count() >= 1" >/dev/null 2>&1; then
        PY_BIN="\$(command -v "\$cand")"
        break
    fi
done
[ -n "\$PY_BIN" ] || finish 11
echo "[py] Using PY_BIN=\$PY_BIN (\$(\$PY_BIN -V))"

command -v git >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq git >/dev/null 2>&1) || true
UV_BIN="\$(command -v uv || true)"
if [ -z "\$UV_BIN" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="/workspace/uvbin" UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1 && UV_BIN="/workspace/uvbin/uv" || true
fi
if [ -n "\$UV_BIN" ]; then
    "\$UV_BIN" pip install --python "\$PY_BIN" --system --break-system-packages \
        "vllm==0.34.0" "huggingface_hub[hf_xet]" safetensors numpy einops \
        "git+https://github.com/alesha-pro/Strata.git@feat/looped-qwen4exp#subdirectory=vllm_looped_qwen38" || finish 11
    "\$UV_BIN" pip install --python "\$PY_BIN" --system --break-system-packages flashinfer-cubin 2>/dev/null || true
else
    "\$PY_BIN" -m pip install --break-system-packages --upgrade \
        "vllm==0.34.0" "huggingface_hub[hf_xet]" safetensors numpy einops \
        "git+https://github.com/alesha-pro/Strata.git@feat/looped-qwen4exp#subdirectory=vllm_looped_qwen38" || finish 11
    "\$PY_BIN" -m pip install --break-system-packages flashinfer-cubin 2>/dev/null || true
fi

echo "=== [0.5/3] Instant CUDA 13 + vLLM 0.34.0 Pre-Download Gate ==="
"\$PY_BIN" -c "import torch, vllm; print('CUDA13_VLLM_OK:', torch.cuda.get_device_name(0), 'vllm=' + vllm.__version__)" || finish 12

echo "=== [1/3] Downloading Qwen/Qwen3.8-Flash-Next-FP8 (full_text) ==="
MODEL_DIR="/workspace/models/Qwen3.8-Flash-Next-FP8"
"\$PY_BIN" -c "
from looped_qwen_next.anchor_store import download_fp8_shards_selective
download_fp8_shards_selective('Qwen/Qwen3.8-Flash-Next-FP8', '\$MODEL_DIR', mode='full_text', core_start=16)
" || finish 13

echo "=== [2/3] Running vLLM 0.34.0 Exact 24k Gate-2 Greedy Evaluation on ckpt_merged_v3.safetensors ==="
"\$PY_BIN" /workspace/loopedqwen-next/scripts/eval_gate2_vllm_h200.py \
    --model-path "\$MODEL_DIR" \
    --ckpt "/workspace/merged_ckpt/ckpt_merged_v3.safetensors" \
    --eval-jsonl "/workspace/loopedqwen-next/data/eval_gate2_24k_aligned.jsonl" \
    --out-dir "\$JOB_DIR/results" \
    --max-tokens-xhigh 24576 \
    --max-tokens-direct 2048 || finish 14

trap - EXIT
finish 0
EOF

printf '%s\n' "$REMOTE_SCRIPT" | $S "cat > /workspace/gate2_job/run_gate2.sh && chmod +x /workspace/gate2_job/run_gate2.sh" || end_pod 81 "write run_gate2.sh failed"
st=$($S "rm -f /workspace/gate2_job/DONE /workspace/gate2_job/PID
  setsid nohup bash /workspace/gate2_job/run_gate2.sh >/dev/null 2>&1 </dev/null &
  for i in \$(seq 1 30); do [ -s /workspace/gate2_job/PID ] && break; sleep 1; done
  [ -s /workspace/gate2_job/PID ] && echo \"started \$(cat /workspace/gate2_job/PID) \$(date +%s)\"" 2>/dev/null)
case "$st" in started*) ;; *) end_pod 81 "run_gate2.sh failed to start: $st" ;; esac
read -r _ JPID STARTED <<< "$st"
JOB_STARTED=1

job_json=$(python3 -c 'import json, sys; a=sys.argv[1:]; print(json.dumps({"name":a[0],"pid_file":a[1],"done_file":a[2],"results":a[3],"cap_min":int(a[4]),"started_at":int(a[5]),"progress_file":a[6],"logs":a[7:]}))' \
    "$NAME" "/workspace/gate2_job/PID" "/workspace/gate2_job/DONE" "/workspace/gate2_job/results" "$CAP_MIN" "$STARTED" \
    "/workspace/gate2_job/HEARTBEAT" "/workspace/gate2_job/gate2.log" "/workspace/selfdestruct.log")
printf '%s\n' "$job_json" | $S "cat > /workspace/JOB.json.tmp && mv -f /workspace/JOB.json.tmp /workspace/JOB.json"
log "JOB.json registered with supervisor: $job_json"

last_sync=0
while :; do
    st=$($S 'if [ -f /workspace/gate2_job/DONE ]; then echo "done $(cat /workspace/gate2_job/DONE)"; elif kill -0 $(cat /workspace/gate2_job/PID 2>/dev/null) 2>/dev/null; then echo alive; else echo dead; fi' 2>/dev/null)
    case "$st" in
        done*) RC=$(echo "${st#done }" | tr -d ' \r\n'); end_pod "${RC:-0}" "finished rc=$RC" ;;
        dead) end_pod 82 "died without DONE" ;;
        alive)
            if [ $(( $(date +%s) - last_sync )) -ge 60 ]; then
                collect_live
                last_sync=$(date +%s)
            fi
            ;;
    esac
    if [ $(( $(date +%s) - T0 )) -ge $(( CAP_MIN * 60 )) ]; then
        end_pod 84 "dynamic budget cap (${CAP_MIN}m) reached"
    fi
    sleep "$POLL_S"
done
