#!/usr/bin/env bash
# Supervised 1x H200 Launcher for Looped Qwen3.8-Flash-Next Stage 1 (`Canary-75 -> SFT-300`)
# Uses `pod_deploy.py` (`loop-qwen4next-sft`) so the live
# M5 `pod_watchdog.py` v3 supervisor monitors the pod, while keeping all local logs/checkpoints
# isolated inside `./cloud/`.
set -uo pipefail

# Self-freeze so editing files mid-run can never corrupt the running bash launcher
if [ -z "${_FROZEN:-}" ]; then
    t=$(mktemp -t launch_sft_h200)
    cp "$0" "$t"
    _FROZEN=1 exec bash "$t" "$@"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
SUP="${SUP:-${REPO}/../cloud_supervisor}"
MY_CLOUD="$REPO/cloud"
RUNS_LOCAL="$REPO/runs/sft_loop_v1"
NAME="${1:-loop-qwen4next-sft}"
CAP_MIN="${CAP_MIN:-180}"
POLL_S="${POLL_S:-20}"
STALL_MIN="${STALL_MIN:-15}"
STATUS_EVERY_S="${STATUS_EVERY_S:-240}"
UNREACH_END_MIN="${UNREACH_END_MIN:-15}"
SSH_WAIT_S="${SSH_WAIT_S:-360}"

mkdir -p "$MY_CLOUD/known_hosts.d" "$MY_CLOUD/results" "$RUNS_LOCAL"

log() { echo "$(date '+%F %T') [qwen4-sft-launch] $*"; }
mt() { stat -f %m "$1" 2>/dev/null || stat -c %Y "$1" 2>/dev/null || echo 0; }

case "$NAME" in
    loop-*|probe-*|main-*|eval-*) ;;
    *) log "ERROR: name '$NAME' must start with loop-/probe-/main-/eval- for pod_watchdog supervision"; exit 2 ;;
esac

export SUP_DIR="$SUP"
export IMAGE="${IMAGE:-runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404}"
# Prefer 1x H200 (141 GB, $3.59/h Community, pins 100% of suffix in VRAM); auto-falls back to RTX PRO 6000 Blackwell (96 GB)
# or H100 NVL (94 GB, $2.59/h Community) using `--pin-layers auto` (`16-31` in VRAM) if H200 is busy!
export GPUS="${GPUS:-NVIDIA H200,NVIDIA RTX PRO 6000 Blackwell Server Edition,NVIDIA H100 NVL}"
export COUNT=1
export DISK="${DISK:-280}"
export VOLUME=0
export MINCUDA="${MINCUDA:-}"
export MINRAM="${MINRAM:-160}"
# Avoid wedged Community H200 host <wedged-host> (`CUDA-capable device(s) is/are busy or unavailable`)
export CLOUDS="${CLOUDS:-SECURE}"

QUEUE_MAX_MIN="${QUEUE_MAX_MIN:-90}"
QUEUE_POLL_S="${QUEUE_POLL_S:-30}"
rm -f "$MY_CLOUD/sft_active_pod_id" 2>/dev/null || true
q_t0=$(date +%s)
ID=""
while :; do
    log "Requesting 1x GPU pod via pod_deploy_r5.py ($CLOUDS, DISK=${DISK}GB, CAP_MIN=${CAP_MIN}m)..."
    out=$(python3 "${POD_DEPLOY_R5:-$SUP/pod_deploy_r5.py}" "$NAME" "${SSH_KEYS_FILE:-$HOME/.ssh/authorized_keys}")
    drc=$?
    read -r ID HOST PORT GPU RATE <<< "$(printf '%s\n' "$out" | tail -1)"
    if [ $drc -eq 0 ] && [ -n "${ID:-}" ]; then
        break
    fi
    if [ $(( $(date +%s) - q_t0 )) -ge $(( QUEUE_MAX_MIN * 60 )) ]; then
        log "Timed out waiting ${QUEUE_MAX_MIN}m for GPU slot (last rc=$drc)"
        exit 80
    fi
    log "GPU quota/capacity full (rc=$drc); queued at \$0/h, retrying in ${QUEUE_POLL_S}s..."
    sleep "$QUEUE_POLL_S"
done

T0=$(date +%s)
OUT="$MY_CLOUD/results/$NAME-$ID"
KH="$MY_CLOUD/known_hosts.d"
mkdir -p "$OUT" "$KH"
echo "$ID" > "$MY_CLOUD/sft_active_pod_id"
echo "$NAME $ID $HOST $PORT $GPU $RATE $(date -u '+%FT%TZ')" >> "$MY_CLOUD/pods.txt"
log "Pod $ID ($GPU @ \$$RATE/h) live at $HOST:$PORT -> $OUT"

SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KH/$ID"
S="ssh $SSHO -p $PORT root@$HOST"
RS="ssh $SSHO -p $PORT"

collect_live() {
    rsync -a --timeout=90 -e "$RS" \
        "root@$HOST:/workspace/sft_job/results/" "$RUNS_LOCAL/" 2>>"$OUT/rsync.err" || true
    rsync -a --timeout=90 -e "$RS" \
        "root@$HOST:/workspace/sft_job/sft.log" \
        "root@$HOST:/workspace/selfdestruct.log" \
        "root@$HOST:/workspace/JOB.json" \
        "$OUT/" 2>>"$OUT/rsync.err" || true
}

end_pod() {
    local rc=$1; shift
    trap '' INT TERM HUP
    log "Ending ($*): syncing final artifacts & deleting pod $ID..."
    for try in 1 2 3; do
        collect_live && break
        sleep 5
    done
    cp -rf "$RUNS_LOCAL/." "$OUT/results_copy/" 2>/dev/null || true
    if python3 "$SUP/pod_deploy.py" --delete "$ID"; then
        log "CONFIRMED DELETED pod $ID ($*); billed $(( ($(date +%s) - T0 + 59) / 60 )) min @ \$$RATE/h"
    else
        log "CRITICAL: DELETE FAILED for pod $ID ($HOST:$PORT) — check immediately!"
        rc=97
    fi
    exit "$rc"
}

JOB_STARTED=0
on_sig() {
    [ "$JOB_STARTED" = 1 ] || end_pod 130 "interrupted during setup"
    log "Launcher interrupted; pod $ID remains guarded by pod_watchdog (JOB.json cap=$CAP_MIN min) + pod selfdestruct.sh"
    exit 130
}
trap on_sig INT TERM HUP

until $S true 2>/dev/null; do
    [ $(( $(date +%s) - T0 )) -lt "$SSH_WAIT_S" ] || end_pod 81 "SSH timeout"
    sleep 8
done

$S 'date +%s > /workspace/SETUP && mkdir -p /workspace/loopedqwen-next/data /workspace/sft_job/results' || end_pod 81 "SETUP write failed"

log "Pushing repo source & train_wave12_tokenized.jsonl (16 MB) to pod..."
rsync -a --timeout=120 \
    --exclude '.venv' --exclude '.git' --exclude '__pycache__' --exclude 'data' --exclude 'runs' --exclude 'cloud/results' \
    -e "$RS" "$REPO/" "root@$HOST:/workspace/loopedqwen-next/" || end_pod 81 "repo rsync failed"
rsync -a --timeout=120 -e "$RS" \
    "$REPO/data/train_wave12_tokenized.jsonl" "root@$HOST:/workspace/loopedqwen-next/data/train_wave12_tokenized.jsonl" || end_pod 81 "data rsync failed"

# Optional RAM-only HF PRO token injection (never echoed, never written to disk, wiped on EXIT)
if [ -r "$HOME/.config/hf_r5_cache.token" ]; then
    python3 - <<'PYTOK' | $S 'umask 077 && cat > /dev/shm/.hf_tok' || true
import pathlib
raw = (pathlib.Path.home() / ".config/hf_r5_cache.token").read_text().strip()
tok = raw.split("=", 1)[-1].strip().strip("'").strip('"') if "=" in raw else raw
print(tok, end="")
PYTOK
fi

# Arm pod-side self-destruct (`CAP_MIN + 5 min`) matching `launch_mxfp4_test.sh` (scoped pod token allows `remove pod`, not `get pod`)
SD_S=$(( (CAP_MIN + 5) * 60 ))
sd=$($S "while IFS= read -r kv; do case \$kv in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export \"\$kv\" ;; esac; done < <(tr '\\0' '\\n' < /proc/1/environ 2>/dev/null)
  if command -v runpodctl >/dev/null && [ -n \"\${RUNPOD_POD_ID:-}\" ]; then
    setsid nohup bash -c 'while IFS= read -r kv; do case \$kv in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export \"\$kv\" ;; esac; done < <(tr \"\\0\" \"\\n\" < /proc/1/environ 2>/dev/null); echo \"\$(date -u +%FT%TZ) [selfdestruct] armed remove in ${SD_S}s for \$RUNPOD_POD_ID\" >> /workspace/selfdestruct.log; sleep $SD_S; runpodctl remove pod \"\$RUNPOD_POD_ID\" >> /workspace/selfdestruct.log 2>&1' >/dev/null 2>&1 </dev/null &
    echo \"armed ok \$RUNPOD_POD_ID\"
  else
    echo \"missing runpodctl or RUNPOD_POD_ID\"
  fi")
case "$sd" in
    *"armed ok"*) log "Pod self-destruct armed: $sd" ;;
    *) end_pod 81 "Pod self-destruct failed to arm: $sd" ;;
esac

st=$($S "rm -f /workspace/sft_job/DONE /workspace/sft_job/PID
  chmod +x /workspace/loopedqwen-next/cloud/run_pod_sft.sh
  setsid nohup bash /workspace/loopedqwen-next/cloud/run_pod_sft.sh >/dev/null 2>&1 </dev/null &
  for i in \$(seq 1 30); do [ -s /workspace/sft_job/PID ] && break; sleep 1; done
  [ -s /workspace/sft_job/PID ] && echo \"started \$(cat /workspace/sft_job/PID) \$(date +%s)\"" 2>/dev/null)
case "$st" in
    started*) ;;
    *) end_pod 81 "run_pod_sft.sh failed to start: '$st'" ;;
esac
read -r _ JPID STARTED <<< "$st"
JOB_STARTED=1
log "Remote SFT job started (PID=$JPID, started_at=$STARTED)"

job_json=$(python3 -c 'import json, sys
a = sys.argv[1:]
print(json.dumps({"name": a[0], "pid_file": a[1], "done_file": a[2], "results": a[3], "cap_min": int(a[4]), "started_at": int(a[5]), "progress_file": a[6], "logs": a[7:]}))' \
    "$NAME" "/workspace/sft_job/PID" "/workspace/sft_job/DONE" "/workspace/sft_job/results" "$CAP_MIN" "$STARTED" \
    "/workspace/sft_job/HEARTBEAT" "/workspace/sft_job/sft.log" "/workspace/selfdestruct.log")

w=$(printf '%s\n' "$job_json" | $S "cat > /workspace/JOB.json.tmp && mv -f /workspace/JOB.json.tmp /workspace/JOB.json && echo written" 2>&1)
[ "$(printf '%s\n' "$w" | tail -1)" = "written" ] || end_pod 81 "Failed writing /workspace/JOB.json: $w"
log "JOB.json registered with supervisor: $job_json"

prev=""
fails=0
unreach_t=""
last_sz=-1
last_chg=$(date +%s)
last_sync=0
canary_logged=0
RC=0
why=""

while :; do
    st=$($S 'if [ -f /workspace/sft_job/DONE ]; then echo "done $(cat /workspace/sft_job/DONE)"; elif kill -0 $(cat /workspace/sft_job/PID 2>/dev/null) 2>/dev/null; then set -- $(wc -c /workspace/sft_job/sft.log 2>/dev/null | tail -1); echo "alive ${1:-0}"; else echo dead; fi' 2>/dev/null)
    s=${st%% *}
    case "$s" in done|alive|dead) ;; *) s="unreachable" ;; esac
    [ "$s" = "$prev" ] || { log "State ${prev:-init} -> $s ($st)"; prev="$s"; }

    case "$s" in
        done)
            RC=$(echo "${st#done }" | tr -d ' \r\n')
            [[ "$RC" =~ ^[0-9]+$ ]] || RC=99
            why="remote SFT finished rc=$RC"
            break
            ;;
        dead)
            RC=82; why="remote SFT died without DONE"; break
            ;;
        alive)
            fails=0; unreach_t=""
            sz=${st#alive }
            if [ "$sz" != "$last_sz" ]; then
                last_sz="$sz"; last_chg=$(date +%s)
            elif [ $(( $(date +%s) - last_chg )) -gt $(( STALL_MIN * 60 )) ]; then
                RC=83; why="stalled for ${STALL_MIN}m"; break
            fi
            if [ $(( $(date +%s) - last_sync )) -ge 60 ]; then
                collect_live
                last_sync=$(date +%s)
                if [ "$canary_logged" = 0 ] && [ -f "$RUNS_LOCAL/ckpt_0075.safetensors" ]; then
                    log "=== CANARY-75 CHECKPOINT SYNCED LOCALLY ($RUNS_LOCAL/ckpt_0075.safetensors)! ==="
                    grep '"nll_t2"' "$RUNS_LOCAL/metrics.jsonl" | tail -n 1 || true
                    canary_logged=1
                fi
            fi
            ;;
        *)
            fails=$((fails + 1))
            [ -n "$unreach_t" ] || unreach_t=$(date +%s)
            if [ $(( $(date +%s) - unreach_t )) -ge $(( UNREACH_END_MIN * 60 )) ]; then
                RC=89; why="SSH unreachable ${UNREACH_END_MIN}m"; break
            fi
            ;;
    esac

    if [ $(( $(date +%s) - T0 )) -gt $(( CAP_MIN * 60 )) ]; then
        RC=84; why="cap ${CAP_MIN}m reached"; break
    fi
    sleep "$POLL_S"
done

end_pod "$RC" "$why"
