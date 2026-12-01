#!/usr/bin/env bash
# Re-attach supervisor watcher to live 2x GPU pod `pod-redacted-06` with updated `CAP_MIN=295`
set -uo pipefail

ID="${1:?pod_id_required}"
HOST="${2:?pod_host_required}"
PORT="${3:-14019}"
RATE="${4:-8.78}"
T0="${5:-1796099379}"
CAP_MIN="${6:-295}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
SUP="${SUP:-${REPO}/../cloud_supervisor}"
MY_CLOUD="$REPO/cloud"
LOCAL_OUT="$REPO/runs/blackwell_eval_rlvr"
NAME="eval-qwen4next"
OUT="$MY_CLOUD/results/$NAME-$ID"
KH="$MY_CLOUD/known_hosts.d"
POLL_S=20

mkdir -p "$OUT" "$KH" "$LOCAL_OUT"
log() { echo "$(date '+%F %T') [qwen4-2gpu-watch] $*"; }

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

trap 'exit 130' INT TERM HUP
log "Attached watcher to $ID ($HOST:$PORT @ \$$RATE/h, CAP_MIN=${CAP_MIN}m, elapsed=$(( ($(date +%s) - T0) / 60 ))m)"
last_sync=0

while :; do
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
