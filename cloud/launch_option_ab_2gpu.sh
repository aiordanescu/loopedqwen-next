#!/usr/bin/env bash
# Supervised Single-Pod Launcher for Option A + Option B (`<= $30.00` Hard Budget Ceiling)
# Runs on a single 2x GPU pod (preferring 2x H100 NVL 188GB @ $6.38/h Secure or 2x Blackwell 192GB @ $5.38/h):
#   1. Option A: ckpt_0025 & ckpt_0150 (`t3`, `t3_cd15` with `loop_cd_ref="first"`) on Direct52 at exact `max_tokens=4096`
#   2. Option B: 2-GPU HBM3 SFT-v2 (`coda=8`, `gate_lora=8`, `lora_lr=3e-5` scaled, `ret=0.25`, `per_doc_ce`)
#   3. Option B Eval: Full 2x2 (`t2, t2_cd15, t3, t3_cd15`) on Direct52 (`max_tokens=4096`) + optional HMMT25 (`20480`)
#   4. Triple teardown guard + confirmed `GET 404` pod deletion!
set -uo pipefail

if [ -z "${_FROZEN:-}" ]; then
    t=$(mktemp -t launch_opt_ab)
    cp "$0" "$t"
    _FROZEN=1 exec bash "$t" "$@"
fi

MAX_BUDGET_USD="${MAX_BUDGET_USD:-28.00}"
SFT_STEPS="${SFT_STEPS:-60}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
SUP="${SUP:-${REPO}/../cloud_supervisor}"
MY_CLOUD="$REPO/cloud"
SFT_V1_DIR="$REPO/runs/sft_loop_v1"
LOCAL_OUT="$REPO/runs/option_ab_v2"
NAME="eval-qwen4next-ab"
POLL_S=25
SSH_WAIT_S=360

mkdir -p "$MY_CLOUD/known_hosts.d" "$MY_CLOUD/results" "$LOCAL_OUT"
log() { echo "$(date '+%F %T') [qwen4-ab] $*"; }

for req in "$SFT_V1_DIR/ckpt_0025.safetensors" "$SFT_V1_DIR/ckpt_0025.json" \
           "$SFT_V1_DIR/ckpt_0150.safetensors" "$SFT_V1_DIR/ckpt_0150.json" \
           "$REPO/data/train_v2_tokenized.jsonl" "$REPO/data/eval_hard_suite_final.jsonl"; do
    [ -s "$req" ] || { log "ERROR: Missing required local artifact $req"; exit 2; }
done

export SUP_DIR="$SUP"
export IMAGE="${IMAGE:-runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404}"
export GPUS="${GPUS:-NVIDIA RTX PRO 6000 Blackwell Server Edition,NVIDIA H100 NVL,NVIDIA H100 PCIe,NVIDIA H100 80GB HBM3,NVIDIA H200}"
export COUNT=2
export DISK="${DISK:-340}"
export VOLUME=0
export MINCUDA=""
# 85 GB/GPU = >= 170 GB host RAM (comfortably holds 51.2 GiB CPU PLE + 24 GiB stashed Prelude during SFT-v2!)
export MINRAM="${MINRAM:-85}"
export CLOUDS="${CLOUDS:-SECURE}"

QUEUE_MAX_MIN="${QUEUE_MAX_MIN:-60}"
QUEUE_POLL_S="${QUEUE_POLL_S:-30}"
q_t0=$(date +%s)
ID=""
while :; do
    log "Requesting 2x GPU pod ($GPUS, COUNT=2, CLOUDS=$CLOUDS, DISK=${DISK}GB, MINRAM=${MINRAM}GB/GPU, MAX_BUDGET=\$${MAX_BUDGET_USD})..."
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
    log "2x GPU slot busy (rc=$drc); queued at \$0/h, retrying in ${QUEUE_POLL_S}s..."
    sleep "$QUEUE_POLL_S"
done

# Compute dynamic CAP_MIN strictly bounded by MAX_BUDGET_USD (`floor(MAX_BUDGET_USD / RATE * 60) - 4`)!
CAP_MIN=$(python3 -c "rate = max(0.5, float('$RATE')); cap = int((float('$MAX_BUDGET_USD') / rate) * 60.0) - 4; print(max(45, min(260, cap)))")
T0=$(date +%s)
OUT="$MY_CLOUD/results/$NAME-$ID"
KH="$MY_CLOUD/known_hosts.d"
mkdir -p "$OUT" "$KH"
echo "$NAME $ID $HOST $PORT $GPU $RATE $(date -u '+%FT%TZ')" >> "$MY_CLOUD/pods.txt"
log "2x Pod $ID ($GPU @ \$$RATE/h -> dynamic CAP_MIN=${CAP_MIN}m <= \$${MAX_BUDGET_USD}) live at $HOST:$PORT -> $LOCAL_OUT"

SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KH/$ID"
S="ssh $SSHO -p $PORT root@$HOST"
RS="ssh $SSHO -p $PORT"

collect_live() {
    rsync -a --timeout=90 -e "$RS" "root@$HOST:/workspace/ab_job/results/" "$LOCAL_OUT/" 2>>"$OUT/rsync.err" || true
    rsync -a --timeout=90 -e "$RS" "root@$HOST:/workspace/ab_job/ab.log" "root@$HOST:/workspace/selfdestruct.log" "root@$HOST:/workspace/JOB.json" "$OUT/" 2>>"$OUT/rsync.err" || true
}

end_pod() {
    local rc=$1; shift
    trap '' INT TERM HUP
    log "Ending ($*): syncing all Option A & Option B artifacts & deleting 2x pod $ID..."
    for try in 1 2 3; do collect_live && break; sleep 5; done
    billed_min=$(( ($(date +%s) - T0 + 59) / 60 ))
    billed_usd=$(python3 -c "print(f'{($billed_min / 60.0) * float(\"$RATE\"):.2f}')")
    if python3 "$SUP/pod_deploy.py" --delete "$ID"; then
        log "CONFIRMED DELETED 2x pod $ID ($*); billed ${billed_min}m @ \$$RATE/h = \$${billed_usd}"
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

$S 'date +%s > /workspace/SETUP && mkdir -p /workspace/loopedqwen-next/data /workspace/ab_job/results /workspace/ckpts_v1' || end_pod 81 "SETUP failed"

if [ -r "$HOME/.config/hf_r5_cache.token" ]; then
    python3 - <<'PYTOK' | $S 'umask 077 && cat > /dev/shm/.hf_tok' || true
import pathlib
raw = (pathlib.Path.home() / ".config/hf_r5_cache.token").read_text().strip()
tok = raw.split("=", 1)[-1].strip().strip("'").strip('"') if "=" in raw else raw
print(tok, end="")
PYTOK
fi

log "Uploading repo source, ckpt_0025, ckpt_0150, train_v2_tokenized.jsonl, and eval_hard_suite_final.jsonl..."
rsync -a --timeout=120 --exclude '.venv' --exclude '.git' --exclude '__pycache__' --exclude 'data' --exclude 'runs' --exclude 'cloud/results' \
    -e "$RS" "$REPO/" "root@$HOST:/workspace/loopedqwen-next/" || end_pod 81 "repo rsync failed"
rsync -a --timeout=180 -e "$RS" \
    "$REPO/data/train_v2_tokenized.jsonl" "$REPO/data/eval_hard_suite_final.jsonl" \
    "root@$HOST:/workspace/loopedqwen-next/data/" || end_pod 81 "data rsync failed"
rsync -a --timeout=180 -e "$RS" \
    "$SFT_V1_DIR/ckpt_0025.safetensors" "$SFT_V1_DIR/ckpt_0025.json" \
    "$SFT_V1_DIR/ckpt_0150.safetensors" "$SFT_V1_DIR/ckpt_0150.json" \
    "root@$HOST:/workspace/ckpts_v1/" || end_pod 81 "ckpt rsync failed"

SD_S=$(( (CAP_MIN + 4) * 60 ))
sd=$($S "while IFS= read -r kv; do case \$kv in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export \"\$kv\" ;; esac; done < <(tr '\\0' '\\n' < /proc/1/environ 2>/dev/null)
  if command -v runpodctl >/dev/null && [ -n \"\${RUNPOD_POD_ID:-}\" ]; then
    setsid nohup bash -c 'while IFS= read -r kv; do case \$kv in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export \"\$kv\" ;; esac; done < <(tr \"\\0\" \"\\n\" < /proc/1/environ 2>/dev/null); echo \"\$(date -u +%FT%TZ) [selfdestruct] armed remove in ${SD_S}s for \$RUNPOD_POD_ID\" >> /workspace/selfdestruct.log; sleep $SD_S; runpodctl remove pod \"\$RUNPOD_POD_ID\" >> /workspace/selfdestruct.log 2>&1' >/dev/null 2>&1 </dev/null &
    echo \"armed ok \$RUNPOD_POD_ID\"
  else
    echo \"missing runpodctl\"
  fi")
case "$sd" in *"armed ok"*) log "Pod self-destruct armed (${CAP_MIN}m + 4m): $sd" ;; *) end_pod 81 "selfdestruct failed: $sd" ;; esac

read -r -d '' REMOTE_SCRIPT <<EOF
#!/usr/bin/env bash
set -uo pipefail
JOB_DIR="/workspace/ab_job"
MAIN_PID=\$\$
echo \$\$ > "\$JOB_DIR/PID"
touch "\$JOB_DIR/HEARTBEAT"
( while sleep 20; do kill -0 "\$MAIN_PID" 2>/dev/null || exit 0; touch "\$JOB_DIR/HEARTBEAT" 2>/dev/null || true; done ) & HB_PID=\$!
exec >> "\$JOB_DIR/ab.log" 2>&1
finish() { rm -f /dev/shm/.hf_tok; kill "\$HB_PID" 2>/dev/null || true; echo "[pod-ab] Finishing rc=\$1 at \$(date -u +%FT%TZ)"; echo "\$1" > "\$JOB_DIR/DONE.tmp" && mv -f "\$JOB_DIR/DONE.tmp" "\$JOB_DIR/DONE"; exit "\$1"; }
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

echo "=== [0/3] 2-GPU Hardware, Host RAM & Disk Check (\$(date -u +%FT%TZ)) ==="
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

echo "=== [0.5/3] Pre-Download 2-GPU Kernel + Compaction + Router LoRA Gate ==="
"\$PY_BIN" -c "
import torch
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
from looped_qwen_next.loop_math import LoopNextConfig
from looped_qwen_next.model import LoopedQwen4Exp, HAS_FLA
from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator, forward_from_anchor_pipeline, stash_prelude_for_2gpu_sft, restore_prelude_for_2gpu_infer

torch.cuda.set_device(0)
tcfg = Qwen4ExpTextConfig.from_dict({
    'vocab_size': 128, 'hidden_size': 128, 'moe_intermediate_size': 128, 'shared_expert_intermediate_size': 128,
    'num_hidden_layers': 8, 'full_attention_interval': 4,
    'layer_types': ['full_attention' if (i+1)%4==0 else 'linear_attention' for i in range(8)],
    'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 32,
    'linear_num_key_heads': 2, 'linear_key_head_dim': 64, 'linear_num_value_heads': 6, 'linear_value_head_dim': 64,
    'linear_conv_kernel_dim': 4, 'num_experts': 8, 'num_experts_per_tok': 2, 'hc_count': 4, 'hc_lowrank': 32,
    'indexer_n_heads': 2, 'indexer_kv_heads': 1, 'indexer_head_dim': 16, 'indexer_compress_ratio': 4, 'indexer_budget': 8,
    'ple_layer_ids': [2], 'ple_embed_dim': 64, 'ngram_size': 3, 'heads_per_ngram': 2, 'ngram_vocab_size_base': 64,
    'make_ngram_vocab_size_divisible_by': 16, 'output_gate_type': 'sigmoid',
    'rope_parameters': {'rope_theta': 10000.0, 'rope_type': 'default', 'partial_rotary_factor': 0.25, 'mrope_section': [2,1,1], 'mrope_interleaved': True},
    'eos_token_id': 2, 'bos_token_id': 1,
})
base = Qwen4ExpForCausalLM(tcfg).bfloat16()
base.model.embed_tokens.to('cuda:0')
for i in range(4): base.model.layers[i].to('cuda:0')
for i in range(4, 8): base.model.layers[i].to('cuda:1')
base.model.hyper_connection_mixer.to('cuda:1')
base.lm_head.to('cuda:1')
base.model.rotary_emb.to('cuda:0')
lcfg = LoopNextConfig(hidden_size=128, core_start=2, core_end=6, mixer_layers=(3,), lora_rank=4, mixer_rank=4, entry_rank=4, coda_lora_layers=1, coda_lora_rank=4, gate_lora_rank=4, loop_cd_ref='first')
m = LoopedQwen4Exp(base, lcfg).eval()
gen = BatchedLoopedKVGenerator(m)
res = gen.generate_batch([[5,6,7,8], [9,10,11,12,13,14,15,16]], num_passes=3, loop_cd_omega=0.15, max_new_tokens=4, temperature=0.0)
st_meta = stash_prelude_for_2gpu_sft(m, sft_split_layer=5, dev0='cuda:0', dev1='cuda:1')
m.train()
ah = torch.randn((1, 16, 512), dtype=torch.bfloat16, device='cuda:0')
h, th = forward_from_anchor_pipeline(m, ah, num_passes=3, return_teacher_coda=True)
h.sum().backward()
restore_prelude_for_2gpu_infer(m, st_meta)
torch.cuda.synchronize('cuda:0'); torch.cuda.synchronize('cuda:1')
print('2GPU_OPTION_AB_GATE_OK HAS_FLA:', HAS_FLA)
" || finish 12

echo "=== [1/3] Downloading Qwen/Qwen3.8-Flash-Next-FP8 (full_text, ONCE) ==="
MODEL_DIR="/workspace/models/Qwen3.8-Flash-Next-FP8"
"\$PY_BIN" -c "
from looped_qwen_next.anchor_store import download_fp8_shards_selective
download_fp8_shards_selective('Qwen/Qwen3.8-Flash-Next-FP8', '\$MODEL_DIR', mode='full_text', core_start=16)
" || finish 13

echo "=== [2/3] Running Option A (ckpt_0025 & ckpt_0150 @ 4096) + Option B SFT-v2 + Option B 2x2 Eval (@ 4096) ==="
"\$PY_BIN" /workspace/loopedqwen-next/scripts/run_option_ab_2gpu_pipeline.py \
    --model-path "\$MODEL_DIR" \
    --ckpt-0025 "/workspace/ckpts_v1/ckpt_0025.safetensors" \
    --ckpt-0150 "/workspace/ckpts_v1/ckpt_0150.safetensors" \
    --v2-rows-jsonl "/workspace/loopedqwen-next/data/train_v2_tokenized.jsonl" \
    --eval-jsonl "/workspace/loopedqwen-next/data/eval_hard_suite_final.jsonl" \
    --anchor-dir "/workspace/anchors_v2" \
    --out-dir "\$JOB_DIR/results" \
    --sft-steps "$SFT_STEPS" \
    --max-tokens-direct 4096 \
    --max-tokens-xhigh 20480 || finish 14

trap - EXIT
finish 0
EOF

printf '%s\n' "$REMOTE_SCRIPT" | $S "cat > /workspace/ab_job/run_ab.sh && chmod +x /workspace/ab_job/run_ab.sh" || end_pod 81 "write run_ab.sh failed"
st=$($S "rm -f /workspace/ab_job/DONE /workspace/ab_job/PID
  setsid nohup bash /workspace/ab_job/run_ab.sh >/dev/null 2>&1 </dev/null &
  for i in \$(seq 1 30); do [ -s /workspace/ab_job/PID ] && break; sleep 1; done
  [ -s /workspace/ab_job/PID ] && echo \"started \$(cat /workspace/ab_job/PID) \$(date +%s)\"" 2>/dev/null)
case "$st" in started*) ;; *) end_pod 81 "run_ab.sh failed to start: $st" ;; esac
read -r _ JPID STARTED <<< "$st"
JOB_STARTED=1

job_json=$(python3 -c 'import json, sys; a=sys.argv[1:]; print(json.dumps({"name":a[0],"pid_file":a[1],"done_file":a[2],"results":a[3],"cap_min":int(a[4]),"started_at":int(a[5]),"progress_file":a[6],"logs":a[7:]}))' \
    "$NAME" "/workspace/ab_job/PID" "/workspace/ab_job/DONE" "/workspace/ab_job/results" "$CAP_MIN" "$STARTED" \
    "/workspace/ab_job/HEARTBEAT" "/workspace/ab_job/ab.log" "/workspace/selfdestruct.log")
printf '%s\n' "$job_json" | $S "cat > /workspace/JOB.json.tmp && mv -f /workspace/JOB.json.tmp /workspace/JOB.json"
log "JOB.json registered with supervisor: $job_json"

last_sync=0
opt_a_25_logged=0
opt_a_150_logged=0
opt_b_sft_logged=0

while :; do
    st=$($S 'if [ -f /workspace/ab_job/DONE ]; then echo "done $(cat /workspace/ab_job/DONE)"; elif kill -0 $(cat /workspace/ab_job/PID 2>/dev/null) 2>/dev/null; then echo alive; else echo dead; fi' 2>/dev/null)
    case "$st" in
        done*) RC=$(echo "${st#done }" | tr -d ' \r\n'); end_pod "${RC:-0}" "finished rc=$RC" ;;
        dead) end_pod 82 "died without DONE" ;;
        alive)
            if [ $(( $(date +%s) - last_sync )) -ge 60 ]; then
                collect_live
                last_sync=$(date +%s)
                if [ "$opt_a_25_logged" = 0 ] && [ -s "$LOCAL_OUT/option_a_ckpt0025_direct52/paired_scorecard.json" ]; then
                    log "=== OPTION A (ckpt_0025 @ 4096) COMPLETE! Synced locally! ==="
                    opt_a_25_logged=1
                fi
                if [ "$opt_a_150_logged" = 0 ] && [ -s "$LOCAL_OUT/option_a_ckpt0150_direct52/paired_scorecard.json" ]; then
                    log "=== OPTION A (ckpt_0150 @ 4096) COMPLETE! Synced locally! ==="
                    opt_a_150_logged=1
                fi
                if [ "$opt_b_sft_logged" = 0 ] && [ -s "$LOCAL_OUT/sft_v2_checkpoints/ckpt_0060.safetensors" ]; then
                    log "=== OPTION B SFT-v2 COMPLETE! Starting Option B 2x2 Eval! ==="
                    opt_b_sft_logged=1
                fi
            fi
            ;;
    esac
    [ $(( $(date +%s) - T0 )) -le $(( CAP_MIN * 60 )) ] || end_pod 84 "dynamic budget cap (${CAP_MIN}m) reached"
    sleep "$POLL_S"
done
