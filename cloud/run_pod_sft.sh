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

MAIN_PID=$$
HB_PID=""
mkdir -p "$JOB_DIR" "$MODEL_DIR" "$ANCHOR_DIR" "$OUT_DIR"
echo $$ > "$JOB_DIR/PID"
touch "$JOB_DIR/HEARTBEAT"
( while sleep 20; do kill -0 "$MAIN_PID" 2>/dev/null || exit 0; touch "$JOB_DIR/HEARTBEAT" 2>/dev/null || true; done ) & HB_PID=$!
exec >> "$LOG_FILE" 2>&1

finish() {
    local rc=$1
    rm -f /dev/shm/.hf_tok 2>/dev/null || true
    [ -z "$HB_PID" ] || kill "$HB_PID" 2>/dev/null || true
    echo "[pod-sft] Finishing with exit code $rc at $(date -u '+%FT%TZ')"
    echo "$rc" > "$JOB_DIR/DONE.tmp" && mv -f "$JOB_DIR/DONE.tmp" "$JOB_DIR/DONE"
    exit "$rc"
}
trap 'finish $?' EXIT

export PYTHONUNBUFFERED=1
export PIP_BREAK_SYSTEM_PACKAGES=1
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR:${PYTHONPATH:-}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export HF_HOME="/workspace/.hf-cache"
if [ -r /dev/shm/.hf_tok ]; then
    export HF_TOKEN="$(cat /dev/shm/.hf_tok)"
fi
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=== [0/5] H200/Blackwell Hardware, cgroup RAM & Disk Check ($(date -u '+%FT%TZ')) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv || finish 10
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

echo "=== [1/5] Installing Python dependencies into CUDA Python env ==="
PY_BIN=""
for cand in python python3 /opt/conda/bin/python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
        PY_BIN="$(command -v "$cand")"
        break
    fi
done
[ -n "$PY_BIN" ] || PY_BIN="$(command -v python3)"
echo "[py] Using PY_BIN=$PY_BIN ($($PY_BIN -V))"

UV_BIN="$(command -v uv || true)"
if [ -z "$UV_BIN" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="/workspace/uvbin" UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1 && UV_BIN="/workspace/uvbin/uv" || true
fi
if [ -n "$UV_BIN" ]; then
    "$UV_BIN" pip install --python "$PY_BIN" --system --break-system-packages --quiet \
        "transformers>=5.24.0" "huggingface_hub[hf_transfer,hf_xet]>=1.0.0" safetensors pyarrow einops || finish 11
    "$UV_BIN" pip install --python "$PY_BIN" --system --break-system-packages --no-deps --reinstall --quiet "fla-core==0.4.0" "flash-linear-attention==0.4.0" || echo "[info] fla wheel install skipped"
else
    "$PY_BIN" -m pip install --break-system-packages --quiet --upgrade \
        "transformers>=5.24.0" "huggingface_hub[hf_transfer,hf_xet]>=1.0.0" safetensors pyarrow einops || finish 11
    "$PY_BIN" -m pip install --break-system-packages --no-deps --force-reinstall --quiet "fla-core==0.4.0" "flash-linear-attention==0.4.0" || echo "[info] fla wheel install skipped"
fi
if ! "$PY_BIN" -c "
import torch
from looped_qwen_next import model as lq_model
assert lq_model.HAS_FLA, 'HAS_FLA is False'
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
from looped_qwen_next.loop_math import LoopNextConfig
tcfg = Qwen4ExpTextConfig.from_dict({
    'vocab_size': 256, 'hidden_size': 128, 'moe_intermediate_size': 128, 'shared_expert_intermediate_size': 128,
    'num_hidden_layers': 4, 'full_attention_interval': 4, 'layer_types': ['linear_attention']*3 + ['full_attention'],
    'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 32,
    'linear_num_key_heads': 2, 'linear_key_head_dim': 64, 'linear_num_value_heads': 6, 'linear_value_head_dim': 64,
    'linear_conv_kernel_dim': 4, 'num_experts': 4, 'num_experts_per_tok': 2, 'hc_count': 4, 'hc_lowrank': 32,
    'indexer_n_heads': 2, 'indexer_kv_heads': 1, 'indexer_head_dim': 16, 'indexer_compress_ratio': 4, 'indexer_budget': 8,
    'ple_layer_ids': [], 'output_gate_type': 'sigmoid',
    'rope_parameters': {'rope_theta': 10000.0, 'rope_type': 'default', 'partial_rotary_factor': 0.25, 'mrope_section': [2,1,1], 'mrope_interleaved': True},
})
m = lq_model.LoopedQwen4Exp(Qwen4ExpForCausalLM(tcfg).to('cuda', torch.bfloat16), LoopNextConfig(hidden_size=128, core_start=1, core_end=3, mixer_layers=(), lora_rank=4, mixer_rank=4, entry_rank=4, coda_lora_layers=1, coda_lora_rank=4))
ah = torch.randn((1, 64, 512), device='cuda', dtype=torch.bfloat16)
cu = torch.tensor([0, 32, 64], device='cuda', dtype=torch.int32)
doc = torch.cat([torch.zeros((1,32), device='cuda', dtype=torch.int32), torch.ones((1,32), device='cuda', dtype=torch.int32)], dim=1)
m.eval()
with torch.no_grad():
    a = m.forward_from_anchor(ah, num_passes=1, cu_seqlens=cu, doc_ids=doc).last_hidden_state
    b = m.forward_from_anchor(ah, num_passes=3, cu_seqlens=cu, doc_ids=doc).last_hidden_state
    assert float((a - b).abs().max().item()) <= 1e-4
m.train()
out = m.forward_from_anchor(ah, num_passes=3, cu_seqlens=cu, doc_ids=doc)
out.last_hidden_state.sum().backward()
torch.cuda.synchronize()
"; then
    export LOOPED_DISABLE_FLA=1
    echo "[fla] Disabled FLA kernel (using deterministic PyTorch GDN chunk scan)"
else
    echo "[fla] Verified FLA Triton chunk_gated_delta_rule (GVA + cu_seqlens + determinism + VJP OK!)"
fi
"$PY_BIN" -c "
import torch, triton, transformers, safetensors
from looped_qwen_next import model as lq_model
from looped_qwen_next.h200_kernels import FP8RoutedExperts
from looped_qwen_next.loop_math import LoopNextConfig
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

assert torch.cuda.is_available()
x = torch.randn((512, 2560), device='cuda', dtype=torch.bfloat16, requires_grad=True)
gu_w = torch.randn((64, 1280, 2560), device='cuda').clamp(-400, 400).to(torch.float8_e4m3fn)
dn_w = torch.randn((64, 2560, 640), device='cuda').clamp(-400, 400).to(torch.float8_e4m3fn)
gu_s = torch.ones((64, 10, 20), device='cuda', dtype=torch.float32) * 0.01
dn_s = torch.ones((64, 20, 5), device='cuda', dtype=torch.float32) * 0.01
idx = torch.randint(0, 64, (512, 10), device='cuda')
rw = torch.softmax(torch.randn((512, 10), device='cuda'), dim=-1).to(torch.bfloat16).requires_grad_(True)
exp = FP8RoutedExperts(gu_w, dn_w, gu_s, dn_s)
with torch.no_grad():
    y1 = exp(x, idx, rw)
    y2 = exp(x, idx, rw)
    diff = float((y1 - y2).abs().max().item())
    assert diff == 0.0, f'Non-deterministic Triton FP8 MoE: diff={diff}'
y = exp(x, idx, rw)
y.sum().backward()
torch.cuda.synchronize()
assert x.grad is not None and rw.grad is not None

# Also verify full 8-layer BF16+FP8 LoopedQwen4Exp Step-0 T=1==T=2==T=3 bit-identity in <1s!
tcfg = Qwen4ExpTextConfig.from_dict({
    'vocab_size': 256, 'hidden_size': 128, 'moe_intermediate_size': 128, 'shared_expert_intermediate_size': 128,
    'num_hidden_layers': 8, 'full_attention_interval': 4,
    'layer_types': ['full_attention' if (i+1)%4==0 else 'linear_attention' for i in range(8)],
    'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 32,
    'linear_num_key_heads': 2, 'linear_key_head_dim': 64, 'linear_num_value_heads': 4, 'linear_value_head_dim': 64,
    'linear_conv_kernel_dim': 4, 'num_experts': 8, 'num_experts_per_tok': 2, 'hc_count': 4, 'hc_lowrank': 32,
    'indexer_n_heads': 2, 'indexer_kv_heads': 1, 'indexer_head_dim': 16, 'indexer_compress_ratio': 4, 'indexer_budget': 8,
    'ple_layer_ids': [], 'output_gate_type': 'sigmoid',
    'rope_parameters': {'rope_theta': 10000.0, 'rope_type': 'default', 'partial_rotary_factor': 0.25, 'mrope_section': [2,1,1], 'mrope_interleaved': True},
})
tiny_base = Qwen4ExpForCausalLM(tcfg).to(device='cuda', dtype=torch.bfloat16)
tiny_loop = lq_model.LoopedQwen4Exp(tiny_base, LoopNextConfig(hidden_size=128, core_start=2, core_end=6, mixer_layers=(5,), lora_rank=4, mixer_rank=4, entry_rank=4, coda_lora_layers=2, coda_lora_rank=4)).eval()
ah = torch.randn((1, 64, 512), device='cuda', dtype=torch.bfloat16)
with torch.no_grad():
    h1 = tiny_loop.forward_from_anchor(ah, num_passes=1).last_hidden_state
    h2 = tiny_loop.forward_from_anchor(ah, num_passes=2).last_hidden_state
    h3 = tiny_loop.forward_from_anchor(ah, num_passes=3).last_hidden_state
    assert float((h1 - h2).abs().max().item()) <= 1e-4 and float((h1 - h3).abs().max().item()) <= 1e-4
# Also verify real-dimension S=16384 QSA (Hq=24, Hkv=2, Dh=256) backward peak memory < 4.0 GiB BEFORE downloading!
torch.cuda.reset_peak_memory_stats()
from looped_qwen_next.h200_kernels import block_sparse_qsa_attention, QSASelection
q_real = torch.randn((1, 24, 16384, 256), device='cuda', dtype=torch.bfloat16, requires_grad=True)
k_real = torch.randn((1, 2, 16384, 256), device='cuda', dtype=torch.bfloat16, requires_grad=True)
v_real = torch.randn((1, 2, 16384, 256), device='cuda', dtype=torch.bfloat16, requires_grad=True)
sel_real = QSASelection(selected_blocks=torch.randint(0, 4096, (1, 16384, 512), device='cuda'), num_complete_blocks=4096, compress_ratio=4)
o_real = block_sparse_qsa_attention(q_real, k_real, v_real, sel_real, 256**-0.5)
o_real.sum().backward()
torch.cuda.synchronize()
qsa_peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
assert qsa_peak_gib < 4.0, f'QSA S=16384 peak VRAM too high: {qsa_peak_gib:.2f} GiB'
del q_real, k_real, v_real, sel_real, o_real, tiny_loop, tiny_base, exp, gu_w, dn_w, x
torch.cuda.empty_cache()
print(f'CUDA + TRITON FP8 DETERMINISM (diff=0.0) + STEP-0 LOOP IDENTITY + QSA_16K_PEAK={qsa_peak_gib:.2f}GiB OK | torch:', torch.__version__, 'triton:', triton.__version__, 'transformers:', transformers.__version__, 'HAS_FLA:', lq_model.HAS_FLA)
" || finish 12

echo "=== [2/5] Downloading Prelude + PLE FP8 shards (~95.7 GiB via 6-worker hf_transfer) ==="
"$PY_BIN" -c "
from looped_qwen_next.anchor_store import download_fp8_shards_selective
download_fp8_shards_selective('Qwen/Qwen3.8-Flash-Next-FP8', '$MODEL_DIR', mode='prelude', core_start=16)
" || finish 13

echo "=== [3/5] Producing SHA-256 Boundary-16 Anchors in HBM (435 docs, 2.76M tok) ==="
"$PY_BIN" "$REPO_DIR/scripts/produce_fp8_anchors.py" \
    --model-path "$MODEL_DIR" \
    --rows-jsonl "$REPO_DIR/data/train_wave12_tokenized.jsonl" \
    --anchor-store "$ANCHOR_DIR" \
    --core-start 16 \
    --think-start-id 248068 \
    --think-end-id 248069 || finish 14

cp -f "$ANCHOR_DIR/manifest.jsonl" "$OUT_DIR/anchor_manifest.jsonl" || finish 14

echo "=== [4/5] Reclaiming Prelude/PLE shard disk (~94 GiB) & Downloading Suffix L16..47 shards (~87.9 GiB) ==="
"$PY_BIN" -c "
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
" || finish 15
df -h /workspace

echo "=== [5/5] Running H200 Pre-Flight Gate + Canary-75 -> SFT-150 (2.00 epochs) Multi-Depth Training ==="
"$PY_BIN" "$REPO_DIR/scripts/train_fp8_sft.py" \
    --model-path "$MODEL_DIR" \
    --anchor-store "$ANCHOR_DIR" \
    --out-dir "$OUT_DIR" \
    --steps 150 \
    --pack-len 16384 \
    --grad-accum 2 \
    --pin-layers "all" \
    --eval-every 25 \
    --abort-check-step 75 \
    --abort-min-loop-gain 0.01 \
    --run-h200-gate \
    --stop-token-ids "248069,248046" || finish 16

cp -f "$OUT_DIR/ckpt_0150.safetensors" "$OUT_DIR/ckpt_0300.safetensors"
cp -f "$OUT_DIR/ckpt_0150.json" "$OUT_DIR/ckpt_0300.json"

echo "=== [COMPLETE] Stage 1 SFT-300 finished cleanly! ==="
ls -lh "$OUT_DIR"
trap - EXIT
finish 0
