#!/usr/bin/env bash
# Turnkey Multi-Node Launcher for Merged NVIDIA DGX Sparks (4x 128GB GB10) running Looped Qwen3.8-Flash-Next
#
# Case 1 — Sparks already joined in a Ray cluster:
#   ./tools/portable_eval/run_sparks_qwen_next.sh 2-3
#
# Case 2 — Raw SSH-reachable Sparks over 200GbE QSFP:
#   ./tools/portable_eval/run_sparks_qwen_next.sh --sparks 192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4 -- 2-3
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
SPARKS_CSV=""
IFACE="auto"
SHARED_FS="0"
MODEL_DIR="${HF_MODEL_DIR:-$HOME/.cache/qwen38_next/Qwen3.8-Flash-Next-FP8}"

EVAL_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --sparks)    SPARKS_CSV="$2"; shift 2 ;;
    --iface)     IFACE="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --shared-fs) SHARED_FS="1"; shift ;;
    --)          shift; EVAL_ARGS+=("$@"); break ;;
    *)           EVAL_ARGS+=("$1"); shift ;;
  esac
done
[ "${#EVAL_ARGS[@]}" -gt 0 ] || EVAL_ARGS=("2-3")

log() { echo "$(date '+%F %T') [sparks-qwen-next] $*"; }

read -r -d '' NODE_SETUP_SH <<'EOS' || true
set -euo pipefail
REPO_ROOT="$1"
PREFER_EXISTING_RAY="${2:-0}"
export PATH="/usr/local/cuda/bin:$HOME/.local/bin:$PATH"

if [ "$PREFER_EXISTING_RAY" = "1" ] && command -v ray >/dev/null 2>&1; then
  RAY_PY="$(head -n 1 "$(command -v ray)" | sed 's/^#!//' | awk '{print $1}')"
  if [ -x "$RAY_PY" ]; then
    "$RAY_PY" -m pip install -q --no-deps -e "$REPO_ROOT" || uv pip install -q --python "$RAY_PY" --no-deps -e "$REPO_ROOT"
    echo "$(cd "$(dirname "$RAY_PY")/.." && pwd)" > "$REPO_ROOT/.active_venv"
  fi
fi

if [ ! -f "$REPO_ROOT/.active_venv" ]; then
  VENV="$REPO_ROOT/.venv"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
    export PATH="$HOME/.local/bin:$PATH"
  fi
  [ -x "$VENV/bin/python" ] || uv venv -q -p 3.12 "$VENV"
  . "$VENV/bin/activate"
  if ! python -c "import vllm, ray" >/dev/null 2>&1; then
    if [ "$(uname -m)" = "aarch64" ]; then
      uv pip install -q --prerelease=allow "vllm" "ray[default]" "huggingface_hub[hf_xet]" safetensors httpx \
        --extra-index-url https://wheels.vllm.ai/nightly/cu130 \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
      || uv pip install -q --prerelease=allow "vllm" "ray[default]" "huggingface_hub[hf_xet]" safetensors httpx \
        --extra-index-url https://wheels.vllm.ai/nightly
    else
      uv pip install -q --prerelease=allow "vllm" "ray[default]" "huggingface_hub[hf_xet]" safetensors httpx \
        --extra-index-url https://wheels.vllm.ai/nightly
    fi
  fi
  uv pip install -q --no-deps -e "$REPO_ROOT"
  echo "$VENV" > "$REPO_ROOT/.active_venv"
fi

ACTIVE_VENV="$(cat "$REPO_ROOT/.active_venv")"
"$ACTIVE_VENV/bin/python" -c 'import importlib.metadata; assert any(e.name=="looped_qwen4_exp" for e in importlib.metadata.entry_points(group="vllm.general_plugins"))'
EOS

detect_fast_iface() {
  if [ "$IFACE" != "auto" ]; then echo "$IFACE"; return 0; fi
  python3 - <<'PY'
import glob, subprocess
best = ("", -1)
for p in glob.glob("/sys/class/net/*/speed"):
    nic = p.split("/")[4]
    if nic == "lo" or nic.startswith(("docker", "veth", "br-", "virbr", "tailscale")):
        continue
    try:
        if open(f"/sys/class/net/{nic}/operstate").read().strip() == "up":
            sp = int(open(p).read().strip())
            if sp > best[1]: best = (nic, sp)
    except Exception:
        pass
if best[0]: print(best[0])
else:
    out = subprocess.check_output(["ip", "route", "get", "1.1.1.1"], text=True).split()
    print(out[out.index("dev") + 1] if "dev" in out else "eth0")
PY
}

resolve_ipv4() { python3 -c "import socket,sys; print(socket.gethostbyname(sys.argv[1]))" "$1"; }

FAST_NIC="$(detect_fast_iface)"
export NCCL_SOCKET_IFNAME="$FAST_NIC" GLOO_SOCKET_IFNAME="$FAST_NIC" TP_SOCKET_IFNAME="$FAST_NIC"

if [ -n "$SPARKS_CSV" ]; then
  IFS=',' read -r -a NODES <<< "$SPARKS_CSV"
  [ "${#NODES[@]}" -ge 4 ] || { echo "FATAL: Qwen3.8-Flash-Next-FP8 (172 GiB w/ PLE) recommends >= 4 merged 128GB DGX Sparks (got ${#NODES[@]})." >&2; exit 2; }
  HEAD_IP="$(resolve_ipv4 "${NODES[0]}")"
  rm -f "$REPO_ROOT/.active_venv"
  bash -c "$NODE_SETUP_SH" _ "$REPO_ROOT" "0"
  ACTIVE_VENV="$(cat "$REPO_ROOT/.active_venv")"

  for w in "${NODES[@]:1}"; do
    if [ "$SHARED_FS" != "1" ]; then
      ssh -o BatchMode=yes "$w" "mkdir -p '$REPO_ROOT'"
      rsync -rlDz --exclude 'results' --exclude '.venv' --exclude '.git' "$REPO_ROOT/" "$w:$REPO_ROOT/"
    fi
    ssh -o BatchMode=yes "$w" "rm -f '$REPO_ROOT/.active_venv'; bash -s -- '$REPO_ROOT' '0'" <<< "$NODE_SETUP_SH"
  done

  mkdir -p "$MODEL_DIR"
  "$ACTIVE_VENV/bin/python" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.8-Flash-Next-FP8', local_dir='$MODEL_DIR', max_workers=12)"
  if [ "$SHARED_FS" != "1" ]; then
    for w in "${NODES[@]:1}"; do
      ssh -o BatchMode=yes "$w" "mkdir -p '$MODEL_DIR'"
      rsync -rlW --inplace --info=progress2 "$MODEL_DIR/" "$w:$MODEL_DIR/"
    done
  fi

  "$ACTIVE_VENV/bin/ray" stop --force >/dev/null 2>&1 || true
  NCCL_SOCKET_IFNAME="$FAST_NIC" GLOO_SOCKET_IFNAME="$FAST_NIC" TP_SOCKET_IFNAME="$FAST_NIC" \
    "$ACTIVE_VENV/bin/ray" start --head --node-ip-address="$HEAD_IP" --port=6379 --num-gpus=1
  for w in "${NODES[@]:1}"; do
    WIP="$(resolve_ipv4 "$w")"
    ssh -o BatchMode=yes "$w" "AV=\$(cat '$REPO_ROOT/.active_venv'); export NCCL_SOCKET_IFNAME='$FAST_NIC' GLOO_SOCKET_IFNAME='$FAST_NIC' TP_SOCKET_IFNAME='$FAST_NIC'; \"\$AV/bin/ray\" stop --force >/dev/null 2>&1 || true; \"\$AV/bin/ray\" start --address='$HEAD_IP:6379' --node-ip-address='$WIP' --num-gpus=1"
  done
  sleep 5
else
  rm -f "$REPO_ROOT/.active_venv"
  bash -c "$NODE_SETUP_SH" _ "$REPO_ROOT" "1"
fi

ACTIVE_VENV="$(cat "$REPO_ROOT/.active_venv")"
export VIRTUAL_ENV="$ACTIVE_VENV" VLLM_BIN="$ACTIVE_VENV/bin/vllm" HF_MODEL_DIR="$MODEL_DIR"
export LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/cuda/targets/sbsa-linux/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/cuda/targets/sbsa-linux/lib:${LD_LIBRARY_PATH:-}"
exec "$SCRIPT_DIR/run_qwen_next_eval" "${EVAL_ARGS[@]}" --backend vllm
