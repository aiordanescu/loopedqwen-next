#!/usr/bin/env bash
# ==============================================================================
# Looped Qwen3.8-Flash-Next — One-Command Apple Silicon (`MLX`) Installer & Runner
# ==============================================================================
# Automatically:
#   1. Detects your Mac's unified memory and reuses any existing `Qwen3.8-Flash-Next`
#      MLX pack in `~/.mlx-serve/models/` or `~/.cache/huggingface/hub/` (0 GB re-download!).
#   2. Otherwise picks the optimal `iQ-MLX` pack with SSD-mmapped `ngram_table.bin`
#      (so the 51.2B 3-gram PLE table uses 0 GB of RAM!):
#        • 64–95 GB Macs  -> 3.3-bpw (~54 GB active RAM)
#        • 96–191 GB Macs -> 4.7-bpw (~75 GB active RAM)
#        • 192 GB+ Macs   -> 8-bit   (~138 GB active RAM)
#   3. Sets up a lightweight isolated `MLX` venv (`~/.looped-qwen-next/mlx-venv` — zero PyTorch!),
#      downloads our 268 MB Merged Adapter (`T=2` default), installs `~/.local/bin/looped-qwen-next`,
#      and launches the local OpenAI server + Browser Chat UI (or `--test` / `--chat`!).
#
# Usage:
#   # Launch local Browser Chat UI + OpenAI API (`http://127.0.0.1:11235`):
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen-next/main/install_mac.sh | bash
#
#   # Run a one-shot terminal smoke test (<think> + tok/s) and exit:
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen-next/main/install_mac.sh | bash -s -- --test
#
#   # Interactive terminal chat:
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen-next/main/install_mac.sh | bash -s -- --chat
# ==============================================================================
set -euo pipefail

GITHUB_REPO="jasontitus/loopedqwen-next"
HF_ADAPTER_REPO="sliderforthewin/Looped-Qwen3.8-Flash-Next"

MODE="serve"          # serve | chat | test
BITS_CHOICE=""        # "" (auto) | 3 | 4 | 6 | 8
BASE_MODEL="auto"
MODEL_DIR="${MODEL_DIR:-}"
VARIANT="merged"      # merged | sft_v21_direct | alesha_v3
NUM_PASSES=""         # "" (from metadata: 2 for merged, 3 for sft_v21_direct)
CD_OMEGA=""
PORT="${PORT:-11235}"
HOST="${HOST:-127.0.0.1}"
START_NOW="1"
OPEN_BROWSER="1"
SKIP_MODELS="0"
MTP_FLAG=""           # "" (auto) | --mtp | --no-mtp
DIRECT_FLAG=""
FORCE="0"
DRY_RUN="0"
INSTALL_ROOT="${LOOPED_QWEN_NEXT_HOME:-$HOME/.looped-qwen-next}"
BIN_DIR="${LOOPED_QWEN_NEXT_BIN_DIR:-$HOME/.local/bin}"

usage() {
  cat <<'EOF'
Usage: install_mac.sh [options]

Launch modes:
  (default)              Start local OpenAI API + Browser Chat UI at http://127.0.0.1:11235
  --test                 Run a one-shot terminal test prompt (<think> + tok/s) and exit
  --chat                 Start interactive multi-turn terminal chat

Model & runtime options:
  --3bit                 Prefer 3.3-bpw pack (~54 GB RAM + SSD PLE, best for 64–95 GB Macs)
  --4bit                 Prefer 4.7-bpw pack (~75 GB RAM + SSD PLE, best for 96–191 GB Macs)
  --6bit                 Prefer 6-bit oQ6e pack (~151 GB RAM)
  --8bit                 Prefer 8-bit pack (~138 GB RAM + SSD PLE, best for 192 GB+ Macs)
  --base-model <id|dir>  Explicit HuggingFace repo ID or local MLX model directory
  --model-dir <dir>      Download base weights to a custom path (e.g. external Thunderbolt SSD)
  --variant <name>       Adapter variant: merged (default, T=2), sft_v21_direct (T=3), alesha_v3
  --passes <1..8>        Override recurrent core passes T (default: 2 for merged)
  --omega <float>        Override LoopCD-Hidden extrapolation weight
  --direct               Use Direct (non-<think>) mode for --test / --chat
  --mtp / --no-mtp       Force-enable or disable native MTP speculative decoding
  --port <n>             HTTP server port (default: 11235)
  --host <ip>            HTTP server bind address (default: 127.0.0.1)
  --no-browser           Do not auto-open Browser Chat UI on server startup
  --no-start             Install runtime, adapter, & launcher without starting now
  --skip-models          Install runtime & launcher only (skip model/adapter downloads)
  --force                Bypass <64 GB RAM or free-disk pre-flight checks
  --dry-run              Detect Mac RAM, existing local packs, & planned setup without installing
  -h, --help             Show this help message
EOF
}

need_arg() {
  if (( $1 < 2 )); then
    echo "ERROR: $2 requires a value." >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --serve) MODE="serve"; shift ;;
    --chat) MODE="chat"; shift ;;
    --test|--smoke) MODE="test"; shift ;;
    --2bit|--3bit|--3.3bpw) BITS_CHOICE="3"; shift ;;
    --4bit|--4.7bpw) BITS_CHOICE="4"; shift ;;
    --6bit) BITS_CHOICE="6"; shift ;;
    --8bit) BITS_CHOICE="8"; shift ;;
    --base-model|--model) need_arg "$#" "$1"; BASE_MODEL="$2"; shift 2 ;;
    --model-dir) need_arg "$#" "$1"; MODEL_DIR="$2"; shift 2 ;;
    --variant) need_arg "$#" "$1"; VARIANT="$2"; shift 2 ;;
    --passes) need_arg "$#" "$1"; NUM_PASSES="$2"; shift 2 ;;
    --omega) need_arg "$#" "$1"; CD_OMEGA="$2"; shift 2 ;;
    --direct|--no-thinking) DIRECT_FLAG="--direct"; shift ;;
    --mtp) MTP_FLAG="--mtp"; shift ;;
    --no-mtp) MTP_FLAG="--no-mtp"; shift ;;
    --port) need_arg "$#" "$1"; PORT="$2"; shift 2 ;;
    --host) need_arg "$#" "$1"; HOST="$2"; shift 2 ;;
    --no-browser) OPEN_BROWSER="0"; shift ;;
    --no-start) START_NOW="0"; shift ;;
    --skip-models) SKIP_MODELS="1"; START_NOW="0"; shift ;;
    --force) FORCE="1"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "ERROR: install_mac.sh requires an Apple Silicon (arm64) Mac running macOS." >&2
  echo "For Linux / NVIDIA CUDA GPUs, run:" >&2
  echo "  curl -fsSL https://raw.githubusercontent.com/${GITHUB_REPO}/main/install_cuda.sh | bash" >&2
  exit 1
fi

RAM_BYTES="$(sysctl -n hw.memsize)"
RAM_GB=$(( (RAM_BYTES + 536870912) / 1073741824 ))

if [[ -z "$NUM_PASSES" ]]; then
  if [[ "$VARIANT" == "sft_v21_direct" ]]; then
    NUM_PASSES="3"
  else
    NUM_PASSES="2"
  fi
fi

SCRIPT_SOURCE_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  SCRIPT_SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

SRC_DIR="$INSTALL_ROOT/src"
mkdir -p "$SRC_DIR/mlx_flash" "$SRC_DIR/scripts" "$INSTALL_ROOT/bin" "$INSTALL_ROOT/cache" "$BIN_DIR"

# Copy or fetch pack_resolver.py early so even --dry-run can auto-discover local packs!
if [[ -n "$SCRIPT_SOURCE_DIR" && -f "$SCRIPT_SOURCE_DIR/mlx_flash/pack_resolver.py" ]]; then
  cp "$SCRIPT_SOURCE_DIR/mlx_flash/pack_resolver.py" "$SRC_DIR/mlx_flash/pack_resolver.py"
else
  curl -fsSL --retry 3 \
    -o "$SRC_DIR/mlx_flash/pack_resolver.py" \
    "https://raw.githubusercontent.com/${GITHUB_REPO}/main/mlx_flash/pack_resolver.py"
fi

# Find a working non-stub python3 for pre-flight probing (avoid triggering Xcode CLT GUI popup!)
PROBE_PY=""
for cand_py in \
  "$INSTALL_ROOT/mlx-venv/bin/python" \
  "/opt/homebrew/bin/python3" \
  "/usr/local/bin/python3" \
  "$(command -v python3 || true)"; do
  if [[ -n "$cand_py" && -x "$cand_py" ]]; then
    if [[ "$cand_py" != "/usr/bin/python3" ]] || xcode-select -p >/dev/null 2>&1; then
      PROBE_PY="$cand_py"
      break
    fi
  fi
done

TIER_REPO=""
TIER_RAM="54"
TIER_DISK="87"
TIER_LABEL=""
EXISTING_LOCAL_BASE=""

if [[ -n "$PROBE_PY" ]]; then
  TIER_ARGS=(--tier-info --ram-gb "$RAM_GB")
  if [[ -n "$BITS_CHOICE" ]]; then
    TIER_ARGS+=(--bits "$BITS_CHOICE")
  fi
  TIER_JSON="$(QWEN_NEXT_MODEL_DIR="${MODEL_DIR:-${QWEN_NEXT_MODEL_DIR:-}}" "$PROBE_PY" "$SRC_DIR/mlx_flash/pack_resolver.py" "${TIER_ARGS[@]}" 2>/dev/null || true)"
  if [[ -n "$TIER_JSON" ]]; then
    TIER_REPO="$("$PROBE_PY" -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["repo"])' "$TIER_JSON")"
    TIER_RAM="$("$PROBE_PY" -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["active_ram_gb"])' "$TIER_JSON")"
    TIER_DISK="$("$PROBE_PY" -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["disk_gb"])' "$TIER_JSON")"
    TIER_LABEL="$("$PROBE_PY" -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["label"])' "$TIER_JSON")"
    EXISTING_LOCAL_BASE="$("$PROBE_PY" -c 'import json,sys; d=json.loads(sys.argv[1]); print(d.get("local_pack") or "")' "$TIER_JSON")"
  fi
fi

if [[ -z "$TIER_REPO" ]]; then
  if (( RAM_GB < 96 )); then
    TIER_REPO="ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-3.3bpw"
    TIER_RAM="54"; TIER_DISK="87"
    TIER_LABEL="3.3-bpw iQ-MLX + SSD-mmapped PLE (~54 GB RAM, ~87 GB disk)"
  elif (( RAM_GB < 192 )); then
    TIER_REPO="ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw"
    TIER_RAM="75"; TIER_DISK="108"
    TIER_LABEL="4.7-bpw iQ-MLX + SSD-mmapped PLE (~75 GB RAM, ~108 GB disk)"
  else
    TIER_REPO="ddalcu/Qwen3.8-Flash-Next-MLX-Serve-8bit"
    TIER_RAM="138"; TIER_DISK="195"
    TIER_LABEL="8-bit MLX + SSD-mmapped PLE (~138 GB RAM, ~195 GB disk)"
  fi
fi

CHOSEN_MODEL="$BASE_MODEL"
DISPLAY_BASE="$BASE_MODEL"
NEED_DOWNLOAD_GB="0"
if [[ "$BASE_MODEL" == "auto" ]]; then
  if [[ -n "$EXISTING_LOCAL_BASE" ]]; then
    CHOSEN_MODEL="$EXISTING_LOCAL_BASE"
    DISPLAY_BASE="$EXISTING_LOCAL_BASE (already cached locally — 0 GB download!)"
  else
    CHOSEN_MODEL="$TIER_REPO"
    DISPLAY_BASE="$TIER_REPO ($TIER_LABEL)"
    NEED_DOWNLOAD_GB="$TIER_DISK"
  fi
fi

echo "========================================================================"
echo " Looped Qwen3.8-Flash-Next — Apple Silicon MLX Setup"
echo "========================================================================"
echo "  Unified Memory          : ${RAM_GB} GB"
echo "  Base Qwen3.8-Flash-Next : ${DISPLAY_BASE}"
echo "  Looped Adapter          : ${VARIANT} (T=${NUM_PASSES}${CD_OMEGA:+, LoopCD omega=${CD_OMEGA}})"
echo "  Launch Mode             : ${MODE}$([[ "$MODE" == "serve" ]] && echo " (http://${HOST}:${PORT})" || true)"
echo "  CLI Launcher            : $BIN_DIR/looped-qwen-next"
echo "========================================================================"

if (( RAM_GB < 60 )) && [[ "$SKIP_MODELS" == "0" && "$FORCE" != "1" ]]; then
  echo "" >&2
  echo "NOTE: Qwen3.8-Flash-Next is a 180B-parameter model (~54 GB active Metal memory" >&2
  echo "      even at 3.3-bpw with the 32 GB PLE table SSD-mmapped), which requires a" >&2
  echo "      64 GB+ Apple Silicon Mac (detected ${RAM_GB} GB)." >&2
  echo "" >&2
  echo "      On 24–48 GB Macs, try Looped Qwen3.8-27B (~15 GB in 4-bit) with one command:" >&2
  echo "        curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash" >&2
  echo "" >&2
  echo "      (Or pass --force if you still wish to proceed with macOS swap.)" >&2
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[dry-run] Exiting after RAM pre-flight check."
    exit 0
  fi
  exit 1
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] Detection complete. Planned launcher command:"
  echo "  $BIN_DIR/looped-qwen-next ${MODE} --passes ${NUM_PASSES}"
  exit 0
fi

# Pre-flight SSD space check before pulling 87–195 GB of base weights
if (( NEED_DOWNLOAD_GB > 0 )) && [[ "$SKIP_MODELS" == "0" && "$FORCE" != "1" ]]; then
  TARGET_DISK_DIR="${MODEL_DIR:-${HF_HOME:-$HOME/.cache/huggingface}}"
  CHECK_D="$TARGET_DISK_DIR"
  while [[ ! -d "$CHECK_D" && "$CHECK_D" != "/" ]]; do
    CHECK_D="$(dirname "$CHECK_D")"
  done
  FREE_KB="$(df -Pk "$CHECK_D" 2>/dev/null | awk 'NR==2 {print $4}')"
  FREE_GIB=$(( ${FREE_KB:-0} / 1048576 ))
  REQ_GIB=$(( NEED_DOWNLOAD_GB + 4 ))
  if (( FREE_GIB < REQ_GIB )); then
    echo "ERROR: Target drive ($CHECK_D) has ${FREE_GIB} GiB free, while ${CHOSEN_MODEL} needs ~${REQ_GIB} GiB on SSD." >&2
    echo "       To store weights on an external Thunderbolt / USB4 SSD instead, re-run with:" >&2
    echo "         MODEL_DIR=/path/to/external-ssd/Qwen3.8-Flash-Next curl -fsSL https://raw.githubusercontent.com/${GITHUB_REPO}/main/install_mac.sh | bash" >&2
    exit 1
  fi
fi

echo "==> [1/4] Installing Looped Qwen3.8-Flash-Next MLX runtime files..."
RUNTIME_FILES=(
  "mlx_flash/__init__.py"
  "mlx_flash/pack_resolver.py"
  "mlx_flash/qwen4_exp_mlx.py"
  "mlx_flash/looped_qwen38_flash.py"
  "mlx_flash/speculative_flash.py"
  "scripts/run_mlx.py"
  "scripts/serve_mlx.py"
  "scripts/quickstart_try.py"
)
if [[ -n "$SCRIPT_SOURCE_DIR" && -f "$SCRIPT_SOURCE_DIR/mlx_flash/qwen4_exp_mlx.py" ]]; then
  for rf in "${RUNTIME_FILES[@]}"; do
    cp "$SCRIPT_SOURCE_DIR/$rf" "$SRC_DIR/$rf"
  done
else
  for rf in "${RUNTIME_FILES[@]}"; do
    curl -fsSL --retry 3 -o "$SRC_DIR/$rf" "https://raw.githubusercontent.com/${GITHUB_REPO}/main/$rf"
  done
fi
chmod +x "$SRC_DIR/scripts/run_mlx.py" "$SRC_DIR/scripts/serve_mlx.py" "$SRC_DIR/scripts/quickstart_try.py"

echo "==> [2/4] Setting up isolated Apple Silicon MLX environment ($INSTALL_ROOT/mlx-venv)..."
VENV_DIR="$INSTALL_ROOT/mlx-venv"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  if ! command -v uv >/dev/null 2>&1 && [[ -z "$PROBE_PY" ]]; then
    echo "    Installing standalone uv (avoids Xcode Command Line Tools popup on fresh Macs)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "$VENV_DIR"
  else
    "$PROBE_PY" -m venv "$VENV_DIR"
    "$VENV_DIR/bin/pip" install -q --upgrade pip
  fi
fi

MLX_DEPS=(
  "mlx>=0.32.0"
  "mlx-lm>=0.31.0"
  "huggingface_hub[hf_xet]>=0.26.0"
  "hf_transfer>=0.1.8"
  "safetensors>=0.4.5"
  "transformers>=4.55.0"
  "numpy>=1.26.0"
)
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$VENV_DIR/bin/python" "${MLX_DEPS[@]}"
else
  "$VENV_DIR/bin/pip" install --upgrade "${MLX_DEPS[@]}"
fi

CACHED_CKPT=""
if [[ "$SKIP_MODELS" == "0" ]]; then
  echo "==> [3/4] Downloading 268 MB Looped Qwen3.8-Flash-Next (${VARIANT}) adapter..."
  CACHED_CKPT="$(HF_HUB_ENABLE_HF_TRANSFER=1 "$VENV_DIR/bin/python" -c "
import sys
sys.path.insert(0, '$SRC_DIR')
from mlx_flash.pack_resolver import resolve_adapter_checkpoint
ck, _ = resolve_adapter_checkpoint(variant='$VARIANT', cache_dir='$INSTALL_ROOT/cache')
print(ck)
")"
  if [[ -n "$MODEL_DIR" && ! -f "$MODEL_DIR/config.json" && "$BASE_MODEL" == "auto" ]]; then
    echo "==> Downloading ${CHOSEN_MODEL} into ${MODEL_DIR}..."
    mkdir -p "$MODEL_DIR"
    HF_HUB_ENABLE_HF_TRANSFER=1 QWEN_NEXT_DOWNLOAD_DIR="$MODEL_DIR" "$VENV_DIR/bin/python" -c "
import sys
sys.path.insert(0, '$SRC_DIR')
from mlx_flash.qwen4_exp_mlx import resolve_qwen4_model_dir
print('Downloaded to:', resolve_qwen4_model_dir('$CHOSEN_MODEL'))
"
    CHOSEN_MODEL="$MODEL_DIR"
  fi
else
  echo "==> [3/4] Skipping adapter/model download (--skip-models)."
fi

LAUNCHER="$INSTALL_ROOT/bin/looped-qwen-next"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_ENABLE_HF_TRANSFER="\${HF_HUB_ENABLE_HF_TRANSFER:-1}"
${MODEL_DIR:+export QWEN_NEXT_MODEL_DIR="\${QWEN_NEXT_MODEL_DIR:-$MODEL_DIR}"}

SUBCMD="serve"
if [[ \$# -gt 0 ]]; then
  case "\$1" in
    serve|chat|test|smoke) SUBCMD="\$1"; shift ;;
  esac
fi

COMMON_ARGS=(
  --model "$CHOSEN_MODEL"
  --variant "$VARIANT"
  --passes "$NUM_PASSES"
)
if [[ -n "${CACHED_CKPT}" && -f "${CACHED_CKPT}" ]]; then
  COMMON_ARGS+=(--checkpoint "${CACHED_CKPT}")
fi
if [[ -n "${CD_OMEGA}" ]]; then
  COMMON_ARGS+=(--omega "${CD_OMEGA}")
fi
if [[ -n "${MTP_FLAG}" ]]; then
  COMMON_ARGS+=("${MTP_FLAG}")
fi

case "\$SUBCMD" in
  serve)
    SERVE_EXTRA=(--host "$HOST" --port "$PORT")
    if [[ "$OPEN_BROWSER" == "1" ]]; then
      SERVE_EXTRA+=(--open-browser)
    fi
    exec "$VENV_DIR/bin/python" "$SRC_DIR/scripts/serve_mlx.py" "\${COMMON_ARGS[@]}" "\${SERVE_EXTRA[@]}" "\$@"
    ;;
  chat)
    if [[ -t 1 && -r /dev/tty ]]; then
      exec "$VENV_DIR/bin/python" "$SRC_DIR/scripts/run_mlx.py" "\${COMMON_ARGS[@]}" ${DIRECT_FLAG} --chat "\$@" </dev/tty
    else
      exec "$VENV_DIR/bin/python" "$SRC_DIR/scripts/run_mlx.py" "\${COMMON_ARGS[@]}" ${DIRECT_FLAG} --chat "\$@"
    fi
    ;;
  test|smoke)
    exec "$VENV_DIR/bin/python" "$SRC_DIR/scripts/run_mlx.py" "\${COMMON_ARGS[@]}" ${DIRECT_FLAG} "\$@"
    ;;
esac
EOF
chmod +x "$LAUNCHER"
ln -sf "$LAUNCHER" "$BIN_DIR/looped-qwen-next"

echo "==> [4/4] Installed CLI launcher: $BIN_DIR/looped-qwen-next"
echo "    • Start Web UI + API : $BIN_DIR/looped-qwen-next"
echo "    • Terminal chat      : $BIN_DIR/looped-qwen-next chat"
echo "    • Quick smoke test   : $BIN_DIR/looped-qwen-next test"

if [[ "$START_NOW" == "1" ]]; then
  echo ""
  exec "$LAUNCHER" "$MODE"
fi
