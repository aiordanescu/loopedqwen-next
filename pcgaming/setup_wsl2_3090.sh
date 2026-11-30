#!/usr/bin/env bash
# Zero-cost CUDA / Triton / zero-host-sync pre-flight script for local WSL2 CUDA workstation (WSL2 Ubuntu + RTX 3090 24 GB)
set -euo pipefail

REPO_DIR="${1:-$HOME/loopedqwen-next}"
cd "$REPO_DIR"

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[h200]"

echo "[3090-preflight] Checking CUDA device & Triton..."
python -c "import torch, triton; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0), 'VRAM_GiB:', round(torch.cuda.get_device_properties(0).total_memory/1024**3, 2), 'Triton:', triton.__version__)"

echo "[3090-preflight] Running full Phase 0 invariant, sync-free QSA, FP8 MoE VJP, and packed multi-doc parity suite on CUDA..."
pytest -v tests/test_loop_invariants_and_bptt.py

echo "[3090-preflight] ALL GATES GREEN — ready for H200 deployment & parallel trace verification!"
