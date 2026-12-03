#!/usr/bin/env bash
# ==============================================================================
# Looped Qwen3.8-Flash-Next — One-Command AMD Strix Halo (`gfx1151`, ROCm) Installer
# ==============================================================================
# For AMD Ryzen AI Max (Strix Halo, `gfx1151`) Linux boxes with 128 GB of unified memory.
# Runs the model on `@superalesha`'s Strata engine (branch `feat/looped-qwen4exp`, which
# carries the loop kernel) inside Docker:
#   1. Checks the box: Linux x86_64, a `gfx1151` GPU behind /dev/kfd, Docker, RAM, disk.
#   2. Downloads TheRock ROCm 7.14.1 for gfx1151 (sha256-checked) and builds the Strata
#      engine package in an `ubuntu:24.04` build container (`VARIANT=halo`), then the
#      Strata image (`tools/docker/build.sh --flavor hip`). Both are reused when present.
#   3. Downloads Unsloth's `UD-IQ4_XS` GGUF (3 shards, 93.7 GB, pinned revision, sha256-
#      checked) or reuses your copy (`GGUF_DIR=...`), plus the 268 MB Looped adapter.
#   4. Starts the container (`T=2` by default) and prints the OpenAI base URL + API key.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen-next/main/install_strix.sh | bash
#
#   # Reuse GGUF shards you already have, Alexey's adapter, 3 passes, another port:
#   curl -fsSL .../install_strix.sh | GGUF_DIR=/srv/gguf/UD-IQ4_XS ADAPTER=alesha LOOP_PASSES=3 PORT=8090 bash
#
# Re-running is safe: finished steps are skipped, and only the container is recreated
# when a setting changed. Assembled from manual steps verified on a Ryzen AI Max+ 395
# (128 GB, Fedora 44, kernel 7.3, Docker 29); this script itself is new.
# ==============================================================================
set -euo pipefail

# ---- Settings (environment variables; flags below override some) -------------
STRIX_HOME="${STRIX_HOME:-${LOOPED_QWEN_NEXT_HOME:-$HOME/.looped-qwen-next}/strix}"

STRATA_REPO="${STRATA_REPO:-https://github.com/alesha-pro/Strata.git}"
STRATA_BRANCH="${STRATA_BRANCH:-feat/looped-qwen4exp}"
STRATA_COMMIT="${STRATA_COMMIT:-aebf1cfa9b408e11e967a2c99fe2da5440665908}"   # engine 0.1.70
ENGINE_VERSION="${ENGINE_VERSION:-0.1.70}"
IMAGE="${IMAGE:-strata-looped:${ENGINE_VERSION}-rocm-gfx1151}"

ROCM_URL="${ROCM_URL:-https://repo.amd.com/rocm/tarball-multi-arch/therock-dist-linux-gfx1151-7.14.1.tar.gz}"
ROCM_SHA256="${ROCM_SHA256:-c40e8f2bd6630a7d11557c762b99c6fa8afb04c9bd0e51ed1675ee1ca24afb00}"

GGUF_REPO="unsloth/Qwen3.8-Flash-Next-GGUF"
GGUF_REVISION="38bb39ee97821de2c9009abb7e93950eec396e66"   # the 3-shard UD-IQ4_XS (Strata's pin)
GGUF_DIR="${GGUF_DIR:-$STRIX_HOME/models/Qwen3.8-Flash-Next-UD-IQ4_XS}"
GGUF_FILES=(
  "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
  "Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf"
  "Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf"
)
GGUF_SIZES=(10946624 49835229856 43836407744)
GGUF_SHA256S=(
  "5ce89370720f8bf90890f439361282104c1aa1482d4013bb9a50923e758e71a4"
  "577a38a2392b40ca2193cea502e1d92f60b8cd370675d308e0ec21885d9daaa7"
  "d4634e6d84f0ebb0940be15c90d3790bf6464e3dea3a1cddc567dc0e83ad8833"
)
VERIFY_GGUF="${VERIFY_GGUF:-0}"     # 1: also sha256 shards you already had (slow, ~94 GB read)

ADAPTER="${ADAPTER:-sliderforthewin}"   # sliderforthewin (merged, default) | alesha
ADAPTER_DIR="${ADAPTER_DIR:-}"          # a folder that already holds ckpt_final.safetensors (+ .json)

PORT="${PORT:-8080}"
HOST="${HOST:-0.0.0.0}"                 # host address to publish on; the server always needs the key
API_KEY="${API_KEY:-}"                  # "" -> reuse the saved one, else make a new one
CONTEXT="${CONTEXT:-128k}"
LOOP_PASSES="${LOOP_PASSES:-2}"         # 2..8; 1 or off = stock model (no loop)
TUNE="${TUNE:-quick}"                   # quick | thorough | skip (first start only)
CONTAINER_NAME="${CONTAINER_NAME:-looped-qwen-next-strix}"
RESTART_POLICY="${RESTART_POLICY:-on-failure:3}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 16)}"

START_NOW="1"
SKIP_MODELS="0"
WAIT_READY="0"
FORCE="0"
DRY_RUN="0"

usage() {
  cat <<'EOF'
Usage: install_strix.sh [options]      (most settings are environment variables, see below)

Options:
  --passes <n>           Loop passes T: 2..8 (default 2); 1 or off runs the stock model
  --adapter <name>       sliderforthewin (merged, default) or alesha
  --port <n>             Host port for the OpenAI API (default 8080)
  --wait                 After starting, wait until the model answers (first start: ~20-40 min)
  --no-start             Build and download everything, but do not start the container
  --skip-models          Build engine + image only (no GGUF / adapter download, no start)
  --force                Bypass the RAM / disk / GPU pre-flight checks
  --dry-run              Run the checks and print the plan; change nothing
  -h, --help             Show this help

Environment:
  GGUF_DIR=<dir>         Folder with (or for) the three UD-IQ4_XS shards (reused when present)
  ADAPTER_DIR=<dir>      Folder that already holds ckpt_final.safetensors (skips the download)
  ADAPTER, LOOP_PASSES, PORT, HOST (default 0.0.0.0), API_KEY (16+ chars; default: generated
  and saved), CONTEXT (default 128k), TUNE (quick), CONTAINER_NAME, IMAGE, JOBS,
  STRIX_HOME (default ~/.looped-qwen-next/strix), VERIFY_GGUF=1 (re-hash existing shards),
  HF_TOKEN (optional, for Hugging Face downloads)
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
    --passes) need_arg "$#" "$1"; LOOP_PASSES="$2"; shift 2 ;;
    --adapter) need_arg "$#" "$1"; ADAPTER="$2"; shift 2 ;;
    --port) need_arg "$#" "$1"; PORT="$2"; shift 2 ;;
    --wait) WAIT_READY="1"; shift ;;
    --no-start) START_NOW="0"; shift ;;
    --skip-models) SKIP_MODELS="1"; START_NOW="0"; shift ;;
    --force) FORCE="1"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

die() { echo "ERROR: $*" >&2; exit 1; }
preflight_fail() {
  if [[ "$FORCE" == "1" ]]; then
    echo "WARNING: $* (continuing because of --force)" >&2
  else
    echo "ERROR: $*" >&2
    echo "       (pass --force to continue anyway)" >&2
    exit 1
  fi
}

# ---- Adapter & loop settings ---------------------------------------------------
case "$ADAPTER" in
  sliderforthewin|merged|default)
    ADAPTER="sliderforthewin"
    ADAPTER_REPO="sliderforthewin/Looped-Qwen3.8-Flash-Next"
    ADAPTER_REVISION="${ADAPTER_REVISION:-e494c4da2b1461e128e3034f1a006148dbd50d9f}"
    ADAPTER_SHA256="43d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81"
    ;;
  alesha|alesha-pro|alesha_v3)
    ADAPTER="alesha"
    ADAPTER_REPO="alesha-pro/Looped-Qwen3.8-Flash-Next"
    ADAPTER_REVISION="${ADAPTER_REVISION:-6dd1db3e9e66ae80e29cfc816f604cc0960e0cec}"
    ADAPTER_SHA256="021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602"
    ;;
  *) die "Unknown ADAPTER '$ADAPTER' (choose sliderforthewin or alesha)." ;;
esac
# A non-default revision has a different file: skip the pinned hash for it.
case "$ADAPTER_REVISION" in
  e494c4da2b1461e128e3034f1a006148dbd50d9f|6dd1db3e9e66ae80e29cfc816f604cc0960e0cec) ;;
  *) ADAPTER_SHA256="" ;;
esac
[[ -n "$ADAPTER_DIR" ]] || ADAPTER_DIR="$STRIX_HOME/adapters/$ADAPTER"

case "$LOOP_PASSES" in
  1|off|stock)
    LOOP_PASSES="off"
    STRATA_SET="loop-adapter=off loop-passes=off"   # the engine refuses --loop-passes 1
    ;;
  [2-8])
    STRATA_SET="loop-adapter=/adapter/ckpt_final.safetensors loop-passes=${LOOP_PASSES}"
    ;;
  *) die "LOOP_PASSES must be 2..8 (or 1/off for the stock model), got '$LOOP_PASSES'." ;;
esac
[[ "$PORT" =~ ^[0-9]+$ ]] || die "PORT must be a number, got '$PORT'."

SRC_DIR="$STRIX_HOME/strata-src"
ROCM_DIR="$STRIX_HOME/rocm-7.14.1-gfx1151"
DL_DIR="$STRIX_HOME/downloads"
BUILD_OUT="$STRIX_HOME/engine-build"
ENGINE_PKG="$BUILD_OUT/components/engine/${ENGINE_VERSION}-linux-x86_64-hip-halo"
DATA_DIR="$STRIX_HOME/data"
KEY_FILE="$STRIX_HOME/api-key"

# ---- Pre-flight checks ---------------------------------------------------------
[[ "$(uname -s)" == "Linux" && "$(uname -m)" == "x86_64" ]] || \
  die "install_strix.sh needs Linux on x86_64 (an AMD Ryzen AI Max / Strix Halo box).
       Apple Silicon: install_mac.sh. NVIDIA: install_cuda.sh."

GPU_DESC="not found"
GFX1151="0"
if [[ -e /dev/kfd ]]; then
  # gfx1151 reports gfx_target_version 110501 in the KFD topology.
  if grep -qs "^gfx_target_version 110501$" /sys/class/kfd/kfd/topology/nodes/*/properties; then
    GFX1151="1"; GPU_DESC="gfx1151 (Strix Halo)"
  elif command -v rocminfo >/dev/null 2>&1 && rocminfo 2>/dev/null | grep -q "gfx1151"; then
    GFX1151="1"; GPU_DESC="gfx1151 (Strix Halo)"
  else
    GPU_DESC="an AMD GPU that is not gfx1151"
  fi
fi

RAM_KB="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
RAM_GIB=$(( RAM_KB / 1048576 ))
GTT_GIB=""
for f in /sys/class/drm/card*/device/mem_info_gtt_total; do
  if [[ -r "$f" ]]; then
    GTT_GIB=$(( $(cat "$f") / 1073741824 ))
    break
  fi
done

DOCKER_OK="0"
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  DOCKER_OK="1"
fi

# Disk: what still has to be fetched or built, in GiB (rounded up).
gguf_missing_bytes() {
  local i n=0 f
  for i in "${!GGUF_FILES[@]}"; do
    f="$GGUF_DIR/${GGUF_FILES[$i]}"
    if [[ ! -f "$f" ]] || (( $(stat -c %s "$f") != GGUF_SIZES[i] )); then
      n=$(( n + GGUF_SIZES[i] ))
    fi
  done
  echo "$n"
}
existing_dir() {   # the nearest folder that exists (for df before mkdir)
  local d="$1"
  while [[ ! -d "$d" && "$d" != "/" ]]; do d="$(dirname "$d")"; done
  echo "$d"
}
free_gib() { df -Pk "$(existing_dir "$1")" 2>/dev/null | awk 'NR==2 {print int($4 / 1048576)}'; }
fs_of() { df -P "$(existing_dir "$1")" 2>/dev/null | awk 'NR==2 {print $1}'; }
NEED_GGUF_GIB=0
if [[ "$SKIP_MODELS" == "0" ]]; then
  NEED_GGUF_GIB=$(( ( $(gguf_missing_bytes) + 1073741823 ) / 1073741824 ))
fi
NEED_BUILD_GIB=0
[[ -f "$ENGINE_PKG/engine-component.json" ]] || NEED_BUILD_GIB=40   # ROCm tarball + SDK + build tree

echo "========================================================================"
echo " Looped Qwen3.8-Flash-Next — AMD Strix Halo (gfx1151, ROCm) Setup"
echo "========================================================================"
echo "  GPU                     : ${GPU_DESC}"
echo "  Memory                  : ${RAM_GIB} GiB RAM${GTT_GIB:+, ${GTT_GIB} GiB GPU-addressable (GTT)}"
echo "  Docker                  : $([[ "$DOCKER_OK" == "1" ]] && echo "ok" || echo "not usable by $(id -un)")"
echo "  Engine                  : Strata ${ENGINE_VERSION} (${STRATA_COMMIT:0:7}), image ${IMAGE}"
echo "  Base GGUF               : UD-IQ4_XS, 3 shards in ${GGUF_DIR} (${NEED_GGUF_GIB} GiB to download)"
echo "  Looped Adapter          : ${ADAPTER_REPO} -> ${ADAPTER_DIR}"
echo "  Loop passes             : T=${LOOP_PASSES}, context ${CONTEXT}, tune ${TUNE}"
echo "  OpenAI Endpoint         : http://${HOST}:${PORT}/v1 (container ${CONTAINER_NAME})"
echo "  Work folder             : ${STRIX_HOME}"
echo "========================================================================"

[[ -e /dev/kfd ]] || preflight_fail "/dev/kfd is missing: the amdgpu kernel driver is not loaded (or this is not an AMD box)."
[[ "$GFX1151" == "1" ]] || preflight_fail "No gfx1151 GPU found. This installer builds the engine for Strix Halo (gfx1151) only."
[[ "$DOCKER_OK" == "1" ]] || die "Docker is not installed or $(id -un) cannot use it (try: sudo usermod -aG docker $(id -un), then log in again)."
if (( RAM_GIB < 110 )); then
  preflight_fail "${RAM_GIB} GiB RAM found; this setup uses ~100 GiB once loaded and was verified on a 128 GB box."
fi
if [[ -n "$GTT_GIB" ]] && (( GTT_GIB < 96 )); then
  echo "WARNING: the GPU can address only ${GTT_GIB} GiB (GTT). The model needs ~65 GiB of GPU allocations plus" >&2
  echo "         working room; if loading fails, raise the GTT limit (e.g. kernel options ttm.pages_limit / amdgpu.gttsize)." >&2
fi
FREE_HOME_GIB="$(free_gib "$STRIX_HOME")"
FREE_GGUF_GIB="$(free_gib "$GGUF_DIR")"
if [[ "$(fs_of "$STRIX_HOME")" == "$(fs_of "$GGUF_DIR")" ]]; then
  NEED=$(( NEED_GGUF_GIB + NEED_BUILD_GIB + 2 ))
  (( FREE_HOME_GIB >= NEED )) || preflight_fail "${FREE_HOME_GIB} GiB free under ${STRIX_HOME}, ~${NEED} GiB needed."
else
  (( FREE_HOME_GIB >= NEED_BUILD_GIB + 2 )) || preflight_fail "${FREE_HOME_GIB} GiB free under ${STRIX_HOME}, ~$(( NEED_BUILD_GIB + 2 )) GiB needed."
  (( FREE_GGUF_GIB >= NEED_GGUF_GIB + 1 )) || preflight_fail "${FREE_GGUF_GIB} GiB free under ${GGUF_DIR}, ~$(( NEED_GGUF_GIB + 1 )) GiB needed."
fi
for tool in git curl sha256sum tar; do
  command -v "$tool" >/dev/null 2>&1 || die "'$tool' is not installed."
done

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] Checks done. Planned container:"
  echo "  docker run -d --name ${CONTAINER_NAME} -p ${HOST}:${PORT}:8080 --device /dev/kfd --device /dev/dri \\"
  echo "    --group-add video --group-add render --ipc host --ulimit memlock=-1:-1 \\"
  echo "    -v ${DATA_DIR}:/data -v ${GGUF_DIR}:/models:ro -v ${ADAPTER_DIR}:/adapter:ro \\"
  echo "    -e FAMILY=unsloth -e MODEL=UD-IQ4_XS -e MODEL_PATH=/models/${GGUF_FILES[0]} -e CONTEXT=${CONTEXT} \\"
  echo "    -e TUNE=${TUNE} -e API_KEY=<key> -e STRATA_SET=\"${STRATA_SET}\" ${IMAGE}"
  exit 0
fi

mkdir -p "$STRIX_HOME" "$DL_DIR" "$DATA_DIR"

hf_curl() {   # hf_curl <url> <out>: resumable download, HF_TOKEN when set
  local auth=()
  [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer ${HF_TOKEN}")
  curl -fL --retry 5 --retry-delay 5 -C - ${auth[@]+"${auth[@]}"} -o "$2" "$1"
}
check_sha() {   # check_sha <file> <sha256>
  local got
  got="$(sha256sum "$1" | awk '{print $1}')"
  [[ "$got" == "$2" ]]
}

# ---- [1/5] Strata source ---------------------------------------------------------
echo "==> [1/5] Strata source (${STRATA_BRANCH} @ ${STRATA_COMMIT:0:7})..."
if [[ ! -d "$SRC_DIR/.git" ]]; then
  git clone --branch "$STRATA_BRANCH" "$STRATA_REPO" "$SRC_DIR"
fi
if [[ "$(git -C "$SRC_DIR" rev-parse HEAD)" != "$STRATA_COMMIT" ]]; then
  git -C "$SRC_DIR" cat-file -e "${STRATA_COMMIT}^{commit}" 2>/dev/null || git -C "$SRC_DIR" fetch origin "$STRATA_BRANCH"
  git -C "$SRC_DIR" checkout --detach "$STRATA_COMMIT"
fi

# ---- [2/5] ROCm SDK + engine package ----------------------------------------------
if [[ -f "$ENGINE_PKG/engine-component.json" ]]; then
  echo "==> [2/5] Reusing engine package: $ENGINE_PKG"
else
  echo "==> [2/5] Building the Strata engine for gfx1151 (TheRock ROCm 7.14.1; ~30-60 min)..."
  if [[ ! -x "$ROCM_DIR/llvm/bin/clang++" ]]; then
    TARBALL="$DL_DIR/$(basename "$ROCM_URL")"
    if [[ ! -f "$TARBALL" ]] || ! check_sha "$TARBALL" "$ROCM_SHA256"; then
      echo "    Downloading $(basename "$ROCM_URL")..."
      curl -fL --retry 5 --retry-delay 5 -C - -o "$TARBALL" "$ROCM_URL"
      check_sha "$TARBALL" "$ROCM_SHA256" || die "sha256 mismatch for $TARBALL (delete it and re-run)."
    fi
    echo "    Extracting to $ROCM_DIR..."
    rm -rf "$ROCM_DIR.tmp"
    mkdir -p "$ROCM_DIR.tmp"
    tar -xzf "$TARBALL" -C "$ROCM_DIR.tmp"
    # The SDK root is the folder with lib/llvm (the tarball may or may not wrap it in a top folder).
    SDK_ROOT="$(dirname "$(dirname "$(find "$ROCM_DIR.tmp" -maxdepth 4 -type d -path '*/lib/llvm' | head -n 1)")")"
    [[ -d "$SDK_ROOT/lib/llvm/bin" ]] || die "Could not find lib/llvm in the ROCm tarball."
    rm -rf "$ROCM_DIR"
    mv "$SDK_ROOT" "$ROCM_DIR"
    rm -rf "$ROCM_DIR.tmp"
    ln -sfn lib/llvm "$ROCM_DIR/llvm"   # build_hip_linux.sh expects $HP/llvm/bin/clang++
  fi
  mkdir -p "$BUILD_OUT"
  # Root in the container (apt), then hand the outputs back to the calling user.
  docker run --rm \
    -v "$SRC_DIR:/src" -v "$ROCM_DIR:/rocm:ro" -v "$BUILD_OUT:/out" \
    -e VARIANT=halo -e HP=/rocm -e OUT=/out -e PKGVER="$ENGINE_VERSION" -e COMMIT="$STRATA_COMMIT" \
    -e JOBS="$JOBS" -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -e DEBIAN_FRONTEND=noninteractive \
    ubuntu:24.04 bash -c '
      set -e
      apt-get update -qq
      apt-get install -y -qq build-essential cmake ninja-build git python3 python3-venv curl patchelf file binutils >/dev/null
      git config --global --add safe.directory "*"
      rc=0
      bash /src/tools/packaging/build_hip_linux.sh || rc=$?
      chown -R "$HOST_UID:$HOST_GID" /out /src
      exit $rc
    ' || die "Engine build failed; see $BUILD_OUT/build.status and the *.log files there."
  [[ -f "$ENGINE_PKG/engine-component.json" ]] || \
    die "Engine build finished but $ENGINE_PKG is missing; see $BUILD_OUT/build.status."
fi

# ---- [3/5] Docker image ---------------------------------------------------------------
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "==> [3/5] Reusing image: $IMAGE"
else
  echo "==> [3/5] Building image $IMAGE..."
  "$SRC_DIR/tools/docker/build.sh" --flavor hip --engine "$ENGINE_PKG" --tag "$IMAGE"
fi

# ---- [4/5] Base GGUF + adapter ----------------------------------------------------------
if [[ "$SKIP_MODELS" == "1" ]]; then
  echo "==> [4/5] Skipping GGUF / adapter download (--skip-models)."
else
  echo "==> [4/5] Base GGUF (UD-IQ4_XS, 93.7 GB) and adapter..."
  mkdir -p "$GGUF_DIR"
  for i in "${!GGUF_FILES[@]}"; do
    f="$GGUF_DIR/${GGUF_FILES[$i]}"
    if [[ -f "$f" ]] && (( $(stat -c %s "$f") == GGUF_SIZES[i] )); then
      if [[ "$VERIFY_GGUF" == "1" ]]; then
        check_sha "$f" "${GGUF_SHA256S[$i]}" || die "sha256 mismatch for existing $f."
      fi
      echo "    Have ${GGUF_FILES[$i]}"
      continue
    fi
    echo "    Downloading ${GGUF_FILES[$i]}..."
    hf_curl "https://huggingface.co/${GGUF_REPO}/resolve/${GGUF_REVISION}/UD-IQ4_XS/${GGUF_FILES[$i]}" "$f.part"
    check_sha "$f.part" "${GGUF_SHA256S[$i]}" || die "sha256 mismatch for $f.part (delete it and re-run)."
    mv "$f.part" "$f"
  done

  mkdir -p "$ADAPTER_DIR"
  if [[ -s "$ADAPTER_DIR/ckpt_final.safetensors" ]]; then
    echo "    Have adapter $ADAPTER_DIR/ckpt_final.safetensors"
  else
    echo "    Downloading ${ADAPTER_REPO} ckpt_final.safetensors (268 MB)..."
    hf_curl "https://huggingface.co/${ADAPTER_REPO}/resolve/${ADAPTER_REVISION}/ckpt_final.safetensors" \
      "$ADAPTER_DIR/ckpt_final.safetensors.part"
    if [[ -n "$ADAPTER_SHA256" ]]; then
      check_sha "$ADAPTER_DIR/ckpt_final.safetensors.part" "$ADAPTER_SHA256" || \
        die "sha256 mismatch for the adapter (delete $ADAPTER_DIR/ckpt_final.safetensors.part and re-run)."
    fi
    mv "$ADAPTER_DIR/ckpt_final.safetensors.part" "$ADAPTER_DIR/ckpt_final.safetensors"
  fi
  if [[ ! -s "$ADAPTER_DIR/ckpt_final.json" ]]; then
    hf_curl "https://huggingface.co/${ADAPTER_REPO}/resolve/${ADAPTER_REVISION}/ckpt_final.json" \
      "$ADAPTER_DIR/ckpt_final.json" || echo "    (no ckpt_final.json; the engine reads the safetensors alone)"
  fi
fi

if [[ "$START_NOW" == "0" ]]; then
  echo "==> [5/5] Not starting the container (--no-start / --skip-models). Re-run without it to start."
  exit 0
fi

# ---- [5/5] Container -------------------------------------------------------------------------
if [[ -z "$API_KEY" && -s "$KEY_FILE" ]]; then
  API_KEY="$(cat "$KEY_FILE")"
fi
if [[ -z "$API_KEY" ]]; then
  if command -v openssl >/dev/null 2>&1; then
    API_KEY="$(openssl rand -hex 24)"
  else
    API_KEY="$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')"
  fi
fi
(( ${#API_KEY} >= 16 )) || die "API_KEY must be 16 or more characters."
( umask 077; printf '%s\n' "$API_KEY" > "$KEY_FILE" )

# Host group ids (names inside the image may differ).
VIDEO_GID="$(getent group video | cut -d: -f3 || true)"
RENDER_GID="$(getent group render | cut -d: -f3 || true)"
GROUP_ARGS=()
[[ -n "$VIDEO_GID" ]] && GROUP_ARGS+=(--group-add "$VIDEO_GID")
[[ -n "$RENDER_GID" ]] && GROUP_ARGS+=(--group-add "$RENDER_GID")

# The container is recreated only when one of these changes.
CONFIG_ID="$(printf '%s|' "$IMAGE" "$HOST" "$PORT" "$GGUF_DIR" "$ADAPTER_DIR" "$CONTEXT" "$TUNE" "$STRATA_SET" "$API_KEY" "$RESTART_POLICY" \
  | sha256sum | cut -c1-16)"
if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  OLD_ID="$(docker container inspect -f '{{ index .Config.Labels "loopedqwen.config" }}' "$CONTAINER_NAME" 2>/dev/null || true)"
  if [[ "$OLD_ID" == "$CONFIG_ID" ]]; then
    echo "==> [5/5] Container $CONTAINER_NAME is already set up this way; making sure it runs..."
    docker start "$CONTAINER_NAME" >/dev/null
  else
    echo "==> [5/5] Settings changed: recreating container $CONTAINER_NAME..."
    docker rm -f "$CONTAINER_NAME" >/dev/null
    OLD_ID=""
  fi
fi
if ! docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  echo "==> [5/5] Starting container $CONTAINER_NAME (T=${LOOP_PASSES})..."
  echo "    (Stop any other large model first: two ~100 GiB models do not fit in 128 GB.)"
  docker run -d --name "$CONTAINER_NAME" \
    --restart "$RESTART_POLICY" \
    --label "loopedqwen.config=$CONFIG_ID" \
    --device /dev/kfd --device /dev/dri \
    ${GROUP_ARGS[@]+"${GROUP_ARGS[@]}"} \
    --ipc host --ulimit memlock=-1:-1 \
    --stop-timeout 60 \
    -p "${HOST}:${PORT}:8080" \
    -v "$DATA_DIR:/data" \
    -v "$GGUF_DIR:/models:ro" \
    -v "$ADAPTER_DIR:/adapter:ro" \
    -e FAMILY=unsloth -e MODEL=UD-IQ4_XS \
    -e "MODEL_PATH=/models/${GGUF_FILES[0]}" \
    -e "CONTEXT=$CONTEXT" -e "TUNE=$TUNE" -e VISION=off \
    -e "API_KEY=$API_KEY" \
    -e "STRATA_SET=$STRATA_SET" \
    "$IMAGE" >/dev/null
fi

SHOW_HOST="$HOST"
[[ "$SHOW_HOST" == "0.0.0.0" ]] && SHOW_HOST="127.0.0.1"
BASE_URL="http://${SHOW_HOST}:${PORT}/v1"

if [[ "$WAIT_READY" == "1" ]]; then
  echo "    Waiting for the model to load (first start tunes and fetches the drafter: ~20-40 min)..."
  until curl -fsS -H "Authorization: Bearer ${API_KEY}" "${BASE_URL}/models" 2>/dev/null | grep -q '"id"'; do
    if [[ "$(docker container inspect -f '{{.State.Running}}' "$CONTAINER_NAME")" != "true" ]]; then
      die "The container stopped; see: docker logs $CONTAINER_NAME"
    fi
    sleep 15
  done
  echo "    Ready."
fi

echo ""
echo "========================================================================"
echo " Looped Qwen3.8-Flash-Next (Strata, gfx1151) — T=${LOOP_PASSES}"
echo "========================================================================"
echo "  Base URL : ${BASE_URL}"
echo "  API key  : ${API_KEY}   (saved in ${KEY_FILE})"
echo "  Model    : any name works (Strata serves one model)"
echo ""
echo "  First start tunes once and downloads the DFlash2 drafter into ${DATA_DIR};"
echo "  follow it with: docker logs -f ${CONTAINER_NAME}"
echo "  Try it      : curl -s ${BASE_URL}/chat/completions -H \"Authorization: Bearer \$(cat ${KEY_FILE})\" \\"
echo "                  -H 'Content-Type: application/json' -d '{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}'"
echo "  Change T    : LOOP_PASSES=3 bash install_strix.sh   (only the container is recreated)"
echo "  Stop        : docker stop ${CONTAINER_NAME}"
echo "========================================================================"
