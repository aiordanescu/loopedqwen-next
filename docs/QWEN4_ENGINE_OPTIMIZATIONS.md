# Qwen 4 (`qwen4_moe` / `qwen4_exp`) High-Throughput Training & `vLLM` Evaluation Playbook

This document captures the concrete kernel, memory, tokenization, and orchestration optimizations required to train and evaluate **Looped `Qwen3.8-Flash-Next`** (`Qwen/Qwen3.8-Flash-Next-FP8`, `48L`, `512` experts, `~6B` active) and **Looped `Qwen4-35B-A3B`** (`Qwen/Qwen4-35B-A3B-FP8`, `40L`, `256` experts, `3.8B` active) at full Hopper (`H100` / `H200`) and Blackwell (`B200` / `RTX PRO 6000` / `DGX Spark`) speed.

---

## 1. TL;DR — Recommended `vLLM` Launch & Python `LLM(...)` Configuration

### CLI (`vllm serve`)

```bash
# 1x H200 (Qwen3.8-Flash-Next-FP8) or 1x 80GB/94GB H100 (Qwen4-35B-A3B-FP8 / Flash-Next-NVFP4):
VLLM_LOOPED_CKPT=sliderforthewin/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors \
VLLM_LOOPED_NUM_PASSES=2 \
VLLM_LOOPED_CD_OMEGA=0.0 \
VLLM_LOOPED_CD_REF=first \
vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
  --trust-remote-code \
  --hf-overrides '{"architectures": ["LoopedQwen4ExpForCausalLM"]}' \
  --engram-config '{"cpu_offload": true}' \
  --attention-config '{"indexer_kv_dtype": "fp8"}' \
  --additional-config '{"gdn_prefill_backend": "triton"}' \
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --gpu-memory-utilization 0.94 \
  --max-num-seqs 96 \
  --max-num-batched-tokens 16384 \
  --max-model-len 32768 \
  --no-enable-prefix-caching
```
*(For `Qwen/Qwen4-35B-A3B-FP8`, use `"architectures": ["LoopedQwen4MoeForCausalLM"]` and `--max-num-seqs 80..104` on a single `80 GB / 94 GB H100`.)*

---

## 2. The Eight Core Optimizations (and Why Each Matters)

### 2.1 Pinned-Host UVA Triton PLE Offload (`--engram-config '{"cpu_offload": true}'`)
- **Problem:** `Qwen3.8-Flash-Next-FP8` carries a `51.2 GB` FP8 3-gram Per-Layer Embedding (`PLE`) table at `layers[1]` (`20.5 GB` on `Qwen4-35B-A3B-FP8`). Keeping it in GPU HBM (`Qwen4ExpPLEDeviceEmbedding`) consumes `25%–36%` of GPU VRAM before allocating a single KV-cache block.
- **Fix:** Passing `engram_config={"cpu_offload": True}` activates `Qwen4ExpPLEPinnedHostEmbedding`:
  1. Pins the FP8 N-gram table in host RAM (`minMemoryInGb >= 96` for `35B`, `>= 160` for `Flash-Next`) and binds a Unified Virtual Addressing (`UVA`) pointer.
  2. Launches `_lookup_ple_embedding_from_pinned_kernel` (a pure GPU Triton UVA gather with **zero CPU synchronization**) on an auxiliary CUDA stream during `layers[0]` (`_start_layer_ple_prefetch`), hiding the `<160 KB` PCIe Gen5 gather completely behind Layer 0's GDN + MoE compute.
  3. Frees **`+20.5 GB` (`35B`) / `+51.2 GB` (`Flash-Next`) of GPU HBM** while remaining **100% compatible with `FULL_DECODE_ONLY` CUDA Graphs**.
- **Custom-Architecture Plugin Trap (`_NGRAM_LAYER_FIELDS` & `MODELS_CONFIG_MAP`):**
  - When overriding `--hf-overrides '{"architectures": ["LoopedQwen4MoeForCausalLM"]}'` (or `LoopedQwen4ExpForCausalLM`), `vLLM`'s `VllmConfig` Pydantic validator checks `vllm.config.engram._NGRAM_LAYER_FIELDS` for the overridden architecture string and raises `ValidationError: EngramConfig requires a model with supported Engram embeddings and non-empty n-gram layer ids` unless the out-of-tree plugin registers its architecture name in **both** `vllm.config.engram._NGRAM_LAYER_FIELDS` (`"ple_layer_ids"`) and `vllm.model_executor.models.config.MODELS_CONFIG_MAP` during `register()` (`vllm_looped_qwen4_exp/__init__.py` & `vllm_looped_qwen38/__init__.py`).
  - Always catch `(TypeError, ValueError)` (since `pydantic.ValidationError` subclasses `ValueError`, not `TypeError`) if probing `engram_config` across `vLLM` versions.

### 2.2 Single-Wave High-Concurrency Batching (`max_num_seqs = 80..128` + FP8 Indexer KV)
- **Problem:** `Qwen4` models only place QSA attention on **`1` in `4` layers** (`10` layers on `35B`, `12` layers on `Flash-Next`, `num_key_value_heads=2`, `head_dim=256`). With `--attention-config '{"indexer_kv_dtype": "fp8"}'`, KV cache costs only **`~12–24 KB/token`**. Leaving `max_num_seqs` at `16–28`:
  1. Splits `LiveCodeBench v6` (`n=40–60`), `GPQA-Diamond` (`n=50`), and `AIME` (`n=30`) into **2–4 sequential waves**, multiplying wall-clock latency by the slowest `24k–32k` straggler in *each* wave.
  2. Starves `256`–`512`-expert FP8 Grouped GEMM (`<0.5 tokens/expert`).
- **Fix:** With `+20.5–51.2 GB` freed by UVA PLE offload, setting `max_num_seqs = 80..128` and `max_num_batched_tokens = 16384` decodes entire `30`–`80`-problem reasoning benchmarks in **one single concurrent wave** (`~3×` faster wall-clock and `3×` higher expert GEMM arithmetic intensity).

### 2.3 Whole-Model Decode CUDA Graphs (`mode=0` + `FULL_DECODE_ONLY`) & Zero-Restart Hot-Swaps
- `compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}` skips multi-minute Dynamo tracing (`<8s` startup) while capturing **the entire unrolled `T`-pass decode step into one single whole-model CUDA Graph**, keeping NVIDIA's C++/CuTe-DSL/Triton custom ops (`hc_down_silu`, `SkinnyGemm`, FlashInfer FP8 QSA, Triton GDN, CUTLASS FP8 MoE) 100% active (`2.3×–3.2×` faster decode than eager).
- **Mandatory CUDA-Graph Invariants & Fused 2-Kernel `addmm` LoRA (`SlicedLoRALinear`):** Zero `.item()` host syncs inside `forward`; pre-packed fixed-address rank-concatenated / block-diagonal `(_fused_a_t, _fused_b_t)` buffers in `SlicedLoRALinear` so multi-slice `in_proj_qkvz` / `in_proj_ba` / `qkv_proj` / `gate_up_proj` execute in 2 `BF16` Tensor-Core GEMMs (`torch.mm` + `torch.addmm`, `0` `.clone()` copies, `7–13 -> 2` kernels per wrapper; **`3.27×` lower LoRA overhead at `B=1` and `2.00×` lower at `B=64`** across 40 `T=3` layer-passes); in-place buffer updates (`update_slices_`) preserving `data_ptr()` across hot-swaps; and calibrated FP8 KV-scale propagation onto extra-pass QSA shells.

### 2.4 Preserving Hopper/Blackwell CuTe-DSL Delayed-HC Fusion Across Looped Passes
- `Qwen4ExpDecoderLayer` returns uncombined `(hidden_states, block_output, injection)` so the next layer's `attn_hyper_connection.combine_and_mix` fuses residual combine + RMSNorm + low-rank down-projection + SiLU into a single Hopper/Blackwell **CuTe-DSL** kernel (`hc_down_silu` + `hc_up_gate_mix_small_m`).
- With sparse QSA macro-block mixers (`[19, 23, 27, 31]` on `48L` `Flash-Next` or `[15, 19, 23, 27]` on `40L` `Qwen4-35B-A3B`), keeping `(bo, inj)` deferred across all `12` non-mixer GDN layers eliminates **`75%` of extra-pass HC/mixer kernel launches** with bit-exact parity (`vllm_looped_qwen4_exp/modeling_looped_qwen4_exp.py`).

### 2.5 Native Triton `GatedDeltaNet` Prefill & The `fla-core` Split-Wheel Trap (SFT)
- **In `vLLM`:** Always pass `--additional-config '{"gdn_prefill_backend": "triton"}'`.
- **In PyTorch SFT (`train_fp8_sft.py`):** `75%` of decoder layers are `GatedDeltaNet`. Starting in `flash-linear-attention >= 0.4`, `flash-linear-attention` is a **metadata-only wrapper** whose actual `fla` Triton kernels live in **`fla-core`**. Installing `--no-deps flash-linear-attention` alone installs `0` kernel files and silently drops `transformers` into a slow Python chunk loop! Always install **both** together:
  ```bash
  uv pip install --python "$PY_BIN" --no-deps --reinstall "fla-core" "flash-linear-attention" einops
  ```

### 2.6 Zero-Daemon `vllm/vllm-openai:qwen4` OCI Layer Overlay (Cloud Pods Without Docker)
- When PyPI `vllm` lags behind `qwen4_moe` / `qwen4_exp` CUDA 13.2 kernels inside unprivileged containers without Docker-in-Docker, create `uv venv /opt/vllm --python 3.14` and stream the `dist-packages` and `cuda_lib64` tar layers directly from `docker.io/vllm/vllm-openai:qwen4` over HTTPS (`driver >= 580`), symlinking host `libcuda.so.1`.

### 2.7 Exact `Qwen4Tokenizer` & `Qwen4ChatEncoder` (`encoding_qwen4.py`) Protocol
1. **Allowed Reasoning Efforts:** `("xhigh", "high", "low", "off")` (`"medium"` raises `ValueError`; `enable_thinking=False` requires `"off"`).
2. **`BatchEncoding` Unpacking:** `apply_chat_template(..., tokenize=True)` returns a `BatchEncoding` mapping (`res["input_ids"]`).
3. **Preserving `</think>` in `vLLM`:** `<think>` (`248068`) and `</think>` (`248069`) live in `all_special_ids`. Always pass `SamplingParams(..., skip_special_tokens=False)` and decode `token_ids` with `skip_special_tokens=False` so `</think>` is never stripped!
4. **Tight `<think>` SFT Formatting & Symmetric Stop-Grading (`Issue #3 A6`):** `Qwen4ChatEncoder._render_assistant` uses `<think>{reasoning.strip()}</think>{content.strip()}<|im_end|>` (`0` padding newlines), and generative benchmarks must require `finish_reason == "stop"` across all arms.

### 2.8 Boundary-12/16 HBM Anchor Caching + `POSIX_FADV_DONTNEED` Shard Streaming
- **`produce_fp8_anchors.py`:** Encodes `embed + Prelude + FP8 PLE` once in HBM (`~5,900 tok/s`) into SHA-256-verified `[L, 4*D]` BF16 anchors on NVMe, then unloads Prelude + PLE during SFT (`saving 31–96 GB` VRAM).
- **`SequentialSafetensorShard` (`anchor_store.py`):** Uses `64 MB` `os.pread` + `POSIX_FADV_DONTNEED` (`1–3s/layer` load, `0` Linux page-cache bloat, preventing silent container cgroup `SIGKILL` OOMs).
- **Pre-Export Hibana Sidecar Gate (`scripts/check_loop_sidecar.py`):** Run on every exported `mlx-serve` / Hibana sidecar directory (`cd_omega=0.0`, `cd_ref="first"`, `mixer_source="core_exit"`, full keyset & SHA-256 check).
