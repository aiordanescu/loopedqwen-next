# Portable Evaluation Kit — Looped `Qwen3.8-Flash-Next` (`qwen4_exp`)

Turnkey `Loop × LoopCD` grid runner across **2× `>=94 GB` GPUs** (`H200` / `RTX PRO 6000`), **Merged `128 GB` NVIDIA DGX Sparks (`4×` GB10 over `200 GbE` + Ray)**, and **Apple Silicon (`M3 Ultra 512 GB` `mlx-serve`)**.

## Quickstart

```bash
# Loops 2 & 3 (with AND without LoopCD omega=0.15):
./tools/portable_eval/run_qwen_next_eval 2-3 --ckpt /path/to/ckpt_0150.safetensors

# Loops 4, 5 & 6 (with AND without LoopCD omega=0.15):
./tools/portable_eval/run_qwen_next_eval 4-6 --ckpt /path/to/ckpt_0150.safetensors

# Merged 4x 128 GB DGX Sparks (already in Ray OR raw SSH IPs):
./tools/portable_eval/run_sparks_qwen_next.sh 2-3 --ckpt /path/to/ckpt_0150.safetensors
./tools/portable_eval/run_sparks_qwen_next.sh --sparks 192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4 -- 2-3 --ckpt /path/to/ckpt_0150.safetensors
```

## Portability Safeguards Built In
- **`vllm.general_plugins` Entry Point (`pyproject.toml`):** `pip install -e .` automatically registers `LoopedQwen4ExpForCausalLM` and `LoopedQwen4ExpForConditionalGeneration` in every worker process with lazy CUDA-free imports and post-`load_weights` adapter binding.
- **Ray Environment Propagation:** Automatically sets `VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY="VLLM_LOOPED_,CUDA_,..."` and verifies all `$VLLM_TP` ranks log `[vllm_looped_qwen4_exp: bound weights on tp_rank=...]`.
- **Unified-Memory (`128 GB` DGX Spark) & Metal Wired-Memory (`M3 Ultra 512 GB`) Headroom:** Caps `--gpu-memory-utilization 0.80` on `<200 GiB` unified-RAM nodes and `--ssd-budget-gb 220` (`<384 GiB` Metal ceiling) on `512 GB` macOS.
