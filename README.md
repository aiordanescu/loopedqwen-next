# `loopedqwen-next`: Recurrent-Depth `Qwen3.8-Flash-Next` (`qwen4_exp`)

End-to-end training, custom H200/Blackwell/H100 CUDA + Triton + `FLA` kernels, persistent 2-GPU hybrid KV/GDN/PLE inference & SFT-v2 pipeline, baseline-matched paired benchmark suite, and `mlx-serve` exporter for **Looped `Qwen/Qwen3.8-Flash-Next-FP8`** (`180B` total / `~6B` active + `51.2B` 3-gram PLE, `model_type: qwen4_exp`).

See [`docs/PROGRESS_2026-11-30.md`](docs/PROGRESS_2026-11-30.md) and [`results/final_paired_scorecards_2026-12-01.json`](results/final_paired_scorecards_2026-12-01.json) for complete benchmark tables, hardware/token/wall-time telemetry, forensic diagnostics, and verified H200/H100 kernel benchmarks.

---

## Key Headline Results (Option A + Option B SFT-v2, Exact `max_tokens=4,096` Parity)

* **Held-Out Multi-Depth Validation (`SFT-v2 ckpt_0020`, `44` docs, `~282K` tok):** All-time best held-out NLL and **`10.3×` higher true recurrent state carry** (`state_gain_t3 = nll_anchor_only_t2 - nll_t3`) vs `SFT-v1 ckpt_0150`:
  $$\text{NLL}(T{=}3)=\mathbf{0.60574} < \text{NLL}(T{=}2)=\mathbf{0.60636} < \text{NLL}(\text{anchor\_only})=\mathbf{0.62414} < \text{NLL}(\text{Stock }T{=}1)=\mathbf{0.63266}$$
  (`loop_gain_t3 = +0.02693` nats/tok; **`state_gain_t3 = +0.01841` nats/tok = `68.4%` of total loop gain** vs `8.7%` in `SFT-v1 ckpt_0150`).
* **Baseline-Matched `LCB v6 Medium Direct52` (`max_tokens=4,096`, `temperature=0.0` vs DeepInfra `Stock T=1` `29/52 = 55.77%`):**
  * **Option B `SFT-v2 ckpt_0020` `t3` (`T=3, ω=0.0`):** **`31 / 52` (`59.62%`, `+3.85 pp` over `Stock T=1`)** with **`-53.5%` fewer completion tokens** (`757.5` vs `1,630.0`, median `367.0`), **`4×` fewer cap hits** (`3` vs `12–15`), and **`0 / 52` subword glitches or pre-code prose** (`+7` hard wins / `-5` losses).
  * **Option A `SFT-v1 ckpt_0025` `t3` (`T=3, ω=0.0`):** **`31 / 52` (`59.62%`, `+3.85 pp` over `Stock T=1`)** (`+4` wins / `-2` losses, `1,606.1` mean tokens); `t3_cd15_first` (`ω=0.15, loop_cd_ref="first"`) recovered **`+11.54 pp`** (`29/52 = 55.77%`) over `SFT-v1 ckpt_0150` `ref="prev"` (`44.23%`) while confirming `ω=0.0 > ω=0.15` on `Direct52`.
  * **Complementary Wins:** `Union(ckpt_0025 t3, SFT-v2 ckpt_0020 t3)` solves **`37 / 52` (`71.15%`, `+15.38 pp` above `Stock T=1`)**.
* **`mlx-serve` Sidecar Bundles Exported:** Recommended **`sft_v2_ckpt_0020_t3`** (`720` BF16 tensors, `L40..47` untouched, Core router LoRA `r=8`), plus `sft_v2_ckpt_0020_t3_cd15_first` and `sft_v1_ckpt_0025_t3`.

---

## SFT-v2 Architecture & Kernel Highlights (`12 / 12` `pytest`)

* **Protected Readout + Pass-Conditioned Expert Routing (`model.py`):**
  * **Coda `coda_lora_layers = 8` (`L32..39` only):** Leaves final lexical readout macro-block `L40..47` **100% frozen** beneath `lm_head`, eliminating `"base"`/`"order"` subword attractors (`34 -> 0`).
  * **Core `LoRARouterWrapper` (`gate_lora_rank = 8` on `L16..31`):** Lets extra recurrent passes dynamically shift `top-10 / 512` expert selection as latent state refines.
  * **Spectrally Scaled Decoupled LoRA LR:** `lora_lr = 3.0e-5` scaled by $\sqrt{2560 / d_{\text{out}}}$ (`0.6455×` on `6,144`-dim, `0.50×` on `10,240`-dim `in_proj_qkv`, `0.4564×` on `12,288`-dim `q_proj`), `ret_frac = 0.25` pure online `s_0` teacher KL, and `--per-doc-ce` equal per-problem weighting.
* **Zero-Sync `B=52` Chunked-Prefill + Active-Batch Compaction (`infer_cache.py`, `h200_kernels.py`):**
  * `prefill_chunk_size = 128` (`< 1.5 GiB` prefill activation VRAM so `B=52` runs in a single pass on `80 GB H100` without OOM splitting), lossless active-row KV+GDN+PLE cache compaction as sequences hit EOS, `torch.searchsorted` zero-sync Triton FP8 MoE tile scheduling (`0` `.item()` GPU sync stalls across all 80 layers/tok), and fused pointwise `seq_len=1` GDN `conv_state` update (`130.3 tok/s` peak `T=3` 2-GPU decode, `5.8×` faster wall-clock per arm).

---

## Repository Layout

* `src/looped_qwen_next/` — `loop_math.py`, `h200_kernels.py`, `model.py`, `anchor_store.py`, `infer_cache.py`
* `scripts/` — `build_sft_v2_dataset.py`, `run_option_ab_2gpu_pipeline.py`, `eval_option_b_ckpt.py`, `train_fp8_sft.py`, `eval_vllm_paired.py`, `export_mlx_serve_loop.py`
* `results/final_paired_scorecards_2026-12-01.json` — Complete SFT-v1, Option A, and Option B SFT-v2 scorecards, hardware/token/time telemetry, and cost ledger
* `cloud/` — Budget-capped auto-deleting RunPod launchers (`launch_option_ab_2gpu.sh`, `launch_sft_h200.sh`, `launch_eval_rlvr_blackwell.sh`)
* `tests/test_loop_invariants_and_bptt.py` — `12/12` unit & end-to-end pipeline test suite
