# `loopedqwen-next`: Recurrent-Depth `Qwen3.8-Flash-Next` (`qwen4_exp`)

End-to-end training, custom H200/Blackwell/H100 CUDA + Triton + `FLA` kernels, persistent 2-GPU hybrid KV/GDN/PLE inference & GSPO RLVR pipeline, paired `2 × 2` (`LoopCD × Depth`) statistical benchmark suite, and `mlx-serve` exporter for **Looped `Qwen/Qwen3.8-Flash-Next-FP8`** (`180B` total / `~6B` active + `51.2B` 3-gram PLE, `model_type: qwen4_exp`).

See [`docs/PROGRESS_2026-11-30.md`](docs/PROGRESS_2026-11-30.md) and [`results/final_paired_scorecards_2026-12-01.json`](results/final_paired_scorecards_2026-12-01.json) for complete `2 × 2` (`{T=2, T=3} × {LoopCD OFF, LoopCD ON}`) benchmark tables, hardware/token/wall-time telemetry, root-cause diagnostics, and verified H200/H100 kernel benchmarks.

---

## Key Headline Results

* **Held-Out Multi-Depth Validation (`SFT-150`, `44` docs, `~280K` tok):** Strict monotonic improvement across recurrent passes:
  $$\text{NLL}(T{=}3)=\mathbf{0.61244} < \text{NLL}(T{=}2)=\mathbf{0.61292} < \text{NLL}(\text{anchor\_only})=\mathbf{0.61471} < \text{NLL}(\text{Stock }T{=}1)=\mathbf{0.63266}$$
  (`loop_gain_t3 = +0.02022` nats/tok, `state_gain_t3 = +0.00227` nats/tok over `anchor_only`).
* **`2 × 2` (`LoopCD × Depth`) Live Generation (`SFT-150` on `LCB v6 Medium Direct52`, `2× NVIDIA H100 80GB HBM3`):**
  * **`t3` (`T=3`, LoopCD OFF `ω=0.0`):** **`25 / 52` (`48.08%`, `+5.77 pp` over `t2`, `15` cap hits, `837.5` median tok)** — strongest looped arm overall (`+4` `T=1 fail -> T=3 pass` recoveries).
  * **`t2_cd15` (`T=2`, LoopCD ON `ω=0.15`):** **`24 / 52` (`46.15%`, `+3.84 pp` over `t2 = 42.31%`)**, demonstrating that `loop_cd_ref = "prev"` helps when contrasting $s_1$ vs unlooped $s_0$ (`T=2`) while over-subtracting converged features when contrasting $s_2$ vs $s_1$ at `T=3` (`40.38%`).
* **`mlx-serve` Sidecar Bundles Exported (`8` total):** `sft_150_{t2,t2_cd15,t3,t3_cd15}` (recommended: **`sft_150_t3`** and **`sft_150_t2_cd15`**) and `rlvr_6_{t2,t2_cd15,t3,t3_cd15}`.

---

## Architecture & Kernel Highlights

* **Macro-Block Split (`48L = 12 × [3 GDN + 1 QSA]`):**
  * **Prelude `L0..15` (Frozen):** `embed_tokens` + `L1` `51.2 GiB` FP8 3-gram PLE + `4` macro-blocks $\rightarrow$ Boundary-16 `[S, 4, 2560]` BF16 anchor (`20,480 B/tok`, SHA-256 verified).
  * **Recurrent Core `L16..31` (`T` passes):** `12` Gated DeltaNet + `4` Qwen Sparse Attention (`L19, 23, 27, 31`) layers with 4-stream `FourStreamWorkspaceEntry` (`r=128`, FP32 internal, exact Step-0 `T=1 == T=2 == T=3` identity `diff == 0.0`), macro-block `GroupedCrossPassMixer`s, and horizon-conditioned `(p_eff, rem_eff)` rank-modulated Stem LoRA (`r=16, alpha=32`, `38.36M` trainable parameters).
  * **Coda `L32..47`:** `4` macro-blocks (`coda_lora` active iff `T > 1`), optional `LoopCD-Hidden` (`ω=0.15, ref="prev"`) before `L32`, online `s_0` teacher top-128 KL + Bernoulli `</think>` stop-hazard matching, and `hyper_connection_mixer` $\rightarrow$ `lm_head` (`V=248,320`).
* **Verified H200 & Multi-GPU H100 Memory / Throughput Optimizations (`11 / 11` `pytest`):**
  1. **Batch-Scaled Checkpointed `index_select` Block-Sparse QSA (`h200_kernels.py`):** Cuts `S=16,384` QSA backward peak VRAM from **`97.97 GiB` $\rightarrow$ `2.98 GiB`** (`32.9×`) and `B=26` prefill peak to `3.82 GiB`.
  2. **Tiled `4,096`-Token Deterministic `FrozenFP8GroupedMoEFn` (`h200_kernels.py`):** Eliminates `18.9 GiB` FP32 `top-10` reduction scratch (`B26_MOE_PEAK = 4.31 GiB`, `diff == 0.0` determinism) with multi-GPU `torch.cuda.device` Triton context binding.
  3. **Zero-Recompile `FLA 0.4.0` GVA Integration (`model.py`, `infer_cache.py`):** `7,415.1 tok/s` Boundary-16 anchor pass (`10.5×` speedup), `950 tok/s` `T=2` / `672 tok/s` `T=3` H200 SFT, and `111.6 tok/s` `T=2` / `86.7 tok/s` `T=3` 2-GPU cached decode.

---

## Repository Layout

* `src/looped_qwen_next/` — `loop_math.py`, `h200_kernels.py`, `model.py`, `anchor_store.py`, `infer_cache.py`
* `scripts/` — `produce_fp8_anchors.py`, `train_fp8_sft.py`, `train_fp8_rlvr.py`, `eval_vllm_paired.py`, `run_blackwell_eval_and_rlvr_daemon.py`, `export_mlx_serve_loop.py`
* `results/final_paired_scorecards_2026-12-01.json` — Complete held-out NLL, `2×2` `SFT-150` & `RLVR-6` scorecards, hardware/token/time telemetry, and cost ledger
* `cloud/` — Supervised auto-deleting RunPod launchers (`launch_sft_h200.sh`, `launch_eval_rlvr_blackwell.sh`, `watch_existing_2gpu_pod.sh`)
* `tests/test_loop_invariants_and_bptt.py` — `11/11` unit & end-to-end pipeline test suite
