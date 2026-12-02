# `loopedqwen-next`: Recurrent-Depth `Qwen3.8-Flash-Next` (`qwen4_exp`)

**A smarter `Qwen3.8-Flash-Next` at the exact same base memory footprint — with 32%–67% fewer generated tokens, `557 tok/s` `vLLM` throughput on `1× H200`, and `132 MB` pre-folded BF16 sidecars for Apple Silicon (`MLX` / `mlx-serve`).**

- **Unified Adapter & Pre-Folded `MLX` Sidecars on Hugging Face:** [`sliderforthewin/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) (MIT)
- **Built Upon & Cross-Compatible With:** Alexey's ([`@superalesha`](https://x.com/superalesha)) [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) & [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata) (MIT)

![Better Together: Merging Open-Source Recurrent-Depth Adapters on Qwen3.8-Flash-Next](assets/01_merged_collaboration_hero.png)

---

## What Is This?

`Qwen/Qwen3.8-Flash-Next` (`model_type: qwen4_exp`) is a `48`-layer (`12 × [3 Gated DeltaNet + 1 Qwen Sparse Attention]`) `180B`-total / `~6B`-active MoE over a 4-stream HyperConnection residual highway with a `51.2B` 3-gram Per-Layer Embedding (PLE) table at `L1`.

Instead of duplicating base weights, **Looped `Qwen3.8-Flash-Next`** keeps 100% of the base model frozen and loops **only the middle 16 layers (`L16..31`)** (`T = 2` default, runtime-selectable `T = 1..8`). Prelude `L0..15` (including the `51.2B` PLE lookup) and Coda `L32..47` + `lm_head` run **once** per token, adding `0 GB` of base weights and only `~42 KB/token` of extra hybrid state.

Our primary **Merged Adapter** ([`sliderforthewin/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) `ckpt_final.safetensors`, `268 MB`) freezes 100% of `@superalesha`'s 1,200-step SFT + 200-step GSPO RLVR recurrence scaffold (`workspace_entry`, 16 `cross_pass_mixers`, pass-delta gates, and `dflash` bridges) and applies a 24-step continual merge in the Core `L16..31` + Coda `L32..39` LoRA subspace (`L40..47` frozen beneath `lm_head`), combining verified `Direct` code supervision with online `<think>` teacher-KL retention.

Every runtime and exporter in this repo supports **both** checkpoint formats (`version: 3` `alesha_v3` and `looped-qwen4-exp-v1`) bit-for-bit (`15 / 15` `pytest`).

---

## Try It Out (Quickstart)

### 1. Serve on NVIDIA GPU with `vLLM 0.34+` (`1× H200` @ `557 tok/s` or `2× GPU`)

`Qwen3.8-Flash-Next-FP8` uses `vLLM 0.34+` (`cu130` wheel) with `--engram-config '{"cpu_offload": true}'` so the `51.2 GiB` PLE table streams from pinned host RAM while the `122 GiB` FP8 MoE + CUDA Graphs sit in GPU HBM. Installing `loopedqwen-next` registers the `vLLM` plugin and **automatically downloads [`sliderforthewin/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) (`T = 2`) by default**:

```bash
# 1. Install vLLM 0.34+ (CUDA 13 wheel) + loopedqwen-next plugin
pip install --extra-index-url https://wheels.vllm.ai/0.34.0/cu130 "vllm==0.34.0"
pip install "git+https://github.com/jasontitus/loopedqwen-next.git"

# 2. Launch OpenAI-compatible server (auto-downloads Merged Adapter at T=2)
vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
  --hf-overrides '{"architectures": ["LoopedQwen4ExpForCausalLM"]}' \
  --engram-config '{"cpu_offload": true}' \
  --gpu-memory-utilization 0.965 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 24 \
  --max-model-len 26624

# 3. Send a test prompt (<think> or --direct)
python scripts/quickstart_try.py --base-url http://127.0.0.1:8000/v1
```

* **Already running `@superalesha`'s [`Strata`](https://github.com/alesha-pro/Strata) (`vllm-looped-qwen38` or C++ `strata`)?** Zero code changes needed — our `ckpt_final.safetensors` + `ckpt_final.json` (`T=2` default, `dflash_bridges.*` preserved) is 100% drop-in compatible:
  ```bash
  hf download sliderforthewin/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json --local-dir ./merged_loop
  VLLM_LOOPED_CKPT=./merged_loop/ckpt_final.safetensors vllm serve Qwen/Qwen3.8-Flash-Next-FP8 ...
  ```

### 2. Apple Silicon Mac (`MLX` / `mlx-serve` — Zero PyTorch Needed)

Pre-folded BF16 sidecar bundles (`131.8 MB` for `T=2`, `157.1 MB` for `T=3` — all pass/horizon gates, `tanh(g_state)`, RMSNorm offsets, and `(A^T, B_eff^T)` LoRAs pre-folded) are ready to download directly from Hugging Face with **zero PyTorch dependency**:

```bash
# Download the 132 MB pre-folded BF16 T=2 sidecar directly
hf download sliderforthewin/Looped-Qwen3.8-Flash-Next \
  --include "mlx/default_t2/*" \
  --local-dir ./Looped-Qwen3.8-Flash-Next-MLX
```

To wire the sidecar into any `MLX` `qwen4_exp` port in ~15 lines, use the zero-PyTorch [`MlxLoopedQwen4Adapter`](src/looped_qwen_next/mlx_sidecar.py) helper (`mlx.core` native):

```python
from looped_qwen_next.mlx_sidecar import MlxLoopedQwen4Adapter

# Auto-downloads `mlx/default_t2` (131.8 MB BF16) from Hugging Face if not cached locally
loop = MlxLoopedQwen4Adapter.from_pretrained("sliderforthewin/Looped-Qwen3.8-Flash-Next", variant="default_t2")

# 1. Prelude L0..15 once -> anchor ([B, S, 10240])
# 2. Core Pass 0 L16..31 once (cache slot 0) -> s_0 (s_prev = s_0)
# 3. Extra pass p = 1 .. loop.num_passes - 1 (cache slot p):
#      h = loop.apply_workspace_entry(p, anchor, s_prev)
#      for lid in range(loop.core_start, loop.core_end):
#          h = loop.apply_mixer(p, lid, h, s_prev)
#          h = run_qwen4_layer_with_lora(lid, h, slot=p, lora_fn=lambda subk, x, y: loop.apply_core_lora(p, lid, subk, x, y))
#      s_prev = h
# 4. Coda L32..47 once (with loop.apply_coda_lora(lid, subk, x, y) on L32..39) -> hyper_connection_mixer -> lm_head
```

*(Want a custom pass count `T=4` or to export a local checkpoint? Run `python scripts/export_mlx_serve_loop.py --out-dir ./mlx_custom --num-passes 4`.)*

### 3. PyTorch 2-GPU Cached Hybrid KV+GDN+PLE Engine (`infer_cache.py`)

```python
from looped_qwen_next import LoopedQwen4Exp
from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator, load_qwen4_fp8_pipeline_2gpu

base_lm = load_qwen4_fp8_pipeline_2gpu("Qwen/Qwen3.8-Flash-Next-FP8", ple_device="cpu")
model = LoopedQwen4Exp.from_checkpoint(base_lm).eval()  # auto-downloads Merged Adapter (T=2)
gen = BatchedLoopedKVGenerator(model)
```

---

## Paired Benchmark Scorecard (`336` Problems, `temperature = 0.0` Greedy)

See [`docs/PROGRESS_2026-11-30.md`](docs/PROGRESS_2026-11-30.md) and [`results/final_paired_scorecards_2026-12-01.json`](results/final_paired_scorecards_2026-12-01.json) for full telemetry and ablations.

| Benchmark Suite (`temperature=0.0` Greedy) | Stock `Qwen3.8-Flash-Next` (`T=1`) | Our `SFT` Adapter (`sft_v21_direct`, `T=3`) | `@superalesha`'s RLVR Adapter (`v3`, `T=2`) | **Merged Adapter (`ckpt_final`, `T=2`)** | Merged Token $\Delta$ vs `T=1` |
|---|---:|---:|---:|---:|---:|
| **`AIME 2025`** (`n=30`, `<think> @ 24k`) | `63.33%` (`19/30`) | — | `80.00%` (`24/30`) | **`86.67%` (`26/30`, `p=0.016`)** | **`-31.5%`** (`9,438` vs `13,771`) |
| **`GPQA-Diamond`** (`n=50`, `<think> @ 24k`) | `80.00%` (`40/50`) | `86.67%`* (`26/30`) | `90.00%` (`45/50`) | **`92.00%` (`46/50`, `p=0.031`)** | **`-36.0%`** (`5,798` vs `9,057`) |
| **`LiveCodeBench v6`** (`n=40`, `<think> @ 24k`) | `57.50%` (`23/40`) | — | **`80.0%` / `82.5%`** (`32`–`33/40`) | **`80.00%` (`32/40`, `p=0.012`)** | **`-38.3%`** (`9,212` vs `14,927`) |
| **`HumanEval+ Direct`** (`n=164`, `direct @ 2k`) | **`95.12%`** (`156/164`) | — | `91.46%` (`150/164`) | **`93.90%` (`154/164`, `+4/-0` vs `v3`)** | **`-11.3%`** (`224` vs `252`) |
| **`LCB Medium Direct52`** (`n=52`, `direct @ 4k`) | `55.77%` (`29/52`) | **`61.54%` (`32/52`)** | `51.92%` (`27/52`) | **`55.77%` (`29/52`, `T=3`)** / `53.85%` (`T=2`) | **`-67.4%`** (`531` vs `1,630`) |
| **Pooled `<think>` Suites (`120` problems)** | `68.33%` (`82/120`) | — | `84.17%`–`85.00%` (`101`–`102`) | **`86.67%` (`104/120`, `+23/-1` vs `T=1`)** | **`-35.8%`** (`556.6 tok/s` H200) |
| **Pooled All `336` Problems** | `79.46%` (`267/336`) | — | `82.74%`–`83.04%` (`278`–`279`) | **`85.12%` (`T=2`) / `85.42%` (`T=3/2`)** | — |

*\*Our `sft_v21_direct` GPQA guard was evaluated on the 30-item `xhigh @ 20,480` subset (`Stock T=1 = 27/30 = 90.0%`).*

### Which Checkpoint Should You Use?
* **Default All-Purpose (`ckpt_final.safetensors` / `mlx/default_t2`):** Use the **Merged Adapter** at `T = 2`. It delivers the highest overall accuracy across `<think>` math, science, and coding (`86.7%` across 120 `<think>` problems, `-36%` tokens) while cleanly preserving `Direct` formatting (`93.9%` `HumanEval+`).
* **Pure Non-Thinking Competitive Coding (`sft_v21_direct/ckpt_0024.safetensors` / `mlx/sft_v21_t3`):** If your pipeline strictly disables `<think>` (`enable_thinking=False`) on hard algorithmic problems, `sft_v21_direct` at `T = 3` reaches **`61.54%` (`+5.77 pp` over Stock `T=1`)** on `LCB v6 Medium Direct52`.

---

## Repository Layout & Tests

```bash
git clone https://github.com/jasontitus/loopedqwen-next.git
cd loopedqwen-next
pip install -e ".[dev]"
pytest tests/test_loop_invariants_and_bptt.py -v   # 15/15 unit & bit-exact dual-format roundtrip tests
```

* `src/looped_qwen_next/` — `loop_math.py`, `model.py`, `mlx_sidecar.py` (zero-PyTorch `MLX` helper), `h200_kernels.py`, `anchor_store.py`, `infer_cache.py`
* `vllm_looped_qwen4_exp/` — Out-of-tree `vLLM 0.34+` V1 Hybrid-Cache + PLE CPU-offload plugin (`TP=1, 2` & CUDA-Graph hot-reload safe)
* `scripts/quickstart_try.py` — One-command OpenAI-compatible client for `vLLM` & `mlx-serve`
* `scripts/export_mlx_serve_loop.py` — Pre-folding BF16 `MLX` / `mlx-serve` sidecar exporter
* `scripts/` — `run_option2_continual_merge.py`, `eval_gate2_vllm_h200.py`, `train_fp8_sft.py`, `train_fp8_rlvr.py`, `eval_vllm_paired.py`

## Credits & License

Huge thanks to **Alexey ([`@superalesha`](https://x.com/superalesha) / [`alesha-pro`](https://huggingface.co/alesha-pro))** for open-sourcing [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) and [`Strata`](https://github.com/alesha-pro/Strata), the **Qwen Team** for `Qwen3.8-Flash-Next`, and **[`@beamivalice`](https://github.com/beamivalice)** (`sushi`), **`@ddalcu`** (`mlx-serve`), and Apple's **`LoopCD`** authors (`arXiv:2610.02185`).

MIT — see [`LICENSE`](LICENSE).
