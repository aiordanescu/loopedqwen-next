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

Every runtime and exporter in this repo supports **both** checkpoint formats (`version: 3` `alesha_v3` and `looped-qwen4-exp-v1`) bit-for-bit (`18 / 18` `pytest`).

---

## Try It Out (One Command)

### 1. Apple Silicon Mac (`64 GB+` Unified Memory — Browser Chat UI + OpenAI API)

Auto-detects your Mac's RAM (`64–95 GB` $\rightarrow$ `3.3-bpw` `~54 GB` RAM; `96–191 GB` $\rightarrow$ `4.7-bpw` `~75 GB` RAM; `192 GB+` $\rightarrow$ `8-bit` `~138 GB` RAM — with the `32 GB` 3-gram PLE table SSD-mmapped so it uses **0 GB of RAM**), reuses any existing `Qwen3.8-Flash-Next` MLX pack in `~/.mlx-serve/models` or `~/.cache/huggingface/hub` with **0 GB re-downloaded**, sets up an isolated `MLX` runtime (`0` PyTorch needed), downloads the `268 MB` Merged Adapter (`T=2`), and opens a local Browser Chat UI + OpenAI `/v1` server at `http://127.0.0.1:11235`:

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen-next/main/install_mac.sh | bash
```

* **Want a one-shot terminal smoke test (`<think>` + `tok/s`) or interactive terminal chat instead?**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen-next/main/install_mac.sh | bash -s -- --test
  # Or anytime after installing:
  ~/.local/bin/looped-qwen-next          # Start Web Chat UI + OpenAI API (:11235)
  ~/.local/bin/looped-qwen-next chat     # Interactive terminal REPL
  ~/.local/bin/looped-qwen-next test     # One-shot <think> benchmark prompt
  ```

### 2. NVIDIA GPU (`CUDA` + `vLLM 0.34+` — `557 tok/s` on `1× H200`, `2× 80 GB+`, or `NVFP4`)

Auto-detects your GPU count & VRAM (`1× H200/B200` FP8 `TP=1`, `2× 80 GB+` FP8 `TP=2`, or `1× 80 GB+` / `2× 48 GB` NVFP4), installs `vLLM 0.34.0` (`cu130` wheel) + our zero-fork `loopedqwen-next` plugin, pre-caches `ckpt_final.safetensors` (`T=2`), writes `~/.local/bin/looped-qwen-next-cuda`, and launches `vllm serve` (`--engram-config '{"cpu_offload": true}'`):

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen-next/main/install_cuda.sh | bash
```

* **Or run a one-command self-contained CUDA smoke test (starts server, runs prompt + `tok/s`, exits):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen-next/main/install_cuda.sh | bash -s -- --test
  ```

<details>
<summary><b>Manual Step-by-Step Setup (`vLLM`, `Strata`, Pre-Folded `MLX` Sidecars, & 2-GPU PyTorch)</b></summary>

#### Manual `vLLM 0.34+` Install

```bash
pip install --extra-index-url https://wheels.vllm.ai/0.34.0/cu130 "vllm==0.34.0"
pip install --no-deps "git+https://github.com/jasontitus/loopedqwen-next.git"

vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
  --trust-remote-code \
  --hf-overrides '{"architectures": ["LoopedQwen4ExpForCausalLM"]}' \
  --engram-config '{"cpu_offload": true}' \
  --attention-config '{"indexer_kv_dtype": "fp8"}' \
  --additional-config '{"gdn_prefill_backend": "triton"}' \
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --gpu-memory-utilization 0.965 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 64 \
  --max-model-len 26624

python scripts/quickstart_try.py --base-url http://127.0.0.1:8000/v1
```

* **Already running `@superalesha`'s [`Strata`](https://github.com/alesha-pro/Strata)?** Our `ckpt_final.safetensors` + `ckpt_final.json` (`T=2` default, `dflash_bridges.*` preserved) is 100% drop-in compatible:
  ```bash
  hf download sliderforthewin/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json --local-dir ./merged_loop
  VLLM_LOOPED_CKPT=./merged_loop/ckpt_final.safetensors vllm serve Qwen/Qwen3.8-Flash-Next-FP8 ...
  ```

#### Pre-Folded BF16 `MLX` Sidecars (`132 MB`, Zero PyTorch)

Pre-folded BF16 sidecar bundles (`mlx/default_t2` at `131.8 MB`, `mlx/default_t3` at `157.1 MB`) are also available for embedding into custom `MLX` engines via [`MlxLoopedQwen4Adapter`](src/looped_qwen_next/mlx_sidecar.py):

```python
from looped_qwen_next.mlx_sidecar import MlxLoopedQwen4Adapter

loop = MlxLoopedQwen4Adapter.from_pretrained("sliderforthewin/Looped-Qwen3.8-Flash-Next", variant="default_t2")
```

#### PyTorch 2-GPU Cached Hybrid KV+GDN+PLE Engine (`infer_cache.py`)

```python
from looped_qwen_next import LoopedQwen4Exp
from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator, load_qwen4_fp8_pipeline_2gpu

base_lm = load_qwen4_fp8_pipeline_2gpu("Qwen/Qwen3.8-Flash-Next-FP8", ple_device="cpu")
model = LoopedQwen4Exp.from_checkpoint(base_lm).eval()  # auto-downloads Merged Adapter (T=2)
gen = BatchedLoopedKVGenerator(model)
```

</details>

### 3. AMD GPU (Strix Halo, or Radeon RX 6000 / 7000 / 9000): community ports

These ports are maintained by [@aiordanescu](https://github.com/aiordanescu), not in this repo. Both load the adapters
unchanged from their Hugging Face repos.

| Hardware | Engine | Adapter | Looped speed (stock) |
|---|---|---|---|
| **Strix Halo** (Ryzen AI Max+ 395, 128 GB) | [Talus fork](https://github.com/aiordanescu/talus-public) (branch `strix`; [docs](https://github.com/aiordanescu/talus-public/blob/strix/docs/LOOPED.md), [Docker build](https://github.com/aiordanescu/talus-public/tree/strix/deploy/strix-halo)) | Flash-Next `ckpt_final`, T=2 | ~52 code / ~38 prose tok/s (68 / 50) |
| | | Qwen4-35B-A3B `ckpt_best_alesha_v3`, T=3 | ~55 code / ~43 prose tok/s (97 / 73) |
| **Radeon RX 6900 XT** (16 GB + 64 GB RAM; built for other RX 6000 cards, untested) | [Strata fork](https://github.com/aiordanescu/Strata) (branch `qwen4-titus-loop`, Strata v0.2.27, the `.strata` pack engine; [docs and quickstart](https://github.com/aiordanescu/Strata/blob/qwen4-titus-loop/docs/QWEN4_TITUS_LOOP.md)) | Qwen4-35B-A3B `ckpt_best_alesha_v3`, T=3, MTP drafter on | 34 code / 30 prose tok/s, 39 on thinking prompts (44 / 54) |
| **NVIDIA RTX 5080** (16 GB, Windows, CUDA 13.4; run by [cobra91](https://github.com/Niko1221/Strata/issues/8066#issuecomment-7444568874)) | the same Strata fork | Qwen4-35B-A3B `ckpt_best_alesha_v3`, T=3, MTP drafter on | 84–95 tok/s (51 without the drafter) |

On both, every adapter tensor loads, output with the adapter off is byte-identical to stock, and T=1 matches stock.
Speculative decoding (the MTP drafter) stays on and exact under the loop on both. Quality numbers are this repo's
scorecards; a re-run of the Qwen4 LiveCodeBench v6 and AIME 2025 suites on these ports (34/60 → 38/60 on Talus, AIME a
tie) is in the two docs linked above. Upstream
proposals: [nsbradley88/talus-public#16](https://github.com/nsbradley88/talus-public/pull/16) and
[Niko1221/Strata#8066](https://github.com/Niko1221/Strata/issues/8066).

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

## Training & Tuning `v4` Wide-Open-Channel Loop Adapters (`docs/OPEN_CHANNEL_V4_GUIDE.md`)

Want to train a `v4` Wide-Open-Channel adapter on `Qwen3.8-Flash-Next` (`25%–60%` active state carry vs. `1%–2%` in `v3`) — **either as a fast `140`-step (`~2.2h` / `~$9`) surgical tune on an existing `v3` adapter (`--warmstart-lora`) or a clean `350`-step (`~5.5h` / `~$21`) two-phase run from scratch** — and benchmark it against `1-Pass Same-LoRA` (`VLLM_LOOPED_CONTROL_T1=1`)?

👉 **Step-by-step instructions, commands, and 4-arm evaluation protocol:** [`docs/OPEN_CHANNEL_V4_GUIDE.md`](docs/OPEN_CHANNEL_V4_GUIDE.md)
👉 **Hopper/Blackwell `vLLM` & PyTorch/Triton Engine Optimization Playbook (`qwen4_moe` / `qwen4_exp`):** [`docs/QWEN4_ENGINE_OPTIMIZATIONS.md`](docs/QWEN4_ENGINE_OPTIMIZATIONS.md)

---

## Repository Layout & Tests

```bash
git clone https://github.com/jasontitus/loopedqwen-next.git
cd loopedqwen-next
pip install -e ".[dev]"
pytest tests/ -v   # 18/18 unit, MLX runtime, & bit-exact dual-format roundtrip tests
```

* `install_mac.sh` / `install_cuda.sh` — One-command Apple Silicon (`MLX` + Web Chat UI + OpenAI `/v1`) & NVIDIA (`vLLM 0.34+`) installers
* `mlx_flash/` & `scripts/{serve_mlx.py,run_mlx.py}` — Self-contained Apple Silicon `qwen4_exp` `MLX` runtime, MTP speculative decoding, and Browser Chat UI server
* `src/looped_qwen_next/` — `loop_math.py`, `model.py`, `mlx_sidecar.py` (zero-PyTorch `MLX` helper), `h200_kernels.py`, `anchor_store.py`, `infer_cache.py`
* `vllm_looped_qwen4_exp/` — Out-of-tree `vLLM 0.34+` V1 Hybrid-Cache + PLE CPU-offload plugin (`TP=1, 2` & CUDA-Graph hot-reload safe)
* `scripts/quickstart_try.py` — One-command OpenAI-compatible client for `vLLM` & `MLX` servers
* `scripts/export_mlx_serve_loop.py` — Pre-folding BF16 `MLX` / `mlx-serve` sidecar exporter
* `scripts/` — `run_option2_continual_merge.py`, `eval_gate2_vllm_h200.py`, `train_fp8_sft.py`, `train_fp8_rlvr.py`, `eval_vllm_paired.py`

## Credits & License

Huge thanks to **Alexey ([`@superalesha`](https://x.com/superalesha) / [`alesha-pro`](https://huggingface.co/alesha-pro))** for open-sourcing [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) and [`Strata`](https://github.com/alesha-pro/Strata), the **Qwen Team** for `Qwen3.8-Flash-Next`, and **[`@beamivalice`](https://github.com/beamivalice)** (`sushi`), **`@ddalcu`** (`mlx-serve`), and Apple's **`LoopCD`** authors (`arXiv:2610.02185`).

MIT — see [`LICENSE`](LICENSE).
