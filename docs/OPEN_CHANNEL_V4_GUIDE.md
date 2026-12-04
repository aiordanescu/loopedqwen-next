# Opening the Inter-Pass Channel in Looped `Qwen3.8-Flash-Next` (`v4` Recipe & 4-Arm Evaluation Protocol)

A sharp observation recently came up from folks benchmarking the released Looped Qwen adapters on agentic workflows: **if you force the Core + Coda LoRA weights ON in a single pass (skipping Pass `0` so the inter-pass channel is shut), single-pass LoRA matches `T=2` on agentic benchmarks while running `~22%` faster.**

We pulled the exact gate tensors across `Looped-Qwen3.8-27B` (`v3` / `v3.1`) and `Looped-Qwen3.8-Flash-Next` (`@superalesha v3` / `Merged v3.1` vs. our readout-frozen `SFT-v2.1`) to check. **The diagnosis is real — and fixable.** Better yet, fixing it unlocks the `98%` of recurrent capacity that `v3` left on the table.

Here is the exact mechanistic post-mortem, drop-in code fixes, training schedule, and 4-arm evaluation protocol so anyone racing ahead on **`Qwen3.8-Flash-Next` (`qwen4_exp`)** or **`Qwen4-35B-A3B` (`qwen4_moe`)** can build and test wide-open-channel `v4` adapters immediately. *(For full Hopper/Blackwell `vLLM` & Triton SFT kernel flags — UVA pinned PLE offload, FP8 QSA indexer KV, delayed-HC CuTe-DSL preservation, `fla-core`, and 3-way parallel eval sharding — see [`docs/QWEN4_ENGINE_OPTIMIZATIONS.md`](QWEN4_ENGINE_OPTIMIZATIONS.md).)*

---

## 1. What Actually Happened in `v3` ("The LoRA Shortcut")

Inspecting the trained safetensor weights reveals why `v3` adapters behave mostly like a `T=1` LoRA on agentic tasks while still showing `T=2 → 3 → 4` gains on hard math/coding:

| Adapter Checkpoint | `mean(\|tanh(g_state)\|)` (`T=2`) | `p95` / `max` `\|tanh(g_state)\|` | `RMS(diag(γ) B A)` in Mixers | Core / Coda LoRA `op-RMS` |
|---|---:|---:|---:|---:|
| **`Looped-Qwen3.8-27B v3.1`** (`ckpt_200`) | **`1.54%`** (`mean +0.13%`) | `3.75%` / `6.79%` | `0.0068` | `0.0154` / `0.0176` |
| **`Flash-Next` (`@superalesha v3` / Merged scaffold)** | **`1.03%`** (`mean -0.04%`) | `2.58%` / `5.33%` | `0.0016` | `0.0106` / `0.0115` |
| **`Flash-Next SFT-v2.1`** *(readout `L40..47` frozen)* | **`1.90%`** (`mean -0.03%`) | `4.41%` / `7.81%` | `0.0003` | `0.0008` / `0.0009` |

### Two Mathematical Culprits Kept the Channel Nearly Shut

1. **Unscaled Cross-Pass Messages vs. `qwen4_exp`'s Pre-Norm Residual Stream (`~20×` Attenuation):**
   In both `HCWorkspaceEntry` and `HCCrossPassMixer`, previous-pass state $s_{p-1} \in \mathbb{R}^{B \times S \times 4 \times 2560}$ is passed through `GroupedRMSNorm` (normalizing its RMS to `1.0`), projected through low-rank `B @ A` (`RMS ≈ 0.3–0.5`), multiplied by zero-initialized `g_mix` or `gamma`, and **added directly into Qwen's un-normalized 4-stream residual highway** — where stream `RMS` at `L16..31` is **`15–30`**, not `1.0`:
   ```python
   # v3 bug: `af` / `xf` has RMS ~ 15–30, while `delta = B(A(norm(s)))` has RMS ~ 0.4!
   out = af + tanh(g_state) * (s_hat - af) + g_mix * delta
   out_mix = (1 + dkappa) * xf + gamma * (mix_b @ (mix_a @ norm(m_prev)))
   ```
   That missing stream-RMS factor attenuates both the forward cross-pass message **and** the backward gradient $\partial \mathcal{L} / \partial \gamma$ by `~20×–40×`.

2. **Step-0 Gradient Race + Optimizer Displacement Cap:**
   To guarantee bit-exact `T=1 == T=2` initialization at Step 0, `g_state = 0`, `g_mix = 0`, and `gamma = 0`. Meanwhile, `210` Core + Coda LoRA matrices sit *inside* normalized QSA, GatedDeltaNet, and Shared-MLP projections across `24` layers. Under standard AdamW (`lr ≈ 1e-4`) over `50–200` steps:
   - Each elementwise gate coordinate can physically move by at most $\text{steps} \times \text{lr} \approx 0.01\text{–}0.02$ (`1%–2%`!).
   - Meanwhile, the `210` LoRA matrices immediately absorb `~85%–89%` of the SFT + GSPO RLVR behavioral/formatting/brevity prior ("the LoRA shortcut").

### Proof That Blocking the Shortcut Already Works (`10.3×` State-Gain Jump)

In `jasontitus/loopedqwen-next`, we tracked **`nll_anchor_only_t2`** on a held-out `282K`-token validation set — zeroing $s_0$ at `WorkspaceEntry` and `CrossPassMixers` while keeping **100% of Core + Coda LoRAs active** (the exact 1-pass LoRA ablation):

| `Qwen3.8-Flash-Next` Run | `nll_base_t1` | `nll_anchor_only_t2` *(LoRA-Only)* | `nll_t3` *(Full Loop)* | **True State Gain (`anchor_only - t3`)** | Share From State Passing | `LCB Medium Direct52` |
|---|---:|---:|---:|---:|---:|---:|
| **`SFT-v1`** (`coda=16`, `lora_lr=1e-4`) | `0.63266` | `0.61471` | `0.61244` | `+0.00227` | `11.2%` *(88.8% LoRA!)* | `48.08%` *(regressed)* |
| **`SFT-v2`** (`L40..47` frozen, `lora_lr=3e-5`, `gate_lr=1.2e-4`) | `0.63266` | `0.62414` | **`0.60574`** | **`+0.01841` (`10.3×`!)** | **`68.4%`** | **`59.62%`** (`61.54%` in `v2.1`) |

Even in `SFT-v2.1`, `24` steps at `lr = 1.2e-4` only had enough optimizer travel to open `|tanh(g_state)|` to `1.9%` (`max 7.8%`). Opening the gates to **`25%–60%`** is the obvious next leap.

---

## 2. The 4-Part `v4` Wide-Open-Channel Recipe

### Fix 1: Per-Stream RMS-Matched `delta` in `WorkspaceEntry` & `CrossPassMixer`

Scale low-rank cross-pass deltas by the per-`(token, stream)` RMS of the target residual stream (with `stop_gradient` on the reference RMS so gates can't game loss by inflating stream norm), and initialize `entry_b` / `mix_b` at $1 / \sqrt{r}$ (since `g_mix = 0` and `gamma = 0` already guarantee exact Step-0 bit-identity!):

```python
def stream_rms(x4: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # x4: [B, S, hc_count=4, hidden=2560] in FP32
    return torch.sqrt(torch.mean(x4 * x4, dim=-1, keepdim=True) + eps)

# Inside FourStreamWorkspaceEntry.forward (exact Step-0 identity preserved via gs=0, gm=0):
ref_scale = stream_rms(af).detach()                      # [B, S, 4, 1], ~15–30 in qwen4_exp
s_hat = rms_match(ns, af)                                # [B, S, 4, 2560]
raw_delta = entry_b(entry_a(torch.cat([ns.flatten(-2), na.flatten(-2)], dim=-1))).reshape_as(af)
delta_scaled = rms_match(raw_delta, af)                  # unit-matched to stream amplitude!
out4 = af + torch.tanh(gs) * (s_hat - af) + torch.tanh(gm) * delta_scaled

# Inside GroupedCrossPassMixer.forward (at L16..31):
raw_mix = mix_b(mix_a(norm_m(m_source).flatten(-2))).reshape_as(xf)
mix_scaled = rms_match(raw_mix, xf)                      # 20x stronger gradient on step 0!
out4 = (1.0 + dkappa) * xf + torch.tanh(gamma) * mix_scaled
```

> [!IMPORTANT]
> Notice two subtle changes above:
> 1. Initializing `entry_b` and `mix_b` at `1 / sqrt(rank)` instead of `1e-3` eliminates the second-order saddle point (`gamma = 0` AND `mix_b ≈ 0` previously made $\partial \mathcal{L} / \partial \text{mix\_a} = 0$ at Step 0!), while `gm = 0` and `gamma = 0` still keep Step-0 output **bit-for-bit identical** to Stock `T=1`.
> 2. Wrapping `gm` and `gamma` in `tanh(...)` + `rms_match(..., xf)` bounds every cross-pass injection cleanly to `[-100%, +100%]` of actual stream RMS, making `gate_lr = 3e-3` completely stable.

### Fix 2: Two-Phase "Channel-First" Schedule + Dedicated Gate LR

Never let `210` LoRA matrices race zero-initialized gates from Step 0:

- **Phase A — Pure Recurrence Scaffold Warmup (`150` steps, *all Core & Coda LoRAs frozen at zero*):**
  - Train **only** `WorkspaceEntry` + `CrossPassMixers`.
  - Parameter groups:
    * Elementwise gates (`g_state_*`, `g_mix_*`, `gamma_*`, `dkappa_*`): **`lr = 5e-3`, `weight_decay = 0.0`** (`150` steps gives up to `0.75` raw gate travel → `tanh(0.75) ≈ 63%` carry!).
    * Low-rank projections (`entry_a/b`, `mix_a/b`, `norm_*`): **`lr = 5e-4`, `weight_decay = 0.01`**.
  - Because **zero** LoRA parameters are active in Phase A, **100% of any NLL / KL improvement over `T=1` must come through genuine multi-pass state transfer** (`nll_anchor_only_t2 == nll_base_t1` identically throughout Phase A!).
- **Phase B — Joint Refinement with Frozen Readout & Stochastic Anchor Dropout (`200` steps):**
  - Unfreeze Core `L16..31` LoRAs + MoE router `mlp.gate` LoRAs + early Coda `L32..39` LoRAs at **`lora_lr = 3e-5` × $\sqrt{2560 / d_{\text{out}}}$**.
  - **Keep final Coda macro-block `L40..47` 100% frozen** beneath `lm_head` so Coda cannot memorize static surface distribution shifts.
  - **Anti-shortcut regularizer:** On `25%` of Phase B microbatches (once `|tanh(g_state)| > 0.10`), apply **Anchor Carry Dropout** or a **State-Margin Auxiliary Term**:
    $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}}(T) + 0.25 \, \text{KL}\big(p_{T=1}(s_0) \,\|\, p_T\big) + \lambda_{\text{margin}} \max\!\big(0,\; \mathcal{L}_{\text{CE}}(T) - \mathcal{L}_{\text{CE}}(\text{sg}[T_{\text{anchor-only}}]) + 0.015\big)$$

### Fix 3: Contrastive Group Baseline in Stage 2 GSPO RLVR

Standard RLVR samples $G$ rollouts from `Looped T=2/3` alone — which rewards any LoRA weight update that shortens verbose `<think>` chains even if Pass `1` ignores Pass `0`.

Instead, for each prompt in Stage 2 GSPO RLVR (`G = 8`):
- Generate `6` rollouts from **`Looped T=2/3`** and `2` rollouts from **`1-Pass Same-LoRA` (`control_t1`, channel shut)** using the exact same current LoRA weights.
- Compute advantages relative to the `1-Pass Same-LoRA` baseline (or penalize trajectories where `control_t1` already gets reward `1.0` with equal length), **directly rewarding problems where multi-pass recurrence beats its own single-pass LoRA**.

---

## 3. Gold-Standard 4-Arm Benchmark Protocol

To make every future claim on Looped `Qwen3.8` / `Qwen3.8-Flash-Next` air-tight, always report **four arms** on the exact same prompts and seeds:

1. **`Stock T=1`** — Unmodified `Qwen/Qwen3.8-Flash-Next-FP8` (`48` layers).
2. **`Matched Standalone T=1 LoRA`** — Same LoRA rank (`r=16`), same target layers (`L16..39`), trained on the **exact same dataset, token budget, and RLVR steps** at `T=1`.
3. **`v4 Adapter @ 1-Pass (`control_t1` / `anchor_only`)`** — The trained `v4` adapter run once with the inter-pass channel zeroed (`48` layers, `~22%` faster than `T=2`).
4. **`v4 Adapter @ Looped T=2 & T=3`** — Full recurrent passes (`64` / `80` layers), reporting both **accuracy** and **accuracy vs. wall-clock latency / FLOPs** across:
   - **Agentic / Tool-Calling Suites:** `BFCL v3`, multi-turn tool-use / SWE-patch repair (where `Arm 2` & `Arm 3` test how much is pure formatting/brevity prior vs. multi-pass planning).
   - **Latent-State & Algorithmic Reasoning Suites:** `AIME 2024/2025`, `LiveCodeBench v6`, `GPQA-Diamond`, and state-tracking / constraint-satisfaction tasks.

---

## 4. Turnkey Commands in `jasontitus/loopedqwen-next` (Surgical Tune vs. Full `v4` Run)

All `v4` Wide-Open-Channel primitives (`--delta-rms-match`, `--freeze-lora-steps`, `--anchor-dropout`, `--warmstart-lora`, `VLLM_LOOPED_CONTROL_T1=1`, and MLX `delta_rms_match` support) are implemented and unit-tested directly on `main` in [`jasontitus/loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next).

### Tune vs. Full Re-Train: Which Should You Run?

* **Cached Boundary-16 Anchors (`L0..15` + `51.2B` PLE): `0%` needs to be redone** if you already have an anchor store (`--anchor-store`), because every `v4` change lives strictly in `L16..47`.
* **Why a *naive* `--resume` of a `v3` adapter won't open the channel:** In `v3` (`@superalesha v3` / `Merged ckpt_final`), `entry_b` and `mix_b` were initialized at `1e-3` without `delta_rms_match`, Coda LoRAs reached all the way to `L47` right under `lm_head`, and all `210` LoRA matrices adapted assuming `x_1 ≈ anchor`. Simply resuming `v3` with everything unfrozen raises CE whenever `g_state` opens, pushing the gate right back down.
* **Two clean paths on `1× H200` (`~$3.80/hr`) or `2× 80–96 GB` GPUs:**
  1. **Option A — Fast Surgical Open-Channel Tune on an Existing Adapter (`140` steps, `~2.2h`, `~$8–$10`) [Try First]:**
     `--warmstart-lora` copies `core_lora` (`L16..31`) + early `coda_lora` (`L32..39`) from `sliderforthewin/Looped-Qwen3.8-Flash-Next` (`ckpt_final` or `sft_v21_direct`) or `alesha-pro/Looped-Qwen3.8-Flash-Next`, **drops `L40..47` readout LoRAs**, and initializes fresh `v4` RMS-matched `workspace_entry` + `cross_pass_mixers`. Steps `1..70` freeze the LoRAs so `entry` + `mixers` learn to route `s_0` into the existing Core LoRAs; Steps `71..140` co-adapt at low `lora_lr` with `25%` anchor-carry dropout.
     - **Hard Gate at Step 70 / 140:** Require `mean_abs_tanh_gs >= 0.20` and held-out `state_gain_t2 = nll_anchor_only_t2 - nll_t2 >= +0.025` nats.
  2. **Option B — Clean `v4` Two-Phase Run from Scratch (`350` steps = `150` LoRA-frozen + `200` joint, `~5.5h`, `~$21–$25`):**
     Zero legacy `anchor`-conditioned bias in `core_lora`. Run this directly for a publication-clean baseline + matched `--control-t1` arm, or as the immediate fallback if `v3`'s `anchor`-adapted `core_lora` resists `s_0` at Option A's Step-70 gate.

```bash
git clone https://github.com/jasontitus/loopedqwen-next.git && cd loopedqwen-next

# Step 1 (Once): Produce Boundary-16 anchors (unloads Prelude L0..15 + 51.2B PLE -> 87.9 GiB VRAM):
python3 scripts/produce_fp8_anchors.py \
  --model-path Qwen/Qwen3.8-Flash-Next-FP8 \
  --dataset data/train_v21_tokenized.jsonl \
  --out-dir /workspace/anchors_v4

# Step 2A (FAST SURGICAL TUNE, ~2.2h / ~$9 on 1x H200):
#   Warm-starts L16..39 LoRAs from existing adapter, drops L40..47 readout LoRAs,
#   trains fresh v4 RMS-matched entry/mixers for 70 frozen steps + 70 joint steps:
PYTHONPATH=src python3 scripts/train_fp8_sft.py \
  --model-path Qwen/Qwen3.8-Flash-Next-FP8 \
  --anchor-store /workspace/anchors_v4 \
  --out-dir runs/v4_surgical_tune \
  --warmstart-lora sliderforthewin/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors \
  --delta-rms-match \
  --freeze-lora-steps 70 \
  --anchor-dropout 0.25 \
  --lr 2.5e-4 --gate-lr-mult 10.0 --warmup-steps 25 --lora-lr 1.5e-5 \
  --coda-lora-layers 8 --gate-lora-rank 8 \
  --steps 140 --eval-every 35 --abort-check-step 70 --abort-min-loop-gain 0.015

# Step 2B (CLEAN v4 FULL TRAIN FROM SCRATCH, ~5.5h / ~$21 on 1x H200):
#   150 LoRA-frozen scaffold steps -> 200 joint steps with L40..47 frozen:
PYTHONPATH=src python3 scripts/train_fp8_sft.py \
  --model-path Qwen/Qwen3.8-Flash-Next-FP8 \
  --anchor-store /workspace/anchors_v4 \
  --out-dir runs/v4_open_channel \
  --delta-rms-match \
  --freeze-lora-steps 150 \
  --anchor-dropout 0.25 \
  --lr 2.5e-4 --gate-lr-mult 10.0 --warmup-steps 25 --lora-lr 2.5e-5 \
  --coda-lora-layers 8 --gate-lora-rank 8 \
  --steps 350 --eval-every 50

# Step 3 (Optional Publication Control): Matched Standalone T=1 LoRA (same data, rank, steps):
PYTHONPATH=src python3 scripts/train_fp8_sft.py \
  --model-path Qwen/Qwen3.8-Flash-Next-FP8 \
  --anchor-store /workspace/anchors_v4 \
  --out-dir runs/v4_matched_t1_lora \
  --control-t1 \
  --lora-lr 2.5e-5 --coda-lora-layers 8 --gate-lora-rank 8 \
  --steps 200 --eval-every 50

# Step 4: Evaluate 1-Pass Same-LoRA (48 layers, channel shut) vs Looped T=2/T=3 in vLLM 0.34.0:
#   Arm 3 (1-Pass Same-LoRA): VLLM_LOOPED_CONTROL_T1=1 VLLM_LOOPED_CKPT=runs/v4_open_channel/ckpt_0350.safetensors
#   Arm 4 (Looped T=2 / T=3): VLLM_LOOPED_NUM_PASSES=2 (or 3) VLLM_LOOPED_CKPT=runs/v4_open_channel/ckpt_0350.safetensors
```

You do **not** need an 8×H200 cluster to run Phase A + Phase B on `180B` `Qwen3.8-Flash-Next`:

1. **Offline Boundary-16 Anchor Caching (`jasontitus/loopedqwen-next`):**
   Because Prelude `L0..15` + the `51.2B` 3-gram PLE table are 100% frozen, [`scripts/produce_fp8_anchors.py`](https://github.com/jasontitus/loopedqwen-next/blob/main/scripts/produce_fp8_anchors.py) / `stash_prelude_for_2gpu_sft` runs `L0..15` once and unloads Prelude+PLE from VRAM — dropping active training memory to **`87.9 GiB`** so `T=2/3` trains at **`888 / 624 tok/s`** on `1× H200` or `2× 80–96 GB` GPUs (`pack_len = 18,432`).
2. **`557 tok/s` Single-GPU `vLLM 0.34.0` Evaluation & RLVR Rollouts:**
   [`vllm_looped_qwen4_exp`](https://github.com/jasontitus/loopedqwen-next/tree/main/vllm_looped_qwen4_exp) (`--engram-config '{"cpu_offload": true}'`) serves `Qwen/Qwen3.8-Flash-Next-FP8` on **`1× H200` at `557 tok/s`** and supports `<5 ms` in-place adapter hot-reloads (`reload_loop_adapter_inplace`) without breaking CUDA Graphs, plus [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata) `version: 3` checkpoint export out of the box.

All code, unit tests, and existing `version: 3` + `v1` adapters are MIT-licensed at:
- **Repo:** `https://github.com/jasontitus/loopedqwen-next`
- **Weights & Sidecars:** `https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next` & `https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next`
