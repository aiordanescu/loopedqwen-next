# `loopedqwen-next`: Recurrent-Depth `Qwen3.8-Flash-Next` (`qwen4_exp`)

Unified recurrent-depth ("looped") training, custom CUDA / Triton / `FLA` kernels, zero-sync 2-GPU hybrid KV+GDN+PLE inference engine, `vLLM` general plugin, and **Apple Silicon (`MLX` / `mlx-serve`) pre-folded adapter exporter** for **`Qwen/Qwen3.8-Flash-Next`** (`180B` total / `~6B` active MoE + `51.2B` 3-gram PLE, `model_type: qwen4_exp`).

### Dual-Format Checkpoint Compatibility (`13 / 13` `pytest` bit-exact)
Out of the box, every runtime and exporter in this repository loads **both** Looped `Qwen3.8-Flash-Next` checkpoint formats mathematically bit-for-bit:
1. **`looped-qwen4-exp-v1` (Ours — `SFT-v2` / `SFT-v2.1`, `168 MB`):** Frozen Prelude `L0..15`, Recurrent Core `L16..31` (`FourStreamWorkspaceEntry` + macro-block `GroupedCrossPassMixer`s at `L19, 23, 27, 31` + Core `mlp.gate` router LoRA `r=8`), and readout-protected Coda (`L32..39` adapted, final readout `L40..47` frozen beneath `lm_head`).
2. **`alesha-pro/Looped-Qwen3.8-Flash-Next` (`version: 3`, `268 MB`):** Direct HuggingFace Hub (`"alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors"`) or local loading with automatic conversion of 1.0-centered `GroupedStandardRMSNorm` weights, `mul_ref_rms` stream scaling, all-16-layer `core_exit` (`m_{p-1}`) cross-pass mixers (`core_steps.0..15`), Core + Coda (`L32..39`) `mlp.gate` router LoRAs (`r=16`), global 4-stream `LoopCD-Hidden`, and `dflash_bridges.*` preservation.

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/jasontitus/loopedqwen-next.git
cd loopedqwen-next
pip install -e .
pytest tests/test_loop_invariants_and_bptt.py -v
```

### 2. Export Pre-Folded BF16 Sidecar for Mac (`MLX` / `mlx-serve`)
Pre-folds all `(p_eff, rem_eff)` pass/horizon gates, `tanh(g_state)`, `1 + delta_kappa`, RMSNorm offsets, and `(A^T, B_eff^T)` LoRA pairs for a target pass count `T` (shrinking `268 MB` FP32 $\rightarrow$ `~134 MB` BF16 with zero runtime gate algebra):

```bash
# Export alesha-pro/Looped-Qwen3.8-Flash-Next (auto-downloads from HuggingFace Hub)
python scripts/export_mlx_serve_loop.py \
  --ckpt alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors \
  --out-dir ./mlx_loop_alesha_t3 \
  --num-passes 3

# Or export a local SFT-v2 / SFT-v2.1 checkpoint
python scripts/export_mlx_serve_loop.py \
  --ckpt runs/sft_v21_choice2/sft_v21_checkpoints/ckpt_0024.safetensors \
  --out-dir ./mlx_loop_sft_v21_t3 \
  --num-passes 3
```

#### Wiring the Pre-Folded Sidecar into Any `MLX` `qwen4_exp` Port (~40 Lines)
Because Prelude `L0..15` (including `embed_tokens` and the `51.2B` `L1` PLE table) and Coda `L32..47` + `lm_head` run **once** per token, `T=3` only loops the middle `16` layers (`L16..31`) twice extra (`~42 KB/token` extra hybrid cache: `4` QSA KV layers + `12` constant-size GDN states per extra pass):
1. **Prelude (`L0..15`):** Run normally once $\rightarrow$ save 4-stream HyperConnection tensor `anchor` (`[B, S, 10240]`).
2. **Pass `0` (`L16..31`):** Run unmodified base layers using cache slot `0` $\rightarrow$ `s_0` (`s_prev = s_0`; if `mixer_source == "layer_tap"`, also record pre-layer `taps[lid]`).
3. **Extra Passes `p = 1 .. T - 1` (`L16..31`, dedicated cache slot `p`):**
   - **Workspace Entry (`L16`):** Group `af = reshape(anchor, [..., 4, 2560])`, `sf = reshape(s_prev, [..., 4, 2560])` in `float32`; normalize per stream `ns = rms_norm(sf) * (1 + norm_s.weight)`, `na = rms_norm(af) * (1 + norm_a.weight)`; compute `s_hat = ns * rms(af)` (`s_hat_mode == "mul_ref_rms"`) or `rms_match(ns, af)` (`"rms_match"`); `delta = (concat([ns, na], -1) @ entry_a_t) @ entry_b_t`; `h = af + gs_tanh[p] * (s_hat - af) + gm[p] * delta`.
   - **Per-Layer Cross-Pass Mixer & Pre-Folded LoRAs:** For `lid in 16..31` with mixer (`all 16` for `alesha_v3`, `19,23,27,31` for `v1`), `m_in = s_prev` (`"core_exit"`) or `taps[lid]` (`"layer_tap"`), `h = one_plus_dkappa[p, lid] * h + gamma[p, lid] * ((rms_norm(m_in) * (1 + norm.weight)) @ mix_a_t @ mix_b_t)`, then run `layers[lid]` adding `(x @ a_t) @ b_eff_t` on its adapted GDN / QSA / `shared_expert` / `mlp.gate` projections using cache slot `p`.
4. **Coda (`L32..47`):** Optional `LoopCD-Hidden` (`loop_cd_omega`), then run `L32..47` once (adding static `coda.*` `(a_t, b_eff_t)` on adapted Coda layers) $\rightarrow$ `hyper_connection_mixer` $\rightarrow$ `lm_head`.

### 3. Serve with `vLLM` (Zero Base-Weight Duplication)
```bash
VLLM_LOOPED_CKPT="alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors" \
VLLM_LOOPED_NUM_PASSES=3 \
vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
  --tensor-parallel-size 2 \
  --hf-overrides '{"architectures": ["LoopedQwen4ExpForCausalLM"], "looped_qwen": {"num_passes": 3, "loop_cd_omega": 0.0}}'
```

### 4. Evaluate or Generate with the 2-GPU Hybrid KV+GDN+PLE Engine (`infer_cache.py`)
```python
from looped_qwen_next import LoopedQwen4Exp
from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator, load_qwen4_fp8_pipeline_2gpu

base_lm = load_qwen4_fp8_pipeline_2gpu("/path/to/Qwen3.8-Flash-Next-FP8", ple_device="cpu")
model = LoopedQwen4Exp.from_checkpoint(
    base_lm, "alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors"
).eval()
gen = BatchedLoopedKVGenerator(model)
```

---

## Headline Results (`SFT-v2` & `SFT-v2.1`, Exact `max_tokens=4,096` Parity)

See [`docs/PROGRESS_2026-11-30.md`](docs/PROGRESS_2026-11-30.md) and [`results/final_paired_scorecards_2026-12-01.json`](results/final_paired_scorecards_2026-12-01.json) for complete benchmark scorecards, hardware telemetry, and ablations.

* **Baseline-Matched `LCB v6 Medium Direct52` (`max_tokens=4,096, temperature=0.0` vs DeepInfra `Stock T=1` `29/52 = 55.77%`):**
  * **`SFT-v2.1 ckpt_0024` `t3` (`T=3, ω=0.0`):** **`32 / 52` (`61.54%`, `+5.77 pp` over `Stock T=1`)** — `+5` wins / only `-2` losses, `1,454.8` mean tokens (`-175.2` vs `T=1`), `0` subword glitches, `0` pre-code prose leaks (`152.9 tok/s` peak `B=52` 2-GPU decode).
  * **`SFT-v2 ckpt_0020` `t3` (`T=3, ω=0.0`):** **`31 / 52` (`59.62%`, `+3.85 pp` over `Stock T=1`)** with **`-53.5%` fewer completion tokens** (`757.5` vs `1,630.0`, median `367.0`) and **`4×` fewer cap hits** (`3` vs `12`).
  * **Oracle Union (`Opt A` $\cup$ `SFT-v2` $\cup$ `SFT-v2.1` `t3`):** **`38 / 52` (`73.08%`, `+17.31 pp` over `Stock T=1`)**.
* **Out-of-Domain `GPQA Diamond 30` Guard (`xhigh, max_tokens=20,480`):** **`26 / 30` (`86.67%`, `mcnemar_p = 1.0` vs `Stock T=1` `27/30 = 90.0%`)** with `0` GPQA training traces and zero early-`</think>` collapse (median `3,784` reasoning tokens).
* **Held-Out Multi-Depth Validation (`44` docs, `~282K` tok):** `NLL(T=3) = 0.60574 < NLL(T=2) = 0.60636 < NLL(anchor_only) = 0.62414 < NLL(Stock T=1) = 0.63266` (**`state_gain_t3 = +0.01841` nats/tok = `68.4%` true recurrent state share**, `10.3×` higher than unregularized Coda SFT).

---

## Repository Layout

* `src/looped_qwen_next/` — `loop_math.py`, `h200_kernels.py`, `model.py`, `anchor_store.py`, `infer_cache.py`
* `vllm_looped_qwen4_exp/` — Out-of-tree `vLLM` V1 Hybrid-Cache + PLE CPU-offload plugin (`TP=1, 2, 4` & CUDA-Graph hot-reload safe)
* `scripts/export_mlx_serve_loop.py` — Dual-format pre-folding `MLX` / `mlx-serve` sidecar exporter
* `scripts/` — `train_fp8_sft.py`, `train_fp8_rlvr.py`, `eval_vllm_paired.py`, `build_sft_v21_dataset.py`, `run_sft_v21_pipeline.py`
* `tests/test_loop_invariants_and_bptt.py` — `13/13` unit & bit-exact dual-format parity test suite

## License
MIT — see [`LICENSE`](LICENSE).
