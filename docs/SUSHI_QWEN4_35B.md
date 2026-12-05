# Running `Looped-Qwen4-35B-A3B` in `beamivalice/sushi` (+ `v4` `delta_rms_match` Spec)

- **Adapter Repo:** [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT)
- **Audited Against:** [`beamivalice/sushi`](https://github.com/beamivalice/sushi) `HEAD @ 35dc854` (`v1.9.1`)

---

## 1. TL;DR — Does `sushi` Work With `Looped-Qwen4-35B-A3B` Today?

**Yes!** `sushi` (`35dc854`) already wires `model_type: "qwen4_moe"` (`Qwen/Qwen4-35B-A3B`) into its `qwen4` Cooler loop runtime, and we ship **both** a drop-in `sushi/default_t{2,3}` bundle that runs out of the box today **and** the full `mlx/default_t{2,3}` Open-Channel `v4` (`delta_rms_match: true`) bundle in [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B):

1. **Already wired in `sushi` (`35dc854`):**
   - `src/arch/registry.zig:20` maps both `"qwen4_exp"` (`Qwen3.8-Flash-Next`) and `"qwen4_moe"` (`Qwen4-35B-A3B`) to the unified `qwen4` architecture.
   - `src/qwen4/qwen4_config.zig:42,78-135` handles `qwen4_moe` (`40` layers, `hc_count = 4`, `hidden_size = 2048`, SiLU GDN output gate `kda_sigmoid_out_gate = false`, `ple_layer_ids = [2]` at `L2` safely inside Prelude `L0..11`).
   - `src/qwen4/qwen4_flags.zig:97,121` enables `--loop`, `--loop-depth`, `--loopcd-omega`, and `--loopcd-ref` on any **Sushi Cooler** pack (`STQ` pack or `BF16` checkpoint; `qwen4_cooler.zig:19-24` intentionally rejects legacy affine-EXL3 / MXFP4 packs).
   - `src/qwen4/qwen4_forward.zig:208-226` flushes `HcPending` before `core_start = 12` and before each mixer layer (`[15, 19, 23, 27]`, `mixer_source = "core_exit"`), matching our PyTorch & `vLLM` forward pass 100%.
2. **Zero Layer LoRAs (`22.8 MB` Total, `0` LoRA GEMMs):**
   - Our winning checkpoint (`ckpt_best`, Step 40, Open-Channel Phase A) has `lora_b == 0.0` across all Core and Coda layers. Exporting with `--strip-zero-loras` sets `coda_lora_layers = 0` and omits all `342` zero LoRA pairs (`qwen4_loop.zig:555,975,1148` skips every `LoraPair` with `rank == 0`), shrinking the sidecar from `69.3 MB` to **`22.8 MB`** with **zero runtime LoRA matmul overhead**.
3. **Why We Ship Two Sidecar Directories (`sushi/` vs `mlx/`):**
   - **`sushi/default_t3` & `sushi/default_t2` (Works Today in `sushi v1.9.1`):** Current `qwen4_loop.zig:1065-1091` strictly whitelists safetensors keys and returns `error.LoopKeyUnexpected` if the extra Hibana `v4` keys (`gm_tanh`, `gamma_tanh`, `one_plus_dkappa_tanh`) are present. `sushi/default_t{2,3}` (`--sushi-compat --strip-zero-loras`) folds `tanh(gm)`, `tanh(gamma)`, and `1 + tanh(dkappa)` into `gm`, `gamma`, and `one_plus_dkappa` and omits the extra keys — **verified with `zig test` against `qwen4_loop.zig` (`0` errors, exact `residentBytes()` match)**.
   - **`mlx/default_t3` & `mlx/default_t2` (Full Open-Channel `v4` `delta_rms_match: true`):** Includes both raw and `*_tanh` keys for Hibana `v4` and for `sushi` once the small `delta_rms_match` kernel support below is added.

---

## 2. Testing Today in `sushi` (`v1.9.1` / `HEAD`)

```bash
# 1. Pull the 22.8 MB drop-in sushi sidecar
hf download sliderforthewin/Looped-Qwen4-35B-A3B \
  --include "sushi/*" "mlx/*" \
  --local-dir ./Looped-Qwen4-35B-A3B

# 2. Serve any Qwen4-35B-A3B Cooler pack (STQ or BF16) with T=3 (trained depth)
sushi serve --model <path-to-Qwen4-35B-A3B-STQ-or-BF16> \
  --loop ./Looped-Qwen4-35B-A3B/sushi/default_t3 \
  --loop-depth 3

# Optional: T=3 + LoopCD-Hidden (reaches 80/80 = 100% on Agentic State Planner)
sushi serve --model <path-to-Qwen4-35B-A3B-STQ-or-BF16> \
  --loop ./Looped-Qwen4-35B-A3B/sushi/default_t3 \
  --loop-depth 3 --loopcd-omega 0.15 --loopcd-ref first
```

Or copy/symlink `./Looped-Qwen4-35B-A3B/sushi/default_t3` to `<pack>/loop` (or `<pack>`'s `loop/` subfolder when building `beamster/Qwen4-35B-A3B-Sushi-STQ-*` packs!) so `--loop` and the Sushi Web UI **Looped reasoning** toggle auto-discover it.

---

## 3. Exact `v4` `delta_rms_match` Spec for `@beamivalice` (~25 Lines in `sushi`)

### What Already Matches 100% Today
In `sushi/default_t3`, the dominant Open-Channel recurrence gate — **per-stream RMS-matched state interpolation** (`s_hat_mode: "rms_match"`, `gs_tanh` up to `3.55%`) in `src/tensor/loop_ops.zig:377-382` — is **already 100% bit-exact**:
```metal
const float rms_s = stats_f[ri * 3u];
const float s_scale = stats_f[ri * 3u + 2u]; // rms_a when s_hat_mode == .rms_match
const float af = sushi_loop_ld(base, idx, T_DT);
const float ns = (sushi_loop_ld(aux, idx, T_DT) / rms_s) * nw;
const float s_hat = ns * s_scale;
const float mixed = af + g_s * (s_hat - af);
```
And `LoopCD-Hidden` (`loop_cd_rms_mode: "per_stream"`, `loop_cd_ref: "first"`) is also 100% bit-exact today.

### What `delta_rms_match: true` (`v4`) Changes on `OP == 1` & `OP == 2`
In Open-Channel `v4` (`looped_qwen_next/loop_math.py:67-93, 189-203, 252-265`), the low-rank projection outputs `delta = acc` (`rank = 128`, initialized small so `rms(delta)` is `~20×` smaller than `rms(base)`) are **per-stream RMS-matched to the target stream** before applying bounded `tanh` gates (`|gm_tanh| ≈ 0.0021`, `|gamma_tanh| ≈ 0.0012`):

1. **`HCWorkspaceEntry` (`OP == 1` in `src/tensor/loop_ops.zig:383`):**
   - `v3` (`delta_rms_match == false`):
     $$\text{out}_{h,d} = \text{mixed}_{h,d} + g_{m,h,d} \cdot \text{acc}_{h,d}$$
   - **`v4` (`delta_rms_match == true`):**
     $$\widehat{\text{acc}}_{h,d} = \text{acc}_{h,d} \cdot \frac{\text{rms}_d(a_h)}{\sqrt{\frac{1}{D}\sum_{j=0}^{D-1} \text{acc}_{h,j}^2 + 10^{-6}}}, \qquad \text{out}_{h,d} = \text{mixed}_{h,d} + \tanh(g_{m,h,d}) \cdot \widehat{\text{acc}}_{h,d}$$
   - Notice `rms_a = stats_f[ri * 3u + 1u]` is **already computed and sitting in `stats_f`** from `ENTRY_NORM_CONCAT_SOURCE`!

2. **`HCCrossPassMixer` (`OP == 2` in `src/tensor/loop_ops.zig:396`):**
   - `v3` (`delta_rms_match == false`):
     $$\text{out}_{h,d} = (1 + \delta\kappa_{h,d}) \cdot x_{h,d} + \gamma_{h,d} \cdot \text{acc}_{h,d}$$
   - **`v4` (`delta_rms_match == true`):**
     $$\widehat{\text{acc}}_{h,d} = \text{acc}_{h,d} \cdot \frac{\sqrt{\frac{1}{D}\sum_{j=0}^{D-1} x_{h,j}^2 + 10^{-6}}}{\sqrt{\frac{1}{D}\sum_{j=0}^{D-1} \text{acc}_{h,j}^2 + 10^{-6}}}, \qquad \text{out}_{h,d} = (1 + \tanh(\delta\kappa_{h,d})) \cdot x_{h,d} + \tanh(\gamma_{h,d}) \cdot \widehat{\text{acc}}_{h,d}$$

3. **Manifest & Safetensors Keys (`src/qwen4/qwen4_loop.zig`):**
   - Parse optional `"delta_rms_match": bool` in `parseMeta` (default `false`, include in `Loaded.digest()`).
   - In `parseLoaded` (`lines 1065-1091`), accept optional `pass.{p}.workspace_entry.gm_tanh`, `pass.{p}.mixer.{lid}.gamma_tanh`, and `pass.{p}.mixer.{lid}.one_plus_dkappa_tanh` (when `delta_rms_match == true`, prefer `*_tanh` if present or apply `@tanh` on load to `gm`/`gamma` and `1 + @tanh(one_plus_dkappa - 1)`).
   - Once added, `sushi` loads **both** `mlx/default_t{2,3}` and `sushi/default_t{2,3}` directly with bit-exact `v4` parity!
