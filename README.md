# `loopedqwen-next`: Recurrent-Depth `Qwen3.8-Flash-Next` (`qwen4_exp`)

Training, H200 kernel optimization, `vLLM` serving plugin, DeepInfra baseline/distillation client, and local WSL2 CUDA workstation (`RTX 3090`) verification suite for **Looped `Qwen/Qwen3.8-Flash-Next-FP8`** (`180B` total / `~6B` active, `model_type: qwen4_exp`).

## Architecture & H200 Highlights

- **Macro-Block Split (`48L = 12 × [3 GDN + 1 QSA]`):**
  - **Prelude `L0..15` (Frozen):** `embed_tokens` + `L1` `51.2B` 3-gram PLE + `4` macro-blocks (`[L, 4, 2560]` BF16 anchor = `20,480 B/token`, zero sidecars).
  - **Recurrent Core `L16..31` (`T` passes):** `12` Gated DeltaNet + `4` Qwen Sparse Attention (`L19, 23, 27, 31`) layers with 4-stream `FourStreamWorkspaceEntry` (`r=128`), macro-block `GroupedCrossPassMixer`s, and horizon-conditioned `(p_eff, rem_eff)` rank-modulated Stem LoRA (`r=16, alpha=32`, native BF16 weights in `Qwen3.8-Flash-Next-FP8`).
  - **Coda `L32..47`:** `4` macro-blocks (`coda_lora` active iff `T > 1`), optional `LoopCD-Hidden` (`ω=0.15, ref="prev"`) before `L32`, pre-mixer `[B, S, 10240]` tap for `Qwen4Mtp`, and `hyper_connection_mixer` → `lm_head` (`V=248,320`).
- **H200 Long-Run Optimizations (`src/looped_qwen_next/h200_kernels.py` & `loop_math.py`):**
  1. **Zero-Sync Vectorized QSA Indexer + Block-Sparse QSA Attention:** Eliminates `transformers`'s `24,576` per-layer Python `torch.nonzero` stalls and `55 GiB` dense `S×S` softmax (`O(S · 2048)`).
  2. **`FrozenFP8GroupedMoEFn` (`[128, 128]` FP8 Forward + `dx` VJP):** Runs forward and backward `dx` directly on frozen `[128, 128]` FP8 expert weights in Triton/Tensor Cores without HBM BF16 dequantization.
  3. **`ChunkedHeadCEKLStop` (`55 GiB → 1.5 GiB`):** Compacts valid positions before `lm_head`, then fuses `248k`-vocab CE + online `s_0` teacher top-128 KL + **token-level Bernoulli Stop-Hazard Matching** (`KL(Bern(p_stop^{s_0}) || Bern(p_stop^{student}))`) in `1,024`-token slices.
  4. **`4`-Token-Aligned `24,576` FFD Sequence Packing:** Pads each sub-document to a `4`-token multiple so QSA's `compress_ratio=4` block pooler never straddles document boundaries, while GDN resets cleanly on `cu_seqlens`.
  5. **Split H200 Topology:** `1× H200` (`141 GiB`) for 3-min HBM `L0..15 + PLE` anchor pass + `87.9 GiB` suffix SFT; `2× H200` (`TP=2`, `282 GiB`) co-resident HBM (`<5 ms` in-place `168 MB` adapter sync, zero PCIe sleep/wake) for Stage 2 `24k` GSPO RLVR + paired 5-arm evaluation.

## Repository Layout

- `src/looped_qwen_next/loop_math.py` — `FourStreamWorkspaceEntry`, `GroupedCrossPassMixer`, `HorizonLoRALinear`, `LoopCD-Hidden`, `ChunkedHeadCEKLStop`
- `src/looped_qwen_next/h200_kernels.py` — Sync-free vectorized QSA indexer, block-sparse QSA attention, `FrozenFP8GroupedMoEFn` Triton VJP, `4`-token-aligned sequence packer
- `src/looped_qwen_next/model.py` — `LoopedQwen4Exp` wrapper, Prelude+PLE unloader, SHA-256 checkpoint I/O
- `src/looped_qwen_next/anchor_store.py` — SHA-256 Boundary-16 anchor disk store & `hf_transfer` selective FP8 shard downloader
- `vllm_looped_qwen4_exp/` — Out-of-tree `vLLM` plugin (`TP=1/2/4`, CUDA-Graph-safe `<5 ms` `reload_loop_adapter_inplace`)
- `scripts/produce_fp8_anchors.py` — Phase 1A 3-minute HBM `embed + L0..15 + PLE` anchor producer
- `scripts/train_fp8_sft.py` — Phase 2 H200 5-min pre-flight gate + packed multi-depth SFT + matched `T=1` control trainer
- `scripts/deepinfra_eval_and_distill.py` — Template-exact (`chat_template.jinja`) async DeepInfra baseline & trace client
- `pcgaming/` — WSL2 RTX 3090 setup script, parallel unit-test/`TLE→AC` verifier + 8/13-gram decontaminator, and Claude handoff prompt
- `tests/test_loop_invariants_and_bptt.py` — End-to-end invariant, parity, packing, FP8 MoE VJP, and finite-difference BPTT test suite
