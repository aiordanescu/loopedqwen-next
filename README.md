# `loopedqwen-next`: Recurrent-Depth `Qwen3.8-Flash-Next` (`qwen4_exp`)

End-to-end training, custom H200/Blackwell CUDA + Triton + `FLA` kernels, persistent 2-GPU hybrid KV/GDN/PLE inference & GSPO RLVR pipeline, paired statistical benchmark suite, and `mlx-serve` exporter for **Looped `Qwen/Qwen3.8-Flash-Next-FP8`** (`180B` total / `~6B` active + `51.2B` 3-gram PLE, `model_type: qwen4_exp`).

See [`docs/PROGRESS_2026-11-30.md`](docs/PROGRESS_2026-11-30.md) and [`PLAN.md`](PLAN.md) for full architecture specifications, Stock `T=1` `222`-item hard benchmark baselines, on-policy trace provenance, and verified H200/Blackwell memory & throughput measurements.

---

## Architecture & Kernel Highlights

* **Macro-Block Split (`48L = 12 × [3 GDN + 1 QSA]`):**
  * **Prelude `L0..15` (Frozen):** `embed_tokens` + `L1` `51.2 GiB` FP8 3-gram PLE + `4` macro-blocks $\rightarrow$ Boundary-16 `[S, 4, 2560]` BF16 anchor (`20,480 B/tok`, SHA-256 verified).
  * **Recurrent Core `L16..31` (`T` passes):** `12` Gated DeltaNet + `4` Qwen Sparse Attention (`L19, 23, 27, 31`) layers with 4-stream `FourStreamWorkspaceEntry` (`r=128`, FP32 internal, exact Step-0 `T=1 == T=2 == T=3` identity `diff == 0.0`), macro-block `GroupedCrossPassMixer`s, and horizon-conditioned `(p_eff, rem_eff)` rank-modulated Stem LoRA (`r=16, alpha=32`, `~42M` trainable parameters).
  * **Coda `L32..47`:** `4` macro-blocks (`coda_lora` active iff `T > 1`), optional `LoopCD-Hidden` (`ω=0.15, ref="prev"`) before `L32`, online `s_0` teacher top-128 KL + Bernoulli `</think>` stop-hazard matching, and `hyper_connection_mixer` $\rightarrow$ `lm_head` (`V=248,320`).
* **Verified H200 & Blackwell Memory / Throughput Optimizations (`11 / 11` `pytest` + Live H200 Verified):**
  1. **Per-Chunk Checkpointed `index_select` Block-Sparse QSA (`h200_kernels.py`):** Cuts `S=16,384` (`Hq=24, Hkv=2, Dh=256`) QSA backward peak VRAM from **`97.97 GiB` $\rightarrow$ `2.98 GiB`** (`32.9×` reduction), plus `@torch.no_grad()` `2,048`-query-tiled `vectorized_qsa_indexer_forward` (`0` host syncs, left-pad safe).
  2. **Deterministic `FrozenFP8GroupedMoEFn` (`h200_kernels.py`):** Runs forward & backward `dx` directly on frozen `[128, 128]` block-scaled FP8 expert weights using `argsort(stable=True)` + FP32 `.view(T, K, H).sum(dim=1)` (`diff == 0.0` bit-exact determinism on H200).
  3. **Checkpointed 4-Stream Entry, Mixers & Jaccard (`model.py`):** Wraps `workspace_entry` and `cross_pass_mixers` in non-reentrant `grad_checkpoint` (`-51.5 GiB` saved at `T=4`) while keeping `track_expert_jaccard=True` inside the checkpointed forward (`123.81 GiB / 139.80 GiB` peak HBM at `pack_len=16,384`, `pin_layers="all"`).
  4. **Zero-Recompile `FLA 0.4.0` GVA Integration (`model.py`, `infer_cache.py`):** Pre-normalizes Q/K in FP32 before GVA expansion (`use_qk_l2norm_in_kernel=False`) + eager `_eager_rmsnorm_gated` to eliminate `T: tl.constexpr` and `NB: tl.constexpr` Triton recompilations (`7,415.1 tok/s` Boundary-16 anchor pass = `10.5×` speedup; `950 tok/s` `T=2` / `672 tok/s` `T=3` / `518 tok/s` `T=4` H200 SFT) and fixes `transformers 5.24` + `fla 0.4.0` GVA `recurrent_state` shape mismatch during cached decode (`diff = 0.0039`).
  5. **Persistent 2-GPU Hybrid Pipeline (`infer_cache.py`):** Streams `embed + L0..23` onto `cuda:0` (`~63.8 GiB`), `51.2 GiB` L1 PLE onto `cpu`, and `L24..47 + lm_head` onto `cuda:1` (`~68.6 GiB`) once, powering both `BatchedLoopedKVGenerator` (`base_cache` + `T-1` `extra_caches`, incremental $O(1)$ RoPE) and zero-copy 2-GPU differentiable GSPO RLVR (`0.0 ms` adapter sync).

---

## Repository Layout

* `src/looped_qwen_next/loop_math.py` — `FourStreamWorkspaceEntry`, `GroupedCrossPassMixer`, `HorizonLoRALinear`, `LoopCD-Hidden`, `ChunkedHeadCEKLStop`
* `src/looped_qwen_next/h200_kernels.py` — `2,048`-tiled QSA indexer, `2.98 GiB` checkpointed block-sparse QSA attention, deterministic `FrozenFP8GroupedMoEFn`, `4`-token-aligned sequence packer
* `src/looped_qwen_next/model.py` — `LoopedQwen4Exp` wrapper, zero-recompile `FLA` GDN varlen forward, SHA-256 checkpoint I/O
* `src/looped_qwen_next/anchor_store.py` — Sequential `64 MB` `os.pread` + `POSIX_FADV_DONTNEED` shard reader, `ShardedFP8Embedding`, selective `prelude`/`suffix` FP8 loader
* `src/looped_qwen_next/infer_cache.py` — 2-GPU FP8 pipeline loader, `BatchedLoopedKVGenerator`, `_cached_gdn_forward_gva_safe`, differentiable 2-GPU RLVR anchor & forward functions
* `scripts/produce_fp8_anchors.py` — HBM `embed + L0..15 + PLE` SHA-256 Boundary-16 anchor producer (`7,415 tok/s` on `1× H200`)
* `scripts/train_fp8_sft.py` — Stage 1 H200 pre-flight gate + packed `T ∈ {2,3,4}` multi-depth SFT + held-out `loop_gain` / `state_gain` ablations
* `scripts/train_fp8_rlvr.py` — Stage 2 co-resident 2-GPU Depth-Contrastive GSPO RLVR trainer
* `scripts/eval_vllm_paired.py` — Paired multi-depth benchmark evaluator with per-suite hardware, wall-time, token, `tok/s`, cost, and exact McNemar p-value telemetry
* `scripts/run_blackwell_eval_and_rlvr_daemon.py` — Warm 2-GPU daemon chaining same-hardware `Stock T=1`, `Canary-75`, `SFT`, `GSPO RLVR-80`, and final `222`-item hard evaluation
* `scripts/export_mlx_serve_loop.py` — Zero-copy `mlx-serve` (`iQ-MLX-4.7bpw`) adapter & horizon-table exporter
* `cloud/launch_sft_h200.sh` & `cloud/launch_eval_rlvr_blackwell.sh` — Supervised auto-deleting RunPod launchers (`$0/h` local checkpoint gating, `JOB.json` heartbeat, `GET 404` cleanup confirmation)
* `tests/test_loop_invariants_and_bptt.py` — `11/11` unit & end-to-end pipeline test suite
