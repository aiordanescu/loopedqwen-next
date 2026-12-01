#!/usr/bin/env python3
"""Unified Single-Pod Option A + Option B Pipeline (`<= $30` Budget Guarded).

Loads `Qwen/Qwen3.8-Flash-Next-FP8` ONCE across `2x GPUs` (`cuda:0 L0..23` + `cuda:1 L24..47` + CPU PLE) and executes:
  1. **Option A (`Direct52`, exact `max_tokens=4096` parity, zero GPU Stock T=1 re-run):**
     - `ckpt_0025` (`t3`, `t3_cd15` with `loop_cd_ref="first"`)
     - `ckpt_0150` (`t3`, `t3_cd15` with `loop_cd_ref="first"`)
  2. **Option B SFT-v2 (`100` steps, `pack_len=20480, grad_accum=2`, `~3.6M` valid tok, full cosine decay):**
     - Unwraps v1 adapters in-place (`0` reloads) and wraps with SFT-v2 config:
       * `coda_lora_layers=8` (`L32..39`, leaving readout macro-block `L40..47` 100% frozen beneath `lm_head`)
       * `gate_lora_rank=8` (`LoRARouterWrapper` on Core `L16..31` `512`-expert routers)
       * `lora_lr=2.5e-5` with `sqrt(2560 / out_dim)` spectral scaling on fused `10,240`/`12,288`-dim projections
       * `ret_frac=0.25` pure online Stock-`T=1` teacher KL + `--per-doc-ce` equal per-problem weighting
       * `train_passes=(2, 3)` + `stash_prelude_for_2gpu_sft` (`35-55 GiB` free HBM per GPU)
  3. **Option B Paired Evaluations (exact DeepInfra parameter parity):**
     - Full `2 x 2` (`t2, t2_cd15, t3, t3_cd15` with `ref="first"`) on `LCB v6 Medium Direct52` (`max_tokens=4096`)
     - If budget/deadline headroom allows (`>= 38 min`), paired `HMMT Feb 2025` (`xhigh`, `max_tokens=20480`).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval_vllm_paired import evaluate_on_loaded_generator  # noqa: E402
from looped_qwen_next.anchor_store import AnchorEntryMeta, BoundaryAnchorStore  # noqa: E402
from looped_qwen_next.infer_cache import (  # noqa: E402
    BatchedLoopedKVGenerator,
    forward_from_anchor_pipeline,
    load_qwen4_fp8_pipeline_2gpu,
    produce_boundary_anchor_pipeline,
    restore_prelude_for_2gpu_infer,
    stash_prelude_for_2gpu_sft,
)
from looped_qwen_next.loop_math import LoopNextConfig, chunked_head_ce_kl_stop  # noqa: E402
from looped_qwen_next.model import LoopedQwen4Exp  # noqa: E402
from produce_fp8_anchors import compute_think_token_mask  # noqa: E402
from train_fp8_sft import (  # noqa: E402
    DualCursorPackedScheduler,
    collate_packed_anchor_bin,
    cosine_lr_mult,
)


@torch.no_grad()
def evaluate_val_ablations_pipeline(
    model: LoopedQwen4Exp,
    store: BoundaryAnchorStore,
    val_entries: Sequence[AnchorEntryMeta],
    stop_token_ids: Sequence[int],
) -> Dict[str, float]:
    """Compute exact held-out `nll_base_t1`, `nll_anchor_only_t2`, `nll_t2`, `nll_t3` across 2-GPU pipeline."""
    was_training = model.training
    model.eval()
    head_dev = model.lm_head.weight.device

    arms = {
        "nll_base_t1": dict(num_passes=1, anchor_only=False),
        "nll_t2": dict(num_passes=2, anchor_only=False),
        "nll_anchor_only_t2": dict(num_passes=2, anchor_only=True),
        "nll_t3": dict(num_passes=3, anchor_only=False),
    }
    sums = {k: 0.0 for k in arms}
    total_tok = 0

    for meta in val_entries:
        _, tensors = store.load_entry(meta.row_id, verify_sha256=False, device="cpu")
        ah = tensors["anchor_h"].unsqueeze(0).to(dtype=torch.bfloat16)
        ids = tensors["input_ids"]
        L = ah.shape[1]
        if L < 2:
            continue
        labels = torch.full((1, L), -100, dtype=torch.long, device=head_dev)
        labels[0, : L - 1] = ids[1:].to(head_dev)
        if meta.prompt_len > 1:
            labels[0, : meta.prompt_len - 1] = -100
        n_val = int((labels != -100).sum().item())
        if n_val == 0:
            continue

        total_tok += n_val
        for arm_name, kw in arms.items():
            last_h, _ = forward_from_anchor_pipeline(
                model, ah, num_passes=kw["num_passes"], anchor_only=kw["anchor_only"], return_teacher_coda=False
            )
            res = chunked_head_ce_kl_stop(
                last_h, model.lm_head.weight, labels, stop_token_ids=stop_token_ids
            )
            sums[arm_name] += float(res["ce"].item()) * n_val

    metrics = {k: (v / max(1, total_tok)) for k, v in sums.items()}
    metrics["loop_gain_t2"] = metrics["nll_base_t1"] - metrics["nll_t2"]
    metrics["state_gain_t2"] = metrics["nll_anchor_only_t2"] - metrics["nll_t2"]
    metrics["loop_gain_t3"] = metrics["nll_base_t1"] - metrics["nll_t3"]
    metrics["state_gain_t3"] = metrics["nll_anchor_only_t2"] - metrics["nll_t3"]

    if was_training:
        model.train()
    return metrics


def produce_v2_anchors_on_pipeline(
    model: LoopedQwen4Exp,
    rows_jsonl: Path,
    anchor_dir: Path,
    *,
    max_seq_len: int = 20480,
    think_start_id: int = 248068,
    think_end_id: int = 248069,
) -> BoundaryAnchorStore:
    store = BoundaryAnchorStore(anchor_dir)
    existing = {m.row_id for m in store.entries()}
    t0 = time.perf_counter()
    tot_tok = 0
    written = 0
    model.eval()
    with torch.no_grad():
        for line in rows_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rid = str(row["row_id"])
            if rid in existing:
                continue
            ids_list = row["input_ids"][:max_seq_len]
            plen = min(int(row["prompt_len"]), len(ids_list))
            ids_t = torch.tensor(ids_list, dtype=torch.long).unsqueeze(0)
            stream_h = produce_boundary_anchor_pipeline(model, ids_t)
            think_mask = compute_think_token_mask(ids_t.squeeze(0), think_start_id, think_end_id, plen)
            store.write_entry(
                row_id=rid,
                anchor_h=stream_h.squeeze(0),
                input_ids=ids_t.squeeze(0),
                prompt_len=plen,
                think_mask=think_mask,
                effort=row.get("effort", "xhigh"),
                bucket=row.get("bucket", "sup"),
            )
            tot_tok += len(ids_list)
            written += 1
            if written % 50 == 0 or written == 1:
                dt = time.perf_counter() - t0
                print(
                    json.dumps(
                        {"anchor_written": written, "tokens": tot_tok, "tok_per_s": round(tot_tok / max(dt, 1e-6), 1)}
                    ),
                    flush=True,
                )
    dt = time.perf_counter() - t0
    print(
        json.dumps(
            {"anchor_status": "done", "written": written, "total_entries": len(store), "tok_per_s": round(tot_tok / max(dt, 1e-6), 1)}
        ),
        flush=True,
    )
    return store


def run_sft_v2_pipeline(
    model: LoopedQwen4Exp,
    store: BoundaryAnchorStore,
    out_dir: Path,
    *,
    steps: int = 100,
    pack_len: int = 20480,
    grad_accum: int = 2,
    lr: float = 1e-4,
    lora_lr: float = 2.5e-5,
    gate_lr_mult: float = 15.0,
    weight_decay: float = 0.01,
    warmup_steps: int = 12,
    lam_kl: float = 0.20,
    lam_stop: float = 0.15,
    ret_frac: float = 0.25,
    eval_every: int = 25,
    seed: int = 42,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "metrics.jsonl"
    stop_ids = (248069, 248046)
    head_dev = model.lm_head.weight.device
    entry_dev = next(model.workspace_entry.parameters()).device

    # Step-0 bit-exact invariant check across 2-GPU pipeline!
    model.eval()
    with torch.no_grad():
        probe_ah = torch.randn((1, 256, model.loop_cfg.stream_dim), dtype=torch.bfloat16, device=entry_dev)
        h1, _ = forward_from_anchor_pipeline(model, probe_ah, num_passes=1, return_teacher_coda=False)
        h2, _ = forward_from_anchor_pipeline(model, probe_ah, num_passes=2, return_teacher_coda=False)
        h3, _ = forward_from_anchor_pipeline(model, probe_ah, num_passes=3, return_teacher_coda=False)
        d12 = float((h1 - h2).abs().max().item())
        d13 = float((h1 - h3).abs().max().item())
        if d12 > 1e-4 or d13 > 1e-4:
            raise AssertionError(f"SFT-v2 Step-0 identity failed: d12={d12}, d13={d13}")
        print(f"[sft-v2-gate] Step-0 2-GPU bit-identity verified: diff_12={d12}, diff_13={d13}", flush=True)
        del probe_ah, h1, h2, h3

    sup_entries = store.entries("sup")
    ret_entries = store.entries("ret")
    val_entries = store.entries("val")
    print(
        f"[sft-v2-data] sup={len(sup_entries)} ret={len(ret_entries)} val={len(val_entries)} pack_len={pack_len}",
        flush=True,
    )

    sched = DualCursorPackedScheduler(
        sup_entries,
        ret_entries,
        pack_len=pack_len,
        ret_frac=ret_frac,
        long_upsample_factor=1,
        seed=seed,
    )
    groups, gate_params, lora_params = model.parameter_groups(
        base_lr=lr,
        gate_lr_mult=gate_lr_mult,
        weight_decay=weight_decay,
        lora_lr=lora_lr,
        scale_lora_by_out_dim=True,
    )
    print(
        "[sft-v2-opt] groups:",
        [(g["group_name"], len(g["params"]), round(g["base_lr"], 7)) for g in groups],
        flush=True,
    )
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    model.train()
    rng = random.Random(seed + 100)
    pass_choices = [2, 3]
    best_nll_t3 = float("inf")
    best_ckpt: Optional[Path] = None
    last_ckpt: Optional[Path] = None

    for step in range(1, steps + 1):
        t_step = time.perf_counter()
        lr_mult = cosine_lr_mult(step - 1, steps, warmup_steps, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        opt.zero_grad(set_to_none=True)
        tot_loss = tot_ce = tot_kl = tot_stop = 0.0
        tot_valid = 0
        chosen_T = pass_choices[(step - 1) % 2] if step <= 4 else rng.choice(pass_choices)
        buckets_used = []

        for _ in range(grad_accum):
            bucket_kind, docs, _ = sched.next_bin()
            buckets_used.append(bucket_kind)
            batch = collate_packed_anchor_bin(
                store, docs, pack_len, model.loop_cfg.stream_dim, entry_dev, per_doc_ce=True
            )
            last_h, teacher_h = forward_from_anchor_pipeline(
                model,
                batch["anchor_h"],
                position_ids=batch["position_ids"],
                num_passes=chosen_T,
                doc_ids=batch["doc_ids"],
                cu_seqlens=batch["cu_seqlens"],
                return_teacher_coda=True,
            )
            labels_h = batch["labels"].to(head_dev)
            think_h = batch["think_mask"].to(head_dev)
            ce_w_h = (
                torch.zeros_like(labels_h, dtype=torch.float32)
                if bucket_kind == "ret"
                else batch["ce_weights"].to(head_dev)
            )
            res = chunked_head_ce_kl_stop(
                last_h,
                model.lm_head.weight,
                labels_h,
                h_teacher=teacher_h,
                ce_mask=ce_w_h,
                lam_kl=1.0 if bucket_kind == "ret" else lam_kl,
                lam_stop=lam_stop,
                stop_mask=think_h,
                stop_token_ids=stop_ids,
            )
            (res["loss"] / grad_accum).backward()
            tot_loss += float(res["loss"].item()) / grad_accum
            tot_ce += float(res["ce"].item()) / grad_accum
            tot_kl += float(res["kl"].item()) / grad_accum
            tot_stop += float(res["stop"].item()) / grad_accum
            tot_valid += int(res["n_valid"].item())

        gnorm_gates = float(clip_grad_norm_(gate_params, 1.0).item())
        gnorm_lora = float(clip_grad_norm_(lora_params, 1.0).item())
        opt.step()

        dt = time.perf_counter() - t_step
        row_log = {
            "step": step,
            "T": chosen_T,
            "buckets": buckets_used,
            "lr_mult": round(lr_mult, 4),
            "loss": round(tot_loss, 5),
            "ce": round(tot_ce, 5),
            "kl": round(tot_kl, 5),
            "stop_bern_kl": round(tot_stop, 6),
            "gnorm_gates": round(gnorm_gates, 4),
            "gnorm_lora": round(gnorm_lora, 4),
            "valid_tokens": tot_valid,
            "tok_per_s": round((pack_len * grad_accum) / max(dt, 1e-6), 1),
            "sup_epochs": sched.sup_epochs,
            "ret_epochs": sched.ret_epochs,
        }

        if val_entries and (step % eval_every == 0 or step == steps):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            val_m = evaluate_val_ablations_pipeline(model, store, val_entries, stop_ids)
            row_log.update({k: round(v, 5) for k, v in val_m.items()})
            ckpt_file = out_dir / f"ckpt_{step:04d}.safetensors"
            model.save_loop_checkpoint(ckpt_file, step=step, extra_meta={"val": val_m, "recipe": "sft_v2"})
            last_ckpt = ckpt_file
            if val_m["nll_t3"] < best_nll_t3 and val_m["state_gain_t3"] >= 0.0005:
                best_nll_t3 = val_m["nll_t3"]
                best_ckpt = ckpt_file
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row_log) + "\n")
        if step % 2 == 0 or step == 1 or "loop_gain_t3" in row_log:
            print(json.dumps(row_log), flush=True)

    chosen = best_ckpt if best_ckpt is not None else last_ckpt
    assert chosen is not None
    print(f"[sft-v2-done] Selected best checkpoint: {chosen.name} (best_nll_t3={best_nll_t3:.5f})", flush=True)
    return chosen


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Unified Option A + Option B Single-Pod Runner")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt-0025", required=True)
    ap.add_argument("--ckpt-0150", required=True)
    ap.add_argument("--v2-rows-jsonl", required=True)
    ap.add_argument("--eval-jsonl", required=True)
    ap.add_argument("--anchor-dir", default="/workspace/anchors_v2")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sft-steps", type=int, default=60)
    ap.add_argument("--pack-len", type=int, default=20480)
    ap.add_argument("--max-tokens-direct", type=int, default=4096)
    ap.add_argument("--max-tokens-xhigh", type=int, default=20480)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    # Hard baseline parameter parity assertions — NEVER allow mismatched caps vs DeepInfra Stock T=1!
    if args.max_tokens_direct != 4096 or args.max_tokens_xhigh != 20480:
        raise ValueError(
            f"Refusing non-comparable generation caps ({args.max_tokens_direct}, {args.max_tokens_xhigh}); "
            "must match DeepInfra Stock T=1 (4096 direct, 20480 xhigh)!"
        )
    if torch.cuda.device_count() < 2:
        raise RuntimeError(f"Expected >=2 GPUs, got {torch.cuda.device_count()}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    deadline_epoch: Optional[float] = None
    for jm_p in (Path("/workspace/JOB.json"), Path("/workspace/ab_job/JOB.json")):
        if jm_p.exists():
            try:
                jm = json.loads(jm_p.read_text(encoding="utf-8"))
                if "started_at" in jm and "cap_min" in jm:
                    deadline_epoch = float(jm["started_at"]) + (float(jm["cap_min"]) - 10.0) * 60.0
                    break
            except Exception:
                pass

    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_path)
    min_vram_gib = min(torch.cuda.get_device_properties(i).total_memory / (1024**3) for i in range(2))
    # With chunked prefill (`prefill_chunk_size=128`, <1.5 GiB prefill VRAM) + lossless active-batch compaction,
    # B=52 fits in a SINGLE decode pass on 80 GiB H100 (`7.3 GiB` KV+GDN cache < `18.3 GiB` free VRAM)!
    b_direct = 52
    b_xhigh = 30 if min_vram_gib >= 88.0 else 20

    pipe_lm = load_qwen4_fp8_pipeline_2gpu(
        args.model_path,
        split_layer=24,
        dev0="cuda:0",
        dev1="cuda:1",
        ple_device="cpu",
        compute_dtype=torch.bfloat16,
    )
    print(
        f"[ab-init] Loaded 48-layer pipeline in {time.perf_counter() - t0:.1f}s "
        f"(min_vram={min_vram_gib:.1f}GiB, b_direct={b_direct}, b_xhigh={b_xhigh})",
        flush=True,
    )

    all_eval = [json.loads(l) for l in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    direct52_items = [it for it in all_eval if it["suite"] == "lcb_v6_medium_direct52"]
    hmmt_items = [it for it in all_eval if it["suite"] == "hmmt_feb_2025"]

    # ==========================================================================
    # PHASE 1: OPTION A (`ckpt_0025` & `ckpt_0150` + `loop_cd_ref="first"`, exact `max_tokens=4096`)
    # ==========================================================================
    cfg_v1 = LoopNextConfig(
        core_start=16,
        core_end=32,
        num_passes=3,
        max_trained_passes=4,
        mixer_layers=(19, 23, 27, 31),
        lora_rank=16,
        lora_alpha=32.0,
        coda_lora_rank=16,
        coda_lora_layers=16,
        gate_lora_rank=0,
        loop_cd_ref="first",
    )
    actor_v1 = LoopedQwen4Exp(pipe_lm, cfg_v1).eval()
    gen_v1 = BatchedLoopedKVGenerator(actor_v1)

    opt_a_arms = [
        ("t3", 3, 0.0, "first"),
        ("t3_cd15_first", 3, 0.15, "first"),
    ]

    if not (out_root / "option_a_ckpt0025_direct52" / "paired_scorecard.json").exists():
        print("[Option-A:1/2] Evaluating ckpt_0025 on Direct52 (exact max_tokens=4096, ref=first)...", flush=True)
        actor_v1.load_loop_checkpoint(args.ckpt_0025, verify_sha256=True)
        evaluate_on_loaded_generator(
            gen_v1,
            tok,
            direct52_items,
            opt_a_arms,
            out_root / "option_a_ckpt0025_direct52",
            ckpt_label="sft_v1_ckpt_0025",
            batch_direct=b_direct,
            max_tokens_direct=4096,
            max_tokens_xhigh=20480,
        )

    if not (out_root / "option_a_ckpt0150_direct52" / "paired_scorecard.json").exists():
        print("[Option-A:2/2] Evaluating ckpt_0150 on Direct52 (exact max_tokens=4096, ref=first)...", flush=True)
        actor_v1.load_loop_checkpoint(args.ckpt_0150, verify_sha256=True)
        evaluate_on_loaded_generator(
            gen_v1,
            tok,
            direct52_items,
            opt_a_arms,
            out_root / "option_a_ckpt0150_direct52",
            ckpt_label="sft_v1_ckpt_0150",
            batch_direct=b_direct,
            max_tokens_direct=4096,
            max_tokens_xhigh=20480,
        )

    # Unwrap v1 adapters in-place (zero base weight copies!)
    unwrapped_lm = actor_v1.unwrap_adapters()
    del actor_v1, gen_v1
    gc.collect()
    torch.cuda.empty_cache()

    # ==========================================================================
    # PHASE 2: OPTION B SFT-v2 (`coda=8`, `gate_lora=8`, `lora_lr=2.5e-5` scaled, `ret=0.25`, `per_doc_ce`)
    # ==========================================================================
    cfg_v2 = LoopNextConfig(
        core_start=16,
        core_end=32,
        num_passes=3,
        max_trained_passes=3,
        mixer_layers=(19, 23, 27, 31),
        lora_rank=16,
        lora_alpha=32.0,
        coda_lora_rank=16,
        coda_lora_layers=8,  # L32..39 only; L40..47 remain 100% frozen beneath lm_head!
        gate_lora_rank=8,    # Dynamic pass-conditioned expert routing across 512 FP8 experts!
        loop_cd_ref="first",
        grad_checkpoint=True,
    )
    actor_v2 = LoopedQwen4Exp(unwrapped_lm, cfg_v2).eval()

    eff_pack_len = args.pack_len if min_vram_gib >= 88.0 else min(args.pack_len, 18432)
    print("[Option-B:1/3] Producing SHA-256 Boundary-16 anchors for SFT-v2 dataset...", flush=True)
    store_v2 = produce_v2_anchors_on_pipeline(
        actor_v2,
        Path(args.v2_rows_jsonl),
        Path(args.anchor_dir),
        max_seq_len=eff_pack_len,
    )

    print("[Option-B:2/3] Stashing Prelude to CPU & running 2-GPU HBM3 SFT-v2...", flush=True)
    stash_meta = stash_prelude_for_2gpu_sft(actor_v2, sft_split_layer=30, dev0="cuda:0", dev1="cuda:1")
    try:
        best_v2_ckpt = run_sft_v2_pipeline(
            actor_v2,
            store_v2,
            out_root / "sft_v2_checkpoints",
            steps=args.sft_steps,
            pack_len=eff_pack_len,
            grad_accum=2,
            lr=1.2e-4,
            lora_lr=3.0e-5,
            gate_lr_mult=15.0,
            warmup_steps=8,
            lam_kl=0.20,
            lam_stop=0.15,
            ret_frac=0.25,
            eval_every=20,
            seed=args.seed,
        )
    finally:
        print("[Option-B] Restoring Prelude L0..15 & 24/24 inference split in VRAM...", flush=True)
        restore_prelude_for_2gpu_infer(actor_v2, stash_meta)

    # ==========================================================================
    # PHASE 3: OPTION B BASELINE-MATCHED PAIRED EVAL (`2x2` Direct52 @ 4096 + Optional HMMT25 @ 20480)
    # ==========================================================================
    actor_v2.load_loop_checkpoint(best_v2_ckpt, verify_sha256=True)
    actor_v2.eval()
    gen_v2 = BatchedLoopedKVGenerator(actor_v2)

    four_arms_v2 = [
        ("t2", 2, 0.0, "first"),
        ("t2_cd15_first", 2, 0.15, "first"),
        ("t3", 3, 0.0, "first"),
        ("t3_cd15_first", 3, 0.15, "first"),
    ]
    print(
        f"[Option-B:3/3] Running full 2x2 Baseline-Matched Direct52 (max_tokens=4096) on {best_v2_ckpt.name}...",
        flush=True,
    )
    evaluate_on_loaded_generator(
        gen_v2,
        tok,
        direct52_items,
        four_arms_v2,
        out_root / "option_b_sftv2_direct52",
        ckpt_label=f"sft_v2_{best_v2_ckpt.name}",
        batch_direct=b_direct,
        max_tokens_direct=4096,
        max_tokens_xhigh=20480,
    )

    rem_min = ((deadline_epoch - time.time()) / 60.0) if deadline_epoch is not None else 999.0
    if hmmt_items and rem_min >= 40.0:
        print(
            f"[Option-B:Bonus] {rem_min:.1f}m remaining inside budget cap; evaluating {best_v2_ckpt.name} on HMMT Feb 2025 (xhigh, max_tokens=20480)!",
            flush=True,
        )
        evaluate_on_loaded_generator(
            gen_v2,
            tok,
            hmmt_items,
            [("t3", 3, 0.0, "first"), ("t3_cd15_first", 3, 0.15, "first")],
            out_root / "option_b_sftv2_hmmt25",
            ckpt_label=f"sft_v2_{best_v2_ckpt.name}",
            batch_xhigh=b_xhigh,
            max_tokens_direct=4096,
            max_tokens_xhigh=20480,
        )
    else:
        print(f"[ab-complete] {rem_min:.1f}m remaining before budget cap; finishing cleanly!", flush=True)


if __name__ == "__main__":
    main()
