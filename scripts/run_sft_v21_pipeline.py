#!/usr/bin/env python3
"""Focused Single-Pod Choice-2 Pipeline (`<= $18` Hard Cap):

Executes end-to-end on `2x GPUs` with ZERO model reloads:
  1. **SFT-v2.1 (`48` packed steps = `1.0` full epoch + full cosine cooldown `1.0 -> 0.10`):**
     - Keeps `L40..47` 100% frozen beneath `lm_head` (`coda_lora_layers=8`) + Core router LoRA (`gate_lora_rank=8`)
     - Preserves natural concise (`<= 2,800`-tok) `Stock T=1` `direct` planning traces + `ce_doc_norm="sqrt"`
       (`1 / sqrt(n_sup)`) so 200-token snippets never drown out DP planning or `xhigh` reasoning
     - `lora_lr=3.0e-5` spectrally scaled by `sqrt(2560 / out_dim)`, `ret_frac=0.25` pure online `s_0` KL
     - Validates on the exact 44 held-out `val` rows at steps `24`, `36`, and `48` and selects best `nll_t3`!
  2. **Baseline-Matched `t3`-Only Evaluations (Exact DeepInfra Parameter Parity, Zero Baseline Re-Runs):**
     - **Guaranteed Primary:** `LCB v6 Medium Direct52` (`t3`, `T=3, omega=0.0, max_tokens=4096`)
     - **If `>= 45 min` remains (`Blackwell` / `H100 NVL`):** `GPQA Diamond 30` (`t3`, `xhigh @ max_tokens=20480`)
     - **Elif `>= 22 min` remains (`H100 80GB`):** `LCB v6 Medium Direct52` (`t2`, `T=2, omega=0.0, max_tokens=4096`)
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval_vllm_paired import evaluate_on_loaded_generator  # noqa: E402
from looped_qwen_next.anchor_store import BoundaryAnchorStore  # noqa: E402
from looped_qwen_next.infer_cache import (  # noqa: E402
    BatchedLoopedKVGenerator,
    forward_from_anchor_pipeline,
    load_qwen4_fp8_pipeline_2gpu,
    restore_prelude_for_2gpu_infer,
    stash_prelude_for_2gpu_sft,
)
from looped_qwen_next.loop_math import LoopNextConfig, chunked_head_ce_kl_stop  # noqa: E402
from looped_qwen_next.model import LoopedQwen4Exp  # noqa: E402
from run_option_ab_2gpu_pipeline import evaluate_val_ablations_pipeline, produce_v2_anchors_on_pipeline  # noqa: E402
from train_fp8_sft import (  # noqa: E402
    DualCursorPackedScheduler,
    collate_packed_anchor_bin,
    cosine_lr_mult,
)


def run_sft_v21_training(
    model: LoopedQwen4Exp,
    store: BoundaryAnchorStore,
    out_dir: Path,
    *,
    steps: int = 48,
    pack_len: int = 18432,
    grad_accum: int = 2,
    lr: float = 1.2e-4,
    lora_lr: float = 3.0e-5,
    gate_lr_mult: float = 15.0,
    weight_decay: float = 0.01,
    warmup_steps: int = 6,
    lam_kl: float = 0.20,
    lam_stop: float = 0.15,
    ret_frac: float = 0.25,
    eval_steps: tuple[int, ...] = (24, 36, 48),
    seed: int = 42,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "metrics.jsonl"
    stop_ids = (248069, 248046)
    head_dev = model.lm_head.weight.device
    entry_dev = next(model.workspace_entry.parameters()).device

    model.eval()
    with torch.no_grad():
        probe_ah = torch.randn((1, 256, model.loop_cfg.stream_dim), dtype=torch.bfloat16, device=entry_dev)
        h1, _ = forward_from_anchor_pipeline(model, probe_ah, num_passes=1, return_teacher_coda=False)
        h2, _ = forward_from_anchor_pipeline(model, probe_ah, num_passes=2, return_teacher_coda=False)
        h3, _ = forward_from_anchor_pipeline(model, probe_ah, num_passes=3, return_teacher_coda=False)
        d12 = float((h1 - h2).abs().max().item())
        d13 = float((h1 - h3).abs().max().item())
        if d12 > 1e-4 or d13 > 1e-4:
            raise AssertionError(f"SFT-v2.1 Step-0 identity failed: d12={d12}, d13={d13}")
        print(f"[sft-v2.1-gate] Step-0 2-GPU bit-identity verified: diff_12={d12}, diff_13={d13}", flush=True)
        del probe_ah, h1, h2, h3

    sup_entries = store.entries("sup")
    ret_entries = store.entries("ret")
    val_entries = store.entries("val")
    print(
        f"[sft-v2.1-data] sup={len(sup_entries)} ret={len(ret_entries)} val={len(val_entries)} "
        f"pack_len={pack_len} ce_doc_norm=sqrt",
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
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    model.train()
    rng = random.Random(seed + 200)
    pass_choices = [2, 3]
    eval_set = set(eval_steps) | {steps}
    best_nll_t3 = float("inf")
    best_ckpt: Optional[Path] = None
    last_ckpt: Optional[Path] = None

    for step in range(1, steps + 1):
        t_step = time.perf_counter()
        lr_mult = cosine_lr_mult(step - 1, steps, warmup_steps, min_ratio=0.10)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        opt.zero_grad(set_to_none=True)
        tot_loss = tot_ce = tot_kl = tot_stop = 0.0
        tot_valid = 0
        chosen_T = pass_choices[(step - 1) % 2] if step <= 6 else rng.choice(pass_choices)
        buckets_used: List[str] = []

        for _ in range(grad_accum):
            bucket_kind, docs, _ = sched.next_bin()
            buckets_used.append(bucket_kind)
            batch = collate_packed_anchor_bin(
                store,
                docs,
                pack_len,
                model.loop_cfg.stream_dim,
                entry_dev,
                ce_doc_norm="sqrt",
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

        if val_entries and step in eval_set:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            val_m = evaluate_val_ablations_pipeline(model, store, val_entries, stop_ids)
            row_log.update({k: round(v, 5) for k, v in val_m.items()})
            ckpt_file = out_dir / f"ckpt_{step:04d}.safetensors"
            model.save_loop_checkpoint(ckpt_file, step=step, extra_meta={"val": val_m, "recipe": "sft_v2.1_sqrt_ce"})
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
    print(f"[sft-v2.1-done] Selected best checkpoint: {chosen.name} (best_nll_t3={best_nll_t3:.5f})", flush=True)
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description="SFT-v2.1 Full Cosine Cooldown + t3 Baseline-Matched Eval")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--v21-rows-jsonl", required=True)
    ap.add_argument("--eval-jsonl", required=True)
    ap.add_argument("--anchor-dir", default="/workspace/anchors_v21")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sft-steps", type=int, default=48)
    ap.add_argument("--pack-len", type=int, default=20480)
    ap.add_argument("--max-tokens-direct", type=int, default=4096)
    ap.add_argument("--max-tokens-xhigh", type=int, default=20480)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.max_tokens_direct != 4096 or args.max_tokens_xhigh != 20480:
        raise ValueError("Refusing non-comparable generation caps; must match DeepInfra Stock T=1 (4096 / 20480)!")
    if torch.cuda.device_count() < 2:
        raise RuntimeError(f"Expected >=2 GPUs, got {torch.cuda.device_count()}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    deadline_epoch: Optional[float] = None
    for jm_p in (Path("/workspace/JOB.json"), Path("/workspace/v21_job/JOB.json")):
        if jm_p.exists():
            try:
                jm = json.loads(jm_p.read_text(encoding="utf-8"))
                if "started_at" in jm and "cap_min" in jm:
                    deadline_epoch = float(jm["started_at"]) + (float(jm["cap_min"]) - 6.0) * 60.0
                    break
            except Exception:
                pass

    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_path)
    min_vram_gib = min(torch.cuda.get_device_properties(i).total_memory / (1024**3) for i in range(2))
    eff_pack_len = args.pack_len if min_vram_gib >= 88.0 else min(args.pack_len, 18432)

    pipe_lm = load_qwen4_fp8_pipeline_2gpu(
        args.model_path,
        split_layer=24,
        dev0="cuda:0",
        dev1="cuda:1",
        ple_device="cpu",
        compute_dtype=torch.bfloat16,
    )
    print(
        f"[v21-init] Loaded 48-layer pipeline in {time.perf_counter() - t0:.1f}s "
        f"(min_vram={min_vram_gib:.1f}GiB, eff_pack_len={eff_pack_len})",
        flush=True,
    )

    cfg_v21 = LoopNextConfig(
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
    actor = LoopedQwen4Exp(pipe_lm, cfg_v21).eval()

    print("[v21:1/3] Producing SHA-256 Boundary-16 anchors for SFT-v2.1 dataset...", flush=True)
    store = produce_v2_anchors_on_pipeline(
        actor,
        Path(args.v21_rows_jsonl),
        Path(args.anchor_dir),
        max_seq_len=eff_pack_len,
    )

    print("[v21:2/3] Stashing Prelude to CPU & running 48-step cosine-cooled SFT-v2.1...", flush=True)
    stash_meta = stash_prelude_for_2gpu_sft(actor, sft_split_layer=30, dev0="cuda:0", dev1="cuda:1")
    try:
        best_ckpt = run_sft_v21_training(
            actor,
            store,
            out_root / "sft_v21_checkpoints",
            steps=args.sft_steps,
            pack_len=eff_pack_len,
            grad_accum=2,
            lr=1.2e-4,
            lora_lr=3.0e-5,
            gate_lr_mult=15.0,
            warmup_steps=6,
            lam_kl=0.20,
            lam_stop=0.15,
            ret_frac=0.25,
            eval_steps=(24, 36, args.sft_steps),
            seed=args.seed,
        )
    finally:
        print("[v21] Restoring Prelude L0..15 & 24/24 inference split in VRAM...", flush=True)
        restore_prelude_for_2gpu_infer(actor, stash_meta)

    actor.load_loop_checkpoint(best_ckpt, verify_sha256=True)
    actor.eval()
    gen = BatchedLoopedKVGenerator(actor)

    all_eval = [json.loads(l) for l in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    direct52_items = [it for it in all_eval if it["suite"] == "lcb_v6_medium_direct52"]
    gpqa30_items = [it for it in all_eval if it["suite"] == "gpqa_diamond_30"]

    print(
        f"[v21:3/3] Evaluating {best_ckpt.name} t3 (T=3, omega=0.0) on Direct52 (exact max_tokens=4096)...",
        flush=True,
    )
    sc_direct = evaluate_on_loaded_generator(
        gen,
        tok,
        direct52_items,
        [("t3", 3, 0.0, "first")],
        out_root / "sftv21_direct52",
        ckpt_label=f"sft_v21_{best_ckpt.stem}",
        batch_direct=52,
        max_tokens_direct=4096,
        max_tokens_xhigh=20480,
    )

    rem_min = ((deadline_epoch - time.time()) / 60.0) if deadline_epoch is not None else 999.0
    if gpqa30_items and rem_min >= 45.0:
        print(
            f"[v21:Bonus-xhigh] {rem_min:.1f}m remaining inside cap; evaluating {best_ckpt.name} t3 on GPQA Diamond 30 (xhigh, max_tokens=20480)!",
            flush=True,
        )
        evaluate_on_loaded_generator(
            gen,
            tok,
            gpqa30_items,
            [("t3", 3, 0.0, "first")],
            out_root / "sftv21_gpqa30_xhigh",
            ckpt_label=f"sft_v21_{best_ckpt.stem}",
            batch_xhigh=30,
            max_tokens_direct=4096,
            max_tokens_xhigh=20480,
        )
    elif rem_min >= 22.0:
        print(
            f"[v21:Bonus-t2] {rem_min:.1f}m remaining inside cap; evaluating {best_ckpt.name} t2 (T=2, omega=0.0) on Direct52 (@4096) to verify T=1 -> T=2 -> T=3 depth curve!",
            flush=True,
        )
        sub_t2 = evaluate_on_loaded_generator(
            gen,
            tok,
            direct52_items,
            [("t2", 2, 0.0, "first")],
            out_root / "sftv21_direct52" / "_sub_t2",
            ckpt_label=f"sft_v21_{best_ckpt.stem}",
            batch_direct=52,
            max_tokens_direct=4096,
            max_tokens_xhigh=20480,
        )
        sc_direct["arms"].update(sub_t2["arms"])
        (out_root / "sftv21_direct52" / "paired_scorecard.json").write_text(
            json.dumps(sc_direct, indent=2), encoding="utf-8"
        )
    else:
        print(f"[v21-complete] {rem_min:.1f}m remaining before budget cap; finishing cleanly!", flush=True)


if __name__ == "__main__":
    main()
