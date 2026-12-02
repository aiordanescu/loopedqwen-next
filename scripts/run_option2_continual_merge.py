#!/usr/bin/env python3
"""Option-2 Frozen-Scaffold Continual Merge + Exact `24k` Gate-2 Greedy Evaluation (`<= $18.50`).

Executes end-to-end on `2x GPUs` with ZERO base-model reloads:
  1. **Warm-Start from `alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors` (`version: 3`):**
     - Preserves 100% of `@superalesha`'s `1,400`-step (`1,200` SFT + `200` GSPO RLVR) recurrent
       state manifold (`workspace_entry`, all `16` `cross_pass_mixers`, per-pass `pass_delta`/`rem_delta`,
       and `dflash_bridges.*`).
  2. **Pre-Merge Baseline on `LCB v6 Medium Direct52` (`@ 4,096` greedy, `T=2` & `T=3`):**
     - Measures unmodified `@superalesha v3` on `Direct52` before merging so every `Direct` suite has
       an exact 3-way paired comparison (`Stock T=1` vs. `@superalesha v3` vs. `Merged`).
  3. **24-Step Continual Merge (`pack_len = 8,192`, `lora_lr = 1.5e-5` spectrally scaled):**
     - Freezes `workspace_entry` + `cross_pass_mixers` + `pass_delta`/`rem_delta` (`max_abs_diff == 0.0`).
     - Precomputes exact frozen `@superalesha v3` hidden states (`h_teacher_alesha`) at `T=2` & `T=3`
       for all `<think>` `ret` bins and `val_think` rows (`~1.1 GiB` CPU RAM, `< 25s`!).
     - Each `grad_accum = 2` step pairs:
       * `1` `Direct` (`<think>\\n\\n</think>`) `sup` bin (`ce_doc_norm="sqrt"`, `lam_kl=0.15` vs `Stock T=1`)
       * `1` `<think>` (`xhigh`/`medium`/`low`) `ret` bin (`ce_mask=0`, `lam_kl=1.0, lam_stop=0.30` vs `h_teacher_alesha`)
     - Validates at steps `0, 8, 16, 24` on `val_direct` (NLL) and `val_think` (`kl_vs_alesha <= 0.035`),
       and exports the unified merged adapter in BOTH `looped-qwen4-exp-v1` (`ckpt_merged_v1.safetensors`)
       and `alesha-v3` (`ckpt_merged_v3.safetensors`, drop-in compatible with `Strata` & `vLLM`)!
  4. **Exact-Match `24k` Gate-2 Greedy Evaluation (`temperature = 0.0` across all suites):**
     - `humaneval_plus_direct` (`n = 164`, `direct @ 2,048`, `T=2` & `T=3`)
     - `lcb_v6_medium_direct52` (`n = 52`, `direct @ 4,096`, `T=2` & `T=3`)
     - `lcb_v6_gate2_40` (`n = 40`, `xhigh @ 24,576`, `T=2, omega=0.0`)
     - `gpqa_diamond_gate2_50` (`n = 50`, `xhigh @ 24,576`, `T=2, omega=0.0`)
     - `aime_2025` (`n = 30`, `xhigh @ 24,576`, `T=2, omega=0.0`)
     - `lcb_v6_gate2_40` (`n = 40`, `xhigh @ 24,576`, `T=3, omega=0.15, ref="prev"`) (if budget allows)
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from looped_qwen_next.h200_kernels import pack_documents_4tok_aligned  # noqa: E402
from looped_qwen_next.infer_cache import (  # noqa: E402
    BatchedLoopedKVGenerator,
    forward_from_anchor_pipeline,
    load_qwen4_fp8_pipeline_2gpu,
    restore_prelude_for_2gpu_infer,
    stash_prelude_for_2gpu_sft,
)
from looped_qwen_next.loop_math import chunked_head_ce_kl_stop  # noqa: E402
from looped_qwen_next.model import LoopedQwen4Exp  # noqa: E402
from run_option_ab_2gpu_pipeline import evaluate_val_ablations_pipeline, produce_v2_anchors_on_pipeline  # noqa: E402
from train_fp8_sft import collate_packed_anchor_bin, cosine_lr_mult  # noqa: E402


@torch.no_grad()
def evaluate_think_kl_vs_alesha(
    model: LoopedQwen4Exp,
    store: BoundaryAnchorStore,
    val_think_entries: Sequence[AnchorEntryMeta],
    alesha_val_h: Dict[Tuple[str, int], torch.Tensor],
    stop_token_ids: Sequence[int],
) -> Dict[str, float]:
    """Compute exact held-out `<think>` top-128 KL & Bernoulli stop-hazard KL against frozen `@superalesha v3`."""
    was_training = model.training
    model.eval()
    head_dev = model.lm_head.weight.device
    sums = {"kl_vs_alesha_t2": 0.0, "stop_vs_alesha_t2": 0.0, "kl_vs_alesha_t3": 0.0, "stop_vs_alesha_t3": 0.0}
    tot_tok = 0

    for meta in val_think_entries:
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
        think_h = (
            tensors["think_mask"][:L].unsqueeze(0).to(head_dev)
            if "think_mask" in tensors
            else torch.ones((1, L), dtype=torch.bool, device=head_dev)
        )
        zero_ce = torch.zeros_like(labels, dtype=torch.float32)
        tot_tok += n_val

        for T in (2, 3):
            last_h, _ = forward_from_anchor_pipeline(model, ah, num_passes=T, return_teacher_coda=False)
            ht = alesha_val_h[(meta.row_id, T)].to(device=head_dev, dtype=last_h.dtype)
            res = chunked_head_ce_kl_stop(
                last_h,
                model.lm_head.weight,
                labels,
                h_teacher=ht,
                ce_mask=zero_ce,
                lam_kl=1.0,
                lam_stop=1.0,
                stop_mask=think_h,
                stop_token_ids=stop_token_ids,
            )
            sums[f"kl_vs_alesha_t{T}"] += float(res["kl"].item()) * n_val
            sums[f"stop_vs_alesha_t{T}"] += float(res["stop"].item()) * n_val

    out = {k: v / max(1, tot_tok) for k, v in sums.items()}
    if was_training:
        model.train()
    return out


def run_continual_merge_training(
    model: LoopedQwen4Exp,
    store: BoundaryAnchorStore,
    out_dir: Path,
    *,
    steps: int = 24,
    pack_len: int = 8192,
    lora_lr: float = 1.5e-5,
    weight_decay: float = 0.01,
    warmup_steps: int = 4,
    sup_lam_kl_stock: float = 0.15,
    ret_lam_kl_alesha: float = 1.0,
    ret_lam_stop_alesha: float = 0.30,
    max_think_kl_drift: float = 0.035,
    eval_steps: Tuple[int, ...] = (8, 16, 24),
    seed: int = 42,
) -> Tuple[Path, Path]:
    """Run 24-step frozen-scaffold continual merge and return `(ckpt_merged_v1, ckpt_merged_v3)`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "merge_metrics.jsonl"
    stop_ids = (248069, 248046)
    head_dev = model.lm_head.weight.device
    entry_dev = next(model.workspace_entry.parameters()).device
    rng = random.Random(seed)

    sup_entries = list(store.entries("sup"))
    ret_entries = list(store.entries("ret"))
    val_direct = list(store.entries("val_direct"))
    val_think = list(store.entries("val_think"))
    if not sup_entries or not ret_entries:
        raise RuntimeError(f"Expected non-empty sup & ret buckets, got sup={len(sup_entries)} ret={len(ret_entries)}")

    # Build deterministic `sup` (`Direct`) bin cursor & exact `steps` `<think>` `ret` bins
    def _build_packed_bins(pool: List[AnchorEntryMeta]) -> List[List[AnchorEntryMeta]]:
        shuf = list(pool)
        rng.shuffle(shuf)
        specs = pack_documents_4tok_aligned([e.seq_len for e in shuf], pack_len=pack_len)
        bins = [[shuf[i] for i in sp.doc_indices] for sp in specs]
        rng.shuffle(bins)
        return bins

    sup_bins: List[List[AnchorEntryMeta]] = []
    while len(sup_bins) < steps:
        sup_bins.extend(_build_packed_bins(sup_entries))
    sup_bins = sup_bins[:steps]

    ret_bins_pool: List[List[AnchorEntryMeta]] = []
    while len(ret_bins_pool) < steps:
        ret_bins_pool.extend(_build_packed_bins(ret_entries))
    ret_bins = ret_bins_pool[:steps]
    step_depths = [2 if (s % 2 == 1) else 3 for s in range(1, steps + 1)]

    # 1. Snapshot frozen scaffold & precompute exact `@superalesha v3` teacher hidden states BEFORE step 1!
    t_pre = time.perf_counter()
    model.eval()
    scaffold_snap = {
        f"we.{n}": p.detach().cpu().clone() for n, p in model.workspace_entry.named_parameters()
    }
    scaffold_snap.update(
        {f"mix.{n}": p.detach().cpu().clone() for n, p in model.cross_pass_mixers.named_parameters()}
    )

    precomputed_ret_teacher: List[torch.Tensor] = []
    alesha_val_h: Dict[Tuple[str, int], torch.Tensor] = {}
    with torch.no_grad():
        for step_idx, (r_docs, T_step) in enumerate(zip(ret_bins, step_depths)):
            batch_r = collate_packed_anchor_bin(
                store, r_docs, pack_len, model.loop_cfg.stream_dim, entry_dev, ce_doc_norm="none"
            )
            h_al, _ = forward_from_anchor_pipeline(
                model,
                batch_r["anchor_h"],
                position_ids=batch_r["position_ids"],
                num_passes=T_step,
                doc_ids=batch_r["doc_ids"],
                cu_seqlens=batch_r["cu_seqlens"],
                return_teacher_coda=False,
            )
            precomputed_ret_teacher.append(h_al.detach().to(device="cpu", dtype=torch.bfloat16))
            del batch_r, h_al

        for meta in val_think:
            _, tensors = store.load_entry(meta.row_id, verify_sha256=False, device="cpu")
            ah = tensors["anchor_h"].unsqueeze(0).to(dtype=torch.bfloat16)
            for T_val in (2, 3):
                hv, _ = forward_from_anchor_pipeline(model, ah, num_passes=T_val, return_teacher_coda=False)
                alesha_val_h[(meta.row_id, T_val)] = hv.detach().to(device="cpu", dtype=torch.bfloat16)

    print(
        f"[merge-precompute] Cached {len(precomputed_ret_teacher)} `<think>` ret bins + "
        f"{len(alesha_val_h)} val_think teacher states in {time.perf_counter() - t_pre:.1f}s",
        flush=True,
    )

    # 2. Freeze recurrence scaffold (`workspace_entry`, `cross_pass_mixers`, `pass_delta`, `rem_delta`)
    model.freeze_recurrence_scaffold_(freeze_pass_deltas=True)
    groups, gate_params, lora_params = model.parameter_groups(
        base_lr=lora_lr,
        gate_lr_mult=1.0,
        weight_decay=weight_decay,
        lora_lr=lora_lr,
        scale_lora_by_out_dim=True,
    )
    assert len(gate_params) == 0, f"Expected 0 trainable gate params when scaffold frozen, got {len(gate_params)}"
    n_trainable = sum(p.numel() for p in lora_params)
    print(f"[merge-freeze] Frozen recurrence scaffold; trainable Core+Coda LoRA params = {n_trainable:,}", flush=True)

    # Step-0 baseline validation (`kl_vs_alesha == 0.0`)
    val0_d = evaluate_val_ablations_pipeline(model, store, val_direct, stop_ids) if val_direct else {}
    val0_t = evaluate_think_kl_vs_alesha(model, store, val_think, alesha_val_h, stop_ids) if val_think else {}
    step0_row = {
        "step": 0,
        **{f"direct_{k}": round(v, 5) for k, v in val0_d.items()},
        **{k: round(v, 6) for k, v in val0_t.items()},
    }
    print(json.dumps(step0_row), flush=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(step0_row) + "\n")

    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    model.train()
    eval_set = set(eval_steps) | {steps}
    best_score = float("inf")
    best_v1: Optional[Path] = None
    last_v1: Optional[Path] = None

    for step in range(1, steps + 1):
        t_step = time.perf_counter()
        lr_mult = cosine_lr_mult(step - 1, steps, warmup_steps, min_ratio=0.10)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        opt.zero_grad(set_to_none=True)
        T_cur = step_depths[step - 1]

        # Micro-batch 1: Verified `Direct` (`<think>\n\n</think>`) supervision (`ce_doc_norm="sqrt"` + `0.15` Stock-T1 KL)
        b_sup = collate_packed_anchor_bin(
            store, sup_bins[step - 1], pack_len, model.loop_cfg.stream_dim, entry_dev, ce_doc_norm="sqrt"
        )
        h_sup, t_stock = forward_from_anchor_pipeline(
            model,
            b_sup["anchor_h"],
            position_ids=b_sup["position_ids"],
            num_passes=T_cur,
            doc_ids=b_sup["doc_ids"],
            cu_seqlens=b_sup["cu_seqlens"],
            return_teacher_coda=(sup_lam_kl_stock > 0.0),
        )
        res_sup = chunked_head_ce_kl_stop(
            h_sup,
            model.lm_head.weight,
            b_sup["labels"].to(head_dev),
            h_teacher=t_stock,
            ce_mask=b_sup["ce_weights"].to(head_dev),
            lam_kl=sup_lam_kl_stock,
            lam_stop=0.0,
            stop_token_ids=stop_ids,
        )
        (0.5 * res_sup["loss"]).backward()
        sup_ce_v = float(res_sup["ce"].item())
        sup_kl_v = float(res_sup["kl"].item())
        n_sup_tok = int(res_sup["n_valid"].item())
        del b_sup, h_sup, t_stock, res_sup

        # Micro-batch 2: Pure `@superalesha v3` `<think>` self-KL + Bernoulli stop-hazard retention (`CE = 0`!)
        b_ret = collate_packed_anchor_bin(
            store, ret_bins[step - 1], pack_len, model.loop_cfg.stream_dim, entry_dev, ce_doc_norm="none"
        )
        h_ret, _ = forward_from_anchor_pipeline(
            model,
            b_ret["anchor_h"],
            position_ids=b_ret["position_ids"],
            num_passes=T_cur,
            doc_ids=b_ret["doc_ids"],
            cu_seqlens=b_ret["cu_seqlens"],
            return_teacher_coda=False,
        )
        lbl_ret = b_ret["labels"].to(head_dev)
        zero_ce = torch.zeros_like(lbl_ret, dtype=torch.float32)
        ht_al = precomputed_ret_teacher[step - 1].to(device=head_dev, dtype=h_ret.dtype)
        res_ret = chunked_head_ce_kl_stop(
            h_ret,
            model.lm_head.weight,
            lbl_ret,
            h_teacher=ht_al,
            ce_mask=zero_ce,
            lam_kl=ret_lam_kl_alesha,
            lam_stop=ret_lam_stop_alesha,
            stop_mask=b_ret["think_mask"].to(head_dev),
            stop_token_ids=stop_ids,
        )
        (0.5 * res_ret["loss"]).backward()
        ret_kl_v = float(res_ret["kl"].item())
        ret_stop_v = float(res_ret["stop"].item())
        n_ret_tok = int(res_ret["n_valid"].item())
        del b_ret, h_ret, ht_al, res_ret

        gnorm_lora = float(clip_grad_norm_(lora_params, 1.0).item())
        opt.step()

        dt = time.perf_counter() - t_step
        row_log: Dict[str, Any] = {
            "step": step,
            "T": T_cur,
            "lr_mult": round(lr_mult, 4),
            "direct_ce": round(sup_ce_v, 5),
            "direct_kl_stock": round(sup_kl_v, 5),
            "think_kl_alesha": round(ret_kl_v, 5),
            "think_stop_alesha": round(ret_stop_v, 6),
            "gnorm_lora": round(gnorm_lora, 4),
            "sup_valid_tok": n_sup_tok,
            "ret_valid_tok": n_ret_tok,
            "tok_per_s": round((2 * pack_len) / max(dt, 1e-6), 1),
        }

        if step in eval_set:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            vd = evaluate_val_ablations_pipeline(model, store, val_direct, stop_ids) if val_direct else {}
            vt = evaluate_think_kl_vs_alesha(model, store, val_think, alesha_val_h, stop_ids) if val_think else {}
            row_log.update({f"direct_{k}": round(v, 5) for k, v in vd.items()})
            row_log.update({k: round(v, 6) for k, v in vt.items()})

            ck_v1 = out_dir / f"ckpt_merge_{step:04d}.safetensors"
            model.save_loop_checkpoint(
                ck_v1,
                step=step,
                extra_meta={"recipe": "option2_frozen_scaffold_merge_v31", "val_direct": vd, "val_think": vt},
            )
            last_v1 = ck_v1

            d_score = 0.5 * (vd.get("nll_t2", 0.0) + vd.get("nll_t3", 0.0)) if vd else sup_ce_v
            t_drift = 0.5 * (vt.get("kl_vs_alesha_t2", 0.0) + vt.get("kl_vs_alesha_t3", 0.0)) if vt else 0.0
            if d_score < best_score and t_drift <= max_think_kl_drift:
                best_score = d_score
                best_v1 = ck_v1
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row_log) + "\n")
        print(json.dumps(row_log), flush=True)

    # Verify frozen recurrence scaffold stayed 100% bit-identical (`max_abs_diff == 0.0`)!
    max_scaf_diff = 0.0
    for n, p in model.workspace_entry.named_parameters():
        max_scaf_diff = max(max_scaf_diff, float((p.detach().cpu() - scaffold_snap[f"we.{n}"]).abs().max().item()))
    for n, p in model.cross_pass_mixers.named_parameters():
        max_scaf_diff = max(max_scaf_diff, float((p.detach().cpu() - scaffold_snap[f"mix.{n}"]).abs().max().item()))
    if max_scaf_diff != 0.0:
        raise AssertionError(f"Frozen recurrence scaffold mutated during merge: max_diff={max_scaf_diff}")
    print(f"[merge-verified] Recurrence scaffold bit-exact invariant holds (`max_diff == 0.0`)!", flush=True)

    chosen_v1 = best_v1 if best_v1 is not None else last_v1
    assert chosen_v1 is not None
    model.load_loop_checkpoint(chosen_v1, verify_sha256=True)

    final_v1 = out_dir / "ckpt_merged_v1.safetensors"
    final_v3 = out_dir / "ckpt_merged_v3.safetensors"
    meta_common = {
        "recipe": "option2_frozen_scaffold_continual_merge_v31",
        "selected_from": chosen_v1.name,
        "best_direct_nll_avg": round(best_score, 5),
        "base_adapter": "alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors",
    }
    model.save_loop_checkpoint(final_v1, step=steps, extra_meta=meta_common)
    model.save_alesha_v3_checkpoint(final_v3, step=steps, extra_meta=meta_common)
    print(f"[merge-exported] Saved {final_v1.name} + {final_v3.name} (selected={chosen_v1.name})", flush=True)
    return final_v1, final_v3


def main() -> None:
    ap = argparse.ArgumentParser(description="Option-2 Continual Merge + Greedy 24k Gate-2 Evaluation")
    ap.add_argument("--model-path", required=True, help="Local Qwen3.8-Flash-Next-FP8 directory")
    ap.add_argument(
        "--alesha-ckpt",
        default="alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors",
        help="Local path or HF Hub spec for @superalesha v3 checkpoint",
    )
    ap.add_argument("--merge-rows-jsonl", default=str(ROOT / "data/train_merge_v31_tokenized.jsonl"))
    ap.add_argument("--eval-jsonl", default=str(ROOT / "data/eval_gate2_24k_aligned.jsonl"))
    ap.add_argument("--anchor-dir", default="/workspace/anchors_merge_v31")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--merge-steps", type=int, default=24)
    ap.add_argument("--pack-len", type=int, default=8192)
    ap.add_argument("--lora-lr", type=float, default=1.5e-5)
    ap.add_argument("--batch-direct", type=int, default=52)
    ap.add_argument("--batch-xhigh", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if torch.cuda.device_count() < 2:
        raise RuntimeError(f"Expected >= 2 GPUs, got {torch.cuda.device_count()}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    deadline_epoch: Optional[float] = None
    for jm_p in (Path("/workspace/JOB.json"), Path("/workspace/merge_job/JOB.json")):
        if jm_p.exists():
            try:
                jm = json.loads(jm_p.read_text(encoding="utf-8"))
                if "started_at" in jm and "cap_min" in jm:
                    deadline_epoch = float(jm["started_at"]) + (float(jm["cap_min"]) - 6.0) * 60.0
                    break
            except Exception:
                pass

    def _rem_min() -> float:
        return 999.0 if deadline_epoch is None else (deadline_epoch - time.time()) / 60.0

    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_path)
    pipe_lm = load_qwen4_fp8_pipeline_2gpu(
        args.model_path,
        split_layer=24,
        dev0="cuda:0",
        dev1="cuda:1",
        ple_device="cpu",
        compute_dtype=torch.bfloat16,
    )
    print(f"[merge-init] Loaded 48-layer FP8 pipeline in {time.perf_counter() - t0:.1f}s", flush=True)

    actor = LoopedQwen4Exp.from_checkpoint(
        pipe_lm, args.alesha_ckpt, verify_sha256=True, grad_checkpoint=True
    ).eval()
    print(
        f"[merge-init] Loaded @superalesha v3 adapter: s_hat={actor.loop_cfg.s_hat_mode}, "
        f"mixer={actor.loop_cfg.mixer_source}, cd_ref={actor.loop_cfg.loop_cd_ref}, "
        f"bridges={len(actor.dflash_bridges)}",
        flush=True,
    )

    all_eval = [json.loads(ln) for ln in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_suite = {
        s: [it for it in all_eval if it["suite"] == s]
        for s in (
            "humaneval_plus_direct",
            "lcb_v6_medium_direct52",
            "lcb_v6_gate2_40",
            "gpqa_diamond_gate2_50",
            "aime_2025",
        )
    }

    # 1. Pre-merge @superalesha v3 baseline on `LCB v6 Medium Direct52` (`T=2` & `T=3`, greedy @ 4,096)
    gen = BatchedLoopedKVGenerator(actor)
    print("[merge:1/4] Evaluating unmodified @superalesha v3 on LCB v6 Medium Direct52 (T=2 & T=3)...", flush=True)
    pre_d52_dir = out_root / "eval_alesha_premerge_direct52"
    evaluate_on_loaded_generator(
        gen,
        tok,
        by_suite["lcb_v6_medium_direct52"],
        [("t2", 2, 0.0), ("t3", 3, 0.0)],
        pre_d52_dir,
        ckpt_label="alesha_v3_unmodified",
        batch_direct=args.batch_direct,
        max_tokens_direct=4096,
        temperature_xhigh=0.0,
    )
    # Stamp `alesha_t2_passed` / `alesha_t2_tokens` onto `lcb_v6_medium_direct52` items for exact post-merge paired flips!
    al_d52_t2 = {
        r["id"]: r
        for r in (
            json.loads(ln)
            for ln in (pre_d52_dir / "t2_results.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }
    for it in by_suite["lcb_v6_medium_direct52"]:
        if it["id"] in al_d52_t2:
            it["alesha_t2_passed"] = bool(al_d52_t2[it["id"]]["passed"])
            it["alesha_t2_tokens"] = int(al_d52_t2[it["id"]]["completion_tokens"])

    # 2. Boundary-16 anchors + 24-step continual merge
    print("[merge:2/4] Producing SHA-256 Boundary-16 anchors for continual-merge dataset...", flush=True)
    store = produce_v2_anchors_on_pipeline(
        actor,
        Path(args.merge_rows_jsonl),
        Path(args.anchor_dir),
        max_seq_len=args.pack_len,
    )

    print("[merge:3/4] Stashing Prelude & running 24-step frozen-scaffold continual merge...", flush=True)
    stash_meta = stash_prelude_for_2gpu_sft(actor, sft_split_layer=30, dev0="cuda:0", dev1="cuda:1")
    try:
        merged_v1, merged_v3 = run_continual_merge_training(
            actor,
            store,
            out_root / "merged_checkpoints",
            steps=args.merge_steps,
            pack_len=args.pack_len,
            lora_lr=args.lora_lr,
            seed=args.seed,
        )
    finally:
        print("[merge] Restoring Prelude L0..15 & 24/24 inference split in VRAM...", flush=True)
        restore_prelude_for_2gpu_infer(actor, stash_meta)

    actor.load_loop_checkpoint(merged_v3, verify_sha256=True)
    actor.eval()
    gen.refresh_devices()

    # 3. Exact `24k` Gate-2 + `Direct52` 100% Greedy (`temperature=0.0`) Evaluation!
    print("[merge:4/4] Running Exact 24k Gate-2 + Direct52 Greedy Evaluation on Merged v3.1...", flush=True)

    # 3a. Both Direct suites (`humaneval_plus_direct` @ 2048 + `lcb_v6_medium_direct52` @ 4096) at `T=2` & `T=3`
    evaluate_on_loaded_generator(
        gen,
        tok,
        by_suite["humaneval_plus_direct"] + by_suite["lcb_v6_medium_direct52"],
        [("t2", 2, 0.0), ("t3", 3, 0.0)],
        out_root / "eval_merged_direct_t2_t3",
        ckpt_label=merged_v3.name,
        batch_direct=args.batch_direct,
        max_tokens_direct=4096,
        temperature_xhigh=0.0,
    )

    # 3b. Gate-2 `<think>` suites (`T=2, omega=0.0`, `max_tokens=24576`, `temperature=0.0`) one suite at a time for instant checkpointing!
    for s_key in ("lcb_v6_gate2_40", "gpqa_diamond_gate2_50", "aime_2025"):
        if _rem_min() < 18.0:
            print(f"[merge:budget-guard] Remaining {_rem_min():.1f}m < 18m; stopping cleanly before {s_key}", flush=True)
            break
        evaluate_on_loaded_generator(
            gen,
            tok,
            by_suite[s_key],
            [("t2", 2, 0.0)],
            out_root / f"eval_merged_{s_key}_t2",
            ckpt_label=merged_v3.name,
            batch_xhigh=args.batch_xhigh,
            max_tokens_xhigh=24576,
            temperature_xhigh=0.0,
        )

    # 3c. Gate-2 `LCB v6 40` `T=3 + LoopCD (omega=0.15, ref="prev")` arm!
    if _rem_min() >= 30.0:
        evaluate_on_loaded_generator(
            gen,
            tok,
            by_suite["lcb_v6_gate2_40"],
            [("t3_cd15", 3, 0.15, "prev")],  # type: ignore[list-item]
            out_root / "eval_merged_lcb_v6_gate2_40_t3_cd15",
            ckpt_label=merged_v3.name,
            batch_xhigh=max(8, args.batch_xhigh // 2),
            max_tokens_xhigh=24576,
            temperature_xhigh=0.0,
        )
    else:
        print(
            f"[merge:budget-guard] Remaining {_rem_min():.1f}m < 30m; skipping optional t3_cd15 LCB arm.",
            flush=True,
        )

    print("[merge:ALL-DONE] Continual merge + Gate-2 24k greedy evaluation complete!", flush=True)


if __name__ == "__main__":
    main()
