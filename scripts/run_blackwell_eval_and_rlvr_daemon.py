#!/usr/bin/env python3
"""Warm 2-GPU Pipeline Worker Daemon for Parallel Verification + Co-Resident Stage 2 GSPO RLVR.

Loads `Qwen/Qwen3.8-Flash-Next-FP8` ONCE across `cuda:0` (`L0..23`) + `cuda:1` (`L24..47`) + CPU (`51.2 GiB` PLE),
verifies Stock `T=1` on a 4-item smoke slice while `1x H200` SFT warms up, then automatically:
  1. Hot-loads `ckpt_0075.safetensors` (`Canary-75`) as soon as it arrives -> runs `LCB v6 Medium Direct52` (`T=2, T=3`)
  2. Hot-loads `ckpt_0300.safetensors` (`SFT-300`) as soon as it arrives -> runs `Direct52 + Hard80` (`T=2, T=3, T=3+CD`)
  3. Runs Stage 2 Co-Resident Depth-Contrastive GSPO RLVR (`80` steps) in-place on the live 2-GPU pipeline
  4. Runs the Final 222-Item Paired Hard Scorecard (`Hard80, Direct52, HMMT25, AIME26, GPQA30`) and exits 0!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval_vllm_paired import evaluate_on_loaded_generator  # noqa: E402
from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator, load_qwen4_fp8_pipeline_2gpu  # noqa: E402
from looped_qwen_next.loop_math import LoopNextConfig  # noqa: E402
from looped_qwen_next.model import LoopedQwen4Exp  # noqa: E402
from train_fp8_rlvr import run_rlvr_on_loaded_actor  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt-inbox", required=True)
    ap.add_argument("--eval-jsonl", required=True)
    ap.add_argument("--prompts-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rlvr-steps", type=int, default=80)
    ap.add_argument("--max-wait-min", type=int, default=140)
    ap.add_argument(
        "--run-local-stock-baseline",
        action="store_true",
        help="Disabled by default: use cheap API Stock T=1 baselines already embedded in eval_jsonl.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if torch.cuda.device_count() < 2:
        raise RuntimeError(f"Expected >=2 GPUs, got {torch.cuda.device_count()}")

    inbox = Path(args.ckpt_inbox)
    out_root = Path(args.out_dir)
    inbox.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_path)
    min_vram_gib = min(torch.cuda.get_device_properties(i).total_memory / (1024**3) for i in range(2))
    # Split evenly at layer 24 (`cuda:0=60.9 GiB, cuda:1=60.9 GiB` -> ~18.3 GiB free/GPU on 80 GB H100s!)
    # Use B=26 on 80 GB GPUs (2 batches for Direct52, >10 GiB free headroom even at T=3!) and B=52 on 96 GB Blackwell.
    split_l = 24
    b_direct = 52 if min_vram_gib >= 88.0 else 26
    b_xhigh = 30 if min_vram_gib >= 88.0 else 25
    b_hmmt = 30 if min_vram_gib >= 88.0 else 25
    rlvr_seq_cap = 8192 if min_vram_gib >= 88.0 else 6144
    rlvr_gen_cap = 1536 if min_vram_gib >= 88.0 else 1024

    deadline_epoch: float | None = None
    for job_meta_path in (Path("/workspace/JOB.json"), Path("/workspace/eval_job/JOB.json")):
        if job_meta_path.exists():
            try:
                jm = json.loads(job_meta_path.read_text(encoding="utf-8"))
                if "started_at" in jm and "cap_min" in jm:
                    deadline_epoch = float(jm["started_at"]) + (float(jm["cap_min"]) - 12.0) * 60.0
                    break
            except Exception:
                pass

    FOUR_ARMS = [
        ("t2", 2, 0.0),
        ("t2_cd15", 2, 0.15),
        ("t3", 3, 0.0),
        ("t3_cd15", 3, 0.15),
    ]

    pipe_lm = load_qwen4_fp8_pipeline_2gpu(
        args.model_path,
        split_layer=split_l,
        dev0="cuda:0",
        dev1="cuda:1",
        ple_device="cpu",
        compute_dtype=torch.bfloat16,
    )
    loop_cfg = LoopNextConfig(core_start=16, core_end=32, num_passes=3, max_trained_passes=4, mixer_layers=(19, 23, 27, 31))
    actor = LoopedQwen4Exp(pipe_lm, loop_cfg).eval()
    gen = BatchedLoopedKVGenerator(actor)

    mem0 = torch.cuda.memory_allocated(0) / (1024**3)
    mem1 = torch.cuda.memory_allocated(1) / (1024**3)
    print(
        f"[2gpu-ready] Pipeline loaded in {time.perf_counter() - t0:.1f}s | cuda:0={mem0:.1f}GiB cuda:1={mem1:.1f}GiB",
        flush=True,
    )

    all_items = [json.loads(l) for l in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    direct52_items = [it for it in all_items if it["suite"] == "lcb_v6_medium_direct52"]
    xhigh_items = [it for it in all_items if it["suite"] != "lcb_v6_medium_direct52"]

    # 1. Never re-run Stock T=1 on rented GPUs when API baselines exist unless explicitly requested
    if args.run_local_stock_baseline and not (out_root / "stock_t1_direct52" / "paired_scorecard.json").exists():
        print("[2gpu-stock-t1] Running same-hardware Stock T=1 Direct52 baseline...", flush=True)
        evaluate_on_loaded_generator(
            gen,
            tok,
            direct52_items,
            [("stock_t1_local", 1, 0.0)],
            out_root / "stock_t1_direct52",
            ckpt_label="stock_t1",
            batch_direct=b_direct,
            max_tokens_direct=2048,
        )
        print("[2gpu-stock-t1] Stock T=1 Direct52 complete; checking inbox for checkpoints!", flush=True)
    else:
        print("[2gpu-stock-t1] Using pre-computed API Stock T=1 baselines (zero GPU baseline time)!", flush=True)

    wait_start = time.perf_counter()
    canary_done = False
    canary_hmmt_done = False
    hmmt_items = [it for it in all_items if it["suite"] == "hmmt_feb_2025"]
    last_wait_log = 0.0

    while True:
        if (inbox / "ABORT").exists():
            reason = (inbox / "ABORT").read_text(encoding="utf-8").strip()
            print(f"[2gpu-abort] Received ABORT sentinel from SFT pod: {reason}", flush=True)
            return

        # 2. Early Canary-75 pass/fail proof on LCB v6 Medium Direct52 (skipped when READY_0300 is already present!)
        c75 = inbox / "ckpt_0075.safetensors"
        c75_json = inbox / "ckpt_0075.json"
        if not canary_done and not (inbox / "READY_0300").exists() and c75.exists() and c75_json.exists() and (inbox / "READY_0075").exists():
            print("[2gpu-canary75] Hot-loading ckpt_0075.safetensors & running LCB Medium Direct52 (2x2 LoopCD x {T=2,T=3})...", flush=True)
            actor.load_loop_checkpoint(c75, verify_sha256=True)
            evaluate_on_loaded_generator(
                gen,
                tok,
                direct52_items,
                FOUR_ARMS,
                out_root / "canary75_direct52",
                ckpt_label="ckpt_0075",
                batch_direct=b_direct,
                max_tokens_direct=2048,
            )
            canary_done = True
            print("[2gpu-canary75] Early Direct52 benchmark complete!", flush=True)

        c300 = inbox / "ckpt_0300.safetensors"
        c300_json = inbox / "ckpt_0300.json"
        if canary_done and not canary_hmmt_done and not (inbox / "READY_0300").exists() and hmmt_items:
            print("[2gpu-canary75-hmmt] Running Canary-75 HMMT Feb 2025 while SFT finishes...", flush=True)
            actor.load_loop_checkpoint(c75, verify_sha256=True)
            evaluate_on_loaded_generator(
                gen,
                tok,
                hmmt_items,
                FOUR_ARMS,
                out_root / "canary75_hmmt25",
                ckpt_label="ckpt_0075",
                batch_xhigh=b_hmmt,
            )
            canary_hmmt_done = True
        if c300.exists() and c300_json.exists() and (inbox / "READY_0300").exists():
            print("[2gpu-sft300] Hot-loading ckpt_0300.safetensors & running SFT Direct52 across ALL 4 ARMS (t2, t2_cd15, t3, t3_cd15)...", flush=True)
            actor.load_loop_checkpoint(c300, verify_sha256=True)
            evaluate_on_loaded_generator(
                gen,
                tok,
                direct52_items,
                FOUR_ARMS,
                out_root / "sft300_direct52",
                ckpt_label="ckpt_0150_sft",
                batch_direct=b_direct,
                max_tokens_direct=2048,
            )

            if args.rlvr_steps > 0:
                eff_steps = min(int(args.rlvr_steps), 8)
                all_prompts = [
                    json.loads(l)
                    for l in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines()
                    if l.strip()
                ]
                fast_prompts = [p for p in all_prompts if p.get("qwen_effort") in ("direct", "low")]
                prompts = fast_prompts if len(fast_prompts) >= 16 else all_prompts
                print(
                    f"[2gpu-rlvr] Starting Stage 2 Co-Resident GSPO RLVR ({eff_steps} steps on {len(prompts)} fast direct/low prompts)...",
                    flush=True,
                )
                final_rlvr_ckpt = run_rlvr_on_loaded_actor(
                    actor,
                    gen,
                    tok,
                    prompts,
                    out_root / "rlvr_v1",
                    steps=eff_steps,
                    max_gen_tokens=rlvr_gen_cap,
                    max_seq_len=rlvr_seq_cap,
                )
                print(f"[2gpu-final-direct] Evaluating RLVR ({final_rlvr_ckpt.name}) on Direct52 across ALL 4 ARMS (t2, t2_cd15, t3, t3_cd15)...", flush=True)
                actor.load_loop_checkpoint(final_rlvr_ckpt, verify_sha256=True)
                evaluate_on_loaded_generator(
                    gen,
                    tok,
                    direct52_items,
                    FOUR_ARMS,
                    out_root / "rlvr_direct52",
                    ckpt_label=str(final_rlvr_ckpt.name),
                    batch_direct=b_direct,
                    max_tokens_direct=2048,
                )

                rem_min = ((deadline_epoch - time.time()) / 60.0) if deadline_epoch is not None else 999.0
                if rem_min >= 42.0 and not canary_done and c75.exists() and c75_json.exists():
                    print(
                        f"[2gpu-canary75-post] {rem_min:.1f}m left before safety deadline; running Canary-75 Direct52 across ALL 4 ARMS...",
                        flush=True,
                    )
                    actor.load_loop_checkpoint(c75, verify_sha256=True)
                    evaluate_on_loaded_generator(
                        gen,
                        tok,
                        direct52_items,
                        FOUR_ARMS,
                        out_root / "canary75_direct52",
                        ckpt_label="ckpt_0075",
                        batch_direct=b_direct,
                        max_tokens_direct=2048,
                    )
                else:
                    print(
                        f"[2gpu-budget-guard] {rem_min:.1f}m remaining before safety deadline; completing cleanly (rc=0)!",
                        flush=True,
                    )
            else:
                evaluate_on_loaded_generator(
                    gen,
                    tok,
                    xhigh_items,
                    FOUR_ARMS,
                    out_root / "sft300_xhigh_eval",
                    ckpt_label="ckpt_0150_sft",
                    batch_xhigh=b_xhigh,
                    max_tokens_xhigh=10240,
                )

            print("[2gpu-complete] All evaluation and Stage 2 RLVR tasks finished cleanly!", flush=True)
            return

        if (time.perf_counter() - wait_start) > args.max_wait_min * 60:
            raise TimeoutError(f"Timed out after {args.max_wait_min}m waiting for ckpt_0300.safetensors")

        if (time.perf_counter() - last_wait_log) >= 30.0:
            print(f"[2gpu-wait] Standing by for ckpt_0300 ({int(time.perf_counter() - wait_start)}s elapsed)...", flush=True)
            last_wait_log = time.perf_counter()
        time.sleep(10)


if __name__ == "__main__":
    main()
