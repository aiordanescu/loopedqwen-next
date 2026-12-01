#!/usr/bin/env python3
"""Deadline-aware Option B SFT-v2 Baseline-Matched Paired Evaluator (`max_tokens=4096`).

Runs primary `T=3` arms (`t3`, `t3_cd15_first`) FIRST so they are 100% guaranteed inside the pod
budget cap, then automatically runs `t2` and `t2_cd15_first` if sufficient wall-clock margin remains
before `JOB.json` `cap_min`. Saves `paired_scorecard.json` incrementally after every single arm.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval_vllm_paired import evaluate_on_loaded_generator  # noqa: E402
from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator, load_qwen4_fp8_pipeline_2gpu  # noqa: E402
from looped_qwen_next.loop_math import LoopNextConfig  # noqa: E402
from looped_qwen_next.model import LoopedQwen4Exp  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens-direct", type=int, default=4096)
    ap.add_argument("--max-tokens-xhigh", type=int, default=20480)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.max_tokens_direct != 4096 or args.max_tokens_xhigh != 20480:
        raise ValueError("Refusing non-comparable generation caps; must be 4096 (direct) and 20480 (xhigh)!")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    deadline_epoch: Optional[float] = None
    for jm_p in (Path("/workspace/JOB.json"), Path("/workspace/ab_job/JOB.json")):
        if jm_p.exists():
            try:
                jm = json.loads(jm_p.read_text(encoding="utf-8"))
                if "started_at" in jm and "cap_min" in jm:
                    # Leave 5.5 minutes before supervisor cap_min for clean rsync + pod deletion
                    deadline_epoch = float(jm["started_at"]) + (float(jm["cap_min"]) - 5.5) * 60.0
                    break
            except Exception:
                pass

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

    ckpt_path = Path(args.ckpt)
    meta = json.loads(ckpt_path.with_suffix(".json").read_text(encoding="utf-8"))
    cfg_v2 = LoopNextConfig.from_dict(meta, loop_cd_ref="first")
    actor_v2 = LoopedQwen4Exp(pipe_lm, cfg_v2).eval()
    actor_v2.load_loop_checkpoint(ckpt_path, verify_sha256=True)
    gen_v2 = BatchedLoopedKVGenerator(actor_v2)

    print(
        f"[opt-b-eval] Loaded {ckpt_path.name} in {time.perf_counter() - t0:.1f}s "
        f"(coda_lora_layers={cfg_v2.coda_lora_layers}, gate_lora_rank={cfg_v2.gate_lora_rank})",
        flush=True,
    )

    all_eval = [json.loads(l) for l in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    direct52_items = [it for it in all_eval if it["suite"] == "lcb_v6_medium_direct52"]
    out_dir = Path(args.out_dir)

    # 1. Guaranteed primary T=3 paired arms (t3 & t3_cd15_first)
    primary_arms = [
        ("t3", 3, 0.0, "first"),
        ("t3_cd15_first", 3, 0.15, "first"),
    ]
    scorecard = evaluate_on_loaded_generator(
        gen_v2,
        tok,
        direct52_items,
        primary_arms,
        out_dir,
        ckpt_label=f"sft_v2_{ckpt_path.stem}",
        batch_direct=52,
        max_tokens_direct=4096,
        max_tokens_xhigh=20480,
    )

    # 2. Run T=2 arms (`t2`, `t2_cd15_first`) one-by-one if wall-clock headroom permits, merging into paired_scorecard.json!
    for arm_spec in [("t2", 2, 0.0, "first"), ("t2_cd15_first", 2, 0.15, "first")]:
        rem_min = ((deadline_epoch - time.time()) / 60.0) if deadline_epoch is not None else 999.0
        if rem_min < 15.5:
            print(
                f"[opt-b-eval] {rem_min:.1f}m left before budget cap (< 15.5m needed for {arm_spec[0]}); "
                "stopping cleanly to guarantee pod teardown within budget!",
                flush=True,
            )
            break
        print(f"[opt-b-eval] {rem_min:.1f}m remaining -> running {arm_spec[0]} @ max_tokens=4096...", flush=True)
        sub_dir = out_dir / f"_sub_{arm_spec[0]}"
        sub_sc = evaluate_on_loaded_generator(
            gen_v2,
            tok,
            direct52_items,
            [arm_spec],
            sub_dir,
            ckpt_label=f"sft_v2_{ckpt_path.stem}",
            batch_direct=52,
            max_tokens_direct=4096,
            max_tokens_xhigh=20480,
        )
        scorecard["arms"].update(sub_sc["arms"])
        (out_dir / "paired_scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    print("[opt-b-eval] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
