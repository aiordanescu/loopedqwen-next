#!/usr/bin/env python3
"""Paired Multi-Depth Benchmark Evaluator (`BatchedLoopedKVGenerator` 2-GPU Pipeline or `vLLM`).

Evaluates `eval_hard_suite_final.jsonl` (`LCB v6 Hard80`, `LCB v6 Medium Direct52`,
`HMMT Feb 2025`, `AIME 2026`, and `GPQA Diamond 30` early-`</think>` guard) across
paired depth arms (`T=2`, `T=3`, `T=3 + LoopCD (omega=0.15)`) on a single persistent
2-GPU pipeline load (`cuda:0` `L0..23` + `cuda:1` `L24..47`, `51.2 GiB` L1 PLE on CPU),
and computes paired McNemar exact p-values & problem-level flip tables against Stock `T=1`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from finalize_phase1_and_merge import math_equiv  # noqa: E402
from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator, load_qwen4_fp8_pipeline_2gpu  # noqa: E402
from looped_qwen_next.loop_math import LoopNextConfig  # noqa: E402
from looped_qwen_next.model import HAS_FLA, LoopedQwen4Exp  # noqa: E402
from studio_qwen4_runner import build_messages, grade_item  # noqa: E402


def collect_hardware_metadata() -> Dict[str, Any]:
    """Capture exact GPU SKU, count, VRAM, hourly rate, and kernel backend for apples-to-apples comparisons."""
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpus = []
    for idx in range(n_gpus):
        props = torch.cuda.get_device_properties(idx)
        gpus.append(
            {
                "index": idx,
                "name": props.name,
                "total_vram_gib": round(props.total_memory / (1024**3), 2),
                "sm_capability": f"{props.major}.{props.minor}",
            }
        )
    if n_gpus > 0:
        uniq = sorted({g["name"] for g in gpus})
        instance_type = f"{n_gpus}x {uniq[0]}" if len(uniq) == 1 else " + ".join(g["name"] for g in gpus)
    else:
        instance_type = f"CPU ({platform.system()}-{platform.machine()})"

    rate_raw = os.environ.get("EVAL_HOURLY_RATE_USD", "").strip()
    try:
        hourly_rate_usd = round(float(rate_raw), 4) if rate_raw else 0.0
    except ValueError:
        hourly_rate_usd = 0.0

    return {
        "instance_type": instance_type,
        "gpu_count": n_gpus,
        "gpus": gpus,
        "pod_id": os.environ.get("EVAL_POD_ID", ""),
        "cloud_gpu_sku": os.environ.get("EVAL_GPU_SKU", ""),
        "hourly_rate_usd": hourly_rate_usd,
        "hostname": platform.node(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "",
        "has_fla": bool(HAS_FLA),
    }


def mcnemar_exact_pvalue(b_wins: int, c_losses: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs `(b_wins, c_losses)`."""
    n = b_wins + c_losses
    if n == 0:
        return 1.0
    k = min(b_wins, c_losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def parse_think_and_answer(raw_text: str, is_direct: bool) -> Tuple[str, str, bool]:
    if is_direct:
        cleaned = raw_text
        if cleaned.startswith("<think>\n\n</think>\n\n"):
            cleaned = cleaned[len("<think>\n\n</think>\n\n") :]
        mode_ok = "<think>" not in cleaned and "</think>" not in cleaned
        return "", cleaned.strip(), mode_ok

    if "</think>" in raw_text:
        think_part, ans_part = raw_text.split("</think>", 1)
        think_part = think_part.removeprefix("<think>").strip()
        return think_part, ans_part.strip(), len(think_part) >= 16
    return raw_text, raw_text, False


def _grade_single(args: Tuple[Dict[str, Any], str, int, int, str, float, int, Dict[str, Any]]) -> Dict[str, Any]:
    item, gen_text, n_prompt_tok, n_tok, finish_reason, batch_wall_s, batch_sz, hw = args
    is_direct = item["qwen_effort"] == "direct"
    reasoning, answer, mode_ok = parse_think_and_answer(gen_text, is_direct=is_direct)
    ok, info = grade_item(item, answer)
    if not ok and item["verify_type"] in ("hmmt", "aime"):
        if math_equiv(info.get("pred"), info.get("gold")):
            ok = True
            info["equiv_regraded"] = True
    # Same rule as the Stock T=1 grader (studio_qwen4_runner.py:401): a truncated generation is never a pass.
    passed = bool(ok and mode_ok and finish_reason == "stop")
    return {
        "id": item["id"],
        "suite": item["suite"],
        "qwen_effort": item["qwen_effort"],
        "stock_t1_passed": item.get("stock_t1_passed"),
        "stock_t1_tokens": item.get("stock_t1_tokens"),
        "alesha_t2_passed": item.get("alesha_t2_passed"),
        "alesha_t2_tokens": item.get("alesha_t2_tokens"),
        "sft_v21_t3_passed": item.get("sft_v21_t3_passed"),
        "passed": passed,
        "tests_ok": ok,
        "mode_ok": mode_ok,
        "prompt_tokens": n_prompt_tok,
        "completion_tokens": n_tok,
        "total_tokens": n_prompt_tok + n_tok,
        "finish_reason": finish_reason,
        "batch_wall_s": round(batch_wall_s, 3),
        "batch_size": batch_sz,
        "instance_type": hw["instance_type"],
        "pod_id": hw["pod_id"],
        "hourly_rate_usd": hw["hourly_rate_usd"],
        "verify_info": info,
        "reasoning_chars": len(reasoning),
        "answer": answer,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Paired Multi-Depth Evaluator for Looped Qwen3.8-Flash-Next")
    ap.add_argument("--model-path", required=True, help="Local Qwen3.8-Flash-Next-FP8 directory")
    ap.add_argument("--ckpt", default="", help="Looped adapter .safetensors checkpoint (empty for Stock T=1 smoke)")
    ap.add_argument("--eval-jsonl", required=True, help="eval_hard_suite_final.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--suites", default="", help="Optional comma-separated suite filter")
    ap.add_argument("--limit", type=int, default=0, help="Optional max items (e.g. 4 for smoke test)")
    ap.add_argument(
        "--arms",
        default="t2:2:0.0,t2_cd15:2:0.15,t3:3:0.0,t3_cd15:3:0.15",
        help="Comma-separated name:num_passes:cd_omega (2x2 LoopCD x {T=2, T=3})",
    )
    ap.add_argument("--batch-direct", type=int, default=52)
    ap.add_argument("--batch-xhigh", type=int, default=16)
    ap.add_argument("--max-tokens-direct", type=int, default=4096)
    ap.add_argument("--max-tokens-xhigh", type=int, default=20480)
    ap.add_argument("--temperature-xhigh", type=float, default=0.6)
    ap.add_argument("--split-layer", type=int, default=24)
    ap.add_argument("--grade-workers", type=int, default=16)
    return ap.parse_args()


def evaluate_on_loaded_generator(
    gen: BatchedLoopedKVGenerator,
    tok: Any,
    items: List[Dict[str, Any]],
    arms: List[Tuple[str, int, float]],
    out_dir: Path,
    *,
    ckpt_label: str = "",
    batch_direct: int = 52,
    batch_xhigh: int = 16,
    max_tokens_direct: int = 4096,
    max_tokens_xhigh: int = 20480,
    temperature_xhigh: float = 0.6,
    grade_workers: int = 16,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = collect_hardware_metadata()

    # Pre-tokenize all prompts once
    prompt_ids_all: List[List[int]] = []
    for it in items:
        eff = it["qwen_effort"]
        is_direct = eff == "direct"
        msgs = build_messages(it["prompt"], eff)
        user_only = [m for m in msgs if m["role"] != "system"]
        kw = {"enable_thinking": False} if is_direct else {"enable_thinking": True, "reasoning_effort": eff}
        p_txt = tok.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True, **kw)
        prompt_ids_all.append(tok.encode(p_txt, add_special_tokens=False))

    suites_ordered = sorted({it["suite"] for it in items})
    indices_by_suite: Dict[str, List[int]] = {
        s: [i for i, it in enumerate(items) if it["suite"] == s] for s in suites_ordered
    }

    full_report: Dict[str, Any] = {
        "ckpt": ckpt_label,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hw,
        "arms": {},
    }

    def _gen_batch_oom_safe(sub_prompts: List[List[int]], **gkw: Any) -> List[Any]:
        oom = False
        try:
            return gen.generate_batch(sub_prompts, **gkw)
        except torch.cuda.OutOfMemoryError:
            if len(sub_prompts) <= 1:
                raise
            oom = True
        # IMPORTANT: exit `except` block FIRST so Python frees exception traceback frames holding GPU tensors!
        assert oom
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mid = len(sub_prompts) // 2
        print(
            f"[eval:oom-fallback] Splitting batch {len(sub_prompts)} -> {mid} + {len(sub_prompts) - mid}",
            flush=True,
        )
        left = _gen_batch_oom_safe(sub_prompts[:mid], **gkw)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        right = _gen_batch_oom_safe(sub_prompts[mid:], **gkw)
        return left + right

    for arm_spec in arms:
        if len(arm_spec) == 4:
            arm_name, num_t, cd_omega, cd_ref = arm_spec  # type: ignore[misc]
        else:
            arm_name, num_t, cd_omega = arm_spec  # type: ignore[misc]
            cd_ref = gen.model.loop_cfg.loop_cd_ref
        t0_arm = time.perf_counter()
        raw_results: Dict[int, Tuple[str, int, str, float, int]] = {}
        suite_wall_s: Dict[str, float] = {}

        # Run suite-by-suite so every benchmark gets exact unmixed wall-clock time, tok/s, and $ cost!
        for sname in suites_ordered:
            s_indices = indices_by_suite[sname]
            if not s_indices:
                continue
            t0_suite = time.perf_counter()
            s_direct = [i for i in s_indices if items[i]["qwen_effort"] == "direct"]
            s_xhigh = sorted(
                [i for i in s_indices if items[i]["qwen_effort"] != "direct"],
                key=lambda idx: len(prompt_ids_all[idx]),
            )

            # 1. Greedy Direct batches (`temperature=0.0`, `max_tokens=eff_max_direct`)
            for b0 in range(0, len(s_direct), batch_direct):
                sub_idx = s_direct[b0 : b0 + batch_direct]
                sub_prompts = [prompt_ids_all[i] for i in sub_idx]
                eff_max_d = max(int(items[i].get("max_tokens_suite", max_tokens_direct)) for i in sub_idx)
                print(
                    f"[eval:{arm_name}:{sname}] Direct batch {b0 // batch_direct + 1} "
                    f"({len(sub_idx)} items, T={num_t}, omega={cd_omega}, ref={cd_ref}, max_tok={eff_max_d}, instance={hw['instance_type']})",
                    flush=True,
                )
                tb = time.perf_counter()
                samples = _gen_batch_oom_safe(
                    sub_prompts,
                    num_passes=num_t,
                    loop_cd_omega=cd_omega,
                    loop_cd_ref=cd_ref,
                    max_new_tokens=eff_max_d,
                    temperature=0.0,
                    seed=42,
                )
                b_wall = time.perf_counter() - tb
                for idx_orig, smp in zip(sub_idx, samples):
                    txt = tok.decode(smp.token_ids, skip_special_tokens=False)
                    raw_results[idx_orig] = (txt, len(smp.token_ids), smp.finish_reason, b_wall, len(sub_idx))
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # 2. Thinking (`xhigh`) batches (`temperature=temperature_xhigh`), sorted by prompt length
            for b0 in range(0, len(s_xhigh), batch_xhigh):
                sub_idx = s_xhigh[b0 : b0 + batch_xhigh]
                sub_prompts = [prompt_ids_all[i] for i in sub_idx]
                eff_max_x = max(int(items[i].get("max_tokens_suite", max_tokens_xhigh)) for i in sub_idx)
                print(
                    f"[eval:{arm_name}:{sname}] xhigh batch {b0 // batch_xhigh + 1}/{math.ceil(len(s_xhigh)/max(1,batch_xhigh))} "
                    f"({len(sub_idx)} items, T={num_t}, omega={cd_omega}, ref={cd_ref}, temp={temperature_xhigh}, max_tok={eff_max_x}, instance={hw['instance_type']})",
                    flush=True,
                )
                tb = time.perf_counter()
                samples = _gen_batch_oom_safe(
                    sub_prompts,
                    num_passes=num_t,
                    loop_cd_omega=cd_omega,
                    loop_cd_ref=cd_ref,
                    max_new_tokens=eff_max_x,
                    temperature=temperature_xhigh,
                    top_p=0.95,
                    top_k=20,
                    seed=42 + b0,
                )
                b_wall = time.perf_counter() - tb
                for idx_orig, smp in zip(sub_idx, samples):
                    txt = tok.decode(smp.token_ids, skip_special_tokens=False)
                    raw_results[idx_orig] = (txt, len(smp.token_ids), smp.finish_reason, b_wall, len(sub_idx))
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            suite_wall_s[sname] = time.perf_counter() - t0_suite

        gen_wall = time.perf_counter() - t0_arm
        t0_grade = time.perf_counter()
        tasks = [
            (
                items[i],
                raw_results[i][0],
                len(prompt_ids_all[i]),
                raw_results[i][1],
                raw_results[i][2],
                raw_results[i][3],
                raw_results[i][4],
                hw,
            )
            for i in range(len(items))
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=grade_workers) as ex:
            graded = list(ex.map(_grade_single, tasks))
        grade_wall = time.perf_counter() - t0_grade

        arm_file = out_dir / f"{arm_name}_results.jsonl"
        arm_file.write_text("".join(json.dumps(r) + "\n" for r in graded), encoding="utf-8")

        by_suite: Dict[str, Any] = {}
        tot_arm_prompt_tok = 0
        tot_arm_comp_tok = 0
        for sname in sorted({r["suite"] for r in graded}):
            sub = [r for r in graded if r["suite"] == sname]
            n = len(sub)
            p = sum(1 for r in sub if r["passed"])
            p_stock = sum(1 for r in sub if r.get("stock_t1_passed") is True)
            wins = sum(1 for r in sub if r["passed"] and (r.get("stock_t1_passed") is False))
            losses = sum(1 for r in sub if (not r["passed"]) and (r.get("stock_t1_passed") is True))

            comp_toks = [int(r["completion_tokens"]) for r in sub]
            prompt_toks = [int(r["prompt_tokens"]) for r in sub]
            stock_toks = [int(r["stock_t1_tokens"]) for r in sub if r.get("stock_t1_tokens") is not None]
            s_comp_sum = sum(comp_toks)
            s_prompt_sum = sum(prompt_toks)
            tot_arm_comp_tok += s_comp_sum
            tot_arm_prompt_tok += s_prompt_sum

            sw = max(suite_wall_s.get(sname, 0.0), 1e-6)
            mean_comp = s_comp_sum / max(1, n)
            stock_mean = (sum(stock_toks) / len(stock_toks)) if stock_toks else None
            est_cost = round((sw / 3600.0) * hw["hourly_rate_usd"], 4) if hw["hourly_rate_usd"] > 0 else None

            by_suite[sname] = {
                "instance_type": hw["instance_type"],
                "passed": p,
                "stock_t1_passed": p_stock,
                "total": n,
                "acc": round(p / max(1, n), 4),
                "stock_t1_acc": round(p_stock / max(1, n), 4),
                "delta_pp": round(100.0 * (p - p_stock) / max(1, n), 2),
                "flips_t1_fail_to_loop_pass": wins,
                "flips_t1_pass_to_loop_fail": losses,
                "mcnemar_p": round(mcnemar_exact_pvalue(wins, losses), 5),
                "wall_time_s": round(sw, 2),
                "sec_per_item": round(sw / max(1, n), 2),
                "effective_tok_per_s": round(s_comp_sum / sw, 1),
                "est_cost_usd": est_cost,
                "total_prompt_tokens": s_prompt_sum,
                "total_completion_tokens": s_comp_sum,
                "mean_prompt_tokens": round(s_prompt_sum / max(1, n), 1),
                "mean_tokens": round(mean_comp, 1),
                "mean_completion_tokens": round(mean_comp, 1),
                "median_completion_tokens": round(float(statistics.median(comp_toks)), 1) if comp_toks else 0.0,
                "max_completion_tokens": max(comp_toks) if comp_toks else 0,
                "cap_hits": sum(1 for r in sub if r["finish_reason"] == "length"),
                "stock_t1_mean_tokens": round(stock_mean, 1) if stock_mean is not None else None,
                "mean_token_delta_vs_stock_t1": round(mean_comp - stock_mean, 1) if stock_mean is not None else None,
            }
            if any(r.get("alesha_t2_passed") is not None for r in sub):
                p_al = sum(1 for r in sub if r.get("alesha_t2_passed"))
                w_al = sum(1 for r in sub if r["passed"] and not r.get("alesha_t2_passed"))
                l_al = sum(1 for r in sub if (not r["passed"]) and r.get("alesha_t2_passed"))
                al_toks = [int(r["alesha_t2_tokens"]) for r in sub if r.get("alesha_t2_tokens") is not None]
                al_mean = (sum(al_toks) / len(al_toks)) if al_toks else None
                by_suite[sname].update(
                    {
                        "alesha_t2_passed": p_al,
                        "alesha_t2_acc": round(p_al / max(1, n), 4),
                        "delta_pp_vs_alesha_t2": round(100.0 * (p - p_al) / max(1, n), 2),
                        "flips_alesha_fail_to_ours_pass": w_al,
                        "flips_alesha_pass_to_ours_fail": l_al,
                        "mcnemar_p_vs_alesha_t2": round(mcnemar_exact_pvalue(w_al, l_al), 5),
                        "alesha_t2_mean_tokens": round(al_mean, 1) if al_mean is not None else None,
                        "mean_token_delta_vs_alesha_t2": round(mean_comp - al_mean, 1) if al_mean is not None else None,
                    }
                )

        arm_cost = round((gen_wall / 3600.0) * hw["hourly_rate_usd"], 4) if hw["hourly_rate_usd"] > 0 else None
        full_report["arms"][arm_name] = {
            "instance_type": hw["instance_type"],
            "num_passes": num_t,
            "cd_omega": cd_omega,
            "cd_ref": cd_ref,
            "max_tokens_direct": max_tokens_direct,
            "max_tokens_xhigh": max_tokens_xhigh,
            "gen_wall_s": round(gen_wall, 2),
            "grade_wall_s": round(grade_wall, 2),
            "total_prompt_tokens": tot_arm_prompt_tok,
            "total_completion_tokens": tot_arm_comp_tok,
            "effective_tok_per_s": round(tot_arm_comp_tok / max(gen_wall, 1e-6), 1),
            "est_cost_usd": arm_cost,
            "by_suite": by_suite,
        }
        print(json.dumps({arm_name: full_report["arms"][arm_name]}, indent=2), flush=True)
        (out_dir / "paired_scorecard.json").write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")

    return full_report


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = [json.loads(l) for l in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.suites.strip():
        keep = {s.strip() for s in args.suites.split(",") if s.strip()}
        items = [it for it in items if it["suite"] in keep]
    if args.limit > 0:
        items = items[: args.limit]

    arms = []
    for spec in args.arms.split(","):
        if not spec.strip():
            continue
        parts = spec.strip().split(":")
        if len(parts) == 4:
            name, t_str, om_str, ref_str = parts
            arms.append((name, int(t_str), float(om_str), ref_str))
        else:
            name, t_str, om_str = parts
            arms.append((name, int(t_str), float(om_str)))

    n_gpus = torch.cuda.device_count()
    dev0 = "cuda:0" if n_gpus >= 1 else "cpu"
    dev1 = "cuda:1" if n_gpus >= 2 else dev0

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path)
    pipe_lm = load_qwen4_fp8_pipeline_2gpu(
        args.model_path,
        split_layer=args.split_layer,
        dev0=dev0,
        dev1=dev1,
        ple_device="cpu",
        compute_dtype=torch.bfloat16,
    )
    if args.ckpt:
        loop_model = LoopedQwen4Exp.from_checkpoint(pipe_lm, args.ckpt, verify_sha256=True).eval()
    else:
        loop_cfg = LoopNextConfig(core_start=16, core_end=32, num_passes=3, max_trained_passes=4, mixer_layers=(19, 23, 27, 31))
        loop_model = LoopedQwen4Exp(pipe_lm, loop_cfg).eval()

    gen = BatchedLoopedKVGenerator(loop_model)
    evaluate_on_loaded_generator(
        gen,
        tok,
        items,
        arms,
        out_dir,
        ckpt_label=str(args.ckpt),
        batch_direct=args.batch_direct,
        batch_xhigh=args.batch_xhigh,
        max_tokens_direct=args.max_tokens_direct,
        max_tokens_xhigh=args.max_tokens_xhigh,
        temperature_xhigh=args.temperature_xhigh,
        grade_workers=args.grade_workers,
    )


if __name__ == "__main__":
    main()
