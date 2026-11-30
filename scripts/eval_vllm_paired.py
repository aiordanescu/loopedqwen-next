#!/usr/bin/env python3
"""Paired Multi-Depth Benchmark Evaluator (`vllm_looped_qwen4_exp` on `2x H200` `TP=2`).

Evaluates `eval_hard_suite_final.jsonl` (`LCB v6 Hard80`, `LCB v6 Medium Direct52`,
`HMMT Feb 2025`, `AIME 2026`, and `GPQA Diamond 30` early-`</think>` guard) across
paired depth arms (`T=2`, `T=3`, `T=3 + LoopCD (omega=0.15)`) using `<5 ms` in-place
adapter reloads (`reload_loop_adapter_inplace`) without restarting `vLLM`, and computes
paired McNemar exact p-values & problem-level flip tables against Stock `T=1`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from finalize_phase1_and_merge import math_equiv  # noqa: E402
from studio_qwen4_runner import build_messages, grade_item  # noqa: E402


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


def _grade_single(args: Tuple[Dict[str, Any], str, int, str]) -> Dict[str, Any]:
    item, gen_text, n_tok, finish_reason = args
    is_direct = item["qwen_effort"] == "direct"
    reasoning, answer, mode_ok = parse_think_and_answer(gen_text, is_direct=is_direct)
    ok, info = grade_item(item, answer)
    if not ok and item["verify_type"] in ("hmmt", "aime"):
        if math_equiv(info.get("pred"), info.get("gold")):
            ok = True
            info["equiv_regraded"] = True
    passed = bool(ok and mode_ok)
    return {
        "id": item["id"],
        "suite": item["suite"],
        "qwen_effort": item["qwen_effort"],
        "stock_t1_passed": item.get("stock_t1_passed"),
        "passed": passed,
        "tests_ok": ok,
        "mode_ok": mode_ok,
        "completion_tokens": n_tok,
        "finish_reason": finish_reason,
        "verify_info": info,
        "reasoning_chars": len(reasoning),
        "answer": answer,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Paired vLLM Multi-Depth Evaluator for Looped Qwen3.8-Flash-Next")
    ap.add_argument("--model-path", required=True, help="Local Qwen3.8-Flash-Next-FP8 directory")
    ap.add_argument("--ckpt", required=True, help="Looped adapter .safetensors checkpoint")
    ap.add_argument("--eval-jsonl", required=True, help="eval_hard_suite_final.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--suites", default="", help="Optional comma-separated filter (e.g. lcb_v6_medium_direct52,lcb_v6_hard80)")
    ap.add_argument("--arms", default="t2:2:0.0,t3:3:0.0,t3_cd15:3:0.15", help="Comma-separated name:num_passes:cd_omega")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=34816)
    ap.add_argument("--grade-workers", type=int, default=16)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = [json.loads(l) for l in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.suites.strip():
        keep = {s.strip() for s in args.suites.split(",") if s.strip()}
        items = [it for it in items if it["suite"] in keep]

    arms = []
    for spec in args.arms.split(","):
        if not spec.strip():
            continue
        name, t_str, om_str = spec.strip().split(":")
        arms.append((name, int(t_str), float(om_str)))

    max_t = max(t for _, t, _ in arms)
    os.environ["VLLM_LOOPED_CKPT"] = str(args.ckpt)
    os.environ["VLLM_LOOPED_NUM_PASSES"] = str(max_t)
    os.environ["VLLM_LOOPED_CD_OMEGA"] = str(arms[0][2])

    import vllm_looped_qwen4_exp

    vllm_looped_qwen4_exp.register()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model_path)
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.90,
        trust_remote_code=False,
    )

    prompts_rendered = []
    sampling_params = []
    for it in items:
        eff = it["qwen_effort"]
        is_direct = eff == "direct"
        msgs = build_messages(it["prompt"], eff)
        user_only = [m for m in msgs if m["role"] != "system"]
        kw = {"enable_thinking": False} if is_direct else {"enable_thinking": True, "reasoning_effort": eff}
        p_txt = tok.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True, **kw)
        prompts_rendered.append(p_txt)
        if is_direct:
            sampling_params.append(SamplingParams(temperature=0.0, max_tokens=4096, seed=int(it.get("seed", 42))))
        else:
            sampling_params.append(
                SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=32768, seed=int(it.get("seed", 42)))
            )

    full_report: Dict[str, Any] = {"ckpt": str(args.ckpt), "arms": {}}
    ckpt_abs = str(Path(args.ckpt).resolve())

    for arm_name, num_t, cd_omega in arms:
        t0 = time.perf_counter()
        llm.collective_rpc(
            "run_model_method",
            args=("reload_loop_adapter_inplace", ckpt_abs, num_t, cd_omega),
        )
        outputs = llm.generate(prompts_rendered, sampling_params, use_tqdm=True)
        gen_wall = time.perf_counter() - t0

        tasks = [
            (it, out.outputs[0].text, len(out.outputs[0].token_ids), str(out.outputs[0].finish_reason))
            for it, out in zip(items, outputs)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.grade_workers) as ex:
            graded = list(ex.map(_grade_single, tasks))

        arm_file = out_dir / f"{arm_name}_results.jsonl"
        arm_file.write_text("".join(json.dumps(r) + "\n" for r in graded), encoding="utf-8")

        by_suite: Dict[str, Any] = {}
        for sname in sorted({r["suite"] for r in graded}):
            sub = [r for r in graded if r["suite"] == sname]
            n = len(sub)
            p = sum(1 for r in sub if r["passed"])
            p_stock = sum(1 for r in sub if r.get("stock_t1_passed"))
            wins = sum(1 for r in sub if r["passed"] and not r.get("stock_t1_passed"))
            losses = sum(1 for r in sub if (not r["passed"]) and r.get("stock_t1_passed"))
            by_suite[sname] = {
                "passed": p,
                "stock_t1_passed": p_stock,
                "total": n,
                "acc": round(p / max(1, n), 4),
                "stock_t1_acc": round(p_stock / max(1, n), 4),
                "delta_pp": round(100.0 * (p - p_stock) / max(1, n), 2),
                "flips_t1_fail_to_loop_pass": wins,
                "flips_t1_pass_to_loop_fail": losses,
                "mcnemar_p": round(mcnemar_exact_pvalue(wins, losses), 5),
                "mean_tokens": round(sum(r["completion_tokens"] for r in sub) / max(1, n), 1),
            }

        full_report["arms"][arm_name] = {
            "num_passes": num_t,
            "cd_omega": cd_omega,
            "gen_wall_s": round(gen_wall, 1),
            "by_suite": by_suite,
        }
        print(json.dumps({arm_name: full_report["arms"][arm_name]}, indent=2), flush=True)

    (out_dir / "paired_scorecard.json").write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
