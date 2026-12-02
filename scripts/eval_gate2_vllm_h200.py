#!/usr/bin/env python3
"""Exact-Match `24k` Gate-2 Greedy Evaluator on `1x H200` (`vLLM 0.34+` FP8, `430+ tok/s`).

Matches `alesha-pro/Looped-Qwen3.8-Flash-Next` `SCOREBOARD.md` & `Gate-2` engine 100%:
  - `vLLM` FP8 (`Qwen/Qwen3.8-Flash-Next-FP8`, `LoopedQwen4ExpForCausalLM`, `51.2B` PLE in pinned host RAM)
  - 100% Greedy (`temperature = 0.0`) across all suites
  - `max_tokens = 24,576` on `<think>` Gate-2 suites (`lcb_v6_gate2_40`, `gpqa_diamond_gate2_50`, `aime_2025`)
  - Runs each `(T, omega, ref)` arm in an isolated subprocess so CUDA memory & CUDA Graphs reset cleanly,
    saving `*_results.jsonl` and `paired_scorecard.json` incrementally after every single suite!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval_vllm_paired import (  # noqa: E402
    _grade_single,
    collect_hardware_metadata,
    mcnemar_exact_pvalue,
)
from studio_qwen4_runner import build_messages  # noqa: E402


def _summarize_suite(sub: List[Dict[str, Any]], sw: float, hw: Dict[str, Any]) -> Dict[str, Any]:
    n = len(sub)
    p = sum(1 for r in sub if r["passed"])
    p_stock = sum(1 for r in sub if r.get("stock_t1_passed"))
    wins = sum(1 for r in sub if r["passed"] and not r.get("stock_t1_passed"))
    losses = sum(1 for r in sub if (not r["passed"]) and r.get("stock_t1_passed"))

    comp_toks = [int(r["completion_tokens"]) for r in sub]
    prompt_toks = [int(r["prompt_tokens"]) for r in sub]
    stock_toks = [int(r["stock_t1_tokens"]) for r in sub if r.get("stock_t1_tokens") is not None]
    s_comp_sum = sum(comp_toks)
    s_prompt_sum = sum(prompt_toks)
    sw_eff = max(sw, 1e-6)
    mean_comp = s_comp_sum / max(1, n)
    stock_mean = (sum(stock_toks) / len(stock_toks)) if stock_toks else None
    est_cost = round((sw_eff / 3600.0) * hw["hourly_rate_usd"], 4) if hw["hourly_rate_usd"] > 0 else None

    entry: Dict[str, Any] = {
        "instance_type": hw["instance_type"],
        "engine": "vllm_fp8_cudagraph",
        "passed": p,
        "stock_t1_passed": p_stock,
        "total": n,
        "acc": round(p / max(1, n), 4),
        "stock_t1_acc": round(p_stock / max(1, n), 4),
        "delta_pp": round(100.0 * (p - p_stock) / max(1, n), 2),
        "flips_t1_fail_to_loop_pass": wins,
        "flips_t1_pass_to_loop_fail": losses,
        "mcnemar_p": round(mcnemar_exact_pvalue(wins, losses), 5),
        "wall_time_s": round(sw_eff, 2),
        "sec_per_item": round(sw_eff / max(1, n), 2),
        "effective_tok_per_s": round(s_comp_sum / sw_eff, 1),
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
        entry.update(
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
    return entry


def run_worker_arm(
    model_path: str,
    ckpt_path: str,
    eval_jsonl: str,
    out_dir: Path,
    arm_name: str,
    num_passes: int,
    cd_omega: float,
    cd_ref: str,
    suites_csv: str,
    max_tokens_xhigh: int = 24576,
    max_tokens_direct: int = 2048,
    max_num_seqs: int = 56,
) -> None:
    import inspect
    from transformers import AutoTokenizer
    from vllm import LLM, ModelRegistry, SamplingParams
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    archs = ModelRegistry.get_supported_archs()
    if "LoopedQwen4ExpForCausalLM" not in archs:
        raise RuntimeError(f"LoopedQwen4ExpForCausalLM not registered in vLLM! Supported={list(archs)[:12]}")

    # Query VRAM via nvidia-smi BEFORE LLM() so parent process never initializes CUDA before spawn!
    vram_gib = 140.0
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True
        ).strip()
        vram_gib = float(smi.splitlines()[0].strip()) / 1024.0
    except Exception:
        pass

    eff_max_seqs = 16 if num_passes >= 3 else min(max_num_seqs, 24)
    max_model_len = max(max_tokens_xhigh + 2048, 26624)

    print(
        f"[vllm-gate2:{arm_name}] Loading {model_path} + {ckpt_path} "
        f"(T={num_passes}, omega={cd_omega}, ref={cd_ref}, VRAM={vram_gib:.1f}GiB, max_len={max_model_len}, seqs={eff_max_seqs})",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(model_path)
    llm_kw: Dict[str, Any] = {
        "model": model_path,
        "hf_overrides": {"architectures": ["LoopedQwen4ExpForCausalLM"]},
        "max_model_len": max_model_len,
        "gpu_memory_utilization": 0.965,
        "max_num_seqs": eff_max_seqs,
        "max_num_batched_tokens": 4096,
        "enable_prefix_caching": True,
    }
    if vram_gib < 178.0:
        try:
            from vllm.engine.arg_utils import EngineArgs

            if "engram_config" in inspect.signature(EngineArgs.__init__).parameters:
                llm_kw["engram_config"] = {"cpu_offload": True}
                print("[vllm-gate2] Enabled engram_config={'cpu_offload': True} for 51.2B PLE host RAM offload", flush=True)
        except Exception:
            pass
    llm = LLM(**llm_kw)
    hw = collect_hardware_metadata()

    # Immediate 2-second 4-prompt smoke check
    p_smoke = tok.apply_chat_template(
        [{"role": "user", "content": "Write `def add(a, b): return a + b` in a python block."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    s_outs = llm.generate([p_smoke] * 4, SamplingParams(temperature=0.0, max_tokens=64))
    assert "def add" in s_outs[0].outputs[0].text, f"Smoke failed: {s_outs[0].outputs[0].text!r}"
    print(f"[vllm-smoke:{arm_name}] OK: {s_outs[0].outputs[0].text[:80]!r}", flush=True)

    all_items = [json.loads(ln) for ln in Path(eval_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    wanted = [s.strip() for s in suites_csv.split(",") if s.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    sc_path = out_dir / "paired_scorecard.json"
    if sc_path.exists():
        report = json.loads(sc_path.read_text(encoding="utf-8"))
    else:
        report = {
            "ckpt": Path(ckpt_path).name,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "hardware": hw,
            "arms": {},
        }
    arm_entry = report["arms"].setdefault(
        arm_name,
        {
            "instance_type": hw["instance_type"],
            "engine": "vllm_fp8_cudagraph",
            "num_passes": num_passes,
            "cd_omega": cd_omega,
            "cd_ref": cd_ref,
            "max_tokens_direct": max_tokens_direct,
            "max_tokens_xhigh": max_tokens_xhigh,
            "by_suite": {},
        },
    )

    all_graded_arm: List[Dict[str, Any]] = []
    tot_wall = 0.0
    for sname in wanted:
        s_items = [it for it in all_items if it["suite"] == sname]
        if not s_items:
            continue
        suite_jsonl = out_dir / f"{arm_name}_{sname}_results.jsonl"
        if suite_jsonl.exists() and sname in arm_entry["by_suite"]:
            prev_rows = [json.loads(ln) for ln in suite_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(prev_rows) == len(s_items):
                print(f"[vllm-skip:{arm_name}:{sname}] Already complete ({len(prev_rows)} items)", flush=True)
                all_graded_arm.extend(prev_rows)
                continue

        prompts_txt: List[str] = []
        prompt_lens: List[int] = []
        sp_list: List[SamplingParams] = []
        for it in s_items:
            eff = it["qwen_effort"]
            is_direct = eff == "direct"
            msgs = [m for m in build_messages(it["prompt"], eff) if m["role"] != "system"]
            kw = {"enable_thinking": False} if is_direct else {"enable_thinking": True, "reasoning_effort": eff}
            ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
            pids = tok.encode(ptxt, add_special_tokens=False)
            prompts_txt.append(ptxt)
            prompt_lens.append(len(pids))
            cap = int(it.get("max_tokens_suite", max_tokens_direct if is_direct else max_tokens_xhigh))
            sp_list.append(SamplingParams(temperature=0.0, max_tokens=cap))

        print(
            f"[vllm-run:{arm_name}:{sname}] Generating {len(s_items)} items (T={num_passes}, omega={cd_omega}, greedy)...",
            flush=True,
        )
        t0_s = time.perf_counter()
        outputs = llm.generate(prompts_txt, sp_list)
        sw = time.perf_counter() - t0_s
        tot_wall += sw

        tasks = []
        for it, plen, req_out in zip(s_items, prompt_lens, outputs):
            o0 = req_out.outputs[0]
            fin = str(o0.finish_reason or "stop")
            raw_txt = o0.text
            # Re-attach `<think>` prefix if `apply_chat_template` put `<think>\n` inside the prompt!
            if it["qwen_effort"] != "direct" and "</think>" in raw_txt and not raw_txt.lstrip().startswith("<think>"):
                raw_txt = "<think>\n" + raw_txt
            tasks.append((it, raw_txt, plen, len(o0.token_ids), fin, sw, len(s_items), hw))

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            graded_s = list(ex.map(_grade_single, tasks))

        suite_jsonl.write_text("".join(json.dumps(r) + "\n" for r in graded_s), encoding="utf-8")
        all_graded_arm.extend(graded_s)
        s_sum = _summarize_suite(graded_s, sw, hw)
        arm_entry["by_suite"][sname] = s_sum
        print(json.dumps({f"{arm_name}:{sname}": s_sum}, indent=2), flush=True)
        sc_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    (out_dir / f"{arm_name}_results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in all_graded_arm), encoding="utf-8"
    )
    tot_comp = sum(int(r["completion_tokens"]) for r in all_graded_arm)
    arm_entry["gen_wall_s"] = round(tot_wall, 2)
    arm_entry["total_completion_tokens"] = tot_comp
    arm_entry["effective_tok_per_s"] = round(tot_comp / max(tot_wall, 1e-6), 1)
    sc_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="H200 vLLM 0.34+ Gate-2 24k Greedy Evaluator")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-jsonl", default=str(ROOT / "data/eval_gate2_24k_aligned.jsonl"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--arm-name", default="t2")
    ap.add_argument("--num-passes", type=int, default=2)
    ap.add_argument("--cd-omega", type=float, default=0.0)
    ap.add_argument("--cd-ref", default="prev")
    ap.add_argument("--suites", default="humaneval_plus_direct,lcb_v6_gate2_40,gpqa_diamond_gate2_50,aime_2025")
    ap.add_argument("--max-tokens-xhigh", type=int, default=24576)
    ap.add_argument("--max-tokens-direct", type=int, default=2048)
    args = ap.parse_args()

    if args.worker:
        run_worker_arm(
            model_path=args.model_path,
            ckpt_path=args.ckpt,
            eval_jsonl=args.eval_jsonl,
            out_dir=Path(args.out_dir),
            arm_name=args.arm_name,
            num_passes=args.num_passes,
            cd_omega=args.cd_omega,
            cd_ref=args.cd_ref,
            suites_csv=args.suites,
            max_tokens_xhigh=args.max_tokens_xhigh,
            max_tokens_direct=args.max_tokens_direct,
        )
        return

    deadline_epoch = None
    for jp in (Path("/workspace/JOB.json"), Path("/workspace/gate2_job/JOB.json")):
        if jp.exists():
            try:
                jm = json.loads(jp.read_text(encoding="utf-8"))
                if "started_at" in jm and "cap_min" in jm:
                    deadline_epoch = float(jm["started_at"]) + (float(jm["cap_min"]) - 5.0) * 60.0
                    break
            except Exception:
                pass

    # Parent orchestrator: run1 = T=2 (omega=0.0) across all 4 Gate-2 suites, run2 = T=3 (omega=0.15, ref=prev) on LCB-40!
    schedule_arms: List[Tuple[str, int, float, str, str]] = [
        ("t2", 2, 0.0, "prev", "humaneval_plus_direct,lcb_v6_gate2_40,gpqa_diamond_gate2_50,aime_2025"),
        ("t3_cd15", 3, 0.15, "prev", "lcb_v6_gate2_40"),
    ]
    for arm_name, n_p, om, ref, s_csv in schedule_arms:
        if arm_name != "t2" and deadline_epoch is not None:
            rem_m = (deadline_epoch - time.time()) / 60.0
            if rem_m < 18.0:
                print(f"[orchestrator] Remaining {rem_m:.1f}m < 18m; stopping cleanly after primary t2 Gate-2!", flush=True)
                break
        env = dict(os.environ)
        env["VLLM_LOOPED_CKPT"] = str(Path(args.ckpt).resolve())
        env["VLLM_LOOPED_NUM_PASSES"] = str(n_p)
        env["VLLM_LOOPED_CD_OMEGA"] = str(om)
        env["VLLM_LOOPED_CD_REF"] = str(ref)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--model-path",
            args.model_path,
            "--ckpt",
            args.ckpt,
            "--eval-jsonl",
            args.eval_jsonl,
            "--out-dir",
            args.out_dir,
            "--arm-name",
            arm_name,
            "--num-passes",
            str(n_p),
            "--cd-omega",
            str(om),
            "--cd-ref",
            str(ref),
            "--suites",
            s_csv,
            "--max-tokens-xhigh",
            str(args.max_tokens_xhigh),
            "--max-tokens-direct",
            str(args.max_tokens_direct),
        ]
        print(f"[orchestrator] Launching vLLM worker arm={arm_name} (T={n_p}, omega={om}, suites={s_csv})", flush=True)
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
