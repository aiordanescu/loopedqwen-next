#!/usr/bin/env python3
"""Finalize Phase 1 Stock `T=1` Hard Scorecard, Merge Wave-1 + Hard-Wave-2 SFT Dataset,
and Build the Stage 2 Depth-Contrastive RLVR Prompt Pool (`rlvr_hard_prompts.jsonl`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "out"


def _normalize_latex_num(expr: str | None) -> float | None:
    """Safely evaluate simple numeric / sqrt / fraction LaTeX answers for equivalence checks."""
    if not expr:
        return None
    s = expr.strip().strip("$")
    s = s.replace("\\left", "").replace("\\right", "").replace(" ", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # Iteratively convert \frac{a}{b} -> ((a)/(b)) and \sqrt{a} -> math.sqrt(a)
    for _ in range(6):
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"math.sqrt(\1)", s)
    s = s.replace("^", "**").replace("\\pi", "math.pi")
    if not re.fullmatch(r"[0-9+\-*/().mathsqrtpi]+", s):
        return None
    try:
        val = float(eval(s, {"__builtins__": {}}, {"math": math}))
        return val if math.isfinite(val) else None
    except Exception:
        return None


def math_equiv(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    p_clean = pred.strip().replace(" ", "").replace("\\dfrac", "\\frac")
    g_clean = gold.strip().replace(" ", "").replace("\\dfrac", "\\frac")
    if p_clean == g_clean:
        return True
    try:
        if int(p_clean) == int(g_clean):
            return True
    except Exception:
        pass
    vp = _normalize_latex_num(pred)
    vg = _normalize_latex_num(gold)
    if vp is not None and vg is not None and abs(vp - vg) <= 1e-7 * max(1.0, abs(vg)):
        return True
    return False


def load_jsonl(p: Path) -> List[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from studio_qwen4_runner import grade_item

    canary_by_id = {r["id"]: r for r in load_jsonl(OUT_DIR / "canary_eval110_results.jsonl")}
    if (OUT_DIR / "canary_missing3_results.jsonl").exists():
        for r in load_jsonl(OUT_DIR / "canary_missing3_results.jsonl"):
            canary_by_id[r["id"]] = r
    canary_prompts = {r["id"]: r for r in load_jsonl(DATA_DIR / "canary_eval110.jsonl")}
    # Re-grade HumanEval+ locally with numpy present in .venv
    for cid, r in canary_by_id.items():
        if r["suite"] == "humaneval_plus_direct_20" and not r["passed"]:
            ok, info = grade_item(canary_prompts[cid], r.get("answer") or "")
            if ok and r.get("mode_ok", True):
                r["passed"] = True
                r["tests_ok"] = True
                r["verify_info"] = info
    canary_res = list(canary_by_id.values())
    hard_res = load_jsonl(OUT_DIR / "hard_eval177_results.jsonl")
    hard_prompts = {r["id"]: r for r in load_jsonl(DATA_DIR / "hard_eval177.jsonl")}

    # Re-check HMMT & AIME math equivalence so radical forms like \sqrt{95/24} vs \sqrt{570}/12 are fair
    regraded_flips = []
    for r in hard_res:
        if r["suite"] in ("hmmt_feb_2025", "aime_2026") and not r["passed"]:
            info = r.get("verify_info") or {}
            if math_equiv(info.get("pred"), info.get("gold")) and r.get("mode_ok", True):
                r["passed"] = True
                r["tests_ok"] = True
                info["equiv_regraded"] = True
                regraded_flips.append((r["id"], info.get("pred"), info.get("gold")))

    # Assemble canonical Stock T=1 Hard Scorecard
    canary_lcb_hard = [
        r for r in canary_res
        if r["suite"] == "lcb_v6_30" and str(canary_prompts[r["id"]].get("difficulty", "")).lower() == "hard"
    ]
    canary_lcb_med_think = [
        r for r in canary_res
        if r["suite"] == "lcb_v6_30" and str(canary_prompts[r["id"]].get("difficulty", "")).lower() == "medium"
    ]
    hard_lcb65 = [r for r in hard_res if r["suite"] == "lcb_v6_hard80"]
    all_lcb_hard80 = canary_lcb_hard + hard_lcb65

    def summarize(rows: List[dict]) -> dict:
        n = len(rows)
        p = sum(1 for r in rows if r["passed"])
        toks = [r.get("completion_tokens", 0) for r in rows]
        caps = sum(1 for r in rows if r.get("finish_reason") == "length")
        return {
            "passed": p,
            "total": n,
            "acc": round(p / max(1, n), 4),
            "mean_completion_tokens": round(sum(toks) / max(1, n), 1),
            "cap_hits": caps,
        }

    scorecard = {
        "model_api": "Qwen/Qwen3.8-Flash (DeepInfra Stock T=1)",
        "regraded_math_equivalences": regraded_flips,
        "primary_hard_suites": {
            "lcb_v6_hard80_xhigh": summarize(all_lcb_hard80),
            "lcb_v6_medium_direct52": summarize([r for r in hard_res if r["suite"] == "lcb_v6_medium_direct52"]),
            "hmmt_feb_2025_xhigh": summarize([r for r in hard_res if r["suite"] == "hmmt_feb_2025"]),
            "aime_2026_xhigh": summarize([r for r in hard_res if r["suite"] == "aime_2026"]),
        },
        "canary_and_guard_suites": {
            "aime_2025_xhigh": summarize([r for r in canary_res if r["suite"] == "aime_2025"]),
            "gpqa_diamond_30_xhigh": summarize([r for r in canary_res if r["suite"] == "gpqa_diamond_30"]),
            "lcb_v6_medium_canary15_xhigh": summarize(canary_lcb_med_think),
            "humaneval_plus_direct20": summarize([r for r in canary_res if r["suite"] == "humaneval_plus_direct_20"]),
        },
    }
    (DATA_DIR / "stock_t1_hard_scorecard.json").write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")

    # Write unified paired benchmark prompt pack (`eval_hard_suite_final.jsonl`) for `eval_vllm_paired.py`:
    #   - 80 LCB v6 Hard (`xhigh`)
    #   - 52 LCB v6 Medium Direct (`direct`)
    #   - 30 HMMT Feb 2025 (`xhigh`)
    #   - 30 AIME 2026 (`xhigh`)
    #   - 30 GPQA Diamond (`xhigh` early-</think> guard)
    stock_by_id = {r["id"]: r for r in (canary_res + hard_res)}
    eval_pack = []
    for r in canary_lcb_hard:
        p = dict(canary_prompts[r["id"]])
        p["suite"] = "lcb_v6_hard80"
        p["stock_t1_passed"] = bool(r["passed"])
        p["stock_t1_tokens"] = r.get("completion_tokens", 0)
        eval_pack.append(p)
    for pid, p in hard_prompts.items():
        p2 = dict(p)
        r = stock_by_id[pid]
        p2["stock_t1_passed"] = bool(r["passed"])
        p2["stock_t1_tokens"] = r.get("completion_tokens", 0)
        eval_pack.append(p2)
    for pid, p in canary_prompts.items():
        if p["suite"] == "gpqa_diamond_30":
            p2 = dict(p)
            r = stock_by_id[pid]
            p2["stock_t1_passed"] = bool(r["passed"])
            p2["stock_t1_tokens"] = r.get("completion_tokens", 0)
            eval_pack.append(p2)
    (DATA_DIR / "eval_hard_suite_final.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in eval_pack), encoding="utf-8"
    )

    # Merge Wave-1 (`296` passes) + Hard-Wave-2 (`73` passes, deduplicated to <=2 distinct answers per problem,
    # and hard recoveries repeated 2x in `sup` so Stage 1 prioritizes multi-step hard reasoning & Direct code!)
    w1_res = load_jsonl(OUT_DIR / "wave1_train334_results.jsonl")
    w2_res = load_jsonl(OUT_DIR / "hard_wave2_train_results.jsonl")
    w1_prompts = {r["id"]: r for r in load_jsonl(DATA_DIR / "wave1_train334.jsonl")}
    w2_prompts = {r["id"]: r for r in load_jsonl(DATA_DIR / "hard_wave2_train.jsonl")}

    w1_passed = [r for r in w1_res if r.get("passed")]
    w2_by_base: Dict[str, List[dict]] = {}
    seen_code_hash = set()
    w2_kept = []
    for r in w2_res:
        if not r.get("passed"):
            continue
        base_id = r["id"].split("__k")[0]
        ans_h = hashlib.sha1((r.get("answer") or "").strip().encode("utf-8")).hexdigest()[:16]
        key = (base_id, ans_h)
        if key in seen_code_hash:
            continue
        seen_code_hash.add(key)
        lst = w2_by_base.setdefault(base_id, [])
        if len(lst) < 2:
            lst.append(r)
            w2_kept.append(r)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-Flash-Next-FP8")
    rng = random.Random(42)

    all_unique = [(r, False) for r in w1_passed] + [(r, True) for r in w2_kept]
    by_eff: Dict[str, List[dict]] = {}
    for r, _is_hard in all_unique:
        by_eff.setdefault(r["qwen_effort"], []).append(r)
    for lst in by_eff.values():
        rng.shuffle(lst)

    val_ids = set()
    for eff, lst in sorted(by_eff.items()):
        take = max(3, round(44 * len(lst) / max(1, len(all_unique))))
        for r in lst[:take]:
            val_ids.add(r["id"])

    out_tok_path = DATA_DIR / "train_wave12_tokenized.jsonl"
    written_sup = 0
    written_val = 0
    tot_tokens = 0
    skipped_len = 0

    with out_tok_path.open("w", encoding="utf-8") as f:
        for r, is_hard in all_unique:
            effort = r["qwen_effort"]
            is_direct = effort == "direct"
            user_only = [m for m in r["messages"] if m["role"] != "system"]
            tmpl_kw = (
                {"enable_thinking": False}
                if is_direct
                else {"enable_thinking": True, "reasoning_effort": effort}
            )
            prompt_text = tok.apply_chat_template(
                user_only, tokenize=False, add_generation_prompt=True, **tmpl_kw
            )
            if is_direct:
                full_text = prompt_text + r["answer"] + "<|im_end|>\n"
                assistant_hdr = "<|im_start|>assistant\n"
                hdr_pos = prompt_text.rfind(assistant_hdr)
                sup_prefix = prompt_text[: hdr_pos + len(assistant_hdr)]
            else:
                full_text = prompt_text + r["reasoning"] + "\n</think>\n\n" + r["answer"] + "<|im_end|>\n"
                sup_prefix = prompt_text

            full_ids = tok.encode(full_text, add_special_tokens=False)
            prompt_ids = tok.encode(sup_prefix, add_special_tokens=False)
            if len(full_ids) > 24576:
                skipped_len += 1
                continue

            bkt = "val" if r["id"] in val_ids else "sup"
            repeats = 2 if (is_hard and bkt == "sup") else 1
            for rep in range(repeats):
                row_id = r["id"] if rep == 0 else f"{r['id']}__up2"
                rec = {
                    "row_id": row_id,
                    "bucket": bkt,
                    "effort": effort,
                    "suite": r.get("suite"),
                    "is_hard_mined": is_hard,
                    "prompt_len": len(prompt_ids),
                    "seq_len": len(full_ids),
                    "input_ids": full_ids,
                }
                f.write(json.dumps(rec) + "\n")
                tot_tokens += len(full_ids)
                if bkt == "val":
                    written_val += 1
                else:
                    written_sup += 1

    # Also build Stage 2 RLVR hard prompt pack (`rlvr_hard_prompts.jsonl`):
    # Every prompt from Wave-1/Wave-2 where Stock T=1 failed at least once (frontier 0%..67% pass rate)!
    w2_pass_counts: Dict[str, List[bool]] = {}
    for r in w2_res:
        base_id = r["id"].split("__k")[0]
        w2_pass_counts.setdefault(base_id, []).append(bool(r.get("passed")))

    rlvr_prompts = []
    seen_rlvr = set()
    for r in w1_res:
        if not r.get("passed") and r["id"] in w1_prompts:
            p = dict(w1_prompts[r["id"]])
            hist = [False] + w2_pass_counts.get(r["id"], [])
            p["stock_pass_rate"] = round(sum(hist) / len(hist), 3)
            rlvr_prompts.append(p)
            seen_rlvr.add(r["id"])
    for pid, p in w2_prompts.items():
        base_id = pid.split("__k")[0]
        if base_id in seen_rlvr:
            continue
        seen_rlvr.add(base_id)
        p2 = dict(p)
        p2["id"] = base_id
        hist = w2_pass_counts.get(base_id, [])
        p2["stock_pass_rate"] = round(sum(hist) / max(1, len(hist)), 3)
        rlvr_prompts.append(p2)

    (DATA_DIR / "rlvr_hard_prompts.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in rlvr_prompts), encoding="utf-8"
    )

    merge_summary = {
        "wave1_verified": len(w1_passed),
        "wave2_verified_dedup": len(w2_kept),
        "unique_problems_recovered_in_wave2": len(w2_by_base),
        "written_sup_rows": written_sup,
        "written_val_rows": written_val,
        "skipped_over_24k": skipped_len,
        "total_tokenized_tokens": tot_tokens,
        "eval_hard_suite_final_count": len(eval_pack),
        "rlvr_frontier_prompts_count": len(rlvr_prompts),
    }
    (DATA_DIR / "train_wave12_tokenized.summary.json").write_text(
        json.dumps(merge_summary, indent=2) + "\n", encoding="utf-8"
    )
    print("=== SCORECARD ===")
    print(json.dumps(scorecard, indent=2))
    print("=== MERGE SUMMARY ===")
    print(json.dumps(merge_summary, indent=2))


if __name__ == "__main__":
    main()
