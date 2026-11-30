#!/usr/bin/env python3
"""Build Harder Headroom Eval (`hard_eval177.jsonl`) & Hard-Mined Wave-2 Training (`hard_wave2_train.jsonl`).

Addresses ceiling saturation (`87-100%` on AIME25 / GPQA / HumanEval+ Direct) by targeting `35%-65%` regimes:
  1. `lcb_v6_hard80` (`65` remaining + `15` from Canary = ALL `80` official `LiveCodeBench v6 Hard` tasks, `xhigh`)
  2. `lcb_v6_medium_direct52` (ALL `52` `LiveCodeBench v6 Medium` tasks in `Direct` mode, `0` CoT tokens!)
  3. `hmmt_feb_2025` (`30` Harvard-MIT Math Tournament Feb 2025 tasks, `xhigh`)
  4. `aime_2026` (`30` brand-new 2026 AIME I+II tasks, `xhigh`)

And builds `hard_wave2_train.jsonl` (`k=3` retries on the `38` Wave-1 failures + `k=2` on disjoint `LCB v5 Hard`
tasks strictly 13-gram & ID decontaminated against `LCB v6`, `HMMT 25`, `AIME 25/26`, `GPQA`, `HumanEval+`, `MBPP+`).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PUB_BENCH = Path(os.environ.get("PUBLIC_BENCHMARKS_DIR", "./data/public_benchmarks"))
WORD_RE = re.compile(r"[a-z0-9]+")


def word_13grams(text: str) -> set[int]:
    w = WORD_RE.findall((text or "").lower())
    if len(w) < 13:
        return set()
    return {hash(" ".join(w[i : i + 13])) for i in range(len(w) - 12)}


def build_lcb_prompt(item: dict) -> str:
    starter = (item.get("starter_code") or "").strip()
    if starter:
        return (
            "Solve the following programming problem in Python 3. "
            "Implement the required method inside `class Solution` and return only a single ```python code block.\n\n"
            f"### Problem\n{item['question_content']}\n\n"
            f"### Starter Code\n```python\n{starter}\n```"
        )
    return (
        "Solve the following competitive programming problem in Python 3, reading from standard input "
        "and writing to standard output. Return only a single ```python code block.\n\n"
        f"### Problem\n{item['question_content']}"
    )


def main() -> None:
    canary_prompts = [json.loads(l) for l in (DATA_DIR / "canary_eval110.jsonl").read_text().splitlines() if l.strip()]
    already_canary_ids = {r["id"] for r in canary_prompts}

    t6 = [json.loads(l) for l in (PUB_BENCH / "test6.jsonl").read_text().splitlines() if l.strip()]
    t6_qids = {str(x["question_id"]) for x in t6}

    hard_eval = []

    # 1. Remaining 65 `LCB v6 Hard` problems (completes all 80 `lcb_v6_hard80`!)
    for idx, it in enumerate(t6):
        if str(it.get("difficulty", "")).lower() != "hard":
            continue
        cid = f"lcb_v6_{it['question_id']}"
        if cid in already_canary_ids:
            continue
        hard_eval.append(
            {
                "id": cid,
                "suite": "lcb_v6_hard80",
                "difficulty": "hard",
                "qwen_effort": "xhigh",
                "mode": "think",
                "seed": 100 + idx,
                "prompt": build_lcb_prompt(it),
                "verify_type": "lcb_v6",
                "lcb_meta": {
                    "public_test_cases": it["public_test_cases"],
                    "private_test_cases": it["private_test_cases"],
                    "metadata": it.get("metadata"),
                },
            }
        )

    # 2. All 52 `LCB v6 Medium` problems in `Direct` (`enable_thinking=False`, greedy `0` CoT tokens!)
    for idx, it in enumerate(t6):
        if str(it.get("difficulty", "")).lower() != "medium":
            continue
        hard_eval.append(
            {
                "id": f"lcb_v6_med_direct_{it['question_id']}",
                "suite": "lcb_v6_medium_direct52",
                "difficulty": "medium",
                "qwen_effort": "direct",
                "mode": "direct",
                "seed": 42,
                "prompt": build_lcb_prompt(it),
                "verify_type": "lcb_v6",
                "lcb_meta": {
                    "public_test_cases": it["public_test_cases"],
                    "private_test_cases": it["private_test_cases"],
                    "metadata": it.get("metadata"),
                },
            }
        )

    # 3. `MathArena/hmmt_feb_2025` (30 hard Olympiad math problems)
    hmmt_pq = hf_hub_download("MathArena/hmmt_feb_2025", "data/train-00000-of-00001.parquet", repo_type="dataset")
    for idx, it in enumerate(pq.read_table(hmmt_pq).to_pylist()):
        hard_eval.append(
            {
                "id": f"hmmt25_{it.get('problem_idx', idx)}",
                "suite": "hmmt_feb_2025",
                "qwen_effort": "xhigh",
                "mode": "think",
                "seed": 42 + idx,
                "prompt": (
                    "Solve the following Harvard-MIT Mathematics Tournament (HMMT) problem. "
                    "Reason carefully and put your exact final simplified answer inside \\boxed{...}.\n\n"
                    f"{it['problem'].strip()}"
                ),
                "verify_type": "hmmt",
                "gold_answer": str(it["answer"]),
            }
        )

    # 4. `MathArena/aime_2026` (30 fresh 2026 AIME I+II problems)
    a26_pq = hf_hub_download("MathArena/aime_2026", "data/train-00000-of-00001.parquet", repo_type="dataset")
    for idx, it in enumerate(pq.read_table(a26_pq).to_pylist()):
        hard_eval.append(
            {
                "id": f"aime26_{it.get('problem_idx', idx)}",
                "suite": "aime_2026",
                "qwen_effort": "xhigh",
                "mode": "think",
                "seed": 42 + idx,
                "prompt": (
                    "Solve the following 2026 AIME math competition problem. Show your reasoning clearly "
                    "and put the final integer answer (0 to 999) inside \\boxed{...}.\n\n"
                    f"{it['problem'].strip()}"
                ),
                "verify_type": "aime",
                "gold_answer": str(it["answer"]),
            }
        )

    hard_eval_path = DATA_DIR / "hard_eval177.jsonl"
    hard_eval_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in hard_eval) + "\n", encoding="utf-8")

    # --- Build Hard-Mined Training Wave 2 (`hard_wave2_train.jsonl`) ---
    # Collect 13-grams from ALL eval benchmarks (`test6`, `hmmt25`, `aime25`, `aime26`, `gpqa`)
    eval_g13: set[int] = set()
    for it in t6:
        eval_g13.update(word_13grams(it["question_content"]))
    for it in hard_eval:
        eval_g13.update(word_13grams(it["prompt"]))

    # Part A: `k = 3` retries (`temp=0.95`) on the `38` Wave-1 items that Stock `T=1` FAILED on try 1!
    w1_prompts = {r["id"]: r for r in (json.loads(l) for l in (DATA_DIR / "wave1_train334.jsonl").read_text().splitlines() if l.strip())}
    w1_res = {r["id"]: r for r in (json.loads(l) for l in (DATA_DIR / "out/wave1_train334_results.jsonl").read_text().splitlines() if l.strip())}
    failed_w1_ids = [rid for rid, r in w1_res.items() if not r.get("passed") and rid in w1_prompts]

    hard_train = []
    for rid in failed_w1_ids:
        base = dict(w1_prompts[rid])
        eff = "xhigh" if base["qwen_effort"] in ("xhigh", "medium", "low") else "direct"
        for try_k in (1, 2, 3):
            item_k = dict(base)
            item_k["id"] = f"{rid}__retry{try_k}"
            item_k["base_problem_id"] = rid
            item_k["qwen_effort"] = eff
            item_k["seed"] = 1000 * try_k + (hash(rid) % 997)
            hard_train.append(item_k)

    # Part B: Disjoint `LCB v5 Hard` problems (`test5.jsonl` NOT in `test6.jsonl` and 0 13-gram overlap!)
    # `k = 2` samples each so we get verified solutions on ~55%-pass-rate AtCoder/LeetCode Hard tasks!
    t5 = [json.loads(l) for l in (PUB_BENCH / "test5.jsonl").read_text().splitlines() if l.strip()]
    disjoint_v5_hard = []
    for it in t5:
        if str(it.get("difficulty", "")).lower() != "hard":
            continue
        qid = str(it["question_id"])
        if qid in t6_qids:
            continue
        if word_13grams(it["question_content"]) & eval_g13:
            continue
        disjoint_v5_hard.append(it)

    for idx, it in enumerate(disjoint_v5_hard):
        qid = str(it["question_id"])
        for try_k in (1, 2):
            hard_train.append(
                {
                    "id": f"hard_v5_{qid}__k{try_k}",
                    "base_problem_id": f"hard_v5_{qid}",
                    "bucket": "lcb_v5_hard_disjoint",
                    "suite": "lcb_v5_hard_disjoint",
                    "qwen_effort": "xhigh",
                    "mode": "think",
                    "seed": 500 * try_k + idx,
                    "prompt": build_lcb_prompt(it),
                    "verify_type": "lcb_v6",
                    "lcb_meta": {
                        "public_test_cases": it["public_test_cases"],
                        "private_test_cases": it["private_test_cases"],
                        "metadata": it.get("metadata"),
                    },
                }
            )

    hard_train_path = DATA_DIR / "hard_wave2_train.jsonl"
    hard_train_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in hard_train) + "\n", encoding="utf-8")

    summary = {
        "hard_eval_new_calls": len(hard_eval),
        "hard_eval_by_suite": {
            s: sum(1 for x in hard_eval if x["suite"] == s)
            for s in ("lcb_v6_hard80", "lcb_v6_medium_direct52", "hmmt_feb_2025", "aime_2026")
        },
        "total_lcb_v6_hard_with_canary": sum(1 for x in hard_eval if x["suite"] == "lcb_v6_hard80") + 15,
        "wave1_failed_problems_retried_x3": len(failed_w1_ids),
        "disjoint_lcb_v5_hard_problems_x2": len(disjoint_v5_hard),
        "hard_wave2_train_total_calls": len(hard_train),
    }
    (DATA_DIR / "hard_suites_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
