#!/usr/bin/env python3
"""Build Fast-Signal Phase 1 JSONL suites on `./data`:

  1. `smoke4.jsonl`        — 4-prompt live DeepInfra smoke test (`xhigh`, `medium`, `low`, `direct`)
  2. `canary_eval110.jsonl`— 110-item paired Stock `T=1` Canary Scorecard:
                             * 30 LiveCodeBench v6 (15 Medium + 15 Hard, official `xhigh`)
                             * 30 AIME 2025 (full 30 problems, official `xhigh`)
                             * 30 GPQA Diamond (stratified 30 problems, official `xhigh` — early-`</think>` canary!)
                             * 20 HumanEval+ Direct (`enable_thinking=False`, greedy — Direct-mode canary!)
  3. `wave1_train334.jsonl`— 334 already-decontaminated (`6.89M` 13-grams excluded) unit-tested prompts
                             from `prompts_r5.jsonl`, mapped to `qwen4_exp`'s
                             exact supported `reasoning_effort` tiers (`xhigh`, `medium`, `low`, `direct`).
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pyarrow.parquet as pq

OUT_DIR = Path(__file__).resolve().parents[1] / "data"
R5_PROMPTS = Path(os.environ.get("R5_PROMPTS_JSONL", "./data/prompts_r5.jsonl"))
PUB_BENCH = Path(os.environ.get("PUBLIC_BENCHMARKS_DIR", "./data/public_benchmarks"))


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


def build_aime_prompt(item: dict) -> str:
    return (
        "Solve the following AIME math competition problem. Show your reasoning clearly "
        "and put the final integer answer (0 to 999) inside \\boxed{...}.\n\n"
        f"{item['problem'].strip()}"
    )


def build_gpqa_prompt(item: dict) -> str:
    return (
        "Answer the following multiple-choice question. Reason carefully and put only the final "
        "option letter (A, B, C, or D) inside \\boxed{...}.\n\n"
        f"{item['question'].strip()}"
    )


def build_he_prompt(item: dict) -> str:
    return (
        "Complete the following Python function. Return only a single ```python code block "
        "containing the complete, self-contained implementation (including any needed imports).\n\n"
        f"```python\n{item['prompt']}```"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    # 1. Convert `prompts_r5.jsonl` -> `wave1_train334.jsonl` with Qwen4's valid `xhigh` / `medium` / `low` / `direct`
    r5_rows = [json.loads(ln) for ln in R5_PROMPTS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    wave1_rows = []
    high_counter = 0
    for r in r5_rows:
        row = dict(r)
        if r["mode"] == "direct":
            row["qwen_effort"] = "direct"
        elif r["api_effort"] == "low":
            row["qwen_effort"] = "low"
        else:
            # Map `high` -> 70% `xhigh` (long deep validation) + 30% `medium` (uninstructed natural horizon)
            high_counter += 1
            row["qwen_effort"] = "medium" if (high_counter % 10 in (3, 6, 9)) else "xhigh"
        wave1_rows.append(row)

    wave1_path = OUT_DIR / "wave1_train334.jsonl"
    wave1_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in wave1_rows) + "\n", encoding="utf-8")

    # 2. Pick 4 representative items (1 `xhigh` bug_repair, 1 `medium` comp_code, 1 `low` exec_trace, 1 `direct` comp_code) for `smoke4.jsonl`
    smoke4 = []
    wanted = [
        ("xhigh", "bug_repair_high"),
        ("medium", "comp_code_high"),
        ("low", "exec_trace_low"),
        ("direct", "comp_code_direct"),
    ]
    for eff, bkt in wanted:
        cand = next(x for x in wave1_rows if x["qwen_effort"] == eff and x["bucket"] == bkt)
        smoke4.append(cand)
    smoke_path = OUT_DIR / "smoke4.jsonl"
    smoke_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in smoke4) + "\n", encoding="utf-8")

    # 3. Build `canary_eval110.jsonl` (`30` LCB v6 Med/Hard + `30` AIME 2025 + `30` GPQA Diamond + `20` HumanEval+ Direct)
    canary_items = []

    lcb_all = [json.loads(ln) for ln in (PUB_BENCH / "test6.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    lcb_med = [x for x in lcb_all if str(x.get("difficulty", "")).lower() == "medium"]
    lcb_hard = [x for x in lcb_all if str(x.get("difficulty", "")).lower() == "hard"]
    rng.shuffle(lcb_med)
    rng.shuffle(lcb_hard)
    lcb_sel = lcb_med[:15] + lcb_hard[:15]
    for i, it in enumerate(lcb_sel):
        canary_items.append(
            {
                "id": f"lcb_v6_{it['question_id']}",
                "suite": "lcb_v6_30",
                "difficulty": it.get("difficulty"),
                "qwen_effort": "xhigh",
                "mode": "think",
                "seed": 42 + i,
                "prompt": build_lcb_prompt(it),
                "verify_type": "lcb_v6",
                "lcb_meta": {
                    "public_test_cases": it["public_test_cases"],
                    "private_test_cases": it["private_test_cases"],
                    "metadata": it.get("metadata"),
                },
            }
        )

    aime_all = [json.loads(ln) for ln in (PUB_BENCH / "aime_2025.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for i, it in enumerate(aime_all):
        canary_items.append(
            {
                "id": f"aime25_{it.get('problem_idx', i)}",
                "suite": "aime_2025",
                "qwen_effort": "xhigh",
                "mode": "think",
                "seed": 42 + i,
                "prompt": build_aime_prompt(it),
                "verify_type": "aime",
                "gold_answer": str(it["answer"]),
            }
        )

    gpqa_all = [json.loads(ln) for ln in (PUB_BENCH / "gpqa_diamond.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    gpqa_idx = list(range(len(gpqa_all)))
    rng.shuffle(gpqa_idx)
    for rank, idx in enumerate(sorted(gpqa_idx[:30])):
        it = gpqa_all[idx]
        canary_items.append(
            {
                "id": f"gpqa_d_{idx:03d}",
                "suite": "gpqa_diamond_30",
                "qwen_effort": "xhigh",
                "mode": "think",
                "seed": 42 + rank,
                "prompt": build_gpqa_prompt(it),
                "verify_type": "gpqa",
                "gold_answer": str(it["answer"]),
            }
        )

    he_pq = sorted(PUB_BENCH.glob("test-00000-of-00001-*.parquet"))[0]
    he_tbl = pq.read_table(he_pq).to_pylist()
    for i, it in enumerate(he_tbl[:20]):
        canary_items.append(
            {
                "id": f"he_direct_{it['task_id'].replace('/', '_')}",
                "suite": "humaneval_plus_direct_20",
                "qwen_effort": "direct",
                "mode": "direct",
                "seed": 42,
                "prompt": build_he_prompt(it),
                "verify_type": "humaneval_plus",
                "he_meta": {
                    "prompt": it["prompt"],
                    "entry_point": it["entry_point"],
                    "test": it["test"],
                },
            }
        )

    canary_path = OUT_DIR / "canary_eval110.jsonl"
    canary_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in canary_items) + "\n", encoding="utf-8")

    manifest = {
        "smoke4": len(smoke4),
        "wave1_train334": len(wave1_rows),
        "wave1_by_effort": {
            eff: sum(1 for x in wave1_rows if x["qwen_effort"] == eff)
            for eff in ("xhigh", "medium", "low", "direct")
        },
        "canary_eval110": len(canary_items),
        "canary_by_suite": {
            s: sum(1 for x in canary_items if x["suite"] == s)
            for s in ("lcb_v6_30", "aime_2025", "gpqa_diamond_30", "humaneval_plus_direct_20")
        },
    }
    (OUT_DIR / "phase1_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
