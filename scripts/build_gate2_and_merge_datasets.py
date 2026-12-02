#!/usr/bin/env python3
"""Build Option-2 Continual-Merge & Exact-Match `24k` Gate-2 Datasets (`LoopedQwen4Exp`).

Generates two deterministic, 100% decontaminated JSONL artifacts in `data/`:
  1. `data/eval_gate2_24k_aligned.jsonl` (`336` items total):
     - `humaneval_plus_direct` (`n = 164`, `direct`, `max_tokens = 2048`, greedy `temp = 0.0`)
     - `lcb_v6_medium_direct52` (`n = 52`, `direct`, `max_tokens = 4096`, greedy `temp = 0.0`)
     - `lcb_v6_gate2_40` (`n = 40`, stratified `seed=42`, `xhigh @ 24,576`, greedy `temp = 0.0`)
     - `gpqa_diamond_gate2_50` (`n = 50`, shuffled `seed=42`, `xhigh @ 24,576`, greedy `temp = 0.0`)
     - `aime_2025` (`n = 30`, full competition set, `xhigh @ 24,576`, greedy `temp = 0.0`)
     Annotates each Gate-2 item with exact `24,576`-token greedy `stock_t1_*` and `alesha_t2_*`
     pass/token baselines re-graded through the identical `studio_qwen4_runner.grade_item` harness
     (plus `alesha_raw_*` booleans from `alesha-pro/Looped-Qwen3.8-Flash-Next/eval_flash_full`).

  2. `data/train_merge_v31_tokenized.jsonl` (`pack_len = 8,192` continual-merge dataset):
     - `sup` (`Direct` only): all verified `Stock T=1` natural `direct` passes (`<= 2,800` comp tok)
       + concise verified `direct` Python function/solution synthesis traces (`~100` unique problems,
       `~150k` tokens -> `~1.2` epochs across `24` steps at `1` `sup` bin/step).
     - `ret` (`<think>` only): `112` concise `<think>` (`xhigh`, `medium`, `low`) traces (`<= 8,192` tok)
       for pure `@superalesha v3` teacher top-128 KL + Bernoulli stop-hazard anchoring (`ce_mask = 0`).
     - `val`: exact held-out `val` split (`val_direct` + `val_think`, `<= 8,192` tok) to track both
       `Direct` NLL gain and `<think>` KL drift (`kl_vs_alesha`) at steps `0, 8, 16, 24`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_phase1_datasets import (  # noqa: E402
    build_aime_prompt,
    build_gpqa_prompt,
    build_he_prompt,
    build_lcb_prompt,
)
from build_sft_v21_dataset import tokenize_turn  # noqa: E402
from eval_vllm_paired import parse_think_and_answer  # noqa: E402
from studio_qwen4_runner import grade_item  # noqa: E402


def load_jsonl(p: Path) -> List[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_alesha_items(eval_dir: Path, stem: str) -> Dict[int, dict]:
    p = eval_dir / f"{stem}.jsonl"
    if not p.exists():
        return {}
    rows = load_jsonl(p)
    return {int(r["i"]): r for r in rows if isinstance(r, dict) and "i" in r and "tokens" in r}


def _regrade_alesha_at_cap(
    args: Tuple[int, Dict[str, Any], Optional[dict], Optional[dict], Any, int]
) -> Tuple[int, Dict[str, Any]]:
    idx, base_item, r_t1, r_t2, tok, cap_tok = args
    is_direct = base_item["qwen_effort"] == "direct"
    out: Dict[str, Any] = {}

    for prefix, rec in (("stock_t1", r_t1), ("alesha_t2", r_t2)):
        if rec is None:
            continue
        raw_txt = rec.get("text") or ""
        n_tok = int(rec.get("tokens", 0))
        if n_tok <= cap_tok:
            eff_txt = raw_txt
            eff_tok = n_tok
            truncated = rec.get("finish") == "length"
        else:
            enc = tok.encode(raw_txt, add_special_tokens=False)[:cap_tok]
            eff_txt = tok.decode(enc, skip_special_tokens=False)
            eff_tok = cap_tok
            truncated = True

        _, ans, mode_ok = parse_think_and_answer(eff_txt, is_direct=is_direct)
        ok, _ = grade_item(base_item, ans)
        passed_24k = bool(ok and mode_ok)
        raw_24k = bool(rec.get("passed")) and (n_tok <= cap_tok)
        out[f"{prefix}_passed"] = passed_24k
        out[f"{prefix}_tokens"] = eff_tok
        out[f"{prefix}_cap_hit"] = bool(truncated)
        out[f"{prefix}_raw_alesha_passed"] = raw_24k
        out[f"{prefix}_full64k_passed"] = bool(rec.get("passed"))
        out[f"{prefix}_full64k_tokens"] = n_tok

    return idx, out


def build_gate2_eval_items(
    pub_bench_dir: Path,
    alesha_eval_dir: Path,
    hard_eval_path: Path,
    sft_v21_direct52_results: Optional[Path],
    tok: Any,
    cap_xhigh: int = 24576,
    cap_he_direct: int = 2048,
) -> Tuple[List[dict], Dict[str, Any]]:
    items: List[dict] = []
    regrade_jobs: List[Tuple[int, Dict[str, Any], Optional[dict], Optional[dict], Any, int]] = []

    # 1. HumanEval+ Direct (full n = 164)
    he_pq = sorted(pub_bench_dir.glob("test-00000-of-00001-*.parquet"))[0]
    he_rows = pq.read_table(he_pq).to_pylist()
    he_t1 = load_alesha_items(alesha_eval_dir, "humaneval_plus_direct_T1")
    he_t2 = load_alesha_items(alesha_eval_dir, "humaneval_plus_direct_T2")
    for i, r in enumerate(he_rows):
        it = {
            "id": f"he_direct_{r['task_id'].replace('/', '_')}",
            "orig_index": i,
            "suite": "humaneval_plus_direct",
            "qwen_effort": "direct",
            "mode": "direct",
            "seed": 42,
            "max_tokens_suite": cap_he_direct,
            "prompt": build_he_prompt(r),
            "verify_type": "humaneval_plus",
            "he_meta": {
                "prompt": r["prompt"],
                "entry_point": r["entry_point"],
                "test": r["test"],
            },
        }
        pos = len(items)
        items.append(it)
        regrade_jobs.append((pos, it, he_t1.get(i), he_t2.get(i), tok, cap_he_direct))

    # 2. LCB v6 Gate-2 Stratified 40 (`random.Random(42)`, exact 23/40 Stock T=1 slice!)
    lcb_all = load_jsonl(pub_bench_dir / "test6.jsonl")
    lcb_t1 = load_alesha_items(alesha_eval_dir, "livecodebench_v6_T1")
    lcb_t2 = load_alesha_items(alesha_eval_dir, "livecodebench_v6_T2")
    rng_lcb = random.Random(42)
    by_diff: Dict[str, List[int]] = {}
    for idx, row in enumerate(lcb_all):
        by_diff.setdefault(str(row.get("difficulty", "medium")).lower(), []).append(idx)
    lcb_idx40: List[int] = []
    for _, idxs in sorted(by_diff.items()):
        ic = list(idxs)
        rng_lcb.shuffle(ic)
        take = max(1, round(40 * len(ic) / len(lcb_all)))
        lcb_idx40.extend(ic[:take])
    lcb_idx40 = sorted(lcb_idx40[:40])

    for rank, idx in enumerate(lcb_idx40):
        r = lcb_all[idx]
        it = {
            "id": f"lcb_gate2_{r['question_id']}",
            "orig_index": idx,
            "suite": "lcb_v6_gate2_40",
            "difficulty": r.get("difficulty"),
            "qwen_effort": "xhigh",
            "mode": "think",
            "seed": 42 + rank,
            "max_tokens_suite": cap_xhigh,
            "prompt": build_lcb_prompt(r),
            "verify_type": "lcb_v6",
            "lcb_meta": {
                "public_test_cases": r["public_test_cases"],
                "private_test_cases": r["private_test_cases"],
                "metadata": r.get("metadata"),
            },
        }
        pos = len(items)
        items.append(it)
        regrade_jobs.append((pos, it, lcb_t1.get(idx), lcb_t2.get(idx), tok, cap_xhigh))

    # 3. GPQA-Diamond Gate-2 Shuffled 50 (`random.Random(42)`)
    gpqa_all = load_jsonl(pub_bench_dir / "gpqa_diamond.jsonl")
    gpqa_t1 = load_alesha_items(alesha_eval_dir, "gpqa_diamond_T1")
    gpqa_t2 = load_alesha_items(alesha_eval_dir, "gpqa_diamond_T2")
    rng_g = random.Random(42)
    g_idxs = list(range(len(gpqa_all)))
    rng_g.shuffle(g_idxs)
    gpqa_idx50 = sorted(g_idxs[:50])
    for rank, idx in enumerate(gpqa_idx50):
        r = gpqa_all[idx]
        it = {
            "id": f"gpqa_gate2_{idx:03d}",
            "orig_index": idx,
            "suite": "gpqa_diamond_gate2_50",
            "qwen_effort": "xhigh",
            "mode": "think",
            "seed": 42 + rank,
            "max_tokens_suite": cap_xhigh,
            "prompt": build_gpqa_prompt(r),
            "verify_type": "gpqa",
            "gold_answer": str(r["answer"]),
        }
        pos = len(items)
        items.append(it)
        regrade_jobs.append((pos, it, gpqa_t1.get(idx), gpqa_t2.get(idx), tok, cap_xhigh))

    # 4. AIME 2025 (full n = 30)
    aime_all = load_jsonl(pub_bench_dir / "aime_2025.jsonl")
    aime_t1 = load_alesha_items(alesha_eval_dir, "aime_2025_T1")
    aime_t2 = load_alesha_items(alesha_eval_dir, "aime_2025_T2")
    for idx, r in enumerate(aime_all):
        it = {
            "id": f"aime25_{r.get('problem_idx', idx)}",
            "orig_index": idx,
            "suite": "aime_2025",
            "qwen_effort": "xhigh",
            "mode": "think",
            "seed": 42 + idx,
            "max_tokens_suite": cap_xhigh,
            "prompt": build_aime_prompt(r),
            "verify_type": "aime",
            "gold_answer": str(r["answer"]),
        }
        pos = len(items)
        items.append(it)
        regrade_jobs.append((pos, it, aime_t1.get(idx), aime_t2.get(idx), tok, cap_xhigh))

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for pos, extra in ex.map(_regrade_alesha_at_cap, regrade_jobs):
            items[pos].update(extra)

    # 5. Append our exact 52-item `lcb_v6_medium_direct52` suite (`max_tokens = 4096`)
    v21_by_id: Dict[str, dict] = {}
    if sft_v21_direct52_results and sft_v21_direct52_results.exists():
        for r in load_jsonl(sft_v21_direct52_results):
            v21_by_id[r["id"]] = r

    hard_all = load_jsonl(hard_eval_path)
    for r in hard_all:
        if r.get("suite") != "lcb_v6_medium_direct52":
            continue
        it = dict(r)
        it["max_tokens_suite"] = 4096
        if it["id"] in v21_by_id:
            it["sft_v21_t3_passed"] = bool(v21_by_id[it["id"]].get("passed"))
            it["sft_v21_t3_tokens"] = int(v21_by_id[it["id"]].get("completion_tokens", 0))
        items.append(it)

    baseline_summary: Dict[str, Any] = {}
    for sname in sorted({x["suite"] for x in items}):
        sub = [x for x in items if x["suite"] == sname]
        n = len(sub)
        st1 = [x["stock_t1_passed"] for x in sub if "stock_t1_passed" in x]
        at2 = [x["alesha_t2_passed"] for x in sub if "alesha_t2_passed" in x]
        raw_t1 = [x["stock_t1_raw_alesha_passed"] for x in sub if "stock_t1_raw_alesha_passed" in x]
        raw_t2 = [x["alesha_t2_raw_alesha_passed"] for x in sub if "alesha_t2_raw_alesha_passed" in x]
        baseline_summary[sname] = {
            "n": n,
            "stock_t1_passed": sum(bool(v) for v in st1) if st1 else None,
            "stock_t1_acc": round(sum(bool(v) for v in st1) / len(st1), 4) if st1 else None,
            "alesha_t2_passed": sum(bool(v) for v in at2) if at2 else None,
            "alesha_t2_acc": round(sum(bool(v) for v in at2) / len(at2), 4) if at2 else None,
            "alesha_raw_t1_passed": sum(bool(v) for v in raw_t1) if raw_t1 else None,
            "alesha_raw_t2_passed": sum(bool(v) for v in raw_t2) if raw_t2 else None,
        }

    return items, baseline_summary


def build_merge_train_dataset(
    data_dir: Path,
    eval_items: List[dict],
    tok: Any,
    *,
    pack_len: int = 8192,
    seed: int = 42,
) -> Tuple[List[dict], Dict[str, Any]]:
    rng = random.Random(seed)
    out_dir = data_dir / "out"

    # Strict prompt decontamination against ALL eval suites (hard + canary + Gate-2 24k)
    eval_norm_prompts = set()
    for p_eval in (data_dir / "eval_hard_suite_final.jsonl", data_dir / "canary_eval110.jsonl"):
        if p_eval.exists():
            for it in load_jsonl(p_eval):
                eval_norm_prompts.add(" ".join(it["prompt"].split())[:200])
    for it in eval_items:
        eval_norm_prompts.add(" ".join(it["prompt"].split())[:200])

    v21_rows = load_jsonl(data_dir / "train_v21_tokenized.jsonl")
    val_rows_raw = [r for r in v21_rows if r["bucket"] == "val" and int(r["seq_len"]) <= pack_len]
    val_ids = {r["row_id"] for r in v21_rows if r["bucket"] == "val"}

    w1_res = load_jsonl(out_dir / "wave1_train334_results.jsonl")
    w2_res = load_jsonl(out_dir / "hard_wave2_train_results.jsonl")

    def _is_eval_dup(r: dict) -> bool:
        u = next((m["content"] for m in r.get("messages", []) if m["role"] == "user"), "")
        return (" ".join(u.split())[:200]) in eval_norm_prompts

    w1_clean = [r for r in w1_res if not _is_eval_dup(r) and r["id"] not in val_ids]
    w2_clean = [r for r in w2_res if not _is_eval_dup(r) and r["id"] not in val_ids]

    best_by_prob: Dict[str, dict] = {}
    for r in w1_clean + w2_clean:
        if not r.get("passed"):
            continue
        bid = r["id"].split("__k")[0]
        prev = best_by_prob.get(bid)
        if prev is None or int(r.get("completion_tokens", 999999)) < int(prev.get("completion_tokens", 999999)):
            best_by_prob[bid] = r

    # Ensure held-out `val_direct` has >= 16 clean Direct rows (reserve 10 held-out Direct problems if needed)
    val_direct = [dict(r, bucket="val_direct") for r in val_rows_raw if r.get("effort") == "direct"]
    val_think = [dict(r, bucket="val_think") for r in val_rows_raw if r.get("effort") != "direct"]

    natural_direct_probs: List[Tuple[str, dict]] = []
    synth_direct_probs: List[Tuple[str, dict]] = []
    for bid, r in sorted(best_by_prob.items()):
        eff = r["qwen_effort"]
        ans = (r.get("answer") or "").strip()
        comp_tok = int(r.get("completion_tokens", 0))
        if eff == "direct" and comp_tok <= 2800:
            natural_direct_probs.append((bid, r))
        elif eff in ("xhigh", "medium", "low") and ans.startswith("```python") and ans.endswith("```") and len(ans) <= 4500:
            synth_direct_probs.append((bid, r))

    rng.shuffle(natural_direct_probs)
    rng.shuffle(synth_direct_probs)

    reserved_val_bids = set()
    while len(val_direct) < 16 and natural_direct_probs:
        bid, r = natural_direct_probs.pop()
        full_ids, plen = tokenize_turn(tok, r["messages"], "direct", None, (r.get("answer") or "").strip())
        if plen + 4 < len(full_ids) <= min(4096, pack_len):
            reserved_val_bids.add(bid)
            val_direct.append(
                {
                    "row_id": f"{r['id']}__val_direct",
                    "bucket": "val_direct",
                    "effort": "direct",
                    "suite": r.get("suite"),
                    "is_hard_mined": False,
                    "prompt_len": plen,
                    "seq_len": len(full_ids),
                    "input_ids": full_ids,
                }
            )

    # 1. `sup` bucket: 100% verified `Direct` (`enable_thinking=False`) rows (`~96-104` unique problems)
    sup_direct: List[dict] = []
    for bid, r in natural_direct_probs:
        if bid in reserved_val_bids:
            continue
        full_ids, plen = tokenize_turn(tok, r["messages"], "direct", None, (r.get("answer") or "").strip())
        if plen + 4 < len(full_ids) <= min(4096, pack_len):
            sup_direct.append(
                {
                    "row_id": r["id"],
                    "bucket": "sup",
                    "effort": "direct",
                    "suite": r.get("suite"),
                    "is_hard_mined": False,
                    "prompt_len": plen,
                    "seq_len": len(full_ids),
                    "input_ids": full_ids,
                }
            )

    for bid, r in synth_direct_probs[:64]:
        if bid in reserved_val_bids:
            continue
        ans = (r.get("answer") or "").strip()
        full_ids, plen = tokenize_turn(tok, r["messages"], "direct", None, ans)
        if plen + 4 < len(full_ids) <= min(4096, pack_len):
            sup_direct.append(
                {
                    "row_id": f"{r['id']}__direct_clean",
                    "bucket": "sup",
                    "effort": "direct",
                    "suite": r.get("suite"),
                    "is_hard_mined": False,
                    "prompt_len": plen,
                    "seq_len": len(full_ids),
                    "input_ids": full_ids,
                }
            )

    # 2. `ret` bucket: 100% `<think>` (`xhigh`, `medium`, `low`) rows (`<= pack_len`) for pure `@superalesha v3` self-KL + stop-hazard retention!
    think_pool = [
        r
        for r in v21_rows
        if r["bucket"] in ("sup", "ret")
        and r.get("effort") in ("xhigh", "medium", "low")
        and int(r["seq_len"]) <= pack_len
    ]
    # Deduplicate by base row_id (`__ret` stripped)
    dedup_think: Dict[str, dict] = {}
    for r in think_pool:
        base_rid = r["row_id"].removesuffix("__ret")
        if base_rid not in dedup_think:
            dedup_think[base_rid] = r
    think_list = list(dedup_think.values())
    rng.shuffle(think_list)
    ret_think = [
        {
            **r,
            "row_id": f"{r['row_id'].removesuffix('__ret')}__alesha_ret",
            "bucket": "ret",
        }
        for r in think_list[:112]
    ]

    records = val_direct + val_think + sup_direct + ret_think
    by_bkt = Counter(r["bucket"] for r in records)
    tok_by_bkt = {b: sum(int(r["seq_len"]) for r in records if r["bucket"] == b) for b in sorted(by_bkt)}
    ret_eff = Counter(r["effort"] for r in ret_think)

    summary = {
        "pack_len": pack_len,
        "total_rows": len(records),
        "by_bucket": dict(by_bkt),
        "tokens_by_bucket": tok_by_bkt,
        "ret_by_effort_docs": dict(ret_eff),
        "est_sup_bins_at_8192": round(tok_by_bkt.get("sup", 0) / (pack_len * 0.88), 1),
        "est_ret_bins_at_8192": round(tok_by_bkt.get("ret", 0) / (pack_len * 0.88), 1),
        "decontaminated_against_eval_items": len(eval_norm_prompts),
    }
    return records, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Gate-2 24k Eval & Option-2 Continual-Merge Datasets")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument(
        "--pub-bench-dir",
        default=os.environ.get("PUB_BENCH_DIR", str(Path.home() / "experiments/loopedqwen/data/public_benchmarks")),
    )
    ap.add_argument(
        "--alesha-eval-dir",
        default=os.environ.get("ALESHA_EVAL_DIR", ""),
        help="Directory containing cached eval_flash_full/*.jsonl files",
    )
    ap.add_argument(
        "--sft-v21-direct52",
        default=str(ROOT / "runs/sft_v21_pod_results/eval_v21_direct52_t3/t3_results.jsonl"),
    )
    ap.add_argument("--pack-len", type=int, default=8192)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    hf_snap = (
        Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))
        / "hub"
        / "models--Qwen--Qwen3.8-Flash-Next-FP8"
    )
    snaps = sorted((hf_snap / "snapshots").glob("*")) if (hf_snap / "snapshots").exists() else []
    tok_src = str(snaps[-1]) if snaps else "Qwen/Qwen3.8-Flash-Next-FP8"
    tok = AutoTokenizer.from_pretrained(tok_src)

    data_dir = Path(args.data_dir)
    pub_dir = Path(args.pub_bench_dir)
    alesha_dir = Path(args.alesha_eval_dir) if args.alesha_eval_dir else (data_dir / "alesha_eval_flash_full")

    eval_items, eval_summary = build_gate2_eval_items(
        pub_dir,
        alesha_dir,
        data_dir / "eval_hard_suite_final.jsonl",
        Path(args.sft_v21_direct52) if args.sft_v21_direct52 else None,
        tok,
    )
    eval_out = data_dir / "eval_gate2_24k_aligned.jsonl"
    eval_out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in eval_items), encoding="utf-8")
    (data_dir / "eval_gate2_24k_aligned.summary.json").write_text(
        json.dumps(eval_summary, indent=2) + "\n", encoding="utf-8"
    )

    merge_rows, merge_summary = build_merge_train_dataset(
        data_dir, eval_items, tok, pack_len=args.pack_len, seed=42
    )
    merge_out = data_dir / "train_merge_v31_tokenized.jsonl"
    merge_out.write_text("".join(json.dumps(x) + "\n" for x in merge_rows), encoding="utf-8")
    (data_dir / "train_merge_v31_tokenized.summary.json").write_text(
        json.dumps(merge_summary, indent=2) + "\n", encoding="utf-8"
    )

    print("=== GATE-2 24K ALIGNED EVAL BASELINES ===")
    print(json.dumps(eval_summary, indent=2))
    print("\n=== OPTION-2 CONTINUAL MERGE DATASET ===")
    print(json.dumps(merge_summary, indent=2))


if __name__ == "__main__":
    main()
