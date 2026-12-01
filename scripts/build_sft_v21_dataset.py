#!/usr/bin/env python3
"""Build SFT-v2.1 Tokenized Dataset (`train_v21_tokenized.jsonl`) for `LoopedQwen4Exp`:

Fixes the two remaining data issues discovered in the SFT-v2 (`ckpt_0020`) post-mortem while
preserving the EXACT 44 held-out `val` rows (`nll_base_t1 == 0.63266`) for strict validation parity:
  1. Preserves ALL 42 verified natural on-policy `Stock T=1` `direct` passes (`comp_tok <= 2,800`),
     retaining concise step-by-step DP/combinatorics decomposition before ```python (which passed 5/5
     of SFT-v2's DP losses!) + a small 24-row clean bare-code `direct` supplement (down from 95).
  2. Right-sizes `sup` to `~1.22M` highest-signal tokens (`1x` per unique verified problem, preferring
     concise verified traces `<= 13,312` tokens) so `48` packed steps (`grad_accum=2, ret_frac=0.25`,
     `72` `sup` bins at `pack_len=18,432`) completes **1.00 full epoch** over 100% of supervised problems
     alongside full cosine LR cooldown (`1.0 -> 0.10`)!
  3. Zero prompt overlap with all 222 `eval_hard_suite_final.jsonl` items.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "out"
LOCAL_SNAP = Path(
    os.environ.get(
        "QWEN4_TOKENIZER_PATH",
        str(Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub" / "models--Qwen--Qwen3.8-Flash-Next-FP8"),
    )
)


def load_jsonl(p: Path) -> List[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def tokenize_turn(tok, messages: List[dict], effort: str, reasoning: str | None, answer: str) -> tuple[List[int], int]:
    is_direct = effort == "direct"
    user_only = [m for m in messages if m["role"] != "system"]
    tmpl_kw = {"enable_thinking": False} if is_direct else {"enable_thinking": True, "reasoning_effort": effort}
    prompt_text = tok.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True, **tmpl_kw)
    if is_direct:
        full_text = prompt_text + answer + "<|im_end|>\n"
        assistant_hdr = "<|im_start|>assistant\n"
        hdr_pos = prompt_text.rfind(assistant_hdr)
        sup_prefix = prompt_text[: hdr_pos + len(assistant_hdr)]
    else:
        full_text = prompt_text + (reasoning or "") + "\n</think>\n\n" + answer + "<|im_end|>\n"
        sup_prefix = prompt_text

    full_ids = tok.encode(full_text, add_special_tokens=False)
    prompt_ids = tok.encode(sup_prefix, add_special_tokens=False)
    return full_ids, len(prompt_ids)


def main() -> None:
    from transformers import AutoTokenizer

    tok_src = str(LOCAL_SNAP) if LOCAL_SNAP.exists() else "Qwen/Qwen3.8-Flash-Next-FP8"
    tok = AutoTokenizer.from_pretrained(tok_src)
    rng = random.Random(42)

    # 1. Exact 44 `val` rows from SFT-v1 / SFT-v2 (`nll_base_t1 == 0.63266`)
    v1_rows = load_jsonl(DATA_DIR / "train_wave12_tokenized.jsonl")
    v1_val_rows = [r for r in v1_rows if r["bucket"] == "val"]
    val_ids = {r["row_id"] for r in v1_val_rows}
    assert len(val_ids) == 44, f"Expected 44 val rows, got {len(val_ids)}"

    # 2. Strict decontamination check against all 222 eval prompts
    eval_items = load_jsonl(DATA_DIR / "eval_hard_suite_final.jsonl")
    eval_norm_prompts = {" ".join(it["prompt"].split())[:200] for it in eval_items}

    w1_res = load_jsonl(OUT_DIR / "wave1_train334_results.jsonl")
    w2_res = load_jsonl(OUT_DIR / "hard_wave2_train_results.jsonl")

    def _is_eval_dup(r: dict) -> bool:
        u = next((m["content"] for m in r.get("messages", []) if m["role"] == "user"), "")
        return (" ".join(u.split())[:200]) in eval_norm_prompts

    w1_clean = [r for r in w1_res if not _is_eval_dup(r) and r["id"] not in val_ids]
    w2_clean = [r for r in w2_res if not _is_eval_dup(r) and r["id"] not in val_ids]

    # Deduplicate passed traces to 1x best (shortest clean) verified trace per base problem!
    best_by_prob: Dict[str, tuple[dict, bool]] = {}
    for r in w1_clean:
        if not r.get("passed"):
            continue
        bid = r["id"].split("__k")[0]
        best_by_prob[bid] = (r, False)
    for r in w2_clean:
        if not r.get("passed"):
            continue
        bid = r["id"].split("__k")[0]
        prev = best_by_prob.get(bid)
        if prev is None or int(r.get("completion_tokens", 999999)) < int(prev[0].get("completion_tokens", 999999)):
            best_by_prob[bid] = (r, True)

    out_records: List[dict] = list(v1_val_rows)
    direct_synth_pool: List[dict] = []
    non_xhigh_sup: List[dict] = []
    xhigh_sup_candidates: List[dict] = []

    for bid, (r, is_hard) in sorted(best_by_prob.items()):
        eff = r["qwen_effort"]
        ans = (r.get("answer") or "").strip()
        comp_tok = int(r.get("completion_tokens", 0))
        # Keep ALL natural `direct` passes up to 2,800 completion tokens (blocks 4k ramblers while preserving brief DP planning!)
        if eff == "direct" and comp_tok > 2800:
            continue
        full_ids, plen = tokenize_turn(tok, r["messages"], eff, r.get("reasoning"), r.get("answer") or "")
        if len(full_ids) > 13312 or len(full_ids) <= plen + 2:
            continue
        rec = {
            "row_id": r["id"],
            "bucket": "sup",
            "effort": eff,
            "suite": r.get("suite"),
            "is_hard_mined": is_hard,
            "prompt_len": plen,
            "seq_len": len(full_ids),
            "input_ids": full_ids,
        }
        if eff == "xhigh":
            xhigh_sup_candidates.append(rec)
        else:
            non_xhigh_sup.append(rec)

        if eff in ("xhigh", "medium") and ans.startswith("```python") and ans.endswith("```") and len(ans) <= 4500:
            direct_synth_pool.append(r)

    # Add 24 concise clean `direct` bare-code traces (mixing ~2:1 natural direct planning vs immediate code!)
    rng.shuffle(direct_synth_pool)
    for r in direct_synth_pool[:24]:
        ans = (r.get("answer") or "").strip()
        full_ids, plen = tokenize_turn(tok, r["messages"], "direct", None, ans)
        if plen + 4 < len(full_ids) <= 4096:
            non_xhigh_sup.append(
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

    # Target ~1.20M total `sup` tokens (~69 bins @ 18,432 -> 100% 1-epoch coverage in 48 steps!),
    # prioritizing hard-mined Wave-2 `xhigh` wins first, then concise Wave-1 `xhigh` wins!
    xhigh_sup_candidates.sort(key=lambda x: (0 if x["is_hard_mined"] else 1, x["seq_len"]))
    cur_sup_tok = sum(x["seq_len"] for x in non_xhigh_sup)
    target_sup_tok = 1_200_000
    chosen_xhigh = []
    for rec in xhigh_sup_candidates:
        if cur_sup_tok + rec["seq_len"] <= target_sup_tok or rec["is_hard_mined"]:
            chosen_xhigh.append(rec)
            cur_sup_tok += rec["seq_len"]

    out_records.extend(non_xhigh_sup)
    out_records.extend(chosen_xhigh)

    # Build `ret` (`25%` pure online Stock-T=1 teacher KL, `ce_mask=0, lam_kl=1.0`)
    ret_candidates = [
        r
        for r in (w1_clean + w2_clean)
        if (r.get("finish_reason") == "stop" or int(r.get("completion_tokens", 0)) <= 6000) and (r.get("answer") or "").strip()
    ]
    rng.shuffle(ret_candidates)
    seen_ret_id = set()
    ret_added = 0
    for r in ret_candidates:
        if ret_added >= 96:
            break
        rid = f"{r['id']}__ret"
        if rid in seen_ret_id:
            continue
        eff = r["qwen_effort"]
        full_ids, plen = tokenize_turn(tok, r["messages"], eff, r.get("reasoning"), r.get("answer") or "")
        if plen + 8 <= len(full_ids) <= 8192:
            seen_ret_id.add(rid)
            out_records.append(
                {
                    "row_id": rid,
                    "bucket": "ret",
                    "effort": eff,
                    "suite": r.get("suite"),
                    "is_hard_mined": False,
                    "prompt_len": plen,
                    "seq_len": len(full_ids),
                    "input_ids": full_ids,
                }
            )
            ret_added += 1

    out_path = DATA_DIR / "train_v21_tokenized.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec) + "\n")

    by_bkt = Counter(r["bucket"] for r in out_records)
    sup_eff = Counter(r["effort"] for r in out_records if r["bucket"] == "sup")
    ret_eff = Counter(r["effort"] for r in out_records if r["bucket"] == "ret")
    tot_tok_by_bkt = {b: sum(r["seq_len"] for r in out_records if r["bucket"] == b) for b in ("sup", "ret", "val")}
    summary = {
        "total_rows": len(out_records),
        "by_bucket": dict(by_bkt),
        "sup_by_effort_docs": dict(sup_eff),
        "ret_by_effort_docs": dict(ret_eff),
        "tokens_by_bucket": tot_tok_by_bkt,
        "est_sup_bins_at_18432": round(tot_tok_by_bkt["sup"] / (18432 * 0.91), 1),
        "val_preserved_exact_44": len(val_ids) == 44,
    }
    (DATA_DIR / "train_v21_tokenized.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
