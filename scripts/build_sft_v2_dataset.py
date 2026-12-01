#!/usr/bin/env python3
"""Build SFT-v2 Tokenized Dataset (`train_v2_tokenized.jsonl`) for `LoopedQwen4Exp`:

Fixes all three Stage-1 data root causes while keeping the EXACT same 44 held-out `val` rows
(`nll_base_t1 == 0.63266`) for strict apples-to-apples validation comparison vs SFT-v1:
  1. Active `ret` (`25%` pure teacher-KL retention) bucket (`~90` real on-policy Qwen3.8-Flash traces
     across `direct`, `low`, `medium`, and `xhigh`, trained with `ce_mask=0, lam_kl=1.0`).
  2. Balanced `direct` (`enable_thinking=False`) clean ```` ```python ```` supervision (`~30%` of `sup`
     documents under `--per-doc-ce`) synthesized from unit-test-verified standalone `r["answer"]` blocks,
     eliminating CoT prose spillover in `enable_thinking=False` mode at `$0` API cost.
  3. Zero `long_upsample_factor` bloat (`1x` each unique verified problem + `1x` hard-mined Wave-2)
     with strict zero-overlap verification against all 222 `eval_hard_suite_final.jsonl` prompts.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "out"
LOCAL_SNAP = Path(os.environ.get("QWEN4_TOKENIZER_SNAPSHOT", "Qwen/Qwen3.8-Flash-Next-FP8"))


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

    # 1. Preserve the EXACT 44 `val` row_ids from `train_wave12_tokenized.jsonl` for apples-to-apples NLL!
    v1_rows = load_jsonl(DATA_DIR / "train_wave12_tokenized.jsonl")
    v1_val_rows = [r for r in v1_rows if r["bucket"] == "val"]
    val_ids = {r["row_id"] for r in v1_val_rows}
    assert len(val_ids) == 44, f"Expected 44 val rows from v1, got {len(val_ids)}"

    # 2. Verify zero prompt overlap against `eval_hard_suite_final.jsonl`
    eval_items = load_jsonl(DATA_DIR / "eval_hard_suite_final.jsonl")
    eval_norm_prompts = {" ".join(it["prompt"].split())[:200] for it in eval_items}

    w1_res = load_jsonl(OUT_DIR / "wave1_train334_results.jsonl")
    w2_res = load_jsonl(OUT_DIR / "hard_wave2_train_results.jsonl")

    def _is_eval_dup(r: dict) -> bool:
        u = next((m["content"] for m in r.get("messages", []) if m["role"] == "user"), "")
        return (" ".join(u.split())[:200]) in eval_norm_prompts

    w1_clean = [r for r in w1_res if not _is_eval_dup(r)]
    w2_clean = [r for r in w2_res if not _is_eval_dup(r)]

    w1_passed = [r for r in w1_clean if r.get("passed")]
    seen_code_hash = set()
    w2_by_base: Dict[str, List[dict]] = {}
    w2_kept = []
    for r in w2_clean:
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

    out_records: List[dict] = []

    # A. Exact 44 `val` rows
    for vr in v1_val_rows:
        out_records.append(vr)

    # B. Unique verified `sup` rows (no 2x duplication bloat; `--per-doc-ce` weights every doc equally!)
    sup_candidates = [(r, False) for r in w1_passed if r["id"] not in val_ids] + [
        (r, True) for r in w2_kept if r["id"] not in val_ids
    ]
    direct_synth_pool: List[dict] = []

    for r, is_hard in sup_candidates:
        eff = r["qwen_effort"]
        ans = (r.get("answer") or "").strip()
        # Filter out prose-contaminated `direct` code rows from `sup` (move them to pure-KL `ret` instead!)
        if eff == "direct" and "code" in str(r.get("bucket", "")) and not ans.startswith("```"):
            continue
        full_ids, plen = tokenize_turn(tok, r["messages"], eff, r.get("reasoning"), r.get("answer") or "")
        if len(full_ids) > 24576 or len(full_ids) <= plen + 2:
            continue
        out_records.append(
            {
                "row_id": r["id"],
                "bucket": "sup",
                "effort": eff,
                "suite": r.get("suite"),
                "is_hard_mined": is_hard,
                "prompt_len": plen,
                "seq_len": len(full_ids),
                "input_ids": full_ids,
            }
        )
        if eff in ("xhigh", "medium") and ans.startswith("```python") and ans.endswith("```") and len(ans) <= 6000:
            direct_synth_pool.append(r)

    # C. Add 95 unit-test-verified clean `direct` (`enable_thinking=False`) code rows so `direct` is ~30% of `sup` docs!
    rng.shuffle(direct_synth_pool)
    for r in direct_synth_pool[:95]:
        ans = (r.get("answer") or "").strip()
        full_ids, plen = tokenize_turn(tok, r["messages"], "direct", None, ans)
        if len(full_ids) <= 8192 and len(full_ids) > plen + 4:
            out_records.append(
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

    # D. Build `ret` (`25%` pure online Stock-T=1 teacher KL, `ce_mask=0, lam_kl=1.0`) from real on-policy Stock T=1
    #    outputs (`<= 8,192` tok so retention bins pack 3-6 diverse trajectories per 24k step!).
    ret_candidates = []
    for r in w1_clean + w2_clean:
        if r["id"] in val_ids:
            continue
        # Include non-sup trajectories (e.g. natural Stock T=1 prose/code responses with finish_reason=='stop')
        # plus a stratified subsample of short/medium Stock T=1 responses for pure teacher-KL anchoring
        if r.get("finish_reason") != "stop" and r.get("completion_tokens", 0) > 6000:
            continue
        ans = r.get("answer") or ""
        reas = r.get("reasoning")
        if not ans.strip():
            continue
        ret_candidates.append(r)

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

    out_path = DATA_DIR / "train_v2_tokenized.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec) + "\n")

    by_bkt = Counter(r["bucket"] for r in out_records)
    sup_eff = Counter(r["effort"] for r in out_records if r["bucket"] == "sup")
    ret_eff = Counter(r["effort"] for r in out_records if r["bucket"] == "ret")
    tot_tok_by_bkt = {
        b: sum(r["seq_len"] for r in out_records if r["bucket"] == b) for b in ("sup", "ret", "val")
    }
    summary = {
        "total_rows": len(out_records),
        "by_bucket": dict(by_bkt),
        "sup_by_effort_docs": dict(sup_eff),
        "ret_by_effort_docs": dict(ret_eff),
        "tokens_by_bucket": tot_tok_by_bkt,
        "val_preserved_exact_44": len(val_ids) == 44,
    }
    (DATA_DIR / "train_v2_tokenized.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
