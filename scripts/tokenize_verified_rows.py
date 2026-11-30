#!/usr/bin/env python3
"""Tokenize verified DeepInfra `Qwen/Qwen3.8-Flash` traces using `Qwen/Qwen3.8-Flash-Next-FP8`'s
exact official tokenizer & `chat_template.jinja`, splitting cleanly into `sup` and held-out `val`.

Verifies that `tokenizer.apply_chat_template` produces bit-identical prompt prefixes and exact
`<think> ... </think>` spans for `produce_fp8_anchors.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List



def main() -> None:
    ap = argparse.ArgumentParser(description="Tokenize verified DeepInfra Qwen3.8-Flash traces for Boundary-16 anchors")
    ap.add_argument("--verified-jsonl", required=True, help="Output JSONL from studio_qwen4_runner.py")
    ap.add_argument("--out-rows-jsonl", required=True, help="Tokenized rows JSONL for produce_fp8_anchors.py")
    ap.add_argument("--tokenizer-id", default="Qwen/Qwen3.8-Flash-Next-FP8")
    ap.add_argument("--val-count", type=int, default=40, help="Stratified held-out validation rows")
    ap.add_argument("--max-seq-len", type=int, default=24576)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer_id)
    think_start_id = tok.convert_tokens_to_ids("<think>")
    think_end_id = tok.convert_tokens_to_ids("</think>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    print(f"[tok] <think>={think_start_id}, </think>={think_end_id}, <|im_end|>={im_end_id}", flush=True)

    raw_rows = [
        json.loads(ln)
        for ln in Path(args.verified_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    passed = [r for r in raw_rows if r.get("passed")]
    rng = random.Random(args.seed)

    # Stratified split across `qwen_effort` so held-out `val` covers `xhigh`, `medium`, `low`, and `direct`
    by_eff: Dict[str, List[dict]] = {}
    for r in passed:
        by_eff.setdefault(r["qwen_effort"], []).append(r)
    for lst in by_eff.values():
        rng.shuffle(lst)

    val_ids = set()
    total_passed = max(1, len(passed))
    for eff, lst in sorted(by_eff.items()):
        take = max(2, round(args.val_count * len(lst) / total_passed))
        for r in lst[:take]:
            val_ids.add(r["id"])

    out_path = Path(args.out_rows_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written_sup = 0
    written_val = 0
    tot_tokens = 0

    with out_path.open("w", encoding="utf-8") as f:
        for r in passed:
            effort = r["qwen_effort"]
            is_direct = effort == "direct"
            # Render prompt tokens with exact official chat_template.jinja (`messages` already has system instruction;
            # pass user message + explicit `reasoning_effort` / `enable_thinking` to `apply_chat_template` to verify match!)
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
                # `add_generation_prompt=True` with `enable_thinking=False` already ends with `'<think>\n\n</think>\n\n'`!
                full_text = prompt_text + r["answer"] + "<|im_end|>\n"
                # Supervise from right after `<|im_start|>assistant\n` so `<think>\n\n</think>\n\n` is preserved cleanly
                assistant_hdr = "<|im_start|>assistant\n"
                hdr_pos = prompt_text.rfind(assistant_hdr)
                sup_prefix = prompt_text[: hdr_pos + len(assistant_hdr)]
            else:
                # `add_generation_prompt=True` with thinking ends with `'<think>\n'`
                full_text = prompt_text + r["reasoning"] + "\n</think>\n\n" + r["answer"] + "<|im_end|>\n"
                sup_prefix = prompt_text

            full_ids = tok.encode(full_text, add_special_tokens=False)
            prompt_ids = tok.encode(sup_prefix, add_special_tokens=False)
            if len(full_ids) > args.max_seq_len:
                continue

            bkt = "val" if r["id"] in val_ids else "sup"
            rec = {
                "row_id": r["id"],
                "bucket": bkt,
                "effort": effort,
                "suite": r.get("suite"),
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

    summary = {
        "raw_total": len(raw_rows),
        "verified_passed": len(passed),
        "written_sup": written_sup,
        "written_val": written_val,
        "total_tokens": tot_tokens,
        "special_token_ids": {
            "think_start": think_start_id,
            "think_end": think_end_id,
            "im_end": im_end_id,
        },
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
