#!/usr/bin/env python3
"""Phase 1A: Fast HBM Boundary-16 Anchor Producer (`embed + L0..15 + 51.2 GiB FP8 PLE` -> `20 KB/tok` NVMe).

On `1x H200 (141 GiB)`, `embed_tokens + L0..15 + 51.2 GiB FP8 PLE` totals `~95.7 GiB`, fitting
100% inside HBM3e (`4.8 TB/s`) with `~45 GiB` free. Every document is encoded individually
(preventing cross-document PLE dilated-conv or GDN state bleed) and written with SHA-256 receipts.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from looped_qwen_next.anchor_store import BoundaryAnchorStore
from looped_qwen_next.loop_math import LoopNextConfig
from looped_qwen_next.model import LoopedQwen4Exp


def compute_think_token_mask(input_ids: torch.Tensor, think_start_id: int, think_end_id: int, prompt_len: int) -> torch.Tensor:
    """Mark tokens strictly inside assistant `<think> ... </think>` spans (`next-token` prediction positions)."""
    ids = input_ids.tolist()
    n = len(ids)
    mask = [False] * n
    in_think = False
    for pos in range(max(0, prompt_len - 2), n):
        tok = ids[pos]
        if tok == think_start_id:
            in_think = True
        if in_think and pos >= max(0, prompt_len - 1):
            mask[pos] = True
        if tok == think_end_id:
            in_think = False
    return torch.tensor(mask, dtype=torch.bool)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Produce SHA-256 verified Boundary-16 FP8 anchors")
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--rows-jsonl", type=str, required=True, help="Verified tokenized rows JSONL")
    ap.add_argument("--anchor-store", type=str, required=True)
    ap.add_argument("--core-start", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=24576)
    ap.add_argument("--think-start-id", type=int, default=151667)
    ap.add_argument("--think-end-id", type=int, default=151668)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(args.model_path)
    text_cfg = getattr(cfg, "text_config", cfg)
    # Truncate model config to `core_start` layers BEFORE loading so `L16..47` (`88 GiB`) are never allocated!
    text_cfg.num_hidden_layers = int(args.core_start)
    if hasattr(text_cfg, "layer_types"):
        text_cfg.layer_types = list(text_cfg.layer_types[: args.core_start])

    base_lm = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        config=cfg,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device)
    base_lm.eval()

    # Build lightweight Prelude-only wrapper (`core_start == num_hidden_layers` bypasses core/coda wrapping)
    store = BoundaryAnchorStore(args.anchor_store)
    existing = {m.row_id for m in store.entries()}

    t0 = time.perf_counter()
    total_tok = 0
    written = 0

    text_model = base_lm.model.language_model if hasattr(base_lm.model, "language_model") else base_lm.model

    with torch.no_grad():
        for line in Path(args.rows_jsonl).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row["row_id"])
            if row_id in existing:
                continue

            ids_list = row["input_ids"][: args.max_seq_len]
            prompt_len = min(int(row["prompt_len"]), len(ids_list))
            input_ids = torch.tensor(ids_list, dtype=torch.long, device=device).unsqueeze(0)

            # Run exact Prelude `0 .. core_start - 1` (embed + PLE + 4 macro-blocks)
            embeds = text_model.embed_tokens(input_ids)
            pos = torch.arange(input_ids.shape[1], device=device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
            pos_emb = text_model.rotary_emb(embeds, pos)
            stream_h = embeds.repeat(1, 1, text_model.config.hc_count)
            for lid in range(args.core_start):
                stream_h = text_model.layers[lid](
                    stream_h,
                    position_embeddings=pos_emb,
                    attention_mask=None,
                    conv_mask=None,
                    cache=None,
                    ple_input_ids=input_ids,
                )

            think_mask = compute_think_token_mask(
                input_ids.squeeze(0).cpu(), args.think_start_id, args.think_end_id, prompt_len
            )
            store.write_entry(
                row_id=row_id,
                anchor_h=stream_h.squeeze(0),
                input_ids=input_ids.squeeze(0),
                prompt_len=prompt_len,
                think_mask=think_mask,
                effort=row.get("effort", "xhigh"),
                bucket=row.get("bucket", "sup"),
            )
            total_tok += len(ids_list)
            written += 1
            if written % 50 == 0:
                dt = time.perf_counter() - t0
                print(
                    json.dumps(
                        {"written": written, "total_tokens": total_tok, "tok_per_s": round(total_tok / max(dt, 1e-6), 1)}
                    ),
                    flush=True,
                )

    dt = time.perf_counter() - t0
    print(
        json.dumps(
            {"status": "done", "written": written, "total_tokens": total_tok, "tok_per_s": round(total_tok / max(dt, 1e-6), 1)}
        )
    )


if __name__ == "__main__":
    main()
