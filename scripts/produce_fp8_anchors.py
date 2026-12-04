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
    ap.add_argument("--think-start-id", type=int, default=248068)
    ap.add_argument("--think-end-id", type=int, default=248069)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from looped_qwen_next.anchor_store import load_qwen4_fp8_causal_lm_selective

    # Auto-detect VRAM: on >=115 GB H200/B200 (48L Flash-Next) or >=65 GB H100/NVL (40L Qwen4-35B-A3B, 20.5 GiB PLE + 10.5 GiB L0..11),
    # keep PLE in HBM; otherwise park PLE in host RAM so Prelude runs cleanly on any GPU!
    raw_cfg = json.loads((Path(args.model_path) / "config.json").read_text(encoding="utf-8"))
    n_layers_cfg = int(raw_cfg.get("text_config", raw_cfg).get("num_hidden_layers", 48))
    ple_hbm_floor = 65.0 if n_layers_cfg <= 40 else 115.0
    vram_gib = (torch.cuda.get_device_properties(device).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    ple_dev = device if (device.type != "cuda" or vram_gib >= ple_hbm_floor) else torch.device("cpu")
    print(f"[anchor-init] device={device} vram_gib={vram_gib:.1f} layers={n_layers_cfg} ple_device={ple_dev}", flush=True)

    base_lm = load_qwen4_fp8_causal_lm_selective(
        args.model_path,
        mode="prelude",
        core_start=args.core_start,
        compute_dtype=torch.bfloat16,
        device=device,
        ple_device=ple_dev,
    )
    assert args.core_start % 4 == 0 and args.core_start >= 4, f"core_start={args.core_start} must be a multiple of 4 >= 4"
    assert all((int(pid) - 1) < args.core_start for pid in (getattr(base_lm.config, "ple_layer_ids", None) or ())), (
        f"All ple_layer_ids {getattr(base_lm.config, 'ple_layer_ids', None)} must stay inside prelude < {args.core_start}"
    )
    loop_cfg = LoopNextConfig(
        hidden_size=int(base_lm.config.hidden_size),
        hc_count=int(base_lm.config.hc_count),
        core_start=args.core_start,
        core_end=args.core_start,
        mixer_layers=(),
        coda_lora_layers=0,
        coda_lora_rank=0,
    )
    model = LoopedQwen4Exp(base_lm, loop_cfg)
    model.eval()

    store = BoundaryAnchorStore(args.anchor_store)
    existing = {m.row_id for m in store.entries()}

    t0 = time.perf_counter()
    total_tok = 0
    written = 0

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

            stream_h = model.produce_boundary_anchor(input_ids)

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
            if written % 20 == 0 or written == 1:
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
