"""SHA-256 verified Boundary-16 anchor disk store & selective `Qwen3.8-Flash-Next-FP8` shard loader.

Anchor disk budget:
  Each token's Boundary-16 anchor is `[4, 2560]` BF16 = `20,480` bytes (`20 KB/token`).
  `3.5M` tokens = `~71.7 GB` on local NVMe / SSD with zero sidecars or KV caches.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import safetensors.torch as st_torch
import torch


@dataclass
class AnchorEntryMeta:
    row_id: str
    seq_len: int
    prompt_len: int
    effort: str  # "xhigh" | "medium" | "low" | "direct"
    bucket: str  # "sup" | "ret" | "val"
    sha256: str
    rel_path: str


class BoundaryAnchorStore:
    """Manages SHA-256 verified `[L, 4 * D]` BF16 anchor files and packed training batches."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir)
        self.anchors_dir = self.root / "entries"
        self.manifest_path = self.root / "manifest.jsonl"
        self.anchors_dir.mkdir(parents=True, exist_ok=True)
        self._index: Dict[str, AnchorEntryMeta] = {}
        if self.manifest_path.exists():
            for line in self.manifest_path.read_text().splitlines():
                if line.strip():
                    m = AnchorEntryMeta(**json.loads(line))
                    self._index[m.row_id] = m

    def __len__(self) -> int:
        return len(self._index)

    def entries(self, bucket: Optional[str] = None) -> List[AnchorEntryMeta]:
        vals = list(self._index.values())
        return [v for v in vals if v.bucket == bucket] if bucket is not None else vals

    def write_entry(
        self,
        *,
        row_id: str,
        anchor_h: torch.Tensor,  # [L, 4 * D] bf16
        input_ids: torch.Tensor,  # [L] int64 (for next-token targets `input_ids[1:]`)
        prompt_len: int,
        think_mask: Optional[torch.Tensor] = None,  # [L] bool: True on assistant `<think>...</think>` positions
        effort: str = "xhigh",
        bucket: str = "sup",
    ) -> AnchorEntryMeta:
        if anchor_h.ndim == 3 and anchor_h.shape[0] == 1:
            anchor_h = anchor_h.squeeze(0)
        if input_ids.ndim == 2 and input_ids.shape[0] == 1:
            input_ids = input_ids.squeeze(0)
        seq_len = int(anchor_h.shape[0])
        if int(input_ids.shape[0]) != seq_len:
            raise ValueError(f"anchor_h len {seq_len} != input_ids len {input_ids.shape[0]}")

        rel = f"entries/{row_id}.safetensors"
        out_path = self.root / rel
        tensors = {
            "anchor_h": anchor_h.detach().to(torch.bfloat16).cpu().contiguous(),
            "input_ids": input_ids.detach().to(torch.int64).cpu().contiguous(),
        }
        if think_mask is not None:
            tm = think_mask.squeeze(0) if think_mask.ndim == 2 else think_mask
            tensors["think_mask"] = tm.detach().to(torch.bool).cpu().contiguous()

        st_torch.save_file(tensors, str(out_path))
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        meta = AnchorEntryMeta(
            row_id=str(row_id),
            seq_len=seq_len,
            prompt_len=int(prompt_len),
            effort=str(effort),
            bucket=str(bucket),
            sha256=sha,
            rel_path=rel,
        )
        self._index[meta.row_id] = meta
        with self.manifest_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(meta)) + "\n")
        return meta

    def load_entry(
        self, row_id: str, *, verify_sha256: bool = True, device: torch.device | str = "cpu"
    ) -> Tuple[AnchorEntryMeta, Dict[str, torch.Tensor]]:
        meta = self._index[row_id]
        fpath = self.root / meta.rel_path
        if verify_sha256:
            actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
            if actual != meta.sha256:
                raise ValueError(f"Corrupted anchor file {fpath}: expected {meta.sha256}, got {actual}")
        tensors = st_torch.load_file(str(fpath), device=str(device))
        return meta, tensors


def select_fp8_shard_filenames(
    weight_map: Dict[str, str],
    *,
    mode: str = "suffix",  # "prelude" | "suffix" | "full_text"
    core_start: int = 16,
) -> List[str]:
    """Filter `model.safetensors.index.json`'s `weight_map` so Stage 1 downloads ONLY required shards."""
    needed_files = set()
    layer_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.")

    for key, shard_file in weight_map.items():
        if key.startswith("model.visual.") or key.startswith("mtp."):
            continue
        m = layer_re.match(key)
        if mode == "prelude":
            if key.startswith("model.language_model.embed_tokens.") or (m and int(m.group(1)) < core_start):
                needed_files.add(shard_file)
        elif mode == "suffix":
            if (
                key.startswith("lm_head.")
                or key.startswith("model.language_model.hyper_connection_mixer.")
                or (m and int(m.group(1)) >= core_start)
            ):
                needed_files.add(shard_file)
        elif mode == "full_text":
            needed_files.add(shard_file)
        else:
            raise ValueError(f"Unknown shard mode {mode!r}")

    return sorted(needed_files)


def download_fp8_shards_selective(
    repo_id: str = "Qwen/Qwen3.8-Flash-Next-FP8",
    local_dir: str | Path = "/workspace/models/Qwen3.8-Flash-Next-FP8",
    *,
    mode: str = "suffix",
    core_start: int = 16,
) -> Path:
    """Fast `hf_transfer`-accelerated selective shard download for H200 pods."""
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from huggingface_hub import hf_hub_download, snapshot_download

    dst = Path(local_dir)
    dst.mkdir(parents=True, exist_ok=True)
    idx_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json", local_dir=str(dst))
    index_data = json.loads(Path(idx_path).read_text())
    shards = select_fp8_shard_filenames(index_data["weight_map"], mode=mode, core_start=core_start)

    allow = [
        "*.json",
        "*.jinja",
        "*.txt",
        "*.model",
        *shards,
    ]
    snapshot_download(repo_id=repo_id, local_dir=str(dst), allow_patterns=allow)
    return dst
