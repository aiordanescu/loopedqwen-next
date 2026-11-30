"""Looped Qwen3.8-Flash-Next (qwen4_exp) training, kernel, and evaluation package."""

from .loop_math import (
    ChunkedHeadCEKLStop,
    FourStreamWorkspaceEntry,
    GroupedCrossPassMixer,
    GroupedRMSNorm,
    HorizonLoRALinear,
    LoopNextConfig,
    apply_loop_cd_hidden,
    chunked_head_ce_kl_stop,
    clamp_pass_slot,
    rms_match,
)

__all__ = [
    "ChunkedHeadCEKLStop",
    "FourStreamWorkspaceEntry",
    "GroupedCrossPassMixer",
    "GroupedRMSNorm",
    "HorizonLoRALinear",
    "LoopNextConfig",
    "apply_loop_cd_hidden",
    "chunked_head_ce_kl_stop",
    "clamp_pass_slot",
    "rms_match",
]
