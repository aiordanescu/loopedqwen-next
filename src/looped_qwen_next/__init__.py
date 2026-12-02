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
from .mlx_sidecar import MlxLoopedQwen4Adapter
from .model import (
    LoopedQwen4Exp,
    convert_alesha_v3_state_dict,
    export_alesha_v3_state_dict,
    infer_loop_config_from_ckpt,
    is_alesha_v3_state_dict,
    resolve_checkpoint_spec,
)

__all__ = [
    "ChunkedHeadCEKLStop",
    "FourStreamWorkspaceEntry",
    "GroupedCrossPassMixer",
    "GroupedRMSNorm",
    "HorizonLoRALinear",
    "LoopNextConfig",
    "LoopedQwen4Exp",
    "MlxLoopedQwen4Adapter",
    "apply_loop_cd_hidden",
    "chunked_head_ce_kl_stop",
    "clamp_pass_slot",
    "convert_alesha_v3_state_dict",
    "export_alesha_v3_state_dict",
    "infer_loop_config_from_ckpt",
    "is_alesha_v3_state_dict",
    "resolve_checkpoint_spec",
    "rms_match",
]
