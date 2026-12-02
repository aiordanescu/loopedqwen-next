"""Looped Qwen3.8-Flash-Next (qwen4_exp) training, kernel, and evaluation package."""

from .mlx_sidecar import MlxLoopedQwen4Adapter

__all__ = ["MlxLoopedQwen4Adapter"]

try:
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
    from .model import (
        LoopedQwen4Exp,
        convert_alesha_v3_state_dict,
        export_alesha_v3_state_dict,
        infer_loop_config_from_ckpt,
        is_alesha_v3_state_dict,
        resolve_checkpoint_spec,
    )

    __all__.extend(
        [
            "ChunkedHeadCEKLStop",
            "FourStreamWorkspaceEntry",
            "GroupedCrossPassMixer",
            "GroupedRMSNorm",
            "HorizonLoRALinear",
            "LoopNextConfig",
            "LoopedQwen4Exp",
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
    )
except ImportError:
    # Pure-MLX Apple Silicon environments do not require PyTorch.
    pass
