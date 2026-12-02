"""Self-contained Apple Silicon (`MLX`) runtime for Looped `Qwen3.8-Flash-Next` (`qwen4_exp`)."""

from .pack_resolver import (
    ADAPTER_VARIANTS,
    DEFAULT_HF_ADAPTER_REPO,
    HF_TIERS_BY_BITS,
    default_hf_repo_for_ram,
    detect_mac_ram_gb,
    find_local_qwen_next_base,
    is_valid_mlx_qwen_next_dir,
    resolve_adapter_checkpoint,
    select_bits_for_ram,
)

__all__ = [
    "ADAPTER_VARIANTS",
    "DEFAULT_HF_ADAPTER_REPO",
    "HF_TIERS_BY_BITS",
    "default_hf_repo_for_ram",
    "detect_mac_ram_gb",
    "find_local_qwen_next_base",
    "is_valid_mlx_qwen_next_dir",
    "resolve_adapter_checkpoint",
    "select_bits_for_ram",
]

try:
    from .looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash
    from .qwen4_exp_mlx import Model, ModelArgs, Qwen4ExpMTP, TextArgs, load_qwen4_exp_model
    from .speculative_flash import (
        SpecDecodeStats,
        attach_mtp,
        clone_cache,
        mtp_speculative_generate,
        mtp_speculative_stream,
        resolve_mtp_files,
    )

    __all__.extend(
        [
            "FlashLoopConfig",
            "LoopedQwen38Flash",
            "Model",
            "ModelArgs",
            "Qwen4ExpMTP",
            "SpecDecodeStats",
            "TextArgs",
            "attach_mtp",
            "clone_cache",
            "load_qwen4_exp_model",
            "mtp_speculative_generate",
            "mtp_speculative_stream",
            "resolve_mtp_files",
        ]
    )
except ImportError:
    # Allows `pack_resolver` CLI to run under system python3 before `mlx` is installed.
    pass
