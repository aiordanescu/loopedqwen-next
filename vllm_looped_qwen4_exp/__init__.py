"""vLLM out-of-tree general plugin for Looped Qwen3.8-Flash-Next (`qwen4_exp`).

Install editable (`pip install -e .`) and invoke via `VLLM_LOOPED_CKPT=/path/to/ckpt.safetensors`.
Uses lazy attribute imports so `vLLM` coordinator & Ray processes never initialize CUDA early.
"""

from __future__ import annotations

import os
from typing import Any

__all__ = [
    "PreFoldedFourStreamEntry",
    "PreFoldedGroupedCrossPassMixer",
    "SlicedLoRALinear",
    "fold_lora_pair_tp",
    "register",
    "register_vllm_looped_qwen4_exp",
]


def __getattr__(name: str) -> Any:
    if name in (
        "PreFoldedFourStreamEntry",
        "PreFoldedGroupedCrossPassMixer",
        "SlicedLoRALinear",
        "fold_lora_pair_tp",
    ):
        from . import layers

        return getattr(layers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register_vllm_looped_qwen4_exp() -> None:
    """Register `LoopedQwen4ExpForCausalLM` & `LoopedQwen4ExpForConditionalGeneration` in vLLM."""
    from vllm import ModelRegistry

    causal_ref = "vllm_looped_qwen4_exp.modeling_looped_qwen4_exp:LoopedQwen4ExpForCausalLM"
    cond_ref = "vllm_looped_qwen4_exp.modeling_looped_qwen4_exp:LoopedQwen4ExpForConditionalGeneration"
    ModelRegistry.register_model("LoopedQwen4ExpForCausalLM", causal_ref)
    ModelRegistry.register_model("LoopedQwen4ExpForConditionalGeneration", cond_ref)

    # Register vLLM V1 hybrid-cache & PLE CPU-offload mappings for LoopedQwen4Exp
    try:
        from vllm.model_executor.models import config as _model_cfg

        cfg_map = getattr(_model_cfg, "MODELS_CONFIG_MAP", None)
        if isinstance(cfg_map, dict):
            if "Qwen4ExpForCausalLM" in cfg_map:
                cfg_map["LoopedQwen4ExpForCausalLM"] = cfg_map["Qwen4ExpForCausalLM"]
            if "Qwen4ExpForConditionalGeneration" in cfg_map:
                cfg_map["LoopedQwen4ExpForConditionalGeneration"] = cfg_map["Qwen4ExpForConditionalGeneration"]
    except Exception:
        pass

    try:
        from vllm.config import engram as _engram_cfg

        ngram_fields = getattr(_engram_cfg, "_NGRAM_LAYER_FIELDS", None)
        if isinstance(ngram_fields, dict):
            ngram_fields["LoopedQwen4ExpForCausalLM"] = "ple_layer_ids"
            ngram_fields["LoopedQwen4ExpForConditionalGeneration"] = "ple_layer_ids"
    except Exception:
        pass

    # When VLLM_LOOPED_CKPT is active, optionally alias stock Qwen4Exp architectures so
    # `vllm serve Qwen/Qwen3.8-Flash-Next-FP8` works directly without --hf-overrides.
    if os.environ.get("VLLM_LOOPED_CKPT", "").strip() and os.environ.get(
        "VLLM_LOOPED_OVERRIDE_DEFAULT_ARCH", "1"
    ).strip() not in ("0", "false", "no"):
        ModelRegistry.register_model("Qwen4ExpForCausalLM", causal_ref)
        ModelRegistry.register_model("Qwen4ExpForConditionalGeneration", cond_ref)


def register() -> None:
    """Entry point for `vllm.general_plugins`."""
    register_vllm_looped_qwen4_exp()
