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

    # Isolate vLLM AOT/Inductor compile cache per `(num_passes, control_t1)` topology
    # so 48L (`VLLM_LOOPED_CONTROL_T1=1`), 64L (`T=2`), and 80L (`T=3`) never collide on cached AOT graphs.
    ctrl = os.environ.get("VLLM_LOOPED_CONTROL_T1", "0").strip().lower() in ("1", "true", "yes")
    num_p = "1" if ctrl else os.environ.get("VLLM_LOOPED_NUM_PASSES", "auto").strip()
    topo_tag = f"loop_T{num_p}_ctrl{int(ctrl)}"
    base_cache = os.path.expanduser(os.environ.get("VLLM_CACHE_ROOT", "~/.cache/vllm"))
    if topo_tag not in base_cache:
        os.environ["VLLM_CACHE_ROOT"] = os.path.join(base_cache, topo_tag)

    causal_ref = "vllm_looped_qwen4_exp.modeling_looped_qwen4_exp:LoopedQwen4ExpForCausalLM"
    cond_ref = "vllm_looped_qwen4_exp.modeling_looped_qwen4_exp:LoopedQwen4ExpForConditionalGeneration"
    for cname in ("LoopedQwen4ExpForCausalLM", "LoopedQwen4MoeForCausalLM"):
        ModelRegistry.register_model(cname, causal_ref)
    for cname in ("LoopedQwen4ExpForConditionalGeneration", "LoopedQwen4MoeForConditionalGeneration"):
        ModelRegistry.register_model(cname, cond_ref)

    # Register vLLM V1 hybrid-cache & PLE CPU-offload mappings for LoopedQwen4Exp / LoopedQwen4Moe
    try:
        from vllm.model_executor.models import config as _model_cfg

        cfg_map = getattr(_model_cfg, "MODELS_CONFIG_MAP", None)
        if isinstance(cfg_map, dict):
            if "Qwen4ExpForCausalLM" in cfg_map:
                cfg_map["LoopedQwen4ExpForCausalLM"] = cfg_map["Qwen4ExpForCausalLM"]
                cfg_map["LoopedQwen4MoeForCausalLM"] = cfg_map["Qwen4ExpForCausalLM"]
            if "Qwen4ExpForConditionalGeneration" in cfg_map:
                cfg_map["LoopedQwen4ExpForConditionalGeneration"] = cfg_map["Qwen4ExpForConditionalGeneration"]
                cfg_map["LoopedQwen4MoeForConditionalGeneration"] = cfg_map["Qwen4ExpForConditionalGeneration"]
    except Exception:
        pass

    try:
        from vllm.config import engram as _engram_cfg

        ngram_fields = getattr(_engram_cfg, "_NGRAM_LAYER_FIELDS", None)
        if isinstance(ngram_fields, dict):
            for cname in (
                "LoopedQwen4ExpForCausalLM",
                "LoopedQwen4ExpForConditionalGeneration",
                "LoopedQwen4MoeForCausalLM",
                "LoopedQwen4MoeForConditionalGeneration",
            ):
                ngram_fields[cname] = "ple_layer_ids"
    except Exception:
        pass

    # When VLLM_LOOPED_CKPT is active, optionally alias stock Qwen4Exp / Qwen4Moe architectures so
    # `vllm serve Qwen/Qwen3.8-Flash-Next-FP8` or `Qwen/Qwen4-35B-A3B-FP8` works directly without --hf-overrides.
    if os.environ.get("VLLM_LOOPED_CKPT", "").strip() and os.environ.get(
        "VLLM_LOOPED_OVERRIDE_DEFAULT_ARCH", "1"
    ).strip() not in ("0", "false", "no"):
        ModelRegistry.register_model("Qwen4ExpForCausalLM", causal_ref)
        ModelRegistry.register_model("Qwen4ExpForConditionalGeneration", cond_ref)
        ModelRegistry.register_model("Qwen4MoeForCausalLM", causal_ref)
        ModelRegistry.register_model("Qwen4MoeForConditionalGeneration", cond_ref)


def register() -> None:
    """Entry point for `vllm.general_plugins`."""
    register_vllm_looped_qwen4_exp()
