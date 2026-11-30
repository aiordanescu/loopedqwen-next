"""vLLM out-of-tree model plugin for Looped Qwen3.8-Flash-Next (`qwen4_exp`).

Install editable (`pip install -e .`) and invoke via `VLLM_LOOPED_CKPT=/path/to/ckpt.safetensors`
or `register_vllm_looped_qwen4_exp()`.
"""

from .layers import (
    PreFoldedFourStreamEntry,
    PreFoldedGroupedCrossPassMixer,
    SlicedLoRALinear,
    fold_lora_pair_tp,
)

__all__ = [
    "PreFoldedFourStreamEntry",
    "PreFoldedGroupedCrossPassMixer",
    "SlicedLoRALinear",
    "fold_lora_pair_tp",
    "register_vllm_looped_qwen4_exp",
]


def register_vllm_looped_qwen4_exp() -> None:
    """Register `LoopedQwen4ExpForCausalLM` & `LoopedQwen4ExpForConditionalGeneration` in vLLM."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "LoopedQwen4ExpForCausalLM",
        "vllm_looped_qwen4_exp.modeling_looped_qwen4_exp:LoopedQwen4ExpForCausalLM",
    )
    ModelRegistry.register_model(
        "LoopedQwen4ExpForConditionalGeneration",
        "vllm_looped_qwen4_exp.modeling_looped_qwen4_exp:LoopedQwen4ExpForConditionalGeneration",
    )
