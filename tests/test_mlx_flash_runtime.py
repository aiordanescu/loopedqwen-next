"""Unit & parity tests for the Apple Silicon `mlx_flash` runtime and `pack_resolver`."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from mlx_flash.pack_resolver import (
    default_hf_repo_for_ram,
    is_valid_mlx_qwen_next_dir,
    select_bits_for_ram,
)


def test_pack_resolver_ram_tiers(tmp_path: Path) -> None:
    assert select_bits_for_ram(64) == "3"
    assert select_bits_for_ram(96) == "4"
    assert select_bits_for_ram(128) == "4"
    assert select_bits_for_ram(192) == "8"
    assert select_bits_for_ram(512) == "8"
    assert select_bits_for_ram(128, "6bit") == "6"

    assert "3.3bpw" in default_hf_repo_for_ram(64)
    assert "4.7bpw" in default_hf_repo_for_ram(128)
    assert "8bit" in default_hf_repo_for_ram(256)

    # Reject FP8 / NVFP4 CUDA dirs
    fp8_dir = tmp_path / "Qwen3.8-Flash-Next-FP8"
    fp8_dir.mkdir()
    (fp8_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_exp", "quantization_config": {"quant_method": "fp8"}})
    )
    ok, _, _ = is_valid_mlx_qwen_next_dir(fp8_dir)
    assert not ok

    # Accept complete MLX pack dir
    mlx_dir = tmp_path / "Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw"
    mlx_dir.mkdir()
    (mlx_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
                "ngram_table": {"file": "ngram_table.bin", "bits": 4, "group_size": 32},
            }
        )
    )
    (mlx_dir / "model-00001.safetensors").write_bytes(b"\x00" * 64)
    (mlx_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"language_model.lm_head.weight": "model-00001.safetensors"}})
    )
    # Missing ngram_table.bin -> rejected
    ok_missing, _, _ = is_valid_mlx_qwen_next_dir(mlx_dir)
    assert not ok_missing
    # With ngram_table.bin -> accepted
    (mlx_dir / "ngram_table.bin").write_bytes(b"\x00" * 64)
    ok_good, bits, _ = is_valid_mlx_qwen_next_dir(mlx_dir)
    assert ok_good and bits == 4


def test_mlx_flash_end_to_end_and_speculative() -> None:
    mx = pytest.importorskip("mlx.core")
    from mlx_flash.looped_qwen38_flash import FlashLoopConfig, LoopedQwen38Flash
    from mlx_flash.qwen4_exp_mlx import Model, ModelArgs
    from mlx_flash.speculative_flash import attach_mtp, mtp_speculative_generate

    tiny_cfg = {
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 64,
            "num_hidden_layers": 12,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 128,
            "max_position_embeddings": 1024,
            "full_attention_interval": 4,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "hc_count": 4,
            "hc_lowrank": 16,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "ple_layer_ids": [2],
            "ple_embed_dim": 64,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 64,
            "make_ngram_vocab_size_divisible_by": 16,
            "eos_token_id": 2,
            "mtp_num_experts": 4,
            "mtp_num_experts_per_tok": 2,
        },
    }
    base = Model(ModelArgs.from_dict(tiny_cfg))
    mx.eval(base.parameters())

    lcfg = FlashLoopConfig(
        core_start=4,
        core_end=8,
        num_passes=2,
        mixer_rank=16,
        entry_rank=16,
        lora_rank=4,
        router_lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=2,
        max_passes=4,
        t_max=4,
    )
    looped = LoopedQwen38Flash(base, lcfg)
    looped.eval()
    mx.eval(looped.parameters())

    toks = mx.array([[5, 11, 23, 41, 7, 19, 31, 3]], dtype=mx.int32)
    lg_t1 = looped.forward(toks, num_passes=1, deep_supervision=False)
    lg_t2 = looped.forward(toks, num_passes=2, deep_supervision=False)
    lg_t3 = looped.forward(toks, num_passes=3, deep_supervision=False)
    mx.eval(lg_t1, lg_t2, lg_t3)

    # Zero-init step-0 exact identity across T=1, 2, 3
    assert float(mx.max(mx.abs(lg_t1 - lg_t2)).item()) == 0.0
    assert float(mx.max(mx.abs(lg_t1 - lg_t3)).item()) == 0.0

    # Non-zero adapter weights + cached vs uncached parity + QSACache deepcopy safety
    looped.workspace_entry.g_state_base = mx.ones_like(looped.workspace_entry.g_state_base) * 0.25
    looped._mark_adapters_dirty()
    mx.eval(looped.parameters())

    lg_full = looped.forward(toks, num_passes=2, deep_supervision=False)
    cache = looped.make_loop_cache(2)
    _ = looped.forward(toks[:, :5], cache=cache, num_passes=2, deep_supervision=False)
    cache_copy = copy.deepcopy(cache)
    lg_step = looped.forward(toks[:, 5:], cache=cache, num_passes=2, deep_supervision=False)
    lg_step_copy = looped.forward(toks[:, 5:], cache=cache_copy, num_passes=2, deep_supervision=False)
    mx.eval(lg_full, lg_step, lg_step_copy)
    assert float(mx.max(mx.abs(lg_full[:, 5:, :] - lg_step)).item()) < 1e-4
    assert float(mx.max(mx.abs(lg_step - lg_step_copy)).item()) == 0.0

    # Lossless MTP speculative decoding matches greedy autoregressive decoding bit-for-bit
    attach_mtp(looped, freeze_pretrained=True)
    looped.eval()
    prompt_list = [5, 11, 23, 41, 7]
    spec_tokens, stats = mtp_speculative_generate(
        looped, prompt_list, max_tokens=6, num_passes=2, num_draft=1
    )
    ar_cache = looped.make_loop_cache(2)
    cur = mx.array([prompt_list], dtype=mx.int32)
    ar_tokens = []
    for _ in range(6):
        out_lg = looped.forward(cur, cache=ar_cache, num_passes=2, deep_supervision=False)
        nxt = int(mx.argmax(out_lg[0, -1]).item())
        ar_tokens.append(nxt)
        cur = mx.array([[nxt]], dtype=mx.int32)
    assert spec_tokens == ar_tokens
    assert stats.emitted_tokens == 6


def test_metadata_dual_format_parsing() -> None:
    pytest.importorskip("mlx.core")
    from mlx_flash.looped_qwen38_flash import FlashLoopConfig

    v3_meta = {
        "version": 3,
        "T_max": 9,
        "loop_config": {
            "mode": "gated_workspace",
            "core_start": 16,
            "core_end": 32,
            "num_passes": 2,
            "max_passes": 8,
            "lora_moe_router": True,
            "router_lora_rank": 16,
            "coda_router_lora_rank": 16,
        },
    }
    c3 = FlashLoopConfig.from_metadata(v3_meta)
    assert c3.num_passes == 2
    assert c3.t_max == 9
    assert c3.s_hat_mode == "mul_ref_rms"
    assert c3.mixer_source == "core_exit"

    v1_meta = {
        "format": "looped-qwen4-exp-v1",
        "version": 1,
        "loop_config": {
            "core_start": 16,
            "core_end": 32,
            "num_passes": 3,
            "max_trained_passes": 3,
            "mixer_layers": [19, 23, 27, 31],
            "gate_lora_rank": 8,
            "loop_cd_omega": 0.15,
            "loop_cd_ref": "first",
        },
    }
    c1 = FlashLoopConfig.from_metadata(v1_meta)
    assert c1.num_passes == 3
    assert c1.t_max == 3
    assert c1.s_hat_mode == "rms_match"
    assert c1.mixer_source == "layer_tap"
    assert c1.mixer_layers == (19, 23, 27, 31)
    assert c1.router_lora_rank == 8
    assert c1.coda_router_lora_rank == 0
