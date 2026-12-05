"""Phase 0 Verification Suite for `loopedqwen-next` (`qwen4_exp`).

Covers all Gate-0 invariants & adversarial H200 requirements:
  1. Official `Qwen4ExpForCausalLM` == `LoopedQwen4Exp(T=1)` == `T=2(step0)` == `T=3(step0)` == `T=5(clamped)`
  2. Vectorized sync-free QSA indexer + `O(S * budget)` block-sparse QSA attention == official `Qwen4ExpTextAttention`
  3. `4`-token-aligned multi-document sequence packing (`packed([doc_A, doc_B]) == [standalone(doc_A), standalone(doc_B)]`)
  4. `[128, 128]` `float8_e4m3fn` `FrozenFP8GroupedMoEFn` forward + `dx` + `d_routing_weights` VJP vs FP32 reference
  5. `ChunkedHeadCEKLStop` (`7`-tok chunks) CE + sparse top-K KL + Bernoulli stop-hazard VJP vs unchunked autograd
  6. Multi-pass (`T=3`) BPTT analytical gradients (with & without `grad_checkpoint`) vs central finite differences
  7. SHA-256 checkpoint round-trip + `vllm_looped_qwen4_exp` `LoopedQwen4ExpController` parity & fixed-pointer hot-reload
  8. Official `chat_template.jinja` prompt/turn parity + `pcgaming` execution verifier & 8/13-gram decontaminator
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Tuple

import pytest
import torch
import torch.nn.functional as F
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

from looped_qwen_next.anchor_store import BoundaryAnchorStore, select_fp8_shard_filenames
from looped_qwen_next.h200_kernels import (
    FrozenFP8GroupedMoEFn,
    block_sparse_qsa_attention,
    dequant_fp8_block_single,
    pack_documents_4tok_aligned,
    patched_qwen4_attention_forward,
    qsa_selection_to_bool_mask,
    vectorized_qsa_indexer_forward,
)
from looped_qwen_next.loop_math import LoopNextConfig, chunked_head_ce_kl_stop
from looped_qwen_next.model import LoopedQwen4Exp
from vllm_looped_qwen4_exp.modeling_looped_qwen4_exp import (
    LoopedQwen4ExpController,
    VllmLoopNextRuntimeConfig,
)


def make_tiny_qwen4_exp(
    num_layers: int = 12,
    dtype: torch.dtype = torch.float32,
    seed: int = 17,
) -> Tuple[Qwen4ExpTextConfig, Qwen4ExpForCausalLM]:
    """Build a 12-layer (`3` macro-blocks of `3 GDN + 1 QSA`) `Qwen4ExpForCausalLM` on CPU/CUDA."""
    torch.manual_seed(seed)
    layer_types = ["indexed_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)]
    cfg = Qwen4ExpTextConfig(
        vocab_size=96,
        hidden_size=64,
        num_hidden_layers=num_layers,
        full_attention_interval=4,
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hc_count=4,
        hc_lowrank=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=8,
        num_experts_per_tok=4,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        seed=1234,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,  # 2 blocks of 4 tokens -> exercises sparse top-k selection for S > 8!
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        output_gate_type="sigmoid",
        partial_rotary_factor=0.25,
        rope_parameters={
            "rope_theta": 10000.0,
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        attention_bias=False,
        norm_topk_prob=True,
    )
    cfg._attn_implementation = "eager"
    model = Qwen4ExpForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("mlp.gate.weight"):
                p.normal_(0, 0.8)  # distinct router logits to prevent top-k tie noise
            elif p.dim() >= 2:
                p.normal_(0, 0.06)
            elif n.endswith("A_log"):
                p.uniform_(-2.0, 0.2)
            elif n.endswith("dt_bias"):
                p.normal_(0, 0.3)
            elif "norm" in n:
                p.normal_(0, 0.15)
            else:
                p.normal_(0, 0.15)
    model = model.to(dtype)
    return cfg, model


def make_tiny_loop_cfg(num_passes: int = 3, grad_checkpoint: bool = True) -> LoopNextConfig:
    return LoopNextConfig(
        core_start=4,
        core_end=8,
        num_passes=num_passes,
        max_passes=6,
        max_trained_passes=4,
        hc_count=4,
        hidden_size=64,
        entry_rank=16,
        mixer_rank=16,
        mixer_layers=(7,),  # Macro-block QSA boundary inside core 4..7
        lora_rank=4,
        lora_alpha=8.0,
        coda_lora_rank=4,
        coda_lora_layers=4,
        grad_checkpoint=grad_checkpoint,
    )


def test_stock_t1_and_step0_bit_identity():
    _, base_lm = make_tiny_qwen4_exp(dtype=torch.float32)
    ref_lm = copy.deepcopy(base_lm).eval()
    loop_model = LoopedQwen4Exp(base_lm, make_tiny_loop_cfg(num_passes=3)).eval()

    # 1. Exact parity vs unmodified HF Qwen4ExpForCausalLM (seq_len=8 <= budget avoids ReLU(dot)==0.0 topk order ties)
    ids_short = torch.randint(3, 90, (2, 8), dtype=torch.long)
    with torch.no_grad():
        ref_logits = ref_lm(input_ids=ids_short).logits
        l_short_t1 = loop_model(ids_short, num_passes=1)
    assert torch.allclose(ref_logits, l_short_t1, atol=1e-5, rtol=1e-5), (ref_logits - l_short_t1).abs().max().item()

    # 2. Exact bit-identity across T=1, T=2, T=3, T=5 (past QSA budget=8!) at step 0 in eval mode
    input_ids = torch.randint(3, 90, (2, 22), dtype=torch.long)
    with torch.no_grad():
        l_t1 = loop_model(input_ids, num_passes=1)
        l_t2 = loop_model(input_ids, num_passes=2)
        l_t3 = loop_model(input_ids, num_passes=3)
        l_t5 = loop_model(input_ids, num_passes=5)  # Exceeds max_trained_passes=4 -> tests slot clamping!

    assert torch.equal(l_t1, l_t2)
    assert torch.equal(l_t1, l_t3)
    assert torch.equal(l_t1, l_t5)

    # 3. Verify Boundary-4 cached anchor forward matches live stem bit-for-bit
    with torch.no_grad():
        anchor = loop_model.produce_boundary_anchor(input_ids)
        loop_model.unload_prelude_and_ple()
        assert loop_model.prelude_unloaded
        from_anchor = loop_model.lm_head(loop_model.forward_from_anchor(anchor, num_passes=3).last_hidden_state)
    assert torch.equal(l_t3, from_anchor)


def test_vectorized_qsa_and_sparse_gather_exact_parity():
    cfg, base_lm = make_tiny_qwen4_exp(dtype=torch.float32)
    attn_ref = copy.deepcopy(base_lm.model.layers[3].self_attn).eval()
    attn_fast = copy.deepcopy(attn_ref).eval()

    bsz, seq_len = 2, 23  # > indexer_budget=8, non-multiple of 4 to test incomplete tail handling!
    torch.manual_seed(99)
    # Give distinct scores so topk has zero ties
    x = torch.randn(bsz, seq_len, cfg.hidden_size)
    pos3 = torch.arange(seq_len).view(1, 1, seq_len).expand(3, bsz, seq_len)
    pos_emb = base_lm.model.rotary_emb(x, pos3)

    causal_bool = torch.tril(torch.ones((bsz, 1, seq_len, seq_len), dtype=torch.bool))
    causal_float = torch.zeros((bsz, 1, seq_len, seq_len), dtype=torch.float32).masked_fill(
        ~causal_bool, torch.finfo(torch.float32).min
    )

    with torch.no_grad():
        ref_mask = attn_ref.indexer(x, pos_emb, causal_bool, cache=None)
        sel = vectorized_qsa_indexer_forward(attn_fast.indexer, x, pos_emb)
        fast_mask = qsa_selection_to_bool_mask(sel, seq_len, seq_len, x.device)
        assert torch.equal(ref_mask, fast_mask), "Vectorized QSA boolean mask diverged from HF reference!"

        ref_out, _ = attn_ref(x, pos_emb, attention_mask=causal_float, cache=None)
        fast_out, _ = patched_qwen4_attention_forward(attn_fast, x, pos_emb)
        assert torch.allclose(ref_out, fast_out, atol=1e-5, rtol=1e-5)

        # Now force the long-sequence `O(S * budget)` block-gather path (`dense_threshold=0, q_chunk_size=5`)!
        q_s, gate = torch.chunk(attn_fast.q_proj(x).view(bsz, seq_len, -1, attn_fast.head_dim * 2), 2, dim=-1)
        q_s = attn_fast.q_norm(q_s.view(bsz, seq_len, -1, attn_fast.head_dim)).transpose(1, 2)
        k_s = attn_fast.k_norm(attn_fast.k_proj(x).view(bsz, seq_len, -1, attn_fast.head_dim)).transpose(1, 2)
        v_s = attn_fast.v_proj(x).view(bsz, seq_len, -1, attn_fast.head_dim).transpose(1, 2)
        from looped_qwen_next.h200_kernels import _apply_partial_rope

        cos, sin = pos_emb
        q_s = _apply_partial_rope(q_s, cos, sin, unsqueeze_dim=1)
        k_s = _apply_partial_rope(k_s, cos, sin, unsqueeze_dim=1)
        sparse_raw = block_sparse_qsa_attention(
            q_s, k_s, v_s, sel, attn_fast.scaling, q_chunk_size=5, dense_threshold=0
        )
        sparse_out = attn_fast.o_proj(sparse_raw.reshape(bsz, seq_len, -1) * torch.sigmoid(gate.reshape(bsz, seq_len, -1)))
        assert torch.allclose(ref_out, sparse_out, atol=1e-5, rtol=1e-5), (ref_out - sparse_out).abs().max().item()


def test_4tok_aligned_packed_multidoc_exact_isolation():
    """Verify `packed([doc_A, doc_B]) == [standalone(doc_A), standalone(doc_B)]` at `T=3` with active adapters!"""
    _, base_lm = make_tiny_qwen4_exp(dtype=torch.float32, seed=31)
    loop_model = LoopedQwen4Exp(base_lm, make_tiny_loop_cfg(num_passes=3, grad_checkpoint=False))
    # Activate non-zero gates, mixers, and LoRA weights so all recurrent paths are live!
    with torch.no_grad():
        for name, p in loop_model.trainable_named_parameters():
            if "lora_b" in name or "g_state" in name or "g_mix" in name or "gamma" in name or "dkappa" in name:
                p.normal_(0, 0.15)
    loop_model.eval()

    torch.manual_seed(101)
    ids_a = torch.randint(3, 90, (1, 9), dtype=torch.long)   # len 9 -> padded to 12
    ids_b = torch.randint(3, 90, (1, 11), dtype=torch.long)  # len 11 -> padded to 12

    with torch.no_grad():
        anc_a = loop_model.produce_boundary_anchor(ids_a)  # [1, 9, 256]
        anc_b = loop_model.produce_boundary_anchor(ids_b)  # [1, 11, 256]

        out_a = loop_model.forward_from_anchor(anc_a, num_passes=3).last_hidden_state  # [1, 9, 64]
        out_b = loop_model.forward_from_anchor(anc_b, num_passes=3).last_hidden_state  # [1, 11, 64]

        specs = pack_documents_4tok_aligned([9, 11], pack_len=24)
        assert len(specs) == 1
        sp = specs[0]
        # Both 9 and 11 pad to 12 (`align_up(9,4)=12`, `align_up(11,4)=12`), so stable FFD keeps `[0, 1]`!
        assert sp.doc_indices == [0, 1]
        packed_anc = torch.zeros((1, 24, loop_model.loop_cfg.stream_dim), dtype=torch.float32)
        packed_anc[:, 0:9, :] = anc_a
        packed_anc[:, 12:23, :] = anc_b

        out_packed = loop_model.forward_from_anchor(
            packed_anc,
            position_ids=sp.position_ids,
            num_passes=3,
            doc_ids=sp.doc_ids,
            cu_seqlens=sp.cu_seqlens,
        ).last_hidden_state

    assert torch.allclose(out_packed[:, 0:9, :], out_a, atol=1e-5, rtol=1e-5), (out_packed[:, :9] - out_a).abs().max().item()
    assert torch.allclose(out_packed[:, 12:23, :], out_b, atol=1e-5, rtol=1e-5), (out_packed[:, 12:23] - out_b).abs().max().item()


def test_fp8_grouped_moe_forward_and_vjp():
    torch.manual_seed(55)
    num_experts, hidden_dim, inter_dim, top_k = 4, 256, 128, 2
    n_tok = 19

    gu_f32 = torch.randn(num_experts, 2 * inter_dim, hidden_dim) * 0.2
    dn_f32 = torch.randn(num_experts, hidden_dim, inter_dim) * 0.2
    gu_fp8 = gu_f32.to(torch.float8_e4m3fn)
    dn_fp8 = dn_f32.to(torch.float8_e4m3fn)
    gu_scale = torch.rand(num_experts, (2 * inter_dim) // 128, hidden_dim // 128) * 0.5 + 0.5
    dn_scale = torch.rand(num_experts, hidden_dim // 128, inter_dim // 128) * 0.5 + 0.5

    x1 = (torch.randn(n_tok, hidden_dim) * 0.5).requires_grad_(True)
    rw1 = torch.softmax(torch.randn(n_tok, top_k), dim=-1).requires_grad_(True)
    sel_exp = torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(n_tok)])

    y_fast = FrozenFP8GroupedMoEFn.apply(x1, rw1, sel_exp, gu_fp8, gu_scale, dn_fp8, dn_scale, "silu")
    grad_out = torch.randn_like(y_fast)
    y_fast.backward(grad_out)

    # Exact dequantized autograd reference
    x2 = x1.detach().clone().requires_grad_(True)
    rw2 = rw1.detach().clone().requires_grad_(True)
    y_ref = torch.zeros_like(x2)
    for t in range(n_tok):
        for k_i in range(top_k):
            e = int(sel_exp[t, k_i].item())
            w_gu = dequant_fp8_block_single(gu_fp8[e], gu_scale[e], torch.float32)
            w_dn = dequant_fp8_block_single(dn_fp8[e], dn_scale[e], torch.float32)
            g, u = F.linear(x2[t : t + 1], w_gu).chunk(2, dim=-1)
            eo = F.linear(F.silu(g) * u, w_dn)
            y_ref[t : t + 1] = y_ref[t : t + 1] + rw2[t, k_i] * eo
    y_ref.backward(grad_out)

    assert torch.allclose(y_fast, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(rw1.grad, rw2.grad, atol=1e-4, rtol=1e-4)


def test_chunked_head_ce_kl_bernoulli_stop_vjp_vs_full():
    torch.manual_seed(77)
    bsz, seq_len, dim, vocab = 2, 15, 32, 48
    topk = 12
    stop_ids = (5, 9)
    lam_kl, lam_stop = 0.25, 0.35

    hs1 = (torch.randn(bsz, seq_len, dim, dtype=torch.float32) * 0.4).requires_grad_(True)
    ht = torch.randn(bsz, seq_len, dim, dtype=torch.float32) * 0.4
    w_head = torch.randn(vocab, dim, dtype=torch.float32) * 0.2
    labels = torch.randint(0, vocab, (bsz, seq_len))
    labels[0, :3] = -100
    labels[1, -2:] = -100
    think_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    think_mask[:, 3:11] = True

    res = chunked_head_ce_kl_stop(
        hs1,
        w_head,
        labels,
        h_teacher=ht,
        lam_kl=lam_kl,
        lam_stop=lam_stop,
        stop_mask=think_mask,
        stop_token_ids=stop_ids,
        kl_topk=topk,
        chunk_tokens=7,  # Awkward chunk boundary!
    )
    res["loss"].backward()

    # Exact unchunked PyTorch autograd reference
    hs2 = hs1.detach().clone().requires_grad_(True)
    valid = labels.reshape(-1) != -100
    hs_v = hs2.reshape(-1, dim)[valid]
    ht_v = ht.reshape(-1, dim)[valid]
    tgt_v = labels.reshape(-1)[valid]
    sm_v = think_mask.reshape(-1)[valid].float()

    logp_s = F.log_softmax(hs_v @ w_head.t(), dim=-1)
    logp_t = F.log_softmax(ht_v @ w_head.t(), dim=-1)
    ce_ref = F.nll_loss(logp_s, tgt_v, reduction="mean")

    top_lp_t, top_i = torch.topk(logp_t, k=topk, dim=-1)
    top_p_t = top_lp_t.exp()
    rem_p_t = (1.0 - top_p_t.sum(-1, keepdim=True)).clamp_min(0.0)
    top_lp_s = logp_s.gather(-1, top_i)
    rem_p_s = (1.0 - logp_s.exp().gather(-1, top_i).sum(-1, keepdim=True)).clamp_min(1e-12)
    kl_ref = (
        (top_p_t * (top_lp_t - top_lp_s)).sum(-1, keepdim=True)
        + torch.where(rem_p_t > 1e-12, rem_p_t * (rem_p_t.clamp_min(1e-12).log() - rem_p_s.log()), 0.0)
    ).mean()

    s_idx = torch.tensor(stop_ids)
    q_st = logp_t.exp()[:, s_idx].sum(-1).clamp(1e-7, 1.0 - 1e-7)
    p_st = logp_s.exp()[:, s_idx].sum(-1).clamp(1e-7, 1.0 - 1e-7)
    bern_tok = q_st * (q_st.log() - p_st.log()) + (1.0 - q_st) * (torch.log1p(-q_st) - torch.log1p(-p_st))
    stop_ref = (bern_tok * sm_v).sum() / sm_v.sum()

    loss_ref = ce_ref + lam_kl * kl_ref + lam_stop * stop_ref
    loss_ref.backward()

    assert torch.allclose(res["loss"], loss_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(hs1.grad, hs2.grad, atol=1e-5, rtol=1e-5), (hs1.grad - hs2.grad).abs().max().item()


def test_bptt_gradients_vs_central_finite_differences():
    _, base_lm = make_tiny_qwen4_exp(dtype=torch.float32, seed=42)
    model_ckpt = LoopedQwen4Exp(copy.deepcopy(base_lm), make_tiny_loop_cfg(num_passes=3, grad_checkpoint=True))
    # Verify Step-0 (exact zero-init!) gate gradients are non-zero under full gradient checkpointing!
    model_ckpt.train()
    s0_anc = model_ckpt.produce_boundary_anchor(torch.randint(3, 90, (1, 8), dtype=torch.long))
    s0_out = model_ckpt.forward_from_anchor(s0_anc, num_passes=3, return_teacher_coda=True)
    chunked_head_ce_kl_stop(
        s0_out.last_hidden_state, model_ckpt.lm_head.weight, torch.randint(0, 96, (1, 8)), h_teacher=s0_out.teacher_hidden_state, lam_kl=0.2
    )["loss"].backward()
    _, gp_step0, _ = model_ckpt.parameter_groups()
    assert sum(float(p.grad.abs().sum().item()) for p in gp_step0 if p.grad is not None) > 0.0
    model_ckpt.zero_grad(set_to_none=True)

    # Perturb zero-init gates/lora_b so multi-pass BPTT (`T=3`) carries gradients through every recurrent hop
    torch.manual_seed(123)
    with torch.no_grad():
        for name, p in model_ckpt.trainable_named_parameters():
            if any(k in name for k in ("lora_b", "g_state", "g_mix", "gamma", "dkappa", "pass_delta", "rem_delta")):
                p.normal_(0, 0.08)

    model_nockpt = LoopedQwen4Exp(copy.deepcopy(base_lm), make_tiny_loop_cfg(num_passes=3, grad_checkpoint=False))
    model_nockpt.load_state_dict(model_ckpt.state_dict())

    ids = torch.randint(3, 90, (1, 12), dtype=torch.long)
    labels = torch.randint(0, 96, (1, 12), dtype=torch.long)
    anchor = model_ckpt.produce_boundary_anchor(ids)

    model_ckpt.train()
    model_nockpt.train()

    out_c = model_ckpt.forward_from_anchor(anchor, num_passes=3, return_teacher_coda=True)
    loss_c = chunked_head_ce_kl_stop(
        out_c.last_hidden_state, model_ckpt.lm_head.weight, labels, h_teacher=out_c.teacher_hidden_state, lam_kl=0.2
    )["loss"]
    loss_c.backward()

    out_nc = model_nockpt.forward_from_anchor(anchor, num_passes=3, return_teacher_coda=True)
    loss_nc = chunked_head_ce_kl_stop(
        out_nc.last_hidden_state, model_nockpt.lm_head.weight, labels, h_teacher=out_nc.teacher_hidden_state, lam_kl=0.2
    )["loss"]
    loss_nc.backward()

    # 1. Checkpointed BPTT == Uncheckpointed BPTT across ALL trainable parameters!
    for (n1, p1), (_, p2) in zip(model_ckpt.trainable_named_parameters(), model_nockpt.trainable_named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"Ckpt grad mismatch on {n1}"

    # 2. Central finite differences on representative scalars in every parameter family
    probe_targets = [
        "workspace_entry.g_state_base",
        "workspace_entry.g_state_pass",
        "workspace_entry.g_mix_rem",
        "cross_pass_mixers.7.gamma",
        "layers.4.linear_attn.in_proj_qkv.lora_b",
        "layers.4.linear_attn.in_proj_qkv.pass_delta",
        "layers.7.self_attn.q_proj.lora_b",
        "layers.8.mlp.shared_expert.down_proj.lora_b",
    ]
    param_dict = {model_nockpt._canonical_loop_key(n): p for n, p in model_nockpt.trainable_named_parameters()}
    eps = 1e-3
    model_nockpt.eval()
    for pname in probe_targets:
        p = param_dict[pname]
        analytic = float(p.grad.flatten()[0].item())
        orig_val = float(p.data.flatten()[0].item())
        with torch.no_grad():
            p.data.flatten()[0] = orig_val + eps
            lp = chunked_head_ce_kl_stop(
                model_nockpt.forward_from_anchor(anchor, num_passes=3, return_teacher_coda=True).last_hidden_state,
                model_nockpt.lm_head.weight,
                labels,
                h_teacher=out_nc.teacher_hidden_state,
                lam_kl=0.2,
            )["loss"].item()
            p.data.flatten()[0] = orig_val - eps
            lm = chunked_head_ce_kl_stop(
                model_nockpt.forward_from_anchor(anchor, num_passes=3, return_teacher_coda=True).last_hidden_state,
                model_nockpt.lm_head.weight,
                labels,
                h_teacher=out_nc.teacher_hidden_state,
                lam_kl=0.2,
            )["loss"].item()
            p.data.flatten()[0] = orig_val
        fd = (lp - lm) / (2.0 * eps)
        assert abs(analytic - fd) <= max(2e-3, 2e-2 * abs(fd)), f"FD mismatch on {pname}: analytic={analytic}, fd={fd}"


def test_checkpoint_roundtrip_and_vllm_controller_parity(tmp_path: Path):
    cfg, base_lm = make_tiny_qwen4_exp(dtype=torch.float32, seed=88)
    lcfg = make_tiny_loop_cfg(num_passes=3, grad_checkpoint=False)
    trainer_model = LoopedQwen4Exp(copy.deepcopy(base_lm), lcfg)

    # Train 2 real steps so gates, mixers, and LoRA A/B/pass_delta/rem_delta are all non-trivial
    groups, _, _ = trainer_model.parameter_groups(base_lr=5e-3, gate_lr_mult=20.0)
    opt = torch.optim.AdamW(groups)
    ids = torch.randint(3, 90, (1, 16), dtype=torch.long)
    lbl = torch.randint(0, 96, (1, 16), dtype=torch.long)
    anc = trainer_model.produce_boundary_anchor(ids)

    trainer_model.train()
    for _ in range(2):
        opt.zero_grad()
        out = trainer_model.forward_from_anchor(anc, num_passes=3, return_teacher_coda=True, track_expert_jaccard=True)
        assert out.expert_jaccard is not None and 0.0 <= out.expert_jaccard <= 1.0
        chunked_head_ce_kl_stop(
            out.last_hidden_state, trainer_model.lm_head.weight, lbl, h_teacher=out.teacher_hidden_state, lam_kl=0.2
        )["loss"].backward()
        opt.step()

    ckpt_file = tmp_path / "ckpt_0002.safetensors"
    trainer_model.save_loop_checkpoint(ckpt_file, step=2)
    trainer_model.eval()

    # Load into vLLM controller wrapping a fresh base model (`0 GB` duplicate base weights!)
    vllm_base = copy.deepcopy(base_lm).eval()
    for lid in range(cfg.num_hidden_layers):
        from looped_qwen_next.h200_kernels import FP8RoutedExperts

        vllm_base.model.layers[lid].mlp.experts = FP8RoutedExperts.from_hf_experts(vllm_base.model.layers[lid].mlp.experts)

    extra_lists = [
        torch.nn.ModuleList([copy.deepcopy(vllm_base.model.layers[lid]) for lid in range(lcfg.core_start, lcfg.core_end)])
        for _ in range(2)
    ]
    rcfg = VllmLoopNextRuntimeConfig(
        ckpt_path=str(ckpt_file),
        num_passes=3,
        max_trained_passes=4,
        core_start=lcfg.core_start,
        core_end=lcfg.core_end,
        hc_count=lcfg.hc_count,
        hidden_size=lcfg.hidden_size,
        entry_rank=lcfg.entry_rank,
        mixer_rank=lcfg.mixer_rank,
        mixer_layers=lcfg.mixer_layers,
        lora_rank=lcfg.lora_rank,
        lora_alpha=lcfg.lora_alpha,
        coda_lora_rank=lcfg.coda_lora_rank,
        coda_lora_layers=lcfg.coda_lora_layers,
        fp32_lora_eval=False,
        loop_cd_omega=0.15,
        loop_cd_ref="first",
    )
    ctrl = LoopedQwen4ExpController(
        base_layers=vllm_base.model.layers,
        extra_pass_layers=extra_lists,
        final_mixer=vllm_base.model.hyper_connection_mixer,
        rcfg=rcfg,
        text_cfg=cfg,
        dtype=torch.float32,
        device=torch.device("cpu"),
    ).eval()

    # Check CUDA-Graph pointer stability across `reload_loop_adapter_inplace`!
    ptr_before = ctrl.entries[0].gs_tanh.data_ptr()
    lora_ptr_before = ctrl.extra_pass_layers[0][0].linear_attn.in_proj_qkv.b_t_0.data_ptr()
    ctrl.reload_loop_adapter_inplace(ckpt_file, num_passes=3, cd_omega=0.15)
    assert ctrl.entries[0].gs_tanh.data_ptr() == ptr_before
    assert ctrl.extra_pass_layers[0][0].linear_attn.in_proj_qkv.b_t_0.data_ptr() == lora_ptr_before

    pos3 = torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1)
    pos_emb = vllm_base.model.rotary_emb(vllm_base.model.embed_tokens(ids), pos3)

    def _runner(layer, stream_h, _lid):
        return trainer_model._run_single_layer(layer, stream_h, pos_emb, ple_input_ids=ids)

    with torch.no_grad():
        tr_out = trainer_model(ids, num_passes=3, apply_loop_cd=True, loop_cd_omega=0.15)
        stream0 = vllm_base.model.embed_tokens(ids).repeat(1, 1, cfg.hc_count)
        vllm_h = ctrl.run_recurrent_trunk(stream0, _runner, apply_loop_cd=True)
        vllm_out = vllm_base.lm_head(vllm_h)

    assert torch.allclose(tr_out, vllm_out, atol=1e-5, rtol=1e-5), (tr_out - vllm_out).abs().max().item()


def test_deepinfra_template_and_verifier_suite(tmp_path: Path):
    from pcgaming.verify_and_decontam import BenchmarkDecontaminator, run_sandboxed_unit_tests
    from scripts.deepinfra_eval_and_distill import (
        QWEN4_EFFORT_INSTRUCTIONS,
        build_template_aligned_messages,
        canonicalize_qwen4_assistant_turn,
    )

    # 1. Verify effort system prompt injection & idempotency
    msgs = [{"role": "user", "content": "Solve x^2 = 4"}]
    aligned = build_template_aligned_messages(msgs, effort="xhigh")
    assert aligned[0]["role"] == "system"
    assert aligned[0]["content"] == QWEN4_EFFORT_INSTRUCTIONS["xhigh"]
    assert build_template_aligned_messages(aligned, effort="xhigh") == aligned

    # 2. Verify Direct vs Thinking assistant canonicalization
    _, _, direct_txt = canonicalize_qwen4_assistant_turn("def f(): return 1", None, effort="direct")
    assert direct_txt == "<think>\n\n</think>\n\ndef f(): return 1"
    _, _, think_txt = canonicalize_qwen4_assistant_turn("42", "step 1", effort="xhigh")
    assert think_txt == "<think>\nstep 1\n</think>\n\n42"

    # 3. Verify `TLE -> AC` speedup grader & stub rejection
    ok_stub, info_stub = run_sandboxed_unit_tests("def solve(n):\n    pass", "assert True")
    assert not ok_stub and "stub_pass" in info_stub["reason"]

    fast_code = "def sum_sq(n):\n    return n * (n + 1) * (2 * n + 1) // 6"
    slow_code = "def sum_sq(n):\n    s = 0\n    for i in range(1, n + 1):\n        for _ in range(5):\n            s += i * i\n    return s // 5"
    harness = "for k in (10, 500, 40000):\n    assert sum_sq(k) == k * (k + 1) * (2 * k + 1) // 6"
    ok_ac, info_ac = run_sandboxed_unit_tests(fast_code, harness, baseline_slow_code=slow_code, min_speedup=2.0)
    assert ok_ac, info_ac

    # 4. Verify 8-gram Jaccard & 13-gram decontamination + AnchorStore + selective shard filter
    dec = BenchmarkDecontaminator(
        ["Given an array of integers nums and an integer target return indices of the two numbers such that they add up to target"]
    )
    leaked, reason = dec.is_contaminated(
        "Given an array of integers nums and an integer target return indices of the two numbers"
    )
    assert leaked and "13gram" in reason

    store = BoundaryAnchorStore(tmp_path / "anchors")
    m = store.write_entry(
        row_id="r0",
        anchor_h=torch.randn(8, 256, dtype=torch.bfloat16),
        input_ids=torch.arange(8),
        prompt_len=3,
    )
    _, loaded = store.load_entry(m.row_id, verify_sha256=True)
    assert loaded["anchor_h"].shape == (8, 256)

    wmap = {
        "model.language_model.embed_tokens.weight": "model-00001.safetensors",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0": "ple-00001.safetensors",
        "model.language_model.layers.16.mlp.experts.gate_up_proj": "model-00020.safetensors",
        "lm_head.weight": "model-00060.safetensors",
        "model.visual.blocks.0.attn.qkv.weight": "vision-00001.safetensors",
        "mtp.fc_hidden.weight": "mtp-00001.safetensors",
    }
    assert select_fp8_shard_filenames(wmap, mode="prelude", core_start=16) == ["model-00001.safetensors", "ple-00001.safetensors"]
    assert select_fp8_shard_filenames(wmap, mode="suffix", core_start=16) == ["model-00020.safetensors", "model-00060.safetensors"]


def test_selective_fp8_multishard_prelude_suffix_loader(tmp_path: Path):
    """Verify zero-meta selective FP8 loading (`prelude` -> anchor -> `suffix`) on exact `Qwen4ExpForConditionalGeneration` shard layout."""
    import json
    import safetensors.torch as st_torch
    from looped_qwen_next.anchor_store import load_qwen4_fp8_causal_lm_selective

    # Use 128-divisible dims so `[128, 128]` FP8 block scales exercise the exact real H200 codepath!
    torch.manual_seed(99)
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    cfg = Qwen4ExpTextConfig.from_dict(
        {
            "vocab_size": 96,
            "hidden_size": 128,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "num_hidden_layers": 8,
            "full_attention_interval": 4,
            "layer_types": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(8)],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "hc_count": 4,
            "hc_lowrank": 32,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_compress_ratio": 4,
            "indexer_budget": 8,
            "ple_layer_ids": [2],
            "ple_embed_dim": 64,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 64,
            "make_ngram_vocab_size_divisible_by": 16,
            "split_ngram_parts": 4,
            "output_gate_type": "sigmoid",
            "rope_parameters": {
                "rope_theta": 10000.0,
                "rope_type": "default",
                "partial_rotary_factor": 0.25,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
            "eos_token_id": 2,
            "bos_token_id": 1,
            "pad_token_id": 0,
        }
    )
    ref_lm = Qwen4ExpForCausalLM(cfg).to(torch.float32).eval()

    # Quantize experts + PLE table into multi-shard `Qwen4ExpForConditionalGeneration` layout on disk
    ckpt_dir = tmp_path / "fp8_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    shard_pre: dict[str, torch.Tensor] = {}
    shard_ple: dict[str, torch.Tensor] = {}
    shard_suf: dict[str, torch.Tensor] = {}

    def _quant128(w: torch.Tensor):
        s_inv = (w.abs().amax() / 400.0).clamp_min(1e-5).reshape(1, 1).expand(w.shape[0] // 128, w.shape[1] // 128).contiguous()
        q = (w / s_inv.repeat_interleave(128, 0).repeat_interleave(128, 1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        deq = q.float() * s_inv.repeat_interleave(128, 0).repeat_interleave(128, 1)
        return q, s_inv.float(), deq

    with torch.no_grad():
        for lid in range(8):
            dst = shard_pre if lid < 4 else shard_suf
            exp = ref_lm.model.layers[lid].mlp.experts
            for eid in range(4):
                g_w, u_w = exp.gate_up_proj[eid].chunk(2, dim=0)
                d_w = exp.down_proj[eid]
                gq, gs, gdeq = _quant128(g_w)
                uq, us, udeq = _quant128(u_w)
                dq, ds, ddeq = _quant128(d_w)
                # Write quantized values back into ref_lm so reference matches exact FP8 grid
                exp.gate_up_proj[eid, :128].copy_(gdeq)
                exp.gate_up_proj[eid, 128:].copy_(udeq)
                exp.down_proj[eid].copy_(ddeq)
                pfx = f"model.language_model.layers.{lid}.mlp.experts.{eid}"
                dst[f"{pfx}.gate_proj.weight"] = gq
                dst[f"{pfx}.gate_proj.weight_scale_inv"] = gs
                dst[f"{pfx}.up_proj.weight"] = uq
                dst[f"{pfx}.up_proj.weight_scale_inv"] = us
                dst[f"{pfx}.down_proj.weight"] = dq
                dst[f"{pfx}.down_proj.weight_scale_inv"] = ds

            if ref_lm.model.layers[lid].ple is not None:
                ng = ref_lm.model.layers[lid].ple.ple_embedding
                emb_w = ng.ngram_embedding.weight
                w_scale = (emb_w.abs().amax() / 400.0).clamp_min(1e-5).reshape(1)
                emb_q = (emb_w / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                emb_w.copy_(emb_q.float() * w_scale)
                chunks = torch.chunk(emb_q, 4, dim=0)
                p_pfx = f"model.language_model.layers.{lid}.ple.ple_embedding"
                for s_i, ch in enumerate(chunks):
                    shard_ple[f"{p_pfx}.ngram_embedding.shard_{s_i}.weight"] = ch.contiguous()
                shard_ple[f"{p_pfx}.ngram_embedding.weight_scale"] = w_scale.float()
                shard_ple[f"{p_pfx}.layer_multipliers"] = ng.layer_multipliers
                shard_ple[f"{p_pfx}.ngram_heads_offsets"] = ng.ngram_heads_offsets
                shard_ple[f"{p_pfx}.ngram_heads_vocab_sizes"] = ng.ngram_heads_vocab_sizes

        for k, v in list(ref_lm.state_dict().items()):
            if ".mlp.experts." in k or ".ple_embedding." in k:
                continue
            if k == "lm_head.weight":
                shard_suf[k] = v.clone()
                continue
            sub = k.removeprefix("model.")
            full_k = f"model.language_model.{sub}"
            if sub.startswith(("embed_tokens.", "layers.0.", "layers.1.", "layers.2.", "layers.3.")):
                shard_pre[full_k] = v.clone()
            else:
                shard_suf[full_k] = v.clone()

    st_torch.save_file(shard_pre, str(ckpt_dir / "prelude.safetensors"))
    st_torch.save_file(shard_ple, str(ckpt_dir / "ple.safetensors"))
    st_torch.save_file(shard_suf, str(ckpt_dir / "suffix.safetensors"))

    wmap = {}
    for k in shard_pre:
        wmap[k] = "prelude.safetensors"
    for k in shard_ple:
        wmap[k] = "ple.safetensors"
    for k in shard_suf:
        wmap[k] = "suffix.safetensors"
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
    raw_tcfg = cfg.to_dict()
    raw_tcfg["layer_types"] = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(8)]
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
                "text_config": raw_tcfg,
            }
        )
    )

    # Load ONLY prelude -> compute Boundary-4 anchor -> load ONLY suffix -> verify exact logits!
    pre_lm = load_qwen4_fp8_causal_lm_selective(ckpt_dir, mode="prelude", core_start=4, compute_dtype=torch.float32, device="cpu")
    pre_loop = LoopedQwen4Exp(pre_lm, LoopNextConfig(hidden_size=128, core_start=4, core_end=4, mixer_layers=(), coda_lora_layers=0, coda_lora_rank=0))

    suf_lm = load_qwen4_fp8_causal_lm_selective(ckpt_dir, mode="suffix", core_start=4, compute_dtype=torch.float32, device="cpu", pin_layers="4-5")
    suf_loop = LoopedQwen4Exp(suf_lm, LoopNextConfig(hidden_size=128, core_start=4, core_end=8, mixer_layers=(7,), lora_rank=4, mixer_rank=4, entry_rank=4, coda_lora_layers=0, coda_lora_rank=0))
    suf_loop.unload_prelude_and_ple()

    ids = torch.randint(3, 90, (1, 10), dtype=torch.long)
    with torch.no_grad():
        ref_out = ref_lm(ids).logits
        anchor = pre_loop.produce_boundary_anchor(ids)
        suf_h = suf_loop.forward_from_anchor(anchor, num_passes=2).last_hidden_state
        suf_out = suf_loop.lm_head(suf_h)

    assert torch.allclose(ref_out, suf_out, atol=1e-5, rtol=1e-5), (ref_out - suf_out).abs().max().item()


def test_batched_kv_cached_looped_prefill_equals_decode_and_left_pad():
    """Verify `BatchedLoopedKVGenerator` (`T=3 + LoopCD`) matches uncached `forward` across prefill + decode AND left-padded batches!"""
    from transformers.cache_utils import DynamicCache
    from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator

    _, base_lm = make_tiny_qwen4_exp(dtype=torch.float32, seed=202)
    lcfg = make_tiny_loop_cfg(num_passes=3, grad_checkpoint=False)
    loop_model = LoopedQwen4Exp(base_lm, lcfg)
    torch.manual_seed(203)
    with torch.no_grad():
        for name, p in loop_model.trainable_named_parameters():
            if any(k in name for k in ("lora_b", "g_state", "g_mix", "gamma", "dkappa", "pass_delta", "rem_delta")):
                p.normal_(0, 0.12)
    loop_model.eval()

    gen = BatchedLoopedKVGenerator(loop_model)

    # 1. Exact prefill (len 9) + 5 cached 1-token decode steps == full 14-token uncached forward at T=3 + LoopCD(0.15)!
    seq_full = torch.randint(3, 90, (1, 14), dtype=torch.long)
    with torch.no_grad():
        ref_logits = loop_model(seq_full, num_passes=3, apply_loop_cd=True, loop_cd_omega=0.15)

        b_cache = DynamicCache(config=loop_model.config)
        e_caches = [DynamicCache(config=loop_model.config) for _ in range(2)]
        cs_hist = {}

        pref_logits = gen.step_cached(
            seq_full[:, :9],
            torch.arange(9).unsqueeze(0),
            b_cache,
            e_caches,
            cs_hist,
            num_passes=3,
            apply_loop_cd=True,
            loop_cd_omega=0.15,
            return_all_logits=True,
        )
        dec_steps = [pref_logits]
        for t in range(9, 14):
            step_l = gen.step_cached(
                seq_full[:, t : t + 1],
                torch.tensor([[t]], dtype=torch.long),
                b_cache,
                e_caches,
                cs_hist,
                num_passes=3,
                apply_loop_cd=True,
                loop_cd_omega=0.15,
                return_all_logits=False,
            )
            dec_steps.append(step_l)
        cached_logits = torch.cat(dec_steps, dim=1)

    assert torch.allclose(ref_logits, cached_logits, atol=1e-4, rtol=1e-4), (ref_logits - cached_logits).abs().max().item()

    # 2. Left-padded variable-length batch (`len=7` and `len=13`, crossing 4-token QSA block grids!)
    #    must match standalone greedy `generate_batch` token-for-token!
    p_short = torch.randint(3, 90, (7,), dtype=torch.long).tolist()
    p_long = torch.randint(3, 90, (13,), dtype=torch.long).tolist()

    out_solo_0 = gen.generate_batch([p_short], num_passes=3, loop_cd_omega=0.15, max_new_tokens=6, temperature=0.0, stop_token_ids=())
    out_solo_1 = gen.generate_batch([p_long], num_passes=3, loop_cd_omega=0.15, max_new_tokens=6, temperature=0.0, stop_token_ids=())
    out_batched = gen.generate_batch([p_short, p_long], num_passes=3, loop_cd_omega=0.15, max_new_tokens=6, temperature=0.0, stop_token_ids=())

    assert out_batched[0].token_ids == out_solo_0[0].token_ids, (out_batched[0].token_ids, out_solo_0[0].token_ids)
    assert out_batched[1].token_ids == out_solo_1[0].token_ids, (out_batched[1].token_ids, out_solo_1[0].token_ids)


def test_eval_and_rlvr_pipeline_end_to_end_smoke(tmp_path: Path):
    """Verify `evaluate_on_loaded_generator`, `run_rlvr_on_loaded_actor`, and `run_blackwell_eval_and_rlvr_daemon` imports & execution!"""
    import sys

    root = Path(__file__).resolve().parents[1]
    if str(root / "scripts") not in sys.path:
        sys.path.insert(0, str(root / "scripts"))

    import run_blackwell_eval_and_rlvr_daemon  # noqa: F401
    from eval_vllm_paired import evaluate_on_loaded_generator
    from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator
    from train_fp8_rlvr import run_rlvr_on_loaded_actor

    class _DummyTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            return msgs[-1]["content"]

        def encode(self, txt, add_special_tokens=False):
            return [3 + (ord(c) % 80) for c in txt[:8]] or [4, 5, 6]

        def decode(self, ids, skip_special_tokens=False):
            good = bool(ids and (ids[-1] % 2 == 0))
            ans = "\\boxed{42}" if good else "\\boxed{0}"
            return f"<think>step by step reasoning here</think>\n\n{ans}"

    _, base_lm = make_tiny_qwen4_exp(dtype=torch.float32, seed=303)
    actor = LoopedQwen4Exp(base_lm, make_tiny_loop_cfg(num_passes=3, grad_checkpoint=True)).eval()
    gen = BatchedLoopedKVGenerator(actor)
    tok = _DummyTok()

    items = [
        {"id": "i1", "suite": "lcb_v6_medium_direct52", "qwen_effort": "direct", "prompt": "hi", "verify_type": "aime", "gold_answer": "42", "stock_t1_passed": False},
        {"id": "i2", "suite": "aime_2026", "qwen_effort": "xhigh", "prompt": "solve", "verify_type": "aime", "gold_answer": "42", "stock_t1_passed": True},
    ]
    rep = evaluate_on_loaded_generator(
        gen, tok, items, [("t2", 2, 0.0)], tmp_path / "eval_out", max_tokens_direct=4, max_tokens_xhigh=4
    )
    assert "t2" in rep["arms"]

    ckpt_out = run_rlvr_on_loaded_actor(
        actor, gen, tok, items, tmp_path / "rlvr_out", steps=1, prompts_per_step=1, group_t3=2, group_t1=1, max_gen_tokens=4, max_seq_len=16
    )
    assert ckpt_out.exists()


def test_v2_upgrades_compaction_router_lora_and_pipeline_packed():
    """Verify Option A + B upgrades:
    1. `unwrap_adapters` + `gate_lora_rank=4` + `coda_lora_layers=2` (freezing final readout layers!)
    2. `parameter_groups(lora_lr=2.5e-5, scale_lora_by_out_dim=True)` spectral LR balancing
    3. `forward_from_anchor_pipeline` packed multi-doc parity + `stash_prelude_for_2gpu_sft` / `restore_prelude_for_2gpu_infer`
    4. `BatchedLoopedKVGenerator.generate_batch(..., compact_finished=True)` bit-exactness vs `compact_finished=False`
       when either the padded or unpadded row stops early, with `loop_cd_ref="first"`.
    """
    from looped_qwen_next.infer_cache import (
        BatchedLoopedKVGenerator,
        forward_from_anchor_pipeline,
        restore_prelude_for_2gpu_infer,
        stash_prelude_for_2gpu_sft,
    )

    _, base_lm = make_tiny_qwen4_exp(dtype=torch.float32, seed=404)
    ids_probe = torch.randint(3, 90, (1, 14), dtype=torch.long)
    with torch.no_grad():
        stock_logits = base_lm(ids_probe).logits.clone()

    # Wrap with v1 config (coda=4, gate=0), perturb weights, then unwrap & re-wrap with v2 config (coda=2, gate=4)!
    m_v1 = LoopedQwen4Exp(base_lm, make_tiny_loop_cfg(num_passes=3, grad_checkpoint=False))
    with torch.no_grad():
        for n, p in m_v1.trainable_named_parameters():
            if "lora_b" in n or "g_state" in n:
                p.normal_(0, 0.1)
    unwrapped = m_v1.unwrap_adapters()

    cfg_v2 = LoopNextConfig(
        core_start=4,
        core_end=8,
        num_passes=3,
        max_passes=6,
        max_trained_passes=4,
        hc_count=4,
        hidden_size=64,
        entry_rank=16,
        mixer_rank=16,
        mixer_layers=(7,),
        lora_rank=4,
        lora_alpha=8.0,
        coda_lora_rank=4,
        coda_lora_layers=2,  # Leaves L10..11 frozen beneath lm_head!
        gate_lora_rank=4,    # Enables Core MoE router LoRA!
        loop_cd_ref="first",
        grad_checkpoint=True,
    )
    m_v2 = LoopedQwen4Exp(unwrapped, cfg_v2).eval()
    with torch.no_grad():
        assert torch.allclose(m_v2(ids_probe, num_passes=1), stock_logits, atol=1e-5, rtol=1e-5)
        assert torch.equal(m_v2(ids_probe, num_passes=1), m_v2(ids_probe, num_passes=3))

    groups, _, _ = m_v2.parameter_groups(base_lr=1e-4, lora_lr=2.5e-5, gate_lr_mult=15.0, scale_lora_by_out_dim=True)
    gnames = [g["group_name"] for g in groups]
    assert any(x.startswith("gates") for x in gnames) and "entry_mixers" in gnames and any(x.startswith("lora_x") for x in gnames)
    # QSA q_proj has out_features = 4 * 32 * 2 = 256 > hidden_size=64 -> scaled by sqrt(64/256) = 0.5!
    assert "lora_x0.5" in gnames

    # Perturb v2 weights (including router LoRA!) and verify router grad + packed pipeline parity + stash/restore
    torch.manual_seed(405)
    with torch.no_grad():
        for n, p in m_v2.trainable_named_parameters():
            if any(k in n for k in ("lora_b", "g_state", "g_mix", "gamma", "dkappa")):
                p.normal_(0, 0.12)

    anc_a = m_v2.produce_boundary_anchor(torch.randint(3, 90, (1, 9), dtype=torch.long))
    anc_b = m_v2.produce_boundary_anchor(torch.randint(3, 90, (1, 11), dtype=torch.long))
    sp = pack_documents_4tok_aligned([9, 11], pack_len=24)[0]
    packed_anc = torch.zeros((1, 24, cfg_v2.stream_dim), dtype=torch.float32)
    packed_anc[:, 0:9, :] = anc_a
    packed_anc[:, 12:23, :] = anc_b

    stash = stash_prelude_for_2gpu_sft(m_v2, sft_split_layer=8, dev0="cpu", dev1="cpu")
    m_v2.train()
    h_pipe, t_pipe = forward_from_anchor_pipeline(
        m_v2,
        packed_anc,
        position_ids=sp.position_ids,
        num_passes=3,
        doc_ids=sp.doc_ids,
        cu_seqlens=sp.cu_seqlens,
        return_teacher_coda=True,
    )
    h_pipe.sum().backward()
    router_grads = [p.grad.abs().sum().item() for n, p in m_v2.trainable_named_parameters() if ".mlp.gate." in n and p.grad is not None]
    assert len(router_grads) > 0 and sum(router_grads) > 0.0
    m_v2.zero_grad(set_to_none=True)
    restore_prelude_for_2gpu_infer(m_v2, stash)

    m_v2.eval()
    with torch.no_grad():
        h_ref = m_v2.forward_from_anchor(
            packed_anc, position_ids=sp.position_ids, num_passes=3, doc_ids=sp.doc_ids, cu_seqlens=sp.cu_seqlens
        ).last_hidden_state
        assert torch.allclose(h_pipe.detach(), h_ref, atol=1e-5, rtol=1e-5)

    # Verify active-batch KV+GDN+PLE compaction (`compact_finished=True` == `compact_finished=False`)!
    gen = BatchedLoopedKVGenerator(m_v2)
    p0 = [41, 16, 48, 88, 12, 55, 29]
    p1 = [19, 33, 44, 11, 22, 77, 81, 14, 28, 37, 63, 49, 51, 62, 71, 84, 15]
    solo0 = gen.generate_batch(
        [p0], num_passes=3, loop_cd_omega=0.15, loop_cd_ref="first", max_new_tokens=9, temperature=0.0, stop_token_ids=()
    )
    ref_no_compact = gen.generate_batch(
        [p0, p1], num_passes=3, loop_cd_omega=0.15, loop_cd_ref="first", max_new_tokens=9, temperature=0.0, stop_token_ids=(), compact_finished=False
    )
    assert ref_no_compact[0].token_ids == solo0[0].token_ids
    # Case A: unpadded row 1 hits stop token at step 2 -> leaves left-padded row 0 running compacted!
    stop_tok_row1 = ref_no_compact[1].token_ids[2]
    res_c1 = gen.generate_batch(
        [p0, p1], num_passes=3, loop_cd_omega=0.15, loop_cd_ref="first", max_new_tokens=9, temperature=0.0, stop_token_ids=(stop_tok_row1,), compact_finished=True
    )
    res_nc1 = gen.generate_batch(
        [p0, p1], num_passes=3, loop_cd_omega=0.15, loop_cd_ref="first", max_new_tokens=9, temperature=0.0, stop_token_ids=(stop_tok_row1,), compact_finished=False
    )
    assert res_c1[0].token_ids == res_nc1[0].token_ids and res_c1[1].token_ids == res_nc1[1].token_ids

    # Case B: left-padded row 0 hits stop token at step 1 -> leaves unpadded row 1 running compacted!
    stop_tok_row0 = ref_no_compact[0].token_ids[1]
    res_c0 = gen.generate_batch(
        [p0, p1], num_passes=3, loop_cd_omega=0.15, loop_cd_ref="first", max_new_tokens=9, temperature=0.0, stop_token_ids=(stop_tok_row0,), compact_finished=True
    )
    res_nc0 = gen.generate_batch(
        [p0, p1], num_passes=3, loop_cd_omega=0.15, loop_cd_ref="first", max_new_tokens=9, temperature=0.0, stop_token_ids=(stop_tok_row0,), compact_finished=False
    )
    assert res_c0[0].token_ids == res_nc0[0].token_ids and res_c0[1].token_ids == res_nc0[1].token_ids

    # Case C: chunked prefill (`prefill_chunk_size=5`) == unchunked (`prefill_chunk_size=0`) bit-for-bit,
    # AND `load_loop_checkpoint` on `.eval()` invalidates cached `_eval_b_is_zero` / `_eval_zero_cache`!
    res_unchunked = gen.generate_batch(
        [p0, p1], num_passes=3, loop_cd_omega=0.15, loop_cd_ref="first", max_new_tokens=9, temperature=0.0, stop_token_ids=(), prefill_chunk_size=0
    )
    res_chunked5 = gen.generate_batch(
        [p0, p1], num_passes=3, loop_cd_omega=0.15, loop_cd_ref="first", max_new_tokens=9, temperature=0.0, stop_token_ids=(), prefill_chunk_size=5
    )
    assert res_chunked5[0].token_ids == res_unchunked[0].token_ids and res_chunked5[1].token_ids == res_unchunked[1].token_ids

    ckpt_tmp = Path("/tmp/test_eval_cache_invalidation.safetensors")
    sd_mod = m_v2.loop_state_dict()
    for k in sd_mod:
        if "lora_b" in k or "g_state_base" in k:
            sd_mod[k] = sd_mod[k] + 0.05
    import safetensors.torch as st_torch
    st_torch.save_file(sd_mod, str(ckpt_tmp))
    m_v2.load_loop_checkpoint(ckpt_tmp, verify_sha256=False)
    assert all(mod._eval_b_is_zero is None for mod in m_v2._core_loras + m_v2._coda_loras)
    ckpt_tmp.unlink(missing_ok=True)

    # Case D: verify `ce_doc_norm="sqrt"` (`1 / sqrt(n_sup)`) in `collate_packed_anchor_bin`
    from scripts.train_fp8_sft import collate_packed_anchor_bin
    st_sqrt = BoundaryAnchorStore(Path("/tmp/test_sqrt_ce_store"))
    m_short = st_sqrt.write_entry(row_id="d_short", anchor_h=torch.randn(6, 512, dtype=torch.bfloat16), input_ids=torch.arange(6), prompt_len=2)
    m_long = st_sqrt.write_entry(row_id="d_long", anchor_h=torch.randn(18, 512, dtype=torch.bfloat16), input_ids=torch.arange(18), prompt_len=2)
    b_sqrt = collate_packed_anchor_bin(st_sqrt, [m_short, m_long], 32, 512, torch.device("cpu"), ce_doc_norm="sqrt")
    # d_short has 4 valid targets -> w_tok = 1 / sqrt(4) = 0.5 -> sum = 2.0
    # d_long has 16 valid targets -> w_tok = 1 / sqrt(16) = 0.25 -> sum = 4.0
    import shutil
    shutil.rmtree("/tmp/test_sqrt_ce_store", ignore_errors=True)
    assert abs(float(b_sqrt["ce_weights"].sum().item()) - 6.0) < 1e-5


def test_alesha_v3_checkpoint_dual_format_bit_exact_parity(tmp_path: Path):
    """Verify bit-for-bit parity when loading an `alesha-pro/Looped-Qwen3.8-Flash-Next` (`version: 3`)
    checkpoint (`core_steps.*`, `coda.*`, `dflash_bridges.*`, 1.0-centered RMSNorms, `mul_ref_rms` s_hat,
    `core_exit` 16-layer cross-pass mixers, Core+Coda router LoRAs, and global `LoopCD-Hidden`) across:
      1. Direct reference math matching `alesha-pro/Strata` (`HCPreFoldedWorkspaceEntry` + `HCPreFoldedCrossPassMixer` + global `LoopCD`)
      2. `LoopedQwen4Exp.from_checkpoint(...)` (`forward` + `forward_from_anchor_pipeline`)
      3. `BatchedLoopedKVGenerator` (cached prefill + decode)
      4. `vllm_looped_qwen4_exp` (`resolve_vllm_loop_config` + `LoopedQwen4ExpController`)
      5. `scripts/export_mlx_serve_loop.py` sidecar export
    """
    import json
    import subprocess
    import sys
    import safetensors.torch as st_torch
    from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator, forward_from_anchor_pipeline
    from vllm_looped_qwen4_exp.modeling_looped_qwen4_exp import resolve_vllm_loop_config

    cfg, base_lm = make_tiny_qwen4_exp(num_layers=12, dtype=torch.float32, seed=515)
    hc, hd = int(cfg.hc_count), int(cfg.hidden_size)
    stream_dim = hc * hd
    cs, ce = 4, 8
    coda_len = 2  # L8..9 adapted, L10..11 frozen
    max_passes = 8
    n_slots = max_passes - 1  # 7 slots (0..6), with t_max=None -> unclamped across all 7 slots!
    rank_entry, rank_mix, rank_lora = 12, 12, 4
    lora_alpha = 8.0

    # Synthesize non-trivial `alesha-pro` version-3 checkpoint tensors (including norm_s.weight != 1.0 so s_hat formula is tested!)
    gen_rng = torch.Generator().manual_seed(20261201)
    v3_sd = {
        "workspace_entry.entry_a": torch.randn((rank_entry, 2 * stream_dim), generator=gen_rng) * 0.08,
        "workspace_entry.entry_b": torch.randn((stream_dim, rank_entry), generator=gen_rng) * 0.08,
        "workspace_entry.norm_s.weight": 1.0 + torch.randn((stream_dim,), generator=gen_rng) * 0.35,
        "workspace_entry.norm_a.weight": 1.0 + torch.randn((stream_dim,), generator=gen_rng) * 0.35,
        "workspace_entry.g_state_base": torch.randn((stream_dim,), generator=gen_rng) * 0.4,
        "workspace_entry.g_state_pass": torch.randn((n_slots, stream_dim), generator=gen_rng) * 0.2,
        "workspace_entry.g_state_rem": torch.randn((n_slots, stream_dim), generator=gen_rng) * 0.2,
        "workspace_entry.g_mix_base": torch.randn((stream_dim,), generator=gen_rng) * 0.3,
        "workspace_entry.g_mix_pass": torch.randn((n_slots, stream_dim), generator=gen_rng) * 0.15,
        "workspace_entry.g_mix_rem": torch.randn((n_slots, stream_dim), generator=gen_rng) * 0.15,
        # Optional DFlash2 draft bridges present in ckpt_final.safetensors
        "dflash_bridges.layer_5.norm.weight": torch.ones((hd,)),
        "dflash_bridges.layer_5.proj_a": torch.randn((8, hd), generator=gen_rng) * 0.05,
        "dflash_bridges.layer_5.proj_b": torch.randn((hd, 8), generator=gen_rng) * 0.05,
    }

    def _add_lora(prefix: str, in_f: int, out_f: int, with_pass: bool) -> None:
        v3_sd[f"{prefix}.lora_a"] = torch.randn((rank_lora, in_f), generator=gen_rng) * 0.1
        v3_sd[f"{prefix}.lora_b"] = torch.randn((out_f, rank_lora), generator=gen_rng) * 0.1
        if with_pass:
            v3_sd[f"{prefix}.pass_delta"] = torch.randn((n_slots, rank_lora), generator=gen_rng) * 0.2
            v3_sd[f"{prefix}.rem_delta"] = torch.randn((n_slots, rank_lora), generator=gen_rng) * 0.2

    for i in range(ce - cs):
        lid = cs + i
        layer = base_lm.model.layers[lid]
        mpfx = f"core_steps.{i}.mixer"
        v3_sd[f"{mpfx}.norm.weight"] = 1.0 + torch.randn((stream_dim,), generator=gen_rng) * 0.3
        v3_sd[f"{mpfx}.mix_a"] = torch.randn((rank_mix, stream_dim), generator=gen_rng) * 0.08
        v3_sd[f"{mpfx}.mix_b"] = torch.randn((stream_dim, rank_mix), generator=gen_rng) * 0.08
        v3_sd[f"{mpfx}.gamma"] = torch.randn((stream_dim,), generator=gen_rng) * 0.25
        v3_sd[f"{mpfx}.delta_kappa"] = torch.randn((stream_dim,), generator=gen_rng) * 0.15
        v3_sd[f"{mpfx}.gamma_pass"] = torch.randn((n_slots, stream_dim), generator=gen_rng) * 0.1
        v3_sd[f"{mpfx}.gamma_rem"] = torch.randn((n_slots, stream_dim), generator=gen_rng) * 0.1
        v3_sd[f"{mpfx}.dkappa_pass"] = torch.randn((n_slots, stream_dim), generator=gen_rng) * 0.1
        v3_sd[f"{mpfx}.dkappa_rem"] = torch.randn((n_slots, stream_dim), generator=gen_rng) * 0.1

        lpfx = f"core_steps.{i}.layer"
        if layer.layer_type == "linear_attention":
            for s in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                lin = getattr(layer.linear_attn, s)
                _add_lora(f"{lpfx}.linear_attn.{s}", lin.in_features, lin.out_features, True)
        else:
            for s in ("q_proj", "k_proj", "v_proj", "o_proj"):
                lin = getattr(layer.self_attn, s)
                _add_lora(f"{lpfx}.self_attn.{s}", lin.in_features, lin.out_features, True)
        for s in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(layer.mlp.shared_expert, s)
            _add_lora(f"{lpfx}.mlp.shared_expert.{s}", lin.in_features, lin.out_features, True)
        _add_lora(f"{lpfx}.mlp.gate", hd, int(cfg.num_experts), True)

    for j in range(coda_len):
        lid = ce + j
        layer = base_lm.model.layers[lid]
        cpfx = f"coda.{j}"
        if layer.layer_type == "linear_attention":
            for s in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                lin = getattr(layer.linear_attn, s)
                _add_lora(f"{cpfx}.linear_attn.{s}", lin.in_features, lin.out_features, False)
        else:
            for s in ("q_proj", "k_proj", "v_proj", "o_proj"):
                lin = getattr(layer.self_attn, s)
                _add_lora(f"{cpfx}.self_attn.{s}", lin.in_features, lin.out_features, False)
        for s in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(layer.mlp.shared_expert, s)
            _add_lora(f"{cpfx}.mlp.shared_expert.{s}", lin.in_features, lin.out_features, False)
        _add_lora(f"{cpfx}.mlp.gate", hd, int(cfg.num_experts), False)

    v3_meta = {
        "version": 3,
        "arch": "qwen4_exp",
        "loop_config": {
            "core_start": cs,
            "core_end": ce,
            "num_passes": 4,
            "mode": "gated_workspace",
            "entry_rank": rank_entry,
            "mixer_rank": rank_mix,
            "lora_rank": rank_lora,
            "lora_alpha": lora_alpha,
            "lora_targets": "routing_and_out",
            "lora_moe_router": True,
            "router_lora_rank": rank_lora,
            "coda_lora_rank": rank_lora,
            "coda_lora_layers": coda_len,
            "per_pass_conditioning": True,
            "max_passes": max_passes,
            "t_max": None,
            "loop_cd_omega": 0.2,
            "loop_cd_ref": "prev",
            "loop_cd_rms_match": True,
        },
        "step": 200,
        "stage": "flash_stage2_rlvr",
    }
    ckpt_path = tmp_path / "ckpt_final.safetensors"
    st_torch.save_file(v3_sd, str(ckpt_path))
    ckpt_path.with_suffix(".json").write_text(json.dumps(v3_meta, indent=2), encoding="utf-8")

    # 1. Compute standalone ground-truth logits using `alesha-pro`'s exact equations (`T=1` and `T=6` to exercise slot > 2!)
    def _alesha_grouped_std_norm(x: torch.Tensor, w_flat: torch.Tensor) -> torch.Tensor:
        g = x.float().reshape(*x.shape[:-1], hc, hd)
        normed = g * torch.rsqrt(torch.mean(g * g, dim=-1, keepdim=True) + 1e-6)
        return normed.reshape(x.shape) * w_flat.float()

    def _alesha_entry(anc: torch.Tensor, sp: torch.Tensor, p_idx: int, rem_idx: int) -> torch.Tensor:
        af, sf = anc.float(), sp.float()
        ns = _alesha_grouped_std_norm(sf, v3_sd["workspace_entry.norm_s.weight"])
        na = _alesha_grouped_std_norm(af, v3_sd["workspace_entry.norm_a.weight"])
        ag = af.reshape(*af.shape[:-1], hc, hd)
        rms_ps = torch.sqrt(torch.mean(ag * ag, dim=-1, keepdim=True) + 1e-6).expand_as(ag).reshape(af.shape)
        s_hat = ns * rms_ps
        delta = F.linear(F.linear(torch.cat([ns, na], dim=-1), v3_sd["workspace_entry.entry_a"]), v3_sd["workspace_entry.entry_b"])
        gs = v3_sd["workspace_entry.g_state_base"] + v3_sd["workspace_entry.g_state_pass"][p_idx] + v3_sd["workspace_entry.g_state_rem"][rem_idx]
        gm = v3_sd["workspace_entry.g_mix_base"] + v3_sd["workspace_entry.g_mix_pass"][p_idx] + v3_sd["workspace_entry.g_mix_rem"][rem_idx]
        return (af + torch.tanh(gs) * (s_hat - af) + gm * delta).to(anc.dtype)

    def _alesha_mixer(x: torch.Tensor, mp: torch.Tensor, step_i: int, p_idx: int, rem_idx: int) -> torch.Tensor:
        pfx = f"core_steps.{step_i}.mixer."
        u = _alesha_grouped_std_norm(mp, v3_sd[pfx + "norm.weight"])
        delta = F.linear(F.linear(u, v3_sd[pfx + "mix_a"]), v3_sd[pfx + "mix_b"])
        g = v3_sd[pfx + "gamma"] + v3_sd[pfx + "gamma_pass"][p_idx] + v3_sd[pfx + "gamma_rem"][rem_idx]
        dk = v3_sd[pfx + "delta_kappa"] + v3_sd[pfx + "dkappa_pass"][p_idx] + v3_sd[pfx + "dkappa_rem"][rem_idx]
        xf = x.float()
        return (xf + dk * xf + g * delta).to(x.dtype)

    def _bake_layer(src_layer, key_pfx: str, p_idx=None, rem_idx=None):
        lay = copy.deepcopy(src_layer).eval()
        from looped_qwen_next.h200_kernels import FP8RoutedExperts

        lay.mlp.experts = FP8RoutedExperts.from_hf_experts(lay.mlp.experts)
        scale = lora_alpha / float(rank_lora)

        def _fold_weight(w: torch.Tensor, sub: str) -> torch.Tensor:
            a = v3_sd[f"{key_pfx}.{sub}.lora_a"].float()
            b = v3_sd[f"{key_pfx}.{sub}.lora_b"].float()
            gate = torch.ones(rank_lora, dtype=torch.float32)
            if p_idx is not None:
                gate = gate + v3_sd[f"{key_pfx}.{sub}.pass_delta"][p_idx] + v3_sd[f"{key_pfx}.{sub}.rem_delta"][rem_idx]
            return (w.float() + (b * (gate.unsqueeze(0) * scale)) @ a).to(w.dtype)

        with torch.no_grad():
            if lay.layer_type == "linear_attention":
                for s in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                    lin = getattr(lay.linear_attn, s)
                    lin.weight.copy_(_fold_weight(lin.weight, f"linear_attn.{s}"))
            else:
                for s in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    lin = getattr(lay.self_attn, s)
                    lin.weight.copy_(_fold_weight(lin.weight, f"self_attn.{s}"))
            for s in ("gate_proj", "up_proj", "down_proj"):
                lin = getattr(lay.mlp.shared_expert, s)
                lin.weight.copy_(_fold_weight(lin.weight, f"mlp.shared_expert.{s}"))
            lay.mlp.gate.weight.copy_(_fold_weight(lay.mlp.gate.weight, "mlp.gate"))
        return lay

    ref_helper = LoopedQwen4Exp(copy.deepcopy(base_lm), make_tiny_loop_cfg(num_passes=3)).eval()
    ids = torch.randint(3, 90, (1, 10), dtype=torch.long)
    T_test = 6  # Exercises slots 0..4 (`> 2`), proving `t_max=None` keeps all 7 slots unclamped!

    with torch.no_grad():
        stock_logits = base_lm(ids).logits.clone()
        pos3 = torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1)
        pos_emb = base_lm.model.rotary_emb(base_lm.model.embed_tokens(ids), pos3)
        h = base_lm.model.embed_tokens(ids).repeat(1, 1, hc)
        for lid in range(cs):
            lay0 = copy.deepcopy(base_lm.model.layers[lid]).eval()
            from looped_qwen_next.h200_kernels import FP8RoutedExperts

            lay0.mlp.experts = FP8RoutedExperts.from_hf_experts(lay0.mlp.experts)
            h = ref_helper._run_single_layer(lay0, h, pos_emb, ple_input_ids=ids)
        anc_ref = h.clone()
        for lid in range(cs, ce):
            lay0 = copy.deepcopy(base_lm.model.layers[lid]).eval()
            from looped_qwen_next.h200_kernels import FP8RoutedExperts

            lay0.mlp.experts = FP8RoutedExperts.from_hf_experts(lay0.mlp.experts)
            h = ref_helper._run_single_layer(lay0, h, pos_emb)
        m0 = h.clone()
        m_prev = m0
        m_penult = m0
        for p in range(1, T_test):
            m_penult = m_prev
            p_idx, rem_idx = p - 1, T_test - 1 - p
            x = _alesha_entry(anc_ref, m_prev, p_idx, rem_idx)
            for i in range(ce - cs):
                x = _alesha_mixer(x, m_prev, i, p_idx, rem_idx)
                baked = _bake_layer(base_lm.model.layers[cs + i], f"core_steps.{i}.layer", p_idx, rem_idx)
                x = ref_helper._run_single_layer(baked, x, pos_emb)
            m_prev = x
        # Global LoopCD-Hidden across full `[B, S, 4 * D]` (`ref="prev"`, `omega=0.2`)
        mf, rf = m_prev.float(), m_penult.float()
        ext = mf + 0.2 * (mf - rf)
        ext = ext * (torch.sqrt(torch.mean(mf * mf, dim=-1, keepdim=True) + 1e-6) / torch.sqrt(torch.mean(ext * ext, dim=-1, keepdim=True) + 1e-6))
        hcoda = ext.to(m_prev.dtype)
        for lid in range(ce, cfg.num_hidden_layers):
            if lid < ce + coda_len:
                lay_c = _bake_layer(base_lm.model.layers[lid], f"coda.{lid - ce}")
            else:
                lay_c = copy.deepcopy(base_lm.model.layers[lid]).eval()
                from looped_qwen_next.h200_kernels import FP8RoutedExperts

                lay_c.mlp.experts = FP8RoutedExperts.from_hf_experts(lay_c.mlp.experts)
            hcoda = ref_helper._run_single_layer(lay_c, hcoda, pos_emb)
        alesha_ref_logits = base_lm.lm_head(base_lm.model.hyper_connection_mixer(hcoda))

    # 2. Load via `LoopedQwen4Exp.from_checkpoint` (both from `.safetensors` + `.json`, AND from bare `.safetensors` without `.json`!)
    our_model = LoopedQwen4Exp.from_checkpoint(copy.deepcopy(base_lm), ckpt_path).eval()
    assert len(our_model.dflash_bridges) == 3
    assert our_model.loop_cfg.s_hat_mode == "mul_ref_rms"
    assert our_model.loop_cfg.mixer_source == "core_exit"
    assert our_model.loop_cfg.loop_cd_rms_mode == "global"
    assert our_model.loop_cfg.coda_gate_lora_rank == rank_lora

    with torch.no_grad():
        our_t1 = our_model(ids, num_passes=1)
        our_t6 = our_model(ids, num_passes=T_test, apply_loop_cd=True, loop_cd_omega=0.2, loop_cd_ref="prev")
        anc_our = our_model.produce_boundary_anchor(ids)
        pipe_h, _ = forward_from_anchor_pipeline(our_model, anc_our, num_passes=T_test, return_teacher_coda=False)
        our_t6_nocd = our_model(ids, num_passes=T_test, apply_loop_cd=False)

    assert torch.allclose(our_t1, stock_logits, atol=1e-5, rtol=1e-5)
    assert torch.allclose(our_t6, alesha_ref_logits, atol=1e-5, rtol=1e-5), (our_t6 - alesha_ref_logits).abs().max().item()
    assert torch.allclose(our_model.lm_head(pipe_h), our_t6_nocd, atol=1e-5, rtol=1e-5)

    # Also verify bare `.safetensors` without `.json` infers exact topology!
    bare_ckpt = tmp_path / "bare_only.safetensors"
    st_torch.save_file(v3_sd, str(bare_ckpt))
    bare_model = LoopedQwen4Exp.from_checkpoint(copy.deepcopy(base_lm), bare_ckpt, core_start=cs, lora_alpha=lora_alpha).eval()
    with torch.no_grad():
        assert torch.allclose(bare_model(ids, num_passes=T_test, apply_loop_cd=False), our_t6_nocd, atol=1e-5, rtol=1e-5)

    # 3. Verify `BatchedLoopedKVGenerator` (cached prefill + decode) matches `alesha_ref_logits`!
    gen = BatchedLoopedKVGenerator(our_model)
    from transformers.cache_utils import DynamicCache

    b_cache = DynamicCache(config=cfg)
    e_caches = [DynamicCache(config=cfg) for _ in range(T_test - 1)]
    cs_hist = {}
    with torch.no_grad():
        p_log = gen.step_cached(
            ids[:, :7],
            torch.arange(7).unsqueeze(0),
            b_cache,
            e_caches,
            cs_hist,
            num_passes=T_test,
            apply_loop_cd=True,
            loop_cd_omega=0.2,
            loop_cd_ref="prev",
            return_all_logits=True,
        )
        d_logs = [p_log]
        for t_i in range(7, 10):
            d_logs.append(
                gen.step_cached(
                    ids[:, t_i : t_i + 1],
                    torch.tensor([[t_i]]),
                    b_cache,
                    e_caches,
                    cs_hist,
                    num_passes=T_test,
                    apply_loop_cd=True,
                    loop_cd_omega=0.2,
                    loop_cd_ref="prev",
                    return_all_logits=False,
                )
            )
        kv_logits = torch.cat(d_logs, dim=1)
    assert torch.allclose(kv_logits, alesha_ref_logits, atol=1e-4, rtol=1e-4), (kv_logits - alesha_ref_logits).abs().max().item()

    # 4. Verify `vllm_looped_qwen4_exp` (`resolve_vllm_loop_config` with `looped_qwen` override + `LoopedQwen4ExpController`)!
    cfg_vllm_hf = copy.deepcopy(cfg)
    cfg_vllm_hf.looped_qwen = {"ckpt_path": str(ckpt_path), "num_passes": T_test, "loop_cd_omega": 0.2, "loop_cd_ref": "prev"}
    rcfg = resolve_vllm_loop_config(cfg_vllm_hf)
    assert rcfg.s_hat_mode == "mul_ref_rms" and rcfg.mixer_source == "core_exit" and rcfg.loop_cd_rms_mode == "global"

    vllm_base = copy.deepcopy(base_lm).eval()
    for lid in range(cfg.num_hidden_layers):
        from looped_qwen_next.h200_kernels import FP8RoutedExperts

        vllm_base.model.layers[lid].mlp.experts = FP8RoutedExperts.from_hf_experts(vllm_base.model.layers[lid].mlp.experts)
    extra_lists = [
        torch.nn.ModuleList([copy.deepcopy(vllm_base.model.layers[lid]) for lid in range(cs, ce)])
        for _ in range(T_test - 1)
    ]
    ctrl = LoopedQwen4ExpController(
        base_layers=vllm_base.model.layers,
        extra_pass_layers=extra_lists,
        final_mixer=vllm_base.model.hyper_connection_mixer,
        rcfg=rcfg,
        text_cfg=cfg,
        dtype=torch.float32,
        device=torch.device("cpu"),
    ).eval()
    with torch.no_grad():
        s_init = vllm_base.model.embed_tokens(ids).repeat(1, 1, hc)
        vllm_h = ctrl.run_recurrent_trunk(
            s_init,
            lambda lay, sh, _l: ref_helper._run_single_layer(lay, sh, pos_emb, ple_input_ids=ids),
            apply_loop_cd=True,
        )
        vllm_logits = vllm_base.lm_head(vllm_h)
    assert torch.allclose(vllm_logits, alesha_ref_logits, atol=1e-5, rtol=1e-5), (vllm_logits - alesha_ref_logits).abs().max().item()

    # 5. Verify `scripts/export_mlx_serve_loop.py` exports `alesha_v3` cleanly!
    mlx_out = tmp_path / "mlx_v3_export"
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, str(root / "scripts" / "export_mlx_serve_loop.py"), "--ckpt", str(ckpt_path), "--out-dir", str(mlx_out), "--num-passes", "3"],
        check=True,
        capture_output=True,
        text=True,
    )
    sidecar = json.loads((mlx_out / "loop_adapter_mlx.json").read_text(encoding="utf-8"))
    assert sidecar["source_schema"] == "alesha_v3"
    assert sidecar["s_hat_mode"] == "mul_ref_rms"
    assert sidecar["mixer_source"] == "core_exit"
    assert sidecar["loop_cd_rms_mode"] == "global"
    assert sidecar["has_dflash_bridges"] is True


def test_option2_frozen_scaffold_merge_and_alesha_v3_export_roundtrip(tmp_path: Path):
    """Verify `freeze_recurrence_scaffold_`, 2-step continual merge (`Direct` CE + `<think>` `h_teacher_alesha` KL
    with `grad_checkpoint=True`), and bit-exact `save_alesha_v3_checkpoint` round-trip!
    """
    import copy
    import safetensors.torch as st_torch
    from looped_qwen_next.infer_cache import forward_from_anchor_pipeline

    torch.manual_seed(2026)
    cfg, base_lm = make_tiny_qwen4_exp(dtype=torch.float32, seed=21)
    cs, ce, coda_len = 2, 6, 2
    hc, hd = cfg.hc_count, cfg.hidden_size
    stream_dim = hc * hd

    # Build a synthetic non-zero `alesha_v3` checkpoint with `dflash_bridges`
    init_cfg = LoopNextConfig(
        core_start=cs,
        core_end=ce,
        num_passes=3,
        max_passes=4,
        max_trained_passes=4,
        hc_count=hc,
        hidden_size=hd,
        entry_rank=8,
        mixer_rank=8,
        mixer_layers=tuple(range(cs, ce)),
        lora_rank=4,
        lora_alpha=8.0,
        coda_lora_rank=4,
        coda_lora_layers=coda_len,
        gate_lora_rank=4,
        coda_gate_lora_rank=0,
        s_hat_mode="mul_ref_rms",
        mixer_source="core_exit",
        loop_cd_rms_mode="global",
        loop_cd_ref="prev",
        grad_checkpoint=True,
    )
    seed_model = LoopedQwen4Exp(copy.deepcopy(base_lm), init_cfg)
    with torch.no_grad():
        for _, p in seed_model.all_loop_named_parameters():
            p.normal_(0.0, 0.08)
    seed_model.dflash_bridges = {"dflash_bridges.0.weight": torch.randn(hd, hd)}
    src_v3 = seed_model.save_alesha_v3_checkpoint(tmp_path / "seed_v3.safetensors", step=1400)

    # Verify loading `src_v3` matches `seed_model` bit-for-bit BEFORE merge
    model = LoopedQwen4Exp.from_checkpoint(
        copy.deepcopy(base_lm), src_v3, verify_sha256=True, grad_checkpoint=True
    )
    ids = torch.randint(3, cfg.vocab_size - 2, (1, 12), dtype=torch.long)
    seed_model.eval()
    model.eval()
    with torch.no_grad():
        ref_t2 = seed_model(ids, num_passes=2)
        ref_t3_cd = seed_model(ids, num_passes=3, apply_loop_cd=True, loop_cd_omega=0.15, loop_cd_ref="prev")
        got_t2 = model(ids, num_passes=2)
        got_t3_cd = model(ids, num_passes=3, apply_loop_cd=True, loop_cd_omega=0.15, loop_cd_ref="prev")
        anc = model.produce_boundary_anchor(ids)
        ht_alesha, _ = forward_from_anchor_pipeline(model, anc, num_passes=3, return_teacher_coda=False)
        ht_alesha = ht_alesha.detach().clone()
    assert torch.allclose(ref_t2, got_t2, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ref_t3_cd, got_t3_cd, atol=1e-6, rtol=1e-6)

    # Freeze recurrence scaffold & run 2 continual-merge steps under `grad_checkpoint=True`!
    scaf_before = {
        n: p.detach().clone()
        for n, p in model.all_loop_named_parameters()
        if n.startswith(("workspace_entry.", "cross_pass_mixers.")) or n.endswith((".pass_delta", ".rem_delta"))
    }
    lora_before = {
        n: p.detach().clone()
        for n, p in model.all_loop_named_parameters()
        if n.endswith((".lora_a", ".lora_b"))
    }
    model.freeze_recurrence_scaffold_(freeze_pass_deltas=True)
    groups, gate_params, lora_params = model.parameter_groups(
        base_lr=1e-3, lora_lr=1e-3, scale_lora_by_out_dim=True
    )
    assert len(gate_params) == 0 and len(lora_params) == len(lora_before)

    opt = torch.optim.AdamW(groups, lr=1e-3)
    model.train()
    labels = torch.randint(0, cfg.vocab_size, (1, 12), dtype=torch.long)
    labels[0, :3] = -100
    think_mask = torch.ones((1, 12), dtype=torch.bool)

    for step_i, T_s in enumerate((2, 3), start=1):
        opt.zero_grad(set_to_none=True)
        h_sup, t_stock = forward_from_anchor_pipeline(model, anc, num_passes=T_s, return_teacher_coda=True)
        loss_sup = chunked_head_ce_kl_stop(
            h_sup, model.lm_head.weight, labels, h_teacher=t_stock, lam_kl=0.15, stop_token_ids=(4, 5)
        )["loss"]
        h_ret, _ = forward_from_anchor_pipeline(model, anc, num_passes=T_s, return_teacher_coda=False)
        loss_ret = chunked_head_ce_kl_stop(
            h_ret,
            model.lm_head.weight,
            labels,
            h_teacher=ht_alesha,
            ce_mask=torch.zeros_like(labels, dtype=torch.float32),
            lam_kl=1.0,
            lam_stop=0.30,
            stop_mask=think_mask,
            stop_token_ids=(4, 5),
        )["loss"]
        (0.5 * loss_sup + 0.5 * loss_ret).backward()
        assert any(p.grad is not None and p.grad.abs().max().item() > 0 for p in lora_params), f"Zero grad at step {step_i}"
        opt.step()

    # Verify frozen scaffold is 100% bit-identical while Core & Coda LoRAs updated!
    all_after = dict(model.all_loop_named_parameters())
    for k, p0 in scaf_before.items():
        assert torch.equal(all_after[k], p0), f"Frozen parameter {k} mutated!"
    assert any(not torch.equal(all_after[k], p0) for k, p0 in lora_before.items() if f"layers.{cs}." in k)
    assert any(not torch.equal(all_after[k], p0) for k, p0 in lora_before.items() if f"layers.{ce}." in k)

    # Verify BOTH `save_loop_checkpoint` (v1) and `save_alesha_v3_checkpoint` (v3) round-trip bit-identically!
    model.eval()
    out_v1 = model.save_loop_checkpoint(tmp_path / "merged_v1.safetensors", step=2)
    out_v3 = model.save_alesha_v3_checkpoint(tmp_path / "merged_v3.safetensors", step=2)
    assert "dflash_bridges.0.weight" in st_torch.load_file(str(out_v3))

    m_from_v1 = LoopedQwen4Exp.from_checkpoint(copy.deepcopy(base_lm), out_v1).eval()
    m_from_v3 = LoopedQwen4Exp.from_checkpoint(copy.deepcopy(base_lm), out_v3).eval()
    with torch.no_grad():
        target = model(ids, num_passes=3, apply_loop_cd=True, loop_cd_omega=0.15, loop_cd_ref="prev")
        assert torch.allclose(
            m_from_v1(ids, num_passes=3, apply_loop_cd=True, loop_cd_omega=0.15, loop_cd_ref="prev"),
            target,
            atol=1e-6,
            rtol=1e-6,
        )
        assert torch.allclose(
            m_from_v3(ids, num_passes=3, apply_loop_cd=True, loop_cd_omega=0.15, loop_cd_ref="prev"),
            target,
            atol=1e-6,
            rtol=1e-6,
        )


def test_mlx_sidecar_helper_parity_and_vllm_zero_ckpt_guard(tmp_path: Path, monkeypatch):
    """Verify `MlxLoopedQwen4Adapter` matches `LoopedQwen4Exp` on exported `v3` sidecar & `VLLM_LOOPED_CKPT=none` works offline."""
    import subprocess
    import sys
    import numpy as np
    from looped_qwen_next import LoopedQwen4Exp, LoopNextConfig, MlxLoopedQwen4Adapter
    from vllm_looped_qwen4_exp.modeling_looped_qwen4_exp import resolve_vllm_loop_config

    monkeypatch.setenv("VLLM_LOOPED_CKPT", "none")

    class _DummyCfg:
        hc_count = 4
        hidden_size = 64

    rcfg = resolve_vllm_loop_config(_DummyCfg())
    assert rcfg.ckpt_path is None

    _, base_lm = make_tiny_qwen4_exp(dtype=torch.float32, seed=77)
    lcfg = LoopNextConfig(
        core_start=4,
        core_end=8,
        num_passes=2,
        max_passes=8,
        max_trained_passes=9,
        hc_count=4,
        hidden_size=64,
        entry_rank=16,
        mixer_rank=16,
        mixer_layers=(4, 5, 6, 7),
        mixer_source="core_exit",
        s_hat_mode="mul_ref_rms",
        lora_rank=8,
        lora_alpha=16.0,
        coda_lora_rank=8,
        coda_lora_layers=2,
        gate_lora_rank=8,
        coda_gate_lora_rank=8,
        loop_cd_omega=0.15,
        loop_cd_ref="prev",
        loop_cd_rms_mode="global",
    )
    model = LoopedQwen4Exp(base_lm, lcfg)
    with torch.no_grad():
        for name, p in model.all_loop_named_parameters():
            if "lora_b" in name or "g_state" in name or "g_mix" in name or "gamma" in name or "dkappa" in name:
                p.normal_(0.0, 0.08)
    model.eval()
    ckpt_v3 = model.save_alesha_v3_checkpoint(tmp_path / "ckpt_final.safetensors", step=1)
    sidecar_dir = tmp_path / "mlx_t2"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "export_mlx_serve_loop.py"),
            "--ckpt",
            str(ckpt_v3),
            "--out-dir",
            str(sidecar_dir),
        ],
        check=True,
    )
    mlx_loop = MlxLoopedQwen4Adapter.from_pretrained(sidecar_dir, backend="numpy")
    assert mlx_loop.num_passes == 2

    anc = torch.randn(2, 5, 256, dtype=torch.float32)
    s0 = torch.randn(2, 5, 256, dtype=torch.float32)
    p_eff, r_eff = lcfg.pass_indices(1, 2)
    with torch.no_grad():
        ref_we = model.workspace_entry(anc, s0, p_eff, r_eff).numpy()
        got_we = mlx_loop.apply_workspace_entry(1, anc.numpy(), s0.numpy())
        assert np.max(np.abs(ref_we - got_we)) < 2e-2

        ref_mx = model.cross_pass_mixers["5"](torch.from_numpy(got_we), s0, p_eff, r_eff).numpy()
        got_mx = mlx_loop.apply_mixer(1, 5, got_we, s0.numpy())
        assert np.max(np.abs(ref_mx - got_mx)) < 2e-2


def test_sliced_lora_linear_fused_addmm_parity_and_ptr_invariance():
    from vllm_looped_qwen4_exp.layers import SlicedLoRALinear

    g = torch.Generator().manual_seed(123)
    base = torch.nn.Linear(64, 96, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        base.weight.copy_(torch.randn((96, 64), generator=g, dtype=torch.float32).to(torch.bfloat16) * 0.1)

    slices = [
        (0, 32, torch.randn((64, 8), generator=g, dtype=torch.bfloat16) * 0.2, torch.randn((8, 32), generator=g, dtype=torch.bfloat16) * 0.2),
        (32, 64, torch.randn((64, 8), generator=g, dtype=torch.bfloat16) * 0.2, torch.randn((8, 32), generator=g, dtype=torch.bfloat16) * 0.2),
        (64, 96, torch.randn((64, 8), generator=g, dtype=torch.bfloat16) * 0.2, torch.randn((8, 32), generator=g, dtype=torch.bfloat16) * 0.2),
    ]
    fused_mod = SlicedLoRALinear(base, slices, fp32_eval=False)
    ref_mod = SlicedLoRALinear(base, slices, fp32_eval=True)
    assert fused_mod._has_fused
    assert "_fused_a_t" not in fused_mod.state_dict()

    for x in (
        torch.randn((11, 64), generator=g, dtype=torch.bfloat16),
        torch.randn((2, 7, 64), generator=g, dtype=torch.bfloat16),
        torch.randn((5, 128), generator=g, dtype=torch.bfloat16)[:, ::2],
        torch.empty((0, 64), dtype=torch.bfloat16),
    ):
        y_f = fused_mod(x)
        y_r = ref_mod(x)
        assert y_f.shape == y_r.shape and y_f.dtype == torch.bfloat16
        if x.numel() > 0:
            peak = float(y_r.float().abs().max().item())
            assert float((y_f.float() - y_r.float()).abs().max().item()) <= max(1e-3, 1e-2 * peak)

    # Partial slice `(0, 64)` inside `(0, 96)` preserves `[64:96]` bitwise
    part_mod = SlicedLoRALinear(base, slices[:2], fp32_eval=False)
    part_ref = SlicedLoRALinear(base, slices[:2], fp32_eval=True)
    assert part_mod._has_fused
    x_p = torch.randn((9, 64), generator=g, dtype=torch.bfloat16)
    yp_f, yp_r, yp_base = part_mod(x_p), part_ref(x_p), base(x_p)
    assert torch.equal(yp_f[:, 64:], yp_base[:, 64:])
    assert float((yp_f.float() - yp_r.float()).abs().max().item()) <= 1e-2 * float(yp_r.float().abs().max().item())

    ptrs = (
        fused_mod.a_t_0.data_ptr(),
        fused_mod.b_t_0.data_ptr(),
        fused_mod._fused_a_t.data_ptr(),
        fused_mod._fused_b_t.data_ptr(),
    )
    fused_mod.zero_slices_()
    assert torch.equal(fused_mod(x_p), yp_base)
    fused_mod.update_slices_(slices[:1], allow_partial=True)
    assert torch.equal(fused_mod(x_p)[:, 32:], yp_base[:, 32:])
    fused_mod.update_slices_(slices, allow_partial=False)
    assert (
        fused_mod.a_t_0.data_ptr(),
        fused_mod.b_t_0.data_ptr(),
        fused_mod._fused_a_t.data_ptr(),
        fused_mod._fused_b_t.data_ptr(),
    ) == ptrs

    # Adversarial checks: broadcast rejection, atomic update_slices_, TP=4 KV replication, output_partition_sizes, meta->to_empty, empty TP batch
    from vllm_looped_qwen4_exp.layers import fold_lora_pair_tp

    for bad in (
        [(0, 32, torch.randn(64, 4, dtype=torch.bfloat16), torch.ones(4, 1, dtype=torch.bfloat16))],  # (4,1) broadcast
        [(-32, 0, torch.randn(64, 4, dtype=torch.bfloat16), torch.randn(4, 32, dtype=torch.bfloat16))],
        [(0, 48, torch.randn(64, 4, dtype=torch.bfloat16), torch.randn(4, 48, dtype=torch.bfloat16)), (32, 80, torch.randn(64, 4, dtype=torch.bfloat16), torch.randn(4, 48, dtype=torch.bfloat16))],
    ):
        try:
            SlicedLoRALinear(base, bad)
            raise AssertionError("Expected ValueError on invalid slices")
        except ValueError:
            pass

    a0_snap = fused_mod.a_t_0.clone()
    try:
        fused_mod.update_slices_([slices[0], (32, 64, slices[1][2], torch.ones(8, 1, dtype=torch.bfloat16)), slices[2]], allow_partial=False)
        raise AssertionError("Expected ValueError on mismatched slice 1")
    except ValueError:
        assert torch.equal(fused_mod.a_t_0, a0_snap)

    # TP=4 GQA KV replication (num_key_value_heads=2, head_dim=256 -> 512 total rows, replicated across pairs of TP ranks -> 256 per rank)
    kv_t = {"k.lora_a": torch.randn(8, 64), "k.lora_b": torch.randn(512, 8)}
    _, b_rk0 = fold_lora_pair_tp(kv_t, "k", tp_rank=0, tp_size=4, shard_mode="col", num_heads=2)
    _, b_rk1 = fold_lora_pair_tp(kv_t, "k", tp_rank=1, tp_size=4, shard_mode="col", num_heads=2)
    _, b_rk2 = fold_lora_pair_tp(kv_t, "k", tp_rank=2, tp_size=4, shard_mode="col", num_heads=2)
    assert b_rk0.shape == (8, 256) and torch.equal(b_rk0, b_rk1) and not torch.equal(b_rk0, b_rk2)

    # Empty N=0 batch with all_reduce_rank_hidden=True never calls vllm.distributed
    tp_row = SlicedLoRALinear(base, [(0, 96, torch.randn(64, 8, dtype=torch.bfloat16), torch.randn(8, 96, dtype=torch.bfloat16))], all_reduce_rank_hidden=True)
    assert tp_row(torch.empty((0, 64), dtype=torch.bfloat16)).shape == (0, 96)

    with torch.device("meta"):
        mb = torch.nn.Linear(64, 96, bias=False, dtype=torch.bfloat16)
        ms = SlicedLoRALinear(mb, [(0, 32, torch.empty(64, 4, dtype=torch.bfloat16), torch.empty(4, 32, dtype=torch.bfloat16))])
    ms.to_empty(device="cpu")
    ms.base.weight.data.zero_()
    assert torch.equal(ms(x_p), torch.zeros(9, 96, dtype=torch.bfloat16))


def test_loop_quant_ignored_layers_propagation():
    """Extra loop-pass layers inherit pass-0 modules_to_not_convert across CausalLM & ConditionalGeneration."""
    from types import SimpleNamespace
    from vllm_looped_qwen4_exp.layers import loop_quant_ignored_layers

    orig_list = [
        "model.language_model.layers.16.mlp.shared_expert.down_proj",
        "model.language_model.layers.16.mlp.shared_expert.gate_proj",
        "model.language_model.layers.17.mlp.shared_expert.down_proj",
        "layers.16.mlp.shared_expert_gate",
        "model.language_model.layers.16",
        "vision_model.encoder.layers.16.self_attn.q_proj",
    ]
    qcfg = SimpleNamespace(ignored_layers=orig_list, exclude_modules=["model.layers.16.mlp.gate"])
    vcfg = SimpleNamespace(quant_config=qcfg)

    for extra_prefix in ("model.loop_pass_a.layers.16", "language_model.loop_pass_a.layers.16"):
        with loop_quant_ignored_layers(vcfg, 16, extra_prefix):
            assert qcfg.ignored_layers is orig_list
            assert f"{extra_prefix}.mlp.shared_expert.down_proj" in orig_list
            assert f"{extra_prefix}.mlp.shared_expert.gate_proj" in orig_list
            assert f"{extra_prefix}.mlp.shared_expert_gate" in orig_list
            assert extra_prefix in orig_list
            assert f"{extra_prefix}.self_attn.q_proj" not in orig_list
            assert f"{extra_prefix}.mlp.gate" in qcfg.exclude_modules
            assert len(orig_list) == 10
        assert qcfg.ignored_layers is orig_list and len(orig_list) == 6
        assert len(qcfg.exclude_modules) == 1

    # Restoration on exception + set/tuple/None handling
    try:
        with loop_quant_ignored_layers(vcfg, 16, "language_model.loop_pass_b.layers.16"):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert len(orig_list) == 6 and len(qcfg.exclude_modules) == 1

    qcfg_set = SimpleNamespace(ignored_layers={"model.language_model.layers.16.mlp.shared_expert.down_proj"})
    vcfg_set = SimpleNamespace(quant_config=qcfg_set)
    with loop_quant_ignored_layers(vcfg_set, 16, "model.loop_pass_a.layers.16"):
        assert "model.loop_pass_a.layers.16.mlp.shared_expert.down_proj" in qcfg_set.ignored_layers
    assert len(qcfg_set.ignored_layers) == 1

    with loop_quant_ignored_layers(SimpleNamespace(quant_config=None), 16, "model.loop_pass_a.layers.16"):
        pass








