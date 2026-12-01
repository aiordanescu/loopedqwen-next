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
    assert "gates" in gnames and "entry_mixers" in gnames and any(x.startswith("lora_x") for x in gnames)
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



