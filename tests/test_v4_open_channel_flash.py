"""Unit & parity tests for v4 Wide-Open-Channel + VLLM_LOOPED_CONTROL_T1 in Qwen3.8-Flash-Next."""
from __future__ import annotations

import torch

from looped_qwen_next.loop_math import (
    FourStreamWorkspaceEntry,
    GroupedCrossPassMixer,
    LoopNextConfig,
)
from vllm_looped_qwen4_exp.layers import (
    PreFoldedFourStreamEntry,
    PreFoldedGroupedCrossPassMixer,
)


def test_flash_v4_step0_bit_identity_and_unattenuated_grad():
    torch.manual_seed(17)
    hc, hd, rank = 4, 32, 8
    we_v3 = FourStreamWorkspaceEntry(hc, hd, rank=rank, delta_rms_match=False)
    we_v4 = FourStreamWorkspaceEntry(hc, hd, rank=rank, delta_rms_match=True)
    mx_v3 = GroupedCrossPassMixer(hc, hd, rank=rank, delta_rms_match=False)
    mx_v4 = GroupedCrossPassMixer(hc, hd, rank=rank, delta_rms_match=True)

    anchor = torch.randn(2, 6, hc * hd) * 24.0
    s_prev = torch.randn(2, 6, hc * hd) * 28.0

    # Step 0 eval/train bit-exact identity to anchor/x
    we_v4.eval()
    mx_v4.eval()
    assert torch.equal(we_v4(anchor, s_prev, 0, 0), anchor)
    assert torch.equal(mx_v4(anchor, s_prev, 0, 0), anchor)

    we_v3.train()
    we_v4.train()
    mx_v3.train()
    mx_v4.train()
    assert torch.allclose(we_v4(anchor, s_prev, 0, 0), anchor, atol=1e-5)
    assert torch.allclose(mx_v4(anchor, s_prev, 0, 0), anchor, atol=1e-5)

    # Verify v4 eliminates the ~20x*1e3 pre-norm gradient attenuation on g_mix & gamma at Step 0!
    target = torch.randn_like(anchor)
    ((we_v3(anchor, s_prev, 0, 0) * target).mean()).backward()
    ((we_v4(anchor, s_prev, 0, 0) * target).mean()).backward()
    gm_grad_v3 = float(we_v3.g_mix_base.grad.norm().item())
    gm_grad_v4 = float(we_v4.g_mix_base.grad.norm().item())
    assert gm_grad_v4 > gm_grad_v3 * 100.0, f"Expected >100x stronger Step-0 g_mix grad: {gm_grad_v4} vs {gm_grad_v3}"

    ((mx_v3(anchor, s_prev, 0, 0) * target).mean()).backward()
    ((mx_v4(anchor, s_prev, 0, 0) * target).mean()).backward()
    g_grad_v3 = float(mx_v3.gamma.grad.norm().item())
    g_grad_v4 = float(mx_v4.gamma.grad.norm().item())
    assert g_grad_v4 > g_grad_v3 * 100.0, f"Expected >100x stronger Step-0 gamma grad: {g_grad_v4} vs {g_grad_v3}"
    # Also verify mix_a gets non-zero Step-0 gradient when gamma becomes slightly non-zero
    mx_v4.zero_grad()
    with torch.no_grad():
        mx_v4.gamma.fill_(0.05)
    ((mx_v4(anchor, s_prev, 0, 0) * target).mean()).backward()
    assert float(mx_v4.mix_a.grad.norm().item()) > 1e-3


def test_flash_trainer_to_vllm_prefolded_parity_v3_and_v4():
    hc, hd, rank = 4, 32, 8
    for drms in (False, True):
        torch.manual_seed(41 + int(drms))
        we_tr = FourStreamWorkspaceEntry(
            hc, hd, rank=rank, max_extra_passes=3, s_hat_mode="rms_match", delta_rms_match=drms
        )
        mx_tr = GroupedCrossPassMixer(
            hc, hd, rank=rank, max_extra_passes=3, delta_rms_match=drms
        )
        with torch.no_grad():
            we_tr.norm_s.weight.normal_(0, 0.05)
            we_tr.norm_a.weight.normal_(0, 0.05)
            we_tr.g_state_base.normal_(0, 0.6)
            we_tr.g_mix_base.normal_(0, 0.5)
            we_tr.g_state_pass.normal_(0, 0.2)
            we_tr.g_state_rem.normal_(0, 0.2)
            we_tr.g_mix_pass.normal_(0, 0.2)
            we_tr.g_mix_rem.normal_(0, 0.2)

            mx_tr.norm.weight.normal_(0, 0.05)
            mx_tr.gamma.normal_(0, 0.7)
            mx_tr.delta_kappa.normal_(0, 0.15)
            mx_tr.gamma_pass.normal_(0, 0.2)
            mx_tr.gamma_rem.normal_(0, 0.2)
            mx_tr.dkappa_pass.normal_(0, 0.05)
            mx_tr.dkappa_rem.normal_(0, 0.05)

        we_tr.eval()
        mx_tr.eval()
        anchor = torch.randn(2, 5, hc * hd) * 21.0
        s_prev = torch.randn(2, 5, hc * hd) * 25.0

        with torch.no_grad():
            y_we_tr = we_tr(anchor, s_prev, 1, 0)
            y_mx_tr = mx_tr(y_we_tr, s_prev, 1, 0)

        sd = {}
        for k, v in we_tr.state_dict().items():
            sd[f"workspace_entry.{k}"] = v
        for k, v in mx_tr.state_dict().items():
            sd[f"cross_pass_mixers.19.{k}"] = v

        we_vl = PreFoldedFourStreamEntry(hc, hd, rank=rank, s_hat_mode="rms_match")
        we_vl.load_from_ckpt(sd, p_idx=1, rem_idx=0, per_pass=True, delta_rms_match=drms)
        mx_vl = PreFoldedGroupedCrossPassMixer(hc, hd, rank=rank)
        mx_vl.load_from_ckpt(sd, layer_idx=19, p_idx=1, rem_idx=0, per_pass=True, delta_rms_match=drms)

        y_we_vl = we_vl(anchor, s_prev)
        y_mx_vl = mx_vl(y_we_vl, s_prev)

        assert float((y_we_tr - y_we_vl).abs().max().item()) < 2e-5
        assert float((y_mx_tr - y_mx_vl).abs().max().item()) < 3e-5


def test_loop_next_config_roundtrip_preserves_delta_rms_match():
    cfg = LoopNextConfig(delta_rms_match=True, anchor_dropout=0.25, coda_lora_layers=8)
    d = cfg.to_dict()
    cfg2 = LoopNextConfig.from_dict(d)
    assert cfg2.delta_rms_match is True
    assert cfg2.anchor_dropout == 0.25
    assert cfg2.coda_lora_layers == 8
