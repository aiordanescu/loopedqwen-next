#!/usr/bin/env python3
"""Stage 2 Co-Resident `24k` Depth-Contrastive GSPO RLVR Trainer (`2x RTX PRO 6000 Blackwell` / `2x H200`).

Zero-copy 2-GPU Pipeline Architecture (`0` `vLLM` hybrid-cache risk, `0.0 ms` adapter sync):
  * `cuda:0` (`96 GB`): `embed_tokens` + `layers[0..23]` (`~63.8 GiB` VRAM; `51.2 GiB` L1 PLE FP8 table on CPU)
  * `cuda:1` (`96 GB`): `layers[24..47]` + `hyper_connection_mixer` + `lm_head` (`~68.6 GiB` VRAM)
  * `BatchedLoopedKVGenerator` rolls out paired `G=6` `T=3` student trajectories + `G_base=2` `T=1`
    reference trajectories directly on the live `LoopedQwen4Exp` actor, then `forward_from_anchor_pipeline`
    computes exact sequence-level **GSPO** geometric-mean ratio updates (`clip_eps=0.15`) + online `s_0`
    top-128 KL (`0.04`) + Bernoulli `</think>` stop-hazard matching (`0.10`) across `(cuda:0 <-> cuda:1)`!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from finalize_phase1_and_merge import math_equiv  # noqa: E402
from looped_qwen_next.infer_cache import (  # noqa: E402
    BatchedLoopedKVGenerator,
    bind_loop_pipeline_devices,
    forward_from_anchor_pipeline,
    load_qwen4_fp8_pipeline_2gpu,
    produce_boundary_anchor_pipeline,
)
from looped_qwen_next.loop_math import LoopNextConfig, chunked_head_ce_kl_stop  # noqa: E402
from looped_qwen_next.model import LoopedQwen4Exp  # noqa: E402
from produce_fp8_anchors import compute_think_token_mask  # noqa: E402
from studio_qwen4_runner import build_messages, grade_item  # noqa: E402


def chunked_sequence_logprob(
    hidden_states: torch.Tensor,  # [1, L, D]
    lm_head_weight: torch.Tensor,  # [V, D]
    labels: torch.Tensor,  # [1, L] (-100 on prompt)
    chunk_size: int = 1024,
) -> Tuple[torch.Tensor, int]:
    """Compute exact differentiable mean token log-probability `(1/|y|) sum_t log pi(y_t | x, y_<t)`
    in `1,024`-token chunks so `24,576`-token `248k`-vocab sequences use `< 1.5 GiB` HBM!
    """
    h_flat = hidden_states.squeeze(0)
    y_flat = labels.squeeze(0).to(h_flat.device)
    valid_idx = (y_flat != -100).nonzero(as_tuple=False).squeeze(-1)
    n_tok = int(valid_idx.numel())
    if n_tok == 0:
        return hidden_states.sum() * 0.0, 0

    h_val = h_flat.index_select(0, valid_idx)
    y_val = y_flat.index_select(0, valid_idx)

    total_lp = h_val.new_zeros((), dtype=torch.float32)
    for c0 in range(0, n_tok, chunk_size):
        c1 = min(c0 + chunk_size, n_tok)
        logits_c = F.linear(h_val[c0:c1], lm_head_weight).float()
        logp_c = F.log_softmax(logits_c, dim=-1)
        picked = logp_c.gather(-1, y_val[c0:c1].unsqueeze(-1)).squeeze(-1)
        total_lp = total_lp + picked.sum()

    return total_lp / float(n_tok), n_tok


def score_rollout(args: Tuple[Dict[str, Any], str, bool]) -> Tuple[float, Dict[str, Any]]:
    item, raw_text, is_direct = args
    if is_direct:
        cleaned = raw_text.removeprefix("<think>\n\n</think>\n\n")
        mode_ok = "<think>" not in cleaned and "</think>" not in cleaned
        ans = cleaned.strip()
    elif "</think>" in raw_text:
        th, ans = raw_text.split("</think>", 1)
        mode_ok = len(th.removeprefix("<think>").strip()) >= 16
        ans = ans.strip()
    else:
        mode_ok = False
        ans = raw_text

    ok, info = grade_item(item, ans)
    if not ok and item.get("verify_type") in ("hmmt", "aime"):
        if math_equiv(info.get("pred"), info.get("gold")):
            ok = True
    reward = 1.0 if (ok and mode_ok) else (0.05 if mode_ok else 0.0)
    return reward, {"passed": bool(ok and mode_ok), "mode_ok": mode_ok, "info": info}


def run_rlvr_on_loaded_actor(
    actor: LoopedQwen4Exp,
    gen: BatchedLoopedKVGenerator,
    tok: Any,
    prompts: List[Dict[str, Any]],
    out_dir: Path,
    *,
    steps: int = 80,
    prompts_per_step: int = 2,
    group_t3: int = 4,
    group_t1: int = 2,
    max_gen_tokens: int = 12288,
    max_seq_len: int = 16384,
    lr: float = 2e-5,
    gate_lr_mult: float = 10.0,
    clip_eps: float = 0.15,
    depth_bonus: float = 0.30,
    lam_kl: float = 0.04,
    lam_stop: float = 0.10,
    save_every: int = 20,
    seed: int = 42,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "rlvr_metrics.jsonl"
    bind_loop_pipeline_devices(actor)

    groups, gate_params, lora_params = actor.parameter_groups(
        base_lr=lr, gate_lr_mult=gate_lr_mult, weight_decay=0.0
    )
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    rng = random.Random(seed)
    stop_ids = (248069, 248046)
    head_dev = actor.lm_head.weight.device
    final_ckpt = out_dir / f"rlvr_ckpt_{steps:04d}.safetensors"

    for step in range(1, steps + 1):
        t_step = time.perf_counter()
        batch_items = [prompts[rng.randrange(len(prompts))] for _ in range(prompts_per_step)]

        # Prefer mixing direct + thinking or matching effort within step so generation caps stay tight
        prompt_ids_list: List[List[int]] = []
        is_direct_list: List[bool] = []
        for it in batch_items:
            eff = it["qwen_effort"]
            is_dir = eff == "direct"
            is_direct_list.append(is_dir)
            msgs = build_messages(it["prompt"], eff)
            user_only = [m for m in msgs if m["role"] != "system"]
            kw = {"enable_thinking": False} if is_dir else {"enable_thinking": True, "reasoning_effort": eff}
            p_txt = tok.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True, **kw)
            prompt_ids_list.append(tok.encode(p_txt, add_special_tokens=False))

        max_tok_step = min(4096, max_gen_tokens) if all(is_direct_list) else max_gen_tokens

        # 1. Batched paired rollout (`G=group_t3` at `T=3` + `G_base=group_t1` at `T=1`)
        actor.eval()
        expanded_t3 = [pids for pids in prompt_ids_list for _ in range(group_t3)]
        expanded_t1 = [pids for pids in prompt_ids_list for _ in range(group_t1)]

        smps_t3 = gen.generate_batch(
            expanded_t3,
            num_passes=3,
            max_new_tokens=max_tok_step,
            temperature=0.7,
            top_p=0.95,
            top_k=20,
            seed=seed + step * 13,
            log_every=0,
        )
        smps_t1 = gen.generate_batch(
            expanded_t1,
            num_passes=1,
            max_new_tokens=max_tok_step,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=seed + step * 13 + 7,
            log_every=0,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2. Grade rollouts & run GSPO updates on non-zero-variance groups
        actor.train()
        opt.zero_grad(set_to_none=True)
        step_rewards: List[float] = []
        depth_recoveries = 0
        total_trajs = 0

        for idx_p, (it, p_ids, is_dir) in enumerate(zip(batch_items, prompt_ids_list, is_direct_list)):
            sub_t3 = smps_t3[idx_p * group_t3 : (idx_p + 1) * group_t3]
            sub_t1 = smps_t1[idx_p * group_t1 : (idx_p + 1) * group_t1]

            txts_t3 = [tok.decode(s.token_ids, skip_special_tokens=False) for s in sub_t3]
            txts_t1 = [tok.decode(s.token_ids, skip_special_tokens=False) for s in sub_t1]

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                r_t1 = [r for r, _ in ex.map(score_rollout, [(it, tx, is_dir) for tx in txts_t1])]
                r_t3_full = list(ex.map(score_rollout, [(it, tx, is_dir) for tx in txts_t3]))

            t1_solved = any(r >= 1.0 for r in r_t1)
            raw_r = []
            for r_val, meta in r_t3_full:
                bonus = depth_bonus if (meta["passed"] and not t1_solved) else 0.0
                if bonus > 0:
                    depth_recoveries += 1
                raw_r.append(r_val + bonus)
            step_rewards.extend(raw_r)

            mean_r = sum(raw_r) / max(1, len(raw_r))
            # Scale by the spread of the UN-bonused rewards. Z-scoring the bonused vector cancels the bonus:
            # within a group it only raises the "pass" level, and z-scores ignore that.
            base_r = [r_val for r_val, _ in r_t3_full]
            mean_b = sum(base_r) / max(1, len(base_r))
            std_r = math.sqrt(sum((x - mean_b) ** 2 for x in base_r) / max(1, len(base_r)))
            if std_r < 1e-6:
                continue

            advs = [(x - mean_r) / (std_r + 1e-5) for x in raw_r]
            for smp, adv in zip(sub_t3, advs):
                if abs(adv) < 1e-4:
                    continue
                full_ids = (p_ids + list(smp.token_ids))[:max_seq_len]
                if len(full_ids) <= len(p_ids) + 1:
                    continue
                ids_t = torch.tensor(full_ids, dtype=torch.long).unsqueeze(0)
                L = ids_t.shape[1]
                labels = torch.full((1, L), -100, dtype=torch.long, device=head_dev)
                labels[0, len(p_ids) - 1 : L - 1] = ids_t[0, len(p_ids) : L].to(head_dev)
                think_mask = compute_think_token_mask(ids_t.squeeze(0), 248068, 248069, len(p_ids)).unsqueeze(0).to(head_dev)

                with torch.no_grad():
                    actor.eval()
                    ah = produce_boundary_anchor_pipeline(actor, ids_t)
                    h_old, _ = forward_from_anchor_pipeline(actor, ah, num_passes=3, return_teacher_coda=False)
                    old_mean_lp, _ = chunked_sequence_logprob(h_old, actor.lm_head.weight, labels)
                    old_mean_lp = old_mean_lp.detach()
                    actor.train()

                h_new, h_teach = forward_from_anchor_pipeline(actor, ah, num_passes=3, return_teacher_coda=True)
                new_mean_lp, _ = chunked_sequence_logprob(h_new, actor.lm_head.weight, labels)

                rho = torch.exp((new_mean_lp - old_mean_lp).clamp(-5.0, 5.0))
                adv_t = torch.tensor(adv, dtype=torch.float32, device=head_dev)
                surr1 = rho * adv_t
                surr2 = torch.clamp(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                pg_loss = -torch.min(surr1, surr2)

                reg = chunked_head_ce_kl_stop(
                    h_new,
                    actor.lm_head.weight,
                    labels,
                    h_teacher=h_teach,
                    ce_mask=torch.zeros_like(labels, dtype=torch.float32),
                    lam_kl=lam_kl,
                    lam_stop=lam_stop,
                    stop_mask=think_mask,
                    stop_token_ids=stop_ids,
                )
                traj_loss = (pg_loss + reg["loss"]) / float(max(1, prompts_per_step * group_t3))
                traj_loss.backward()
                total_trajs += 1

        if total_trajs > 0:
            gnorm_g = float(clip_grad_norm_(gate_params, 1.0).item())
            gnorm_l = float(clip_grad_norm_(lora_params, 1.0).item())
            opt.step()
        else:
            gnorm_g = gnorm_l = 0.0

        rec = {
            "step": step,
            "mean_reward": round(sum(step_rewards) / max(1, len(step_rewards)), 4),
            "depth_recoveries_t3_over_t1": depth_recoveries,
            "active_trajs": total_trajs,
            "gnorm_gates": round(gnorm_g, 4),
            "gnorm_lora": round(gnorm_l, 4),
            "wall_s": round(time.perf_counter() - t_step, 2),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

        if step % save_every == 0 or step == steps:
            final_ckpt = out_dir / f"rlvr_ckpt_{step:04d}.safetensors"
            actor.save_loop_checkpoint(final_ckpt, step=step, extra_meta=rec)

    actor.eval()
    return final_ckpt


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Co-Resident 24k Depth-Contrastive GSPO RLVR Trainer")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--init-ckpt", required=True, help="Stage-1 SFT ckpt_0300.safetensors")
    ap.add_argument("--prompts-jsonl", required=True, help="rlvr_hard_prompts.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--prompts-per-step", type=int, default=2)
    ap.add_argument("--group-t3", type=int, default=4)
    ap.add_argument("--group-t1", type=int, default=2)
    ap.add_argument("--max-gen-tokens", type=int, default=12288)
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--gate-lr-mult", type=float, default=10.0)
    ap.add_argument("--clip-eps", type=float, default=0.15)
    ap.add_argument("--depth-bonus", type=float, default=0.30)
    ap.add_argument("--lam-kl", type=float, default=0.04)
    ap.add_argument("--lam-stop", type=float, default=0.10)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Stage 2 Co-Resident RLVR requires 2 GPUs (cuda:0 L0..23 + cuda:1 L24..47)!")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path)
    pipe_lm = load_qwen4_fp8_pipeline_2gpu(
        args.model_path, split_layer=24, dev0="cuda:0", dev1="cuda:1", ple_device="cpu", compute_dtype=torch.bfloat16
    )
    loop_cfg = LoopNextConfig(core_start=16, core_end=32, num_passes=3, max_trained_passes=4, mixer_layers=(19, 23, 27, 31))
    actor = LoopedQwen4Exp(pipe_lm, loop_cfg)
    actor.load_loop_checkpoint(args.init_ckpt, verify_sha256=True)
    gen = BatchedLoopedKVGenerator(actor)

    prompts = [json.loads(l) for l in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    run_rlvr_on_loaded_actor(
        actor,
        gen,
        tok,
        prompts,
        Path(args.out_dir),
        steps=args.steps,
        prompts_per_step=args.prompts_per_step,
        group_t3=args.group_t3,
        group_t1=args.group_t1,
        max_gen_tokens=args.max_gen_tokens,
        max_seq_len=args.max_seq_len,
        lr=args.lr,
        gate_lr_mult=args.gate_lr_mult,
        clip_eps=args.clip_eps,
        depth_bonus=args.depth_bonus,
        lam_kl=args.lam_kl,
        lam_stop=args.lam_stop,
        save_every=args.save_every,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
