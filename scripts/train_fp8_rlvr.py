#!/usr/bin/env python3
"""Stage 2 Co-Resident `24k` Depth-Contrastive GSPO RLVR Trainer (`2x H200` `TP=2` / Dual-GPU).

Architecture (`0` PCIe sleep/wake swaps, `<5 ms` adapter sync):
  * GPU 0 (`cuda:0`): Runs `vLLM` (`vllm_looped_qwen4_exp`) or rollout generator sampling
    paired `G=6` `T=3` student rollouts + `G_base=2` `T=1` reference rollouts up to `24,576` tokens,
    and computes Boundary-16 anchors via Prelude `L0..15 + L1 PLE`.
  * GPU 1 (`cuda:1`): Holds the co-resident `87.9 GiB` Suffix Actor (`LoopedQwen4Exp` `L16..47 + lm_head`
    initialized from Stage 1 `ckpt_0300.safetensors`) and runs **GSPO** (sequence-level geometric-mean
    importance ratio `rho_i = exp((1/|y_i|) sum_t log(pi_theta / pi_old))` clipped to `[1-eps, 1+eps]`)
    + online `s_0` top-128 teacher KL (`0.04`) + Bernoulli stop-hazard matching (`0.10`).
  * Depth-Contrastive Reward Bonus:
      `R_i = R_verify(y_i) + 0.30 * I[R_verify(y_i) == 1 and mean(R_verify(T=1)) == 0] - beta_len * overshoot`
    Directly rewards vertical loop compute (`T=3`) for solving frontier problems that `T=1` fails!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from finalize_phase1_and_merge import math_equiv  # noqa: E402
from looped_qwen_next.anchor_store import load_qwen4_fp8_causal_lm_selective  # noqa: E402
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
    y_flat = labels.squeeze(0)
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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Co-Resident 24k Depth-Contrastive GSPO RLVR Trainer")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--init-ckpt", required=True, help="Stage-1 SFT ckpt_0300.safetensors")
    ap.add_argument("--prompts-jsonl", required=True, help="rlvr_hard_prompts.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-t3", type=int, default=6)
    ap.add_argument("--group-t1", type=int, default=2)
    ap.add_argument("--max-gen-tokens", type=int, default=16384)
    ap.add_argument("--max-seq-len", type=int, default=24576)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--gate-lr-mult", type=float, default=10.0)
    ap.add_argument("--clip-eps", type=float, default=0.15, help="GSPO geometric ratio clip")
    ap.add_argument("--depth-bonus", type=float, default=0.30, help="Bonus when T=3 solves a prompt T=1 fails")
    ap.add_argument("--lam-kl", type=float, default=0.04)
    ap.add_argument("--lam-stop", type=float, default=0.10)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Stage 2 Co-Resident RLVR requires 2x H200 GPUs (cuda:0 rollout/prelude + cuda:1 suffix actor)!")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "rlvr_metrics.jsonl"

    # 1. Load Suffix Actor (`87.9 GiB`) on `cuda:1` + Stage-1 checkpoint
    actor_dev = torch.device("cuda:1")
    suf_lm = load_qwen4_fp8_causal_lm_selective(
        args.model_path, mode="suffix", core_start=16, compute_dtype=torch.bfloat16, device=actor_dev
    )
    loop_cfg = LoopNextConfig(core_start=16, core_end=32, num_passes=3, max_trained_passes=4, mixer_layers=(19, 23, 27, 31))
    actor = LoopedQwen4Exp(suf_lm, loop_cfg)
    actor.unload_prelude_and_ple()
    actor.load_loop_checkpoint(args.init_ckpt, strict=True)
    actor.train()

    groups, gate_params, lora_params = actor.parameter_groups(
        base_lr=args.lr, gate_lr_mult=args.gate_lr_mult, weight_decay=0.0
    )
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    # 2. Launch co-resident vLLM (`TP=1`, PLE on CPU RAM so `cuda:0` uses `~85 GiB` + `45 GiB` KV cache)
    # AND Prelude `L0..15` on `cuda:0`? Even cleaner: on `cuda:0`, vLLM (`gpu_memory_utilization=0.62`, `87 GiB`)
    # co-resides with `L0..15` (`34 GiB`, sharing CPU-pinned `51.2 GiB` PLE), OR Prelude runs on `cuda:1` with
    # CPU-pinned PLE (`44.5 GiB` fits inside `cuda:1`'s `53 GiB` free HBM? Wait: keep `cuda:1` free for `24k` BPTT,
    # put Prelude `L0..15` (`34 GiB`) on `cuda:1` in eval-no-grad? `87.9 + 34 = 121.9 GiB`, leaving `19 GiB` for `24k` BPTT!).
    # Putting `ple_device="cpu"` keeps `51.2 GiB` PLE in pinned host RAM (`0` GPU HBM), so `L0..15` is only `40.4 GiB`!
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["VLLM_LOOPED_CKPT"] = str(Path(args.init_ckpt).resolve())
    os.environ["VLLM_LOOPED_NUM_PASSES"] = "3"
    os.environ["VLLM_LOOPED_CD_OMEGA"] = "0.0"

    import vllm_looped_qwen4_exp

    vllm_looped_qwen4_exp.register()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model_path)
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=1,
        max_model_len=args.max_seq_len,
        gpu_memory_utilization=0.88,
        cpu_offload_gb=52,
        trust_remote_code=False,
    )

    # Load Prelude (`embed + L0..15`, with `51.2 GiB` PLE in host RAM) on `cuda:1` (`+40 GiB` -> `128 GiB` total, `13 GiB` free for grad_ckpt BPTT!)
    pre_lm = load_qwen4_fp8_causal_lm_selective(
        args.model_path,
        mode="prelude",
        core_start=16,
        compute_dtype=torch.bfloat16,
        device=actor_dev,
        ple_device="cpu",
    )
    pre_loop = LoopedQwen4Exp(
        pre_lm, LoopNextConfig(core_start=16, core_end=16, mixer_layers=(), coda_lora_layers=0, coda_lora_rank=0)
    ).eval()

    prompts = [json.loads(l) for l in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(args.seed)
    stop_ids = (248069, 248046)
    live_ckpt = out_dir / "live_adapter.safetensors"
    actor.save_loop_checkpoint(live_ckpt, step=0)

    for step in range(1, args.steps + 1):
        t_step = time.perf_counter()
        batch_items = [prompts[rng.randrange(len(prompts))] for _ in range(args.prompts_per_step)]

        rendered = []
        sp_t3 = []
        sp_t1 = []
        for it in batch_items:
            eff = it["qwen_effort"]
            is_direct = eff == "direct"
            msgs = build_messages(it["prompt"], eff)
            user_only = [m for m in msgs if m["role"] != "system"]
            kw = {"enable_thinking": False} if is_direct else {"enable_thinking": True, "reasoning_effort": eff}
            p_txt = tok.apply_chat_template(user_only, tokenize=False, add_generation_prompt=True, **kw)
            rendered.append(p_txt)
            max_tok = 4096 if is_direct else args.max_gen_tokens
            sp_t3.append(SamplingParams(n=args.group_t3, temperature=0.7, top_p=0.95, max_tokens=max_tok))
            sp_t1.append(SamplingParams(n=args.group_t1, temperature=0.6, top_p=0.95, max_tokens=max_tok))

        # Rollout T=3 (current actor) & T=1 (stock reference) via <5 ms in-place switch
        ckpt_abs = str(live_ckpt.resolve())
        llm.collective_rpc("run_model_method", args=("reload_loop_adapter_inplace", ckpt_abs, 3, 0.0))
        outs_t3 = llm.generate(rendered, sp_t3, use_tqdm=False)

        llm.collective_rpc("run_model_method", args=("reload_loop_adapter_inplace", ckpt_abs, 1, 0.0))
        outs_t1 = llm.generate(rendered, sp_t1, use_tqdm=False)

        # Grade all rollouts in parallel on CPU threads
        opt.zero_grad(set_to_none=True)
        step_rewards = []
        depth_recoveries = 0
        total_trajs = 0

        for it, p_txt, o3, o1 in zip(batch_items, rendered, outs_t3, outs_t1):
            is_direct = it["qwen_effort"] == "direct"
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                r_t1 = [r for r, _ in ex.map(score_rollout, [(it, c.text, is_direct) for c in o1.outputs])]
                r_t3_full = list(ex.map(score_rollout, [(it, c.text, is_direct) for c in o3.outputs]))

            t1_solved = any(r >= 1.0 for r in r_t1)
            raw_r = []
            for r_val, meta in r_t3_full:
                bonus = args.depth_bonus if (meta["passed"] and not t1_solved) else 0.0
                if bonus > 0:
                    depth_recoveries += 1
                raw_r.append(r_val + bonus)
            step_rewards.extend(raw_r)

            mean_r = sum(raw_r) / max(1, len(raw_r))
            std_r = math.sqrt(sum((x - mean_r) ** 2 for x in raw_r) / max(1, len(raw_r)))
            if std_r < 1e-6:
                continue  # Zero-variance group -> skip wasted gradient compute!

            advs = [(x - mean_r) / (std_r + 1e-5) for x in raw_r]
            p_ids = tok.encode(p_txt, add_special_tokens=False)

            for comp, adv in zip(o3.outputs, advs):
                if abs(adv) < 1e-4:
                    continue
                full_ids = (p_ids + list(comp.token_ids))[: args.max_seq_len]
                if len(full_ids) <= len(p_ids) + 1:
                    continue
                ids_t = torch.tensor(full_ids, dtype=torch.long, device=actor_dev).unsqueeze(0)
                L = ids_t.shape[1]
                labels = torch.full((1, L), -100, dtype=torch.long, device=actor_dev)
                labels[0, len(p_ids) - 1 : L - 1] = ids_t[0, len(p_ids) : L]
                think_mask = compute_think_token_mask(ids_t.squeeze(0).cpu(), 248068, 248069, len(p_ids)).unsqueeze(0).to(actor_dev)

                with torch.no_grad():
                    ah = pre_loop.produce_boundary_anchor(ids_t)
                    out_old = actor.forward_from_anchor(ah, num_passes=3, return_teacher_coda=False)
                    old_mean_lp, _ = chunked_sequence_logprob(out_old.last_hidden_state, actor.lm_head.weight, labels)
                    old_mean_lp = old_mean_lp.detach()

                out_new = actor.forward_from_anchor(ah, num_passes=3, return_teacher_coda=True)
                new_mean_lp, _ = chunked_sequence_logprob(out_new.last_hidden_state, actor.lm_head.weight, labels)

                # Exact GSPO sequence-level geometric-mean ratio!
                rho = torch.exp((new_mean_lp - old_mean_lp).clamp(-5.0, 5.0))
                adv_t = torch.tensor(adv, dtype=torch.float32, device=actor_dev)
                surr1 = rho * adv_t
                surr2 = torch.clamp(rho, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t
                pg_loss = -torch.min(surr1, surr2)

                reg = chunked_head_ce_kl_stop(
                    out_new.last_hidden_state,
                    actor.lm_head.weight,
                    labels,
                    h_teacher=out_new.teacher_hidden_state,
                    ce_mask=torch.zeros_like(labels, dtype=torch.float32),
                    lam_kl=args.lam_kl,
                    lam_stop=args.lam_stop,
                    stop_mask=think_mask,
                    stop_token_ids=stop_ids,
                )
                traj_loss = (pg_loss + reg["loss"]) / float(max(1, args.prompts_per_step * args.group_t3))
                traj_loss.backward()
                total_trajs += 1

        if total_trajs > 0:
            gnorm_g = float(clip_grad_norm_(gate_params, 1.0).item())
            gnorm_l = float(clip_grad_norm_(lora_params, 1.0).item())
            opt.step()
            actor.save_loop_checkpoint(live_ckpt, step=step)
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

        if step % args.save_every == 0 or step == args.steps:
            actor.save_loop_checkpoint(out_dir / f"rlvr_ckpt_{step:04d}.safetensors", step=step, extra_meta=rec)


if __name__ == "__main__":
    main()
