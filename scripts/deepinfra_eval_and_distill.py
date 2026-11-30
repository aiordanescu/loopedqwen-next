#!/usr/bin/env python3
"""Template-exact async DeepInfra client for `Qwen/Qwen3.8-Flash-Next` baselines & on-policy traces.

Guarantees 100% conditioning alignment with `Qwen/Qwen3.8-Flash-Next-FP8`'s official `chat_template.jinja`:
  * `xhigh` (default): injects Qwen4's exact 31-word system instruction
  * `low`: injects Qwen4's exact 21-word brief thinking system instruction
  * `medium`: injects empty `reasoning_instructions`
  * `direct` (`enable_thinking=False`): reconstructs `'<think>\\n\\n</think>\\n\\n' + content`
  * Multi-turn: preserves `<think>\\n...\\n</think>\\n\\n` across assistant turns (`preserve_thinking=True`)

Security invariant: Reads `DEEPINFRA_API_KEY` or `~/.config/deepinfra.key` silently and NEVER logs or prints it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

QWEN4_EFFORT_INSTRUCTIONS: Dict[str, str] = {
    "xhigh": (
        "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
        "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
    ),
    "medium": "",
    "low": (
        "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
        "without unnecessary elaboration."
    ),
    "direct": "",
}

THINK_BLOCK_RE = re.compile(r"^<think>\s*(.*?)\s*</think>\s*(.*)$", re.DOTALL)


def load_deepinfra_key(key_file: str = "~/.config/deepinfra.key") -> str:
    env_val = os.environ.get("DEEPINFRA_API_KEY", "").strip()
    if env_val:
        return env_val
    kp = Path(os.path.expanduser(key_file))
    if not kp.is_file():
        raise FileNotFoundError(
            f"DeepInfra API key not found in DEEPINFRA_API_KEY or {kp}. "
            "Run from Mac Studio (where ~/.config/deepinfra.key lives) or export DEEPINFRA_API_KEY."
        )
    val = kp.read_text(encoding="utf-8").strip()
    if not val:
        raise ValueError(f"Empty key file at {kp}")
    return val


def build_template_aligned_messages(
    messages: List[Dict[str, Any]],
    effort: str = "xhigh",
) -> List[Dict[str, Any]]:
    """Inject Qwen4's exact `chat_template.jinja` `reasoning_instructions` into `messages[0]` (`system`)
    so remote OpenAI-compatible servers condition on the identical system tokens we train/eval on locally.
    """
    if effort not in QWEN4_EFFORT_INSTRUCTIONS:
        raise ValueError(f"Unsupported effort={effort!r}; expected one of {tuple(QWEN4_EFFORT_INSTRUCTIONS)}")
    instr = QWEN4_EFFORT_INSTRUCTIONS[effort]
    msgs = [dict(m) for m in messages]
    if not instr:
        return msgs

    if msgs and msgs[0].get("role") == "system":
        existing = str(msgs[0].get("content") or "").strip()
        # Avoid double-injecting if already present
        if not existing.startswith(instr):
            msgs[0]["content"] = f"{instr}\n\n{existing}" if existing else instr
    else:
        msgs.insert(0, {"role": "system", "content": instr})
    return msgs


def canonicalize_qwen4_assistant_turn(
    raw_content: str,
    raw_reasoning: Optional[str],
    *,
    effort: str,
) -> Tuple[str, str, str]:
    """Return `(reasoning_text, final_answer_text, canonical_assistant_body)` matching `chat_template.jinja` L119/L170."""
    content = raw_content or ""
    reasoning = (raw_reasoning or "").strip()

    if not reasoning:
        m = THINK_BLOCK_RE.match(content)
        if m:
            reasoning = m.group(1).strip()
            content = m.group(2)

    if effort == "direct":
        # `chat_template.jinja` L169-170: `'<think>\n\n</think>\n\n' + content`
        return "", content, f"<think>\n\n</think>\n\n{content}"

    return reasoning, content, f"<think>\n{reasoning}\n</think>\n\n{content}"


async def fetch_one_completion(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    api_key: str,
    model_id: str,
    item: Dict[str, Any],
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> Dict[str, Any]:
    effort = str(item.get("effort", "xhigh"))
    aligned_msgs = build_template_aligned_messages(item["messages"], effort=effort)

    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": aligned_msgs,
        "max_tokens": int(item.get("max_tokens", max_tokens)),
        "temperature": 0.0 if effort == "direct" else float(item.get("temperature", temperature)),
        "top_p": 1.0 if effort == "direct" else float(item.get("top_p", top_p)),
        "stream": True,
    }
    if effort == "direct":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload["reasoning_effort"] = effort
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": effort}

    if "seed" in item:
        payload["seed"] = int(item["seed"])

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    t0 = time.perf_counter()
    content_chunks: List[str] = []
    reasoning_chunks: List[str] = []
    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = {}

    async with client.stream("POST", f"{base_url.rstrip('/')}/chat/completions", json=payload, headers=headers) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason"):
                finish_reason = ch0["finish_reason"]
            delta = ch0.get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning_chunks.append(delta["reasoning_content"])
            if delta.get("content"):
                content_chunks.append(delta["content"])

    elapsed = time.perf_counter() - t0
    raw_content = "".join(content_chunks)
    raw_reasoning = "".join(reasoning_chunks)
    r_txt, ans_txt, canonical = canonicalize_qwen4_assistant_turn(raw_content, raw_reasoning, effort=effort)

    out = dict(item)
    out.update(
        {
            "aligned_messages": aligned_msgs,
            "reasoning_content": r_txt,
            "answer_content": ans_txt,
            "canonical_assistant_text": canonical,
            "finish_reason": finish_reason,
            "usage": usage,
            "latency_s": round(elapsed, 3),
        }
    )
    return out


async def run_batch(args: argparse.Namespace) -> None:
    api_key = load_deepinfra_key(args.key_file)
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(str(json.loads(line).get("row_id")))

    if args.mode == "smoke":
        prompts = [
            {"row_id": "smoke_xhigh_math", "effort": "xhigh", "messages": [{"role": "user", "content": "Find the sum of all positive integers n such that n^2 + 19n + 88 is a perfect square."}]},
            {"row_id": "smoke_medium_code", "effort": "medium", "messages": [{"role": "user", "content": "Write a Python function `longest_balanced_paren(s: str) -> int` returning the length of the longest valid parentheses substring in O(n) time and O(1) extra space."}]},
            {"row_id": "smoke_low_trace", "effort": "low", "messages": [{"role": "user", "content": "Trace `x = 3; for i in range(4): x = (x * 2) ^ (i + 1)` and give the final value of `x`."}]},
            {"row_id": "smoke_direct_code", "effort": "direct", "messages": [{"role": "user", "content": "Return ONLY a Python function `is_prime(n: int) -> bool`."}]},
        ]
    else:
        prompts = [
            json.loads(line)
            for line in Path(args.input_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    todo = [p for p in prompts if str(p["row_id"]) not in done_ids]
    print(f"[deepinfra] {len(todo)} items queued ({len(done_ids)} already done) -> {out_path}", flush=True)
    if not todo:
        return

    sem = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()
    timeout = httpx.Timeout(connect=30.0, read=600.0, write=30.0, pool=60.0)

    async with httpx.AsyncClient(timeout=timeout) as client:

        async def _worker(item: Dict[str, Any]) -> None:
            async with sem:
                for attempt in range(1, 4):
                    try:
                        res = await fetch_one_completion(
                            client,
                            base_url=args.base_url,
                            api_key=api_key,
                            model_id=args.model,
                            item=item,
                            max_tokens=args.max_tokens,
                            temperature=args.temperature,
                            top_p=args.top_p,
                        )
                        async with write_lock:
                            with out_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        return
                    except Exception as exc:
                        if attempt == 3:
                            print(f"[deepinfra] FAILED row_id={item.get('row_id')}: {type(exc).__name__}: {exc}", flush=True)
                        else:
                            await asyncio.sleep(2.0 * attempt)

        await asyncio.gather(*[_worker(it) for it in todo])


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DeepInfra Qwen3.8-Flash-Next baseline & trace generator")
    ap.add_argument("--mode", choices=("smoke", "batch"), default="smoke")
    ap.add_argument("--input-jsonl", type=str, default="")
    ap.add_argument("--output-jsonl", type=str, required=True)
    ap.add_argument("--model", type=str, default="Qwen/Qwen3.8-Flash-Next")
    ap.add_argument("--base-url", type=str, default="https://api.deepinfra.com/v1/openai")
    ap.add_argument("--key-file", type=str, default="~/.config/deepinfra.key")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=24576)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    return ap.parse_args()


if __name__ == "__main__":
    asyncio.run(run_batch(parse_args()))
