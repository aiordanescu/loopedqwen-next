#!/usr/bin/env python3
"""One-command smoke client to try a running `vLLM` or `mlx-serve` Looped Qwen3.8-Flash-Next server."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request


def main() -> None:
    ap = argparse.ArgumentParser(description="Try Looped Qwen3.8-Flash-Next over an OpenAI-compatible endpoint")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="Server base URL (vLLM: :8000/v1, mlx-serve: :11234/v1)")
    ap.add_argument("--model", default=None, help="Model ID (auto-detected from /v1/models if omitted)")
    ap.add_argument("--prompt", default="Find all positive integers n such that n^2 + 19n + 89 is a perfect square.")
    ap.add_argument("--direct", action="store_true", help="Disable <think> mode (Direct response)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    model_id = args.model
    if not model_id:
        with urllib.request.urlopen(f"{base}/models", timeout=10) as resp:
            models = json.loads(resp.read().decode("utf-8"))
        model_id = models["data"][0]["id"]

    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": args.prompt}],
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "chat_template_kwargs": (
            {"enable_thinking": False}
            if args.direct
            else {"enable_thinking": True, "reasoning_effort": "xhigh"}
        ),
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = out["choices"][0]["message"]
    usage = out.get("usage", {})
    comp_toks = usage.get("completion_tokens", 0)
    print(f"[model={model_id} | mode={'direct' if args.direct else 'think'} | {comp_toks} tok in {dt:.2f}s ({comp_toks/max(dt,1e-3):.1f} tok/s)]")
    if choice.get("reasoning_content"):
        print("\n<think>\n" + choice["reasoning_content"].strip() + "\n</think>\n")
    print(choice.get("content", "").strip())


if __name__ == "__main__":
    main()
