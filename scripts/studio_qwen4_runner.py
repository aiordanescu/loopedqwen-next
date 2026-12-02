#!/usr/bin/env python3
"""Zero-dependency (Python 3.9+ stdlib) DeepInfra `Qwen/Qwen3.8-Flash` Runner + Sandboxed Grader.

Runs directly on `MacStudio-2.local` (`/usr/bin/python3`) using `~/.config/deepinfra.key`
(never printed or logged!) with macOS `sandbox-exec` network/write-denied test grading.

Supports BOTH:
  * `wave1_train334.jsonl` / `smoke4.jsonl` (`stdin_stdout`, `py_assert`, `py_perf`, `exact_literals`)
  * `canary_eval110.jsonl` (`lcb_v6`, `aime`, `gpqa`, `humaneval_plus`)

Enforces 100% alignment with `Qwen/Qwen3.8-Flash-Next-FP8`'s `chat_template.jinja`:
  * Injects exact `reasoning_instructions` into `messages[0]` (`system`) for `xhigh` and `low`
  * Passes `reasoning_effort` in `('xhigh', 'medium', 'low')` for thinking turns
  * Passes `chat_template_kwargs={"enable_thinking": False}` (temperature=0.0) for `direct` turns
  * Reconstructs canonical `chat_template.jinja` assistant text (`<think>\\n...\\n</think>\\n\\n...` or `<think>\\n\\n</think>\\n\\n...`)
"""

import argparse
import base64
import concurrent.futures
import json
import pickle
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

QWEN4_EFFORT_INSTRUCTIONS = {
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


def build_messages(prompt: str, effort: str = "xhigh") -> List[Dict[str, str]]:
    """Build chat messages list for `qwen4_exp` (`chat_template.jinja` or OpenAI API)."""
    msgs: List[Dict[str, str]] = []
    sys_instr = QWEN4_EFFORT_INSTRUCTIONS.get(str(effort), "")
    if sys_instr:
        msgs.append({"role": "system", "content": sys_instr})
    msgs.append({"role": "user", "content": prompt})
    return msgs

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
THINK_TAG_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
GPQA_BOXED_RE = re.compile(r"\\boxed\{\s*\(?([A-Da-d])\)?\s*\}")
GPQA_ANS_RE = re.compile(r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-Da-d])\)?\b", re.IGNORECASE)
GPQA_LAST_RE = re.compile(r"\b([A-D])\b")

SANDBOX = (
    '(version 1)(allow default)(deny network*)(deny file-write*)'
    '(allow file-write* (subpath "/private/tmp") (subpath "/private/var/folders") (literal "/dev/null"))'
)
LCB_IMPORTS = (
    "from typing import *\n"
    "import math, sys, os, re, json, bisect, heapq, collections, itertools, functools\n"
    "from collections import defaultdict, deque, Counter, OrderedDict\n"
    "from functools import lru_cache, cmp_to_key\n"
    "from itertools import accumulate, combinations, permutations, product, groupby\n"
    "sys.setrecursionlimit(200000)\n"
)


def run_py_sandboxed(code: str, stdin_data: str = "", timeout_s: float = 6.0) -> Tuple[bool, str, str]:
    tmp_path: Optional[str] = None
    try:
        if len(code) > 65536:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                tf.write(code)
                tmp_path = tf.name
            argv = [sys.executable, "-I", tmp_path]
        else:
            argv = [sys.executable, "-I", "-c", code]
        if sys.platform == "darwin":
            argv = ["/usr/bin/sandbox-exec", "-p", SANDBOX, *argv]
        proc = subprocess.run(argv, input=stdin_data, capture_output=True, text=True, timeout=timeout_s)
        return proc.returncode == 0, proc.stdout, (proc.stderr or "")[-400:]
    except subprocess.TimeoutExpired:
        return False, "", "timeout"
    except Exception as exc:
        return False, "", str(exc)[:200]
    finally:
        if tmp_path is not None:
            try:
                Path(tmp_path).unlink()
            except Exception:
                pass


def norm_lines(s: str) -> List[str]:
    return [ln.strip() for ln in (s or "").strip().splitlines() if ln.strip()]


def extract_code(body: str) -> Optional[str]:
    blocks = CODE_BLOCK_RE.findall(body or "")
    if blocks:
        return blocks[-1].strip()
    s = (body or "").strip()
    if any(k in s for k in ("def ", "class ", "import ", "sys.stdin", "input(")):
        return s
    return None


def decode_lcb_tests(meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    tests = list(json.loads(meta["public_test_cases"]))
    priv_raw = meta["private_test_cases"]
    try:
        priv = json.loads(priv_raw)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv_raw.encode("utf-8")))))
    tests.extend(priv)
    return tests


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract the last `\\boxed{...}` supporting nested braces (needed for `\\boxed{\\frac{1}{576}}` in HMMT)."""
    idx = (text or "").rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def norm_latex_ans(s: str) -> str:
    s = (s or "").strip()
    for rm in ("\\left", "\\right", "\\,", "\\;", "\\!", "\\ ", " ", "$"):
        s = s.replace(rm, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return s


def grade_item(item: Dict[str, Any], answer_text: str) -> Tuple[bool, Dict[str, Any]]:
    vtype = item["verify_type"]

    if vtype == "hmmt":
        gold_raw = str(item["gold_answer"]).strip()
        pred_raw = extract_last_boxed(answer_text or "")
        ok = (pred_raw is not None) and (norm_latex_ans(pred_raw) == norm_latex_ans(gold_raw))
        return ok, {"pred": pred_raw, "gold": gold_raw}

    if vtype == "aime":
        gold = str(item["gold_answer"]).strip().lstrip("0") or "0"
        boxed = BOXED_RE.findall(answer_text or "")
        cand = None
        if boxed:
            nums = re.findall(r"-?\d+", boxed[-1].replace(",", ""))
            if nums:
                cand = nums[-1].lstrip("0") or "0"
        if cand is None:
            nums = re.findall(r"\b\d{1,3}\b", (answer_text or "")[-200:])
            if nums:
                cand = nums[-1].lstrip("0") or "0"
        return cand == gold, {"pred": cand, "gold": gold}

    if vtype == "gpqa":
        gold = str(item["gold_answer"]).strip().upper()
        m = GPQA_BOXED_RE.findall(answer_text or "")
        if not m:
            m = GPQA_ANS_RE.findall(answer_text or "")
        if not m:
            m = GPQA_LAST_RE.findall((answer_text or "")[-160:])
        pred = m[-1].upper() if m else None
        return pred == gold, {"pred": pred, "gold": gold}

    if vtype == "exact_literals":
        norm_c = re.sub(r"\s+", " ", answer_text or "")
        missing = []
        for lit in item.get("must_contain", []):
            lhs, _, rhs = lit.partition("=")
            pat = re.escape(lhs.strip()) + r"\s*=\s*" + re.escape(rhs.strip())
            if not re.search(pat, norm_c) and rhs.strip() not in norm_c:
                missing.append(lit)
        return len(missing) == 0, {"missing": missing}

    code = extract_code(answer_text)
    if not code:
        return False, {"reason": "no_code_block"}

    if vtype == "humaneval_plus":
        hm = item["he_meta"]
        ep = hm["entry_point"]
        if f"def {ep}" in code:
            src = LCB_IMPORTS + hm["prompt"] + "\n    pass\n\n" + code + "\n\n" + hm["test"] + f"\ncheck({ep})\n"
        else:
            src = hm["prompt"] + code + "\n\n" + hm["test"] + f"\ncheck({ep})\n"
        ok, _, err = run_py_sandboxed(src, timeout_s=8.0)
        return ok, {"err": err} if not ok else {"he_plus": "ok"}

    if vtype == "lcb_v6":
        lm = item["lcb_meta"]
        tests = decode_lcb_tests(lm)
        if not tests:
            return False, {"reason": "empty_tests"}
        testtype = tests[0].get("testtype", "stdin")
        if testtype == "functional":
            md = json.loads(lm["metadata"]) if isinstance(lm["metadata"], str) else (lm["metadata"] or {})
            fn_name = md.get("func_name")
            if not fn_name:
                return False, {"reason": "missing_func_name"}
            runner = (
                LCB_IMPORTS
                + code
                + "\n\nimport json as _json, sys as _sys\n"
                + "_cases = _json.loads(_sys.stdin.read())\n"
                + "_sol = Solution() if 'Solution' in globals() else None\n"
                + f"_fn = getattr(_sol, {fn_name!r}, globals().get({fn_name!r}))\n"
                + "assert _fn is not None\n"
                + "for _tc in _cases:\n"
                + "    _args = [_json.loads(_l) for _l in _tc['input'].splitlines() if _l.strip()]\n"
                + "    _exp = _json.loads(_tc['output'])\n"
                + "    _got = _fn(*_args)\n"
                + "    if isinstance(_got, tuple): _got = list(_got)\n"
                + "    assert _got == _exp\n"
            )
            ok, _, err = run_py_sandboxed(runner, stdin_data=json.dumps(tests), timeout_s=12.0)
            return ok, {"err": err} if not ok else {"cases": len(tests)}

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(LCB_IMPORTS + code + "\n")
            spath = tf.name
        try:
            deadline = time.perf_counter() + 14.0
            for idx, tc in enumerate(tests):
                rem = deadline - time.perf_counter()
                if rem <= 0.1:
                    return False, {"reason": f"timeout_at_case_{idx}"}
                argv = [sys.executable, "-I", spath]
                if sys.platform == "darwin":
                    argv = ["/usr/bin/sandbox-exec", "-p", SANDBOX, *argv]
                proc = subprocess.run(argv, input=tc["input"], capture_output=True, text=True, timeout=min(3.0, rem))
                if proc.returncode != 0:
                    return False, {"reason": f"case_{idx}_rc", "err": (proc.stderr or "")[-200:]}
                if norm_lines(proc.stdout) != norm_lines(tc["output"]):
                    return False, {"reason": f"case_{idx}_wrong"}
            return True, {"cases": len(tests)}
        except subprocess.TimeoutExpired:
            return False, {"reason": "case_timeout"}
        finally:
            try:
                Path(spath).unlink()
            except Exception:
                pass

    if vtype == "stdin_stdout":
        for idx, tc in enumerate(item["io_cases"]):
            ok, got, err = run_py_sandboxed(LCB_IMPORTS + "\n" + code, stdin_data=tc["input"], timeout_s=6.0)
            if not ok:
                return False, {"reason": f"case_{idx}_err", "err": err}
            if norm_lines(got) != norm_lines(tc["output"]):
                return False, {"reason": f"case_{idx}_mismatch"}
        return True, {"cases": len(item["io_cases"])}

    if vtype == "py_assert":
        ok, _, err = run_py_sandboxed(LCB_IMPORTS + "\n" + code + "\n\n" + item["tests"], timeout_s=6.0)
        return ok, {"err": err} if not ok else {"asserts": "ok"}

    if vtype == "py_perf":
        ok, _, err = run_py_sandboxed(LCB_IMPORTS + "\n" + code + "\n\n" + item["tests"], timeout_s=6.0)
        if not ok:
            return False, {"reason": "unit_test_fail", "err": err}
        naive_b = "import time\n" + item["naive_code"] + "\n_t0=time.perf_counter()\n" + item["bench"] + "\nprint('T=', time.perf_counter()-_t0)\n"
        fast_b = "import time\n" + LCB_IMPORTS + "\n" + code + "\n_t0=time.perf_counter()\n" + item["bench"] + "\nprint('T=', time.perf_counter()-_t0)\n"
        ok_n, out_n, _ = run_py_sandboxed(naive_b, timeout_s=8.0)
        ok_f, out_f, err_f = run_py_sandboxed(fast_b, timeout_s=8.0)
        if not ok_n or not ok_f or "T=" not in out_n or "T=" not in out_f:
            return False, {"reason": "bench_fail", "err": err_f}
        tn = float(out_n.split("T=")[-1].strip().splitlines()[0])
        tf = max(1e-6, float(out_f.split("T=")[-1].strip().splitlines()[0]))
        sp = tn / tf
        return sp >= 2.0, {"speedup": round(sp, 2)}

    return False, {"reason": f"unknown:{vtype}"}


def call_qwen4_deepinfra(
    item: Dict[str, Any],
    *,
    api_base: str,
    model: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout_s: float,
) -> Dict[str, Any]:
    effort = str(item.get("qwen_effort", "xhigh"))
    is_direct = effort == "direct"
    sys_instr = QWEN4_EFFORT_INSTRUCTIONS[effort]

    messages = []
    if sys_instr:
        messages.append({"role": "system", "content": sys_instr})
    messages.append({"role": "user", "content": item["prompt"]})

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": min(max_tokens, 4096) if is_direct else max_tokens,
        "temperature": 0.0 if is_direct else temperature,
        "top_p": 1.0 if is_direct else top_p,
        "seed": int(item.get("seed", 42)),
        "stream": False,
    }
    if is_direct:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload["reasoning_effort"] = effort
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": effort}

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "loopedqwen-next/0.1",
    }
    url = api_base.rstrip("/") + "/chat/completions"

    last_err = ""
    t0 = time.perf_counter()
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:350]
            last_err = f"HTTP {exc.code}: {body}"
            if exc.code in (400, 422) and "chat_template_kwargs" in payload and attempt == 0:
                if not is_direct:
                    payload.pop("chat_template_kwargs", None)
                    continue
            if exc.code == 429:
                # Rate-limit backoff with deterministic jitter by item id
                jitter = (hash(item["id"]) % 1000) / 250.0
                time.sleep(min(45.0, 2.5 * (1.7 ** attempt) + jitter))
                continue
            time.sleep(min(16.0, 2 ** attempt))
        except Exception as exc:
            last_err = str(exc)[:300]
            time.sleep(min(16.0, 2 ** attempt))
    else:
        return {"id": item["id"], "suite": item.get("suite") or item.get("bucket"), "qwen_effort": effort, "error": last_err, "passed": False}

    wall_s = time.perf_counter() - t0
    choice = (raw.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    finish_reason = choice.get("finish_reason")
    reasoning = msg.get("reasoning_content")
    content = msg.get("content") or ""

    if reasoning is None and "<think>" in content:
        m = THINK_TAG_RE.match(content)
        if m:
            reasoning, content = m.group(1), m.group(2)

    if is_direct:
        # Strip empty `<think>\n\n</think>` if echoed in content
        if content.lstrip().startswith("<think>"):
            m = THINK_TAG_RE.match(content)
            if m and not m.group(1).strip():
                content = m.group(2)
        had_think = bool(reasoning and reasoning.strip())
        reasoning_out = ""
        canonical_assistant = f"<think>\n\n</think>\n\n{content.strip()}"
    else:
        reasoning_out = (reasoning or "").strip()
        had_think = len(reasoning_out) > 0
        canonical_assistant = f"<think>\n{reasoning_out}\n</think>\n\n{content.strip()}"

    usage = raw.get("usage") or {}
    passed_tests, vinfo = grade_item(item, content.strip())
    mode_ok = (not had_think) if is_direct else (had_think and len(reasoning_out) > 10)
    passed = bool(passed_tests and finish_reason == "stop" and content.strip() and mode_ok)

    return {
        "id": item["id"],
        "suite": item.get("suite") or item.get("bucket"),
        "bucket": item.get("bucket"),
        "qwen_effort": effort,
        "messages": messages,
        "reasoning": reasoning_out,
        "answer": content.strip(),
        "canonical_assistant": canonical_assistant,
        "finish_reason": finish_reason,
        "had_think": had_think,
        "mode_ok": mode_ok,
        "passed_tests": passed_tests,
        "passed": passed,
        "verify_info": vinfo,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "estimated_cost": usage.get("estimated_cost"),
        "wall_s": round(wall_s, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-base", default="https://api.deepinfra.com/v1/openai")
    ap.add_argument("--model", default="Qwen/Qwen3.8-Flash")
    ap.add_argument("--api-key-file", default="~/.config/deepinfra.key")
    ap.add_argument("--max-tokens", type=int, default=24576)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args()

    api_key = Path(args.api_key_file).expanduser().read_text(encoding="utf-8").strip()
    if not api_key:
        raise SystemExit("Empty API key file")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prior_good: Dict[str, Dict[str, Any]] = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if not r.get("error"):
                    prior_good[r["id"]] = r
        # Rewrite clean records only so retries replace transient HTTP 429 lines cleanly
        out_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prior_good.values()),
            encoding="utf-8",
        )
    done_ids = set(prior_good.keys())

    items = [json.loads(ln) for ln in Path(args.prompts).read_text(encoding="utf-8").splitlines() if ln.strip()]
    pending = [x for x in items if x["id"] not in done_ids]
    print(f"[qwen4-di] total={len(items)} done={len(done_ids)} pending={len(pending)} concurrency={args.concurrency}", flush=True)

    t0 = time.perf_counter()
    n_done = len(prior_good)
    n_pass = sum(1 for r in prior_good.values() if r.get("passed"))
    tot_tok = sum(int(r.get("completion_tokens") or 0) for r in prior_good.values())
    tot_cost = sum(float(r.get("estimated_cost") or 0.0) for r in prior_good.values())
    by_suite: Dict[str, List[bool]] = {}
    for r in prior_good.values():
        st = str(r.get("suite") or "default")
        by_suite.setdefault(st, []).append(bool(r.get("passed")))
    run_count = 0

    with out_path.open("a", encoding="utf-8") as out_f, concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [
            pool.submit(
                call_qwen4_deepinfra,
                it,
                api_base=args.api_base,
                model=args.model,
                api_key=api_key,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                timeout_s=args.timeout,
            )
            for it in pending
        ]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            n_done += 1
            run_count += 1
            ok = bool(rec.get("passed"))
            if ok:
                n_pass += 1
            st = str(rec.get("suite") or "default")
            by_suite.setdefault(st, []).append(ok)
            ct = int(rec.get("completion_tokens") or 0)
            tot_tok += ct
            tot_cost += float(rec.get("estimated_cost") or 0.0)
            print(
                f"[{run_count}/{len(pending)} | tot={n_done}/{len(items)}] {rec['id']} ({st}, {rec.get('qwen_effort')}) "
                f"pass={ok} tests={rec.get('passed_tests')} mode_ok={rec.get('mode_ok')} "
                f"tok={ct} wall={rec.get('wall_s')}s info={rec.get('verify_info') or rec.get('error')}",
                flush=True,
            )

    wall = time.perf_counter() - t0
    suite_summary = {
        k: {"passed": sum(v), "total": len(v), "acc": round(sum(v) / max(1, len(v)), 4)}
        for k, v in sorted(by_suite.items())
    }
    summary = {
        "completed": n_done,
        "passed": n_pass,
        "overall_pass_rate": round(n_pass / max(1, n_done), 4),
        "by_suite": suite_summary,
        "completion_tokens": tot_tok,
        "reported_cost_usd": round(tot_cost, 5),
        "wall_s": round(wall, 2),
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
