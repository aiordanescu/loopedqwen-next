#!/usr/bin/env python3
"""Parallel CPU/WSL2 Execution Verifier + `TLE -> AC` Speedup Timer + 8/13-Gram Decontaminator.

Designed to run on local WSL2 CUDA workstation (`16-32` WSL2 threads + `64 GB` RAM) so paid H200 GPUs
spend `0%` of their billable hours waiting on `pytest` or decontamination!
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
TOKEN_SPLIT_RE = re.compile(r"\w+")


def extract_last_python_block(text: str) -> Optional[str]:
    matches = CODE_FENCE_RE.findall(text or "")
    if matches:
        return matches[-1].strip()
    stripped = (text or "").strip()
    if "def " in stripped or "class " in stripped:
        return stripped
    return None


def check_ast_complete(code: str) -> Tuple[bool, str]:
    if not code or not code.strip():
        return False, "empty_code"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"
    # Reject placeholder stubs (`...` or bare `pass` as sole function body)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and len(node.body) == 1:
            stmt = node.body[0]
            if isinstance(stmt, ast.Pass):
                return False, f"stub_pass:{node.name}"
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis:
                return False, f"stub_ellipsis:{node.name}"
    return True, "ok"


def word_ngrams(text: str, n: int) -> Set[Tuple[str, ...]]:
    toks = [t.lower() for t in TOKEN_SPLIT_RE.findall(text or "")]
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


class BenchmarkDecontaminator:
    """Enforces 13-gram exact-match exclusion AND 8-gram Jaccard (`< 0.50`) against held-out benchmarks."""

    def __init__(self, benchmark_texts: Iterable[str], jaccard_threshold: float = 0.50) -> None:
        self.jaccard_threshold = float(jaccard_threshold)
        self.bench_13grams: Set[Tuple[str, ...]] = set()
        self.bench_8gram_sets: List[Set[Tuple[str, ...]]] = []
        for txt in benchmark_texts:
            self.bench_13grams.update(word_ngrams(txt, 13))
            g8 = word_ngrams(txt, 8)
            if g8:
                self.bench_8gram_sets.append(g8)

    def is_contaminated(self, prompt_and_answer: str) -> Tuple[bool, str]:
        g13 = word_ngrams(prompt_and_answer, 13)
        if g13 and (g13 & self.bench_13grams):
            return True, "13gram_match"
        g8 = word_ngrams(prompt_and_answer, 8)
        if g8:
            for b8 in self.bench_8gram_sets:
                inter = len(g8 & b8)
                if inter == 0:
                    continue
                jacc = inter / float(len(g8) + len(b8) - inter)
                if jacc >= self.jaccard_threshold:
                    return True, f"8gram_jaccard:{jacc:.3f}"
        return False, "clean"


def run_sandboxed_unit_tests(
    candidate_code: str,
    test_harness: str,
    *,
    baseline_slow_code: Optional[str] = None,
    min_speedup: float = 2.0,
    timeout_s: float = 8.0,
) -> Tuple[bool, Dict[str, Any]]:
    """Execute candidate Python code + `test_harness` in an isolated temp directory with timeout."""
    ok_ast, ast_reason = check_ast_complete(candidate_code)
    if not ok_ast:
        return False, {"reason": ast_reason}

    with tempfile.TemporaryDirectory(prefix="lq_verify_") as tmpdir:
        script_path = Path(tmpdir) / "run_check.py"

        def _timed_src(sol_code: str) -> str:
            return (
                f"{sol_code}\n\n"
                "import time as __lq_time\n"
                "__lq_t0 = __lq_time.perf_counter()\n"
                f"{test_harness}\n"
                "__lq_dt = __lq_time.perf_counter() - __lq_t0\n"
                "print(f'__LQ_ELAPSED_S__:{__lq_dt:.9f}')\n"
            )

        def _parse_inner_time(stdout_txt: str, fallback: float) -> float:
            for ln in reversed((stdout_txt or "").splitlines()):
                if ln.startswith("__LQ_ELAPSED_S__:"):
                    return max(float(ln.split(":", 1)[1]), 1e-7)
            return max(fallback, 1e-7)

        script_path.write_text(_timed_src(candidate_code), encoding="utf-8")

        env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, {"reason": "timeout", "elapsed_s": timeout_s}
        wall_cand = max(time.perf_counter() - t0, 1e-6)

        if proc.returncode != 0:
            return False, {"reason": "test_failed", "stderr": (proc.stderr or "")[-400:]}

        cand_time = _parse_inner_time(proc.stdout, wall_cand)
        info: Dict[str, Any] = {"reason": "passed", "candidate_time_s": round(cand_time, 6)}

        if baseline_slow_code:
            slow_path = Path(tmpdir) / "run_slow.py"
            slow_path.write_text(_timed_src(baseline_slow_code), encoding="utf-8")
            t_slow0 = time.perf_counter()
            try:
                sproc = subprocess.run(
                    [sys.executable, "-I", str(slow_path)],
                    cwd=tmpdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s * 3.0,
                )
                wall_slow = time.perf_counter() - t_slow0
                slow_time = _parse_inner_time(sproc.stdout, wall_slow) if sproc.returncode == 0 else timeout_s * 3.0
            except subprocess.TimeoutExpired:
                slow_time = timeout_s * 3.0
            speedup = slow_time / cand_time
            info["speedup_vs_baseline"] = round(speedup, 2)
            if speedup < min_speedup:
                return False, {"reason": f"insufficient_speedup:{speedup:.2f}x", **info}

        return True, info


def _grade_single_row(args_tuple) -> Tuple[bool, Dict[str, Any]]:
    row, timeout_s, min_speedup = args_tuple
    finish = row.get("finish_reason")
    if finish == "length":
        return False, {**row, "verify_ok": False, "verify_info": {"reason": "truncated_length_cap"}}

    test_harness = row.get("test_harness")
    if not test_harness:
        # Non-code reasoning row: require exact expected answer match if `expected_answer` is provided
        exp = str(row.get("expected_answer", "")).strip()
        ans = str(row.get("answer_content", "")).strip()
        if exp and exp not in ans:
            return False, {**row, "verify_ok": False, "verify_info": {"reason": "wrong_answer"}}
        return True, {**row, "verify_ok": True, "verify_info": {"reason": "answer_verified"}}

    code = extract_last_python_block(row.get("answer_content", ""))
    if code is None:
        return False, {**row, "verify_ok": False, "verify_info": {"reason": "no_code_block"}}

    ok, info = run_sandboxed_unit_tests(
        code,
        test_harness,
        baseline_slow_code=row.get("baseline_slow_code"),
        min_speedup=min_speedup,
        timeout_s=timeout_s,
    )
    return ok, {**row, "verify_ok": ok, "verify_info": info}


def main() -> None:
    ap = argparse.ArgumentParser(description="Parallel execution verifier & 8/13-gram decontaminator")
    ap.add_argument("--input-jsonl", type=str, required=True)
    ap.add_argument("--output-verified-jsonl", type=str, required=True)
    ap.add_argument("--output-rejected-jsonl", type=str, default="")
    ap.add_argument("--benchmark-jsonl", type=str, nargs="*", default=(), help="Benchmark prompt files for 8/13-gram exclusion")
    ap.add_argument("--workers", type=int, default=max(4, (os.cpu_count() or 8) - 2))
    ap.add_argument("--timeout-s", type=float, default=8.0)
    ap.add_argument("--min-speedup", type=float, default=2.0)
    args = ap.parse_args()

    bench_texts: List[str] = []
    for bf in args.benchmark_jsonl:
        for line in Path(bf).read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                bench_texts.append(str(obj.get("prompt") or obj.get("question") or json.dumps(obj)))
    decontam = BenchmarkDecontaminator(bench_texts)

    raw_rows = [
        json.loads(line)
        for line in Path(args.input_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    clean_rows = []
    n_contam = 0
    for r in raw_rows:
        user_txt = " ".join(str(m.get("content", "")) for m in r.get("messages", []))
        leaked, leak_reason = decontam.is_contaminated(user_txt)
        if leaked:
            n_contam += 1
            continue
        clean_rows.append(r)

    kept = 0
    rejected = 0
    Path(args.output_verified_jsonl).parent.mkdir(parents=True, exist_ok=True)
    f_rej = open(args.output_rejected_jsonl, "w", encoding="utf-8") if args.output_rejected_jsonl else None

    with open(args.output_verified_jsonl, "w", encoding="utf-8") as f_ok:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks = [(r, args.timeout_s, args.min_speedup) for r in clean_rows]
            for ok, graded in pool.map(_grade_single_row, tasks, chunksize=4):
                if ok:
                    kept += 1
                    f_ok.write(json.dumps(graded, ensure_ascii=False) + "\n")
                else:
                    rejected += 1
                    if f_rej is not None:
                        f_rej.write(json.dumps(graded, ensure_ascii=False) + "\n")

    if f_rej is not None:
        f_rej.close()

    print(
        json.dumps(
            {
                "input_total": len(raw_rows),
                "decontaminated_dropped": n_contam,
                "verified_kept": kept,
                "execution_rejected": rejected,
                "workers": args.workers,
            }
        )
    )


if __name__ == "__main__":
    main()
