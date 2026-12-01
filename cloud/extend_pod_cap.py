#!/usr/bin/env python3
"""Safely extend `/workspace/JOB.json` `cap_min` and replace ONLY the pod `selfdestruct` timer
without touching `/workspace/eval_job/PID` or its running GPU worker process.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def child_pids(ppid: int) -> list[int]:
    out = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat = (entry / "stat").read_text()
            rparen = stat.rfind(")")
            fields = stat[rparen + 2 :].split()
            if int(fields[1]) == ppid:
                out.append(pid)
        except Exception:
            continue
    return out


def main() -> None:
    new_cap_min = int(sys.argv[1]) if len(sys.argv) > 1 else 295
    job_path = Path("/workspace/JOB.json")
    jm = json.loads(job_path.read_text(encoding="utf-8"))
    started_at = int(jm["started_at"])
    jm["cap_min"] = new_cap_min
    tmp = Path("/workspace/JOB.json.tmp")
    tmp.write_text(json.dumps(jm), encoding="utf-8")
    os.replace(tmp, job_path)

    eval_pid = int(Path("/workspace/eval_job/PID").read_text().strip())
    os.kill(eval_pid, 0)  # Verify eval job is alive before & after

    # Locate ONLY the old `[selfdestruct]` bash subshell + its `sleep` child
    killed_sd = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in (os.getpid(), eval_pid):
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
            if "[selfdestruct] armed remove" in cmd and "runpodctl remove pod" in cmd:
                kids = child_pids(pid)
                for kp in kids + [pid]:
                    try:
                        os.kill(kp, signal.SIGKILL)
                        killed_sd.append(kp)
                    except ProcessLookupError:
                        pass
        except Exception:
            continue

    rem_s = max(300, int((started_at + (new_cap_min + 5) * 60) - time.time()))
    sd_cmd = (
        'while IFS= read -r kv; do case $kv in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export "$kv" ;; esac; '
        'done < <(tr "\\0" "\\n" < /proc/1/environ 2>/dev/null); '
        f'echo "$(date -u +%FT%TZ) [selfdestruct] extended remove in {rem_s}s for $RUNPOD_POD_ID" >> /workspace/selfdestruct.log; '
        f'sleep {rem_s}; '
        'runpodctl remove pod "$RUNPOD_POD_ID" >> /workspace/selfdestruct.log 2>&1'
    )
    subprocess.Popen(
        ["setsid", "nohup", "bash", "-c", sd_cmd],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )

    os.kill(eval_pid, 0)
    print(f"EXTEND_CAP_OK cap_min={new_cap_min} rem_sd_s={rem_s} killed_old_sd={killed_sd} eval_pid_alive={eval_pid}")


if __name__ == "__main__":
    main()
