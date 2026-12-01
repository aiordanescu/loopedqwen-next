#!/usr/bin/env python3
"""Zero-downtime supervisor-safe transition on 2-GPU pod after `stock_t1_direct52` completes."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

JOB_DIR = Path("/workspace/eval_job")
PID_FILE = JOB_DIR / "PID"
SCORECARD = JOB_DIR / "results" / "stock_t1_direct52" / "paired_scorecard.json"
NEW_SH = Path("/workspace/loopedqwen-next/cloud/run_pod_eval_4arm.sh")


def child_pids(ppid: int) -> list[int]:
    out = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat = (entry / "stat").read_text()
            # Format: pid (comm) state ppid ...
            rparen = stat.rfind(")")
            fields = stat[rparen + 2 :].split()
            if int(fields[1]) == ppid:
                out.append(pid)
        except Exception:
            continue
    return out


def main() -> None:
    if not SCORECARD.exists() or SCORECARD.stat().st_size < 50:
        print("WAIT: stock_t1_direct52/paired_scorecard.json not written yet")
        sys.exit(2)

    old_main = int(PID_FILE.read_text().strip())
    old_kids = child_pids(old_main)
    grandkids = []
    for k in old_kids:
        grandkids.extend(child_pids(k))

    os.chmod(NEW_SH, 0o755)
    subprocess.Popen(
        ["setsid", "nohup", "bash", str(NEW_SH)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )

    new_main = old_main
    for _ in range(40):
        time.sleep(0.1)
        try:
            cur = int(PID_FILE.read_text().strip())
            if cur != old_main:
                new_main = cur
                break
        except Exception:
            pass

    if new_main == old_main:
        raise RuntimeError("New run_pod_eval_4arm.sh did not update /workspace/eval_job/PID")

    # SIGKILL old bash + old children so trap EXIT never writes DONE and VRAM frees immediately!
    for pid in [old_main] + old_kids + grandkids:
        if pid != new_main and pid != os.getpid():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    print(f"HOTSWAP_4ARM_OK old_main={old_main} killed={old_kids + grandkids} new_main={new_main}")


if __name__ == "__main__":
    main()
