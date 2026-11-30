#!/usr/bin/env bash
set -euo pipefail
DIR="$HOME/experiments/loopedqwen-next-di"
mkdir -p "$DIR/out" "$DIR/logs"

nohup /usr/bin/python3 -u "$DIR/studio_qwen4_runner.py" \
    --prompts "$DIR/data/canary_eval110.jsonl" \
    --out "$DIR/out/canary_eval110_results.jsonl" \
    --concurrency 32 \
    > "$DIR/logs/canary_eval110.log" 2>&1 < /dev/null &
echo $! > "$DIR/logs/canary_eval110.pid"

nohup /usr/bin/python3 -u "$DIR/studio_qwen4_runner.py" \
    --prompts "$DIR/data/wave1_train334.jsonl" \
    --out "$DIR/out/wave1_train334_results.jsonl" \
    --concurrency 32 \
    --temperature 0.8 \
    > "$DIR/logs/wave1_train334.log" 2>&1 < /dev/null &
echo $! > "$DIR/logs/wave1_train334.pid"

echo "LAUNCHED canary_pid=$(cat "$DIR/logs/canary_eval110.pid") wave1_pid=$(cat "$DIR/logs/wave1_train334.pid")"
