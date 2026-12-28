#!/usr/bin/env bash
# Stage R9a, all arms, one process each (no game; goes through pueue).
cd "$(dirname "$0")/.."
mkdir -p ext/runs/logs
set -o pipefail
export FLYBOT_THREADS=4
fail=0
for arm in real ps321swap typecol:1 typecol:2 weights signs degree:{1..10} type:{1..10} random:{1..5}; do
  nice -n 10 ext/venv/bin/python -m flybot.r9a_stage --out results/r9a_stage.json --arms "$arm" 2>&1 \
    | grep --line-buffered -v Warning | tee -a ext/runs/logs/r9a-stage.log
  rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || fail=1
  echo "exit $arm $rc" | tee -a ext/runs/logs/r9a-stage.log
done
exit $fail
