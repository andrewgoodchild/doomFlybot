#!/usr/bin/env bash
# Stage SP, all arms, one process each (no game; goes through pueue).
cd "$(dirname "$0")/.."
mkdir -p ext/runs/logs
set -o pipefail
export FLYBOT_THREADS=4
for arm in real weights signs typecol:1 typecol:2 degree:{1..10} type:{1..10} random:{1..5}; do
  nice -n 10 ext/venv/bin/python -m flybot.sp_stage --out results/sp_stage.json --arms "$arm" 2>&1 \
    | grep --line-buffered -v Warning | tee -a ext/runs/logs/sp-stage.log
  echo "exit $arm ${PIPESTATUS[0]}" | tee -a ext/runs/logs/sp-stage.log
done
