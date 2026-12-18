#!/usr/bin/env bash
# Stage R7b, all arms (no game; goes through pueue).
cd "$(dirname "$0")/.."
mkdir -p ext/runs/logs
set -o pipefail
export FLYBOT_THREADS=4
nice -n 10 ext/venv/bin/python -m flybot.r7_sense --cells r7b_cells.npz --groups food cva both fly \
  --out results/r7b_sense.json --arms real weights signs typecol:1 typecol:2 \
  degree:{1..10} type:{1..10} random:{1..5} 2>&1 | grep --line-buffered -v Warning | tee ext/runs/logs/r7b-sense.log
