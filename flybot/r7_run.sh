#!/usr/bin/env bash
# Stage R7, all arms (no game; goes through pueue).
cd "$(dirname "$0")/.."
mkdir -p ext/runs/logs
set -o pipefail
export FLYBOT_THREADS=4
nice -n 10 ext/venv/bin/python -m flybot.r7_sense --arms real weights signs typecol:1 typecol:2 \
  degree:{1..10} type:{1..10} random:{1..5} 2>&1 | grep --line-buffered -v Warning | tee ext/runs/logs/r7-sense.log
