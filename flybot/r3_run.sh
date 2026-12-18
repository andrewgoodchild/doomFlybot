#!/usr/bin/env bash
# Stage R3, all arms. Started from a shell (it plays the game): nohup bash flybot/r3_run.sh &
cd "$(dirname "$0")/.."
mkdir -p ext/runs/logs
export FLYVIS_ROOT_DIR=ext/cache/flyvis FLYBOT_THREADS=4
set -o pipefail
nice -n 10 ext/venv_flyvis/bin/python -m flybot.r3_loop --arms shift real typecol:1 weights type:1 type:2 degree:1 degree:2 random:1 \
  2>&1 | grep -v Warning | tee ext/runs/logs/r3-loop.log
rc=$?; echo "EXIT $rc" >> ext/runs/logs/r3-loop.log; exit $rc
