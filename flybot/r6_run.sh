#!/usr/bin/env bash
# Stage R6, all arms. Started from a shell (it plays the game): nohup bash flybot/r6_run.sh &
cd "$(dirname "$0")/.."
mkdir -p ext/runs/logs
export FLYVIS_ROOT_DIR=ext/cache/flyvis FLYBOT_THREADS=4
set -o pipefail
nice -n 10 ext/venv_flyvis/bin/python -X faulthandler -m flybot.r6_loop --arms shift real typecol:1 weights type:1 degree:1 random:1 \
  2>&1 | grep --line-buffered -v Warning | tee ext/runs/logs/r6-loop.log
rc=$?; echo "EXIT $rc" >> ext/runs/logs/r6-loop.log; exit $rc
