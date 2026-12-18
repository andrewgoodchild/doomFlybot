#!/usr/bin/env bash
# Stage R8: the real graph against five random graphs in stage R6's loop.
# Step 1 gives random graphs 2 to 5 a spread (stage R4's open-loop run); step 2 is R6's loop.
cd "$(dirname "$0")/.."
mkdir -p ext/runs/logs
export FLYVIS_ROOT_DIR=ext/cache/flyvis FLYBOT_THREADS=4
set -o pipefail
LOG=ext/runs/logs/r8-random.log
nice -n 10 ext/venv_flyvis/bin/python -X faulthandler -m flybot.r4_track --arms random:2 random:3 random:4 random:5 \
  --out results/r8_spread.json --runs ext/runs/r8/spread 2>&1 | grep --line-buffered -v Warning | tee $LOG
rc=$?; [ $rc -eq 0 ] || { echo "EXIT $rc" >> $LOG; exit $rc; }
nice -n 10 ext/venv_flyvis/bin/python -X faulthandler -m flybot.r6_loop --arms shift real random:1 random:2 random:3 \
  random:4 random:5 --spread results/r8_spread.json --out results/r8_loop.json --runs ext/runs/r8 2>&1 | grep --line-buffered -v Warning | tee -a $LOG
rc=$?; echo "EXIT $rc" >> $LOG; exit $rc
