#!/usr/bin/env bash
# The three registered graphs, one after another. Started from a shell: nohup bash flybot/doomxfly/run_all.sh &
cd "$(dirname "$0")/../.."
X="${DOOMXFLY_DIR:-$(cd "$(dirname "$0")/../.." && pwd)/ext/doomxfly}"   # the DOOM-x-Fly checkout, its env.sh and outputs
S=ext/runs/logs/dxf-run-status.log
for a in real:$X/out/graph/subgraph_v5.npz n1:$X/out/nulls/null_N1_0.npz n2a:$X/out/nulls/null_N2a_0.npz; do
  bash flybot/doomxfly/run_graph.sh "${a%%:*}" "${a#*:}" >> "ext/runs/logs/dxf-run-${a%%:*}.log" 2>&1 || echo "FAILED ${a%%:*}" >> $S
done
echo ALLDONE >> $S
