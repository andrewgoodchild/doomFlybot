#!/usr/bin/env bash
# Stage X2: a random graph (the author's N4) and no graph at all. Started from a shell: nohup bash flybot/doomxfly/run_more.sh &
cd "$(dirname "$0")/../.."
X="${DOOMXFLY_DIR:-$(cd "$(dirname "$0")/../.." && pwd)/ext/doomxfly}"   # the DOOM-x-Fly checkout, its env.sh and outputs
S=ext/runs/logs/dxf-more-status.log
for a in n4:$X/out/nulls/null_N4_0.npz:dn_vpn eye:$X/out/graph/subgraph_v5.npz:eye; do
  IFS=: read -r tag graph ro <<< "$a"
  bash flybot/doomxfly/run_graph.sh "$tag" "$graph" "$ro" >> "ext/runs/logs/dxf-run-$tag.log" 2>&1 || echo "FAILED $tag" >> $S
done
echo ALLDONE >> $S
