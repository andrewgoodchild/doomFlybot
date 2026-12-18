"""F0d: how many synapses from the eye's input cells to the cells that leave the brain. Self-contained:

    ext/venv/bin/python -I flybot/paths.py

Breadth-first from L1, L2 and L3 over the graph from build_graph.py, counting only connections of at least k
synapses, for k = 1, 5 and 20. A shortest path is a lower bound on how long a signal takes, not the route it uses.
Writes results/f0_paths.json.
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.feather as feather
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
G = ROOT / 'ext' / 'data' / 'graph'
MAX_HOPS = 12


def main():
    nodes = feather.read_table(G / 'nodes.feather')
    typ = np.array(nodes['type'].to_pylist(), dtype=object)
    sup = np.array(nodes['superclass'].to_pylist(), dtype=object)
    n = len(typ)
    e = np.load(G / 'edges.npz')
    src = np.isin(typ, ['L1', 'L2', 'L3'])
    t45 = np.array([bool(t) and t[:2] in ('T4', 'T5') for t in typ])
    groups = {'descending_neuron': sup == 'descending_neuron', 'visual_projection': sup == 'visual_projection',
              'T4_T5': t45, 'LPLC2': typ == 'LPLC2', 'LC4': typ == 'LC4', 'DNp01': typ == 'DNp01',
              'vnc_motor': sup == 'vnc_motor', 'all': np.ones(n, bool)}
    report = {'sources': int(src.sum()), 'max_hops': MAX_HOPS, 'by_min_synapses': {}}
    for k in (1, 5, 20):
        m = e['weight'] >= k
        A = sp.csr_matrix((np.ones(m.sum(), np.float32), (e['post'][m], e['pre'][m])), shape=(n, n))
        dist = np.full(n, -1); dist[src] = 0
        front = src.astype(np.float32)
        for hop in range(1, MAX_HOPS + 1):
            new = (A @ front > 0) & (dist < 0)
            if not new.any():
                break
            dist[new] = hop
            front = new.astype(np.float32)
        rows = {}
        for name, g in groups.items():
            d = dist[g]; r = d[d >= 0]
            rows[name] = {'cells': int(g.sum()), 'reached': int(len(r)),
                          'hops': {str(h): int((r == h).sum()) for h in range(0, MAX_HOPS + 1) if (r == h).any()},
                          'median': float(np.median(r)) if len(r) else None,
                          'p90': float(np.quantile(r, 0.9)) if len(r) else None}
        report['by_min_synapses'][str(k)] = {'connections': int(m.sum()), 'groups': rows}
        print(k, {g: (rows[g]['median'], rows[g]['p90'], rows[g]['reached']) for g in rows}, flush=True)
    (ROOT / 'results' / 'f0_paths.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
