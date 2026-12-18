"""Stage R7's cells: the antenna's smell neurons and its wind-sensing neurons, with the side each enters by.

    ext/venv/bin/python -I flybot/r7_cells.py

Self-contained, because it reads the downloaded annotation file (CLAUDE.md). A sensory neuron's side is its entry
nerve's (the annotation's rootSide); those without one are left out. Groups: 'smell' is every olfactory receptor
neuron, 'co2' the ORN_V type alone, 'wind' Johnston's organ types C and E. Writes ext/data/graph/r7_cells.npz with
indices into the graph's node list.
"""
from pathlib import Path

import numpy as np
import pyarrow.feather as feather

ROOT = Path(__file__).resolve().parent.parent
ann = feather.read_table(ROOT / 'ext/data/malecns_v1/body-annotations-male-cns-v1.0-minconf-0.5.feather')
col = lambda name: np.array([x if x is not None else '' for x in ann[name].to_pylist()], dtype=object)
body, cls, typ, root = np.array(ann['bodyId'].to_pylist()), col('class'), col('type'), col('rootSide')
nodes = feather.read_table(ROOT / 'ext/data/graph/nodes.feather')
index = {b: i for i, b in enumerate(nodes['bodyId'].to_pylist())}
ok = np.isin(root, ['L', 'R']) & np.array([b in index for b in body])
starts = lambda *p: np.array([t.startswith(p) for t in typ])
groups = {'smell': cls == 'olfactory', 'co2': typ == 'ORN_V', 'wind': starts('JO-C', 'JO-E')}
out = {}
for name, m in groups.items():
    m = m & ok
    out[name] = np.array([index[b] for b in body[m]], np.int64)
    out[name + '_right'] = root[m] == 'R'
    print(name, int(m.sum()), 'right', int((root[m] == 'R').sum()), 'types', len(set(typ[m])))
np.savez(ROOT / 'ext/data/graph/r7_cells.npz', **out)
