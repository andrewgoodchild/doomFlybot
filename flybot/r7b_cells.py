"""Stage R7b's cells: single olfactory channels on one antenna, with the side each enters by.

    ext/venv/bin/python -I flybot/r7b_cells.py

Self-contained, because it reads the downloaded annotation file (CLAUDE.md). As flybot/r7_cells.py: a sensory
neuron's side is its entry nerve's (rootSide); those without one are left out. Groups (docs/PREREG.md, stage R7b):
'food' the ORNs of DM1 and VA2, the two glomeruli needed for attraction to vinegar; 'cva' the ORNs of DA1, which
carry the pheromone cVA; 'both' the two together; 'fly' the ORNs of VA1v, another fly-odour channel, for
description. Writes ext/data/graph/r7b_cells.npz with indices into the graph's node list.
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
ok = np.isin(root, ['L', 'R']) & np.array([b in index for b in body]) & (cls == 'olfactory')
food, cva = np.isin(typ, ['ORN_DM1', 'ORN_VA2']), typ == 'ORN_DA1'
groups = {'food': food, 'cva': cva, 'both': food | cva, 'fly': typ == 'ORN_VA1v'}
out = {}
for name, m in groups.items():
    m = m & ok
    out[name] = np.array([index[b] for b in body[m]], np.int64)
    out[name + '_right'] = root[m] == 'R'
    print(name, int(m.sum()), 'right', int((root[m] == 'R').sum()), 'types', sorted(set(typ[m])))
np.savez(ROOT / 'ext/data/graph/r7b_cells.npz', **out)
