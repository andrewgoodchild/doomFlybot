"""Stage R5's cells: the haltere's sensory neurons, with the side of the nerve each enters by.

    ext/venv/bin/python -I flybot/r5_cells.py

Self-contained, because it reads the downloaded annotation file (CLAUDE.md). The graph's own 'side' is the cell body's
side, which most sensory neurons lack; here a sensory neuron's side is its entry nerve's (the annotation's rootSide).
Writes ext/data/graph/r5_cells.npz with indices into the graph's node list.
"""
from pathlib import Path

import numpy as np
import pyarrow.feather as feather

ROOT = Path(__file__).resolve().parent.parent
ann = feather.read_table(ROOT / 'ext/data/malecns_v1/body-annotations-male-cns-v1.0-minconf-0.5.feather')
col = lambda name: np.array(ann[name].to_pylist(), dtype=object)
body, sub, root = col('bodyId'), col('subclass'), col('rootSide')
nodes = feather.read_table(ROOT / 'ext/data/graph/nodes.feather')
index = {b: i for i, b in enumerate(nodes['bodyId'].to_pylist())}
aff = np.isin(root, ['L', 'R']) & (sub == 'haltere') & np.array([b in index for b in body])
np.savez(ROOT / 'ext/data/graph/r5_cells.npz', aff=np.array([index[b] for b in body[aff]], np.int64), aff_right=root[aff] == 'R')
print('haltere sensory neurons', int(aff.sum()), 'right', int((root[aff] == 'R').sum()))
