"""Port check: the same demonstration frames through the model on the CPU (the author's kernel) and on the Mac GPU
(the ported path), on a rewired graph. Prints how far the eye's output and the readout features differ."""
import os, sys, json
import numpy as np, torch
from flybrain.model.core import load_subgraph
from flybrain.train.bc import DEFAULT_GEOMETRY, DEFAULT_NEURONS, Student
from flybrain.env.level import N_ACTIONS
graph, demo, w0 = sys.argv[1], sys.argv[2], float(sys.argv[3])
z = np.load(demo, mmap_mode=None) if False else None
with np.load(demo) as f:
    ep = f["episode"]; n = 40
    rows = np.flatnonzero(ep == ep[0])[:n]
    gray, rgb = f["gray"][:rows[-1] + 1][rows], f["rgb"][:rows[-1] + 1][rows]
out = {}
for dev, backend in (("cpu", "spmm"), ("mps", "reference")):
    os.environ["FLYBRAIN_BACKEND"] = backend
    st = Student(load_subgraph(graph), DEFAULT_GEOMETRY, DEFAULT_NEURONS, "per_edge", "dn_vpn", dev, w0=w0, n_actions=N_ACTIONS, head="mlp")
    state = st.init_state(1); eye, feat = [], []
    with torch.no_grad():
        for t in range(n):
            xc = st.frontend(gray[t:t + 1], rgb[t:t + 1], state)
            eye.append(xc.float().cpu().numpy()); feat.append(st.core_step(state, xc, False).float().cpu().numpy())
    out[dev] = (np.stack(eye), np.stack(feat))
    e, f_ = out[dev]
    print(dev, "eye mean", float(e.mean()), "eye sd over time (mean)", float(e.std(0).mean()), "feat sd over time (median)", float(np.median(f_.std(0))), flush=True)
for name, i in (("eye", 0), ("features", 1)):
    a, b = out["cpu"][i], out["mps"][i]
    print(name, "max abs difference", float(np.abs(a - b).max()), "relative to cpu sd", float(np.abs(a - b).max() / (a.std() + 1e-12)),
          "correlation of change over time", float(np.corrcoef((a[1:] - a[:-1]).ravel(), (b[1:] - b[:-1]).ravel())[0, 1]))
