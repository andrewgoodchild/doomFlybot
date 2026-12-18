"""Check of the 'eye' readout (no graph): on 40 navigator frames the features must be finite, vary, and equal the
eye's own drive at the sampled cells. No agent is trained or played."""
import sys, json, time
import numpy as np, torch
from flybrain.model.core import load_subgraph
from flybrain.train.bc import DEFAULT_GEOMETRY, DEFAULT_NEURONS, Student
from flybrain.env.level import N_ACTIONS
graph, demo, device = sys.argv[1:4]
st = Student(load_subgraph(graph), DEFAULT_GEOMETRY, DEFAULT_NEURONS, "per_edge", "eye", device, n_actions=N_ACTIONS, head="mlp")
z = np.load(demo); gray, rgb = z["gray"][:40], z["rgb"][:40]
state = st.init_state(1); F = []; t0 = time.time()
with torch.no_grad():
    for i in range(40):
        xc = st.frontend(gray[i:i + 1], rgb[i:i + 1], state)
        f = st.core_step(state, xc, False)
        assert torch.allclose(f[:, :st.nodes.numel()], xc.mean(0)[:, st.nodes])
        F.append(f.cpu().numpy()[0])
        lg = st.decide(gray[i:i + 1], rgb[i:i + 1], st.init_state(1))
F = np.array(F); n = st.nodes.numel()
print(json.dumps({"cells": int(n), "clamped": int(xc.shape[2]), "dim": int(F.shape[1]), "finite": bool(np.isfinite(F).all()),
                  "logits_finite": bool(torch.isfinite(lg).all()), "mean_rate": float(F[:, :n].mean()),
                  "share_of_cells_that_vary": float((F[:, :n].std(0) > 1e-4).mean()), "s_per_decision": (time.time() - t0) / 80}))
