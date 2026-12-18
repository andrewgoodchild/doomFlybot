"""Port check on a rewired graph: gain matching and decision rate on this device. No game, no real wiring."""
import sys, time, json
import numpy as np, torch
from flybrain.model.core import load_subgraph
from flybrain.train.bc import DEFAULT_GEOMETRY, DEFAULT_NEURONS, Student
from flybrain.env.level import N_ACTIONS
path, device = sys.argv[1], sys.argv[2]
t0 = time.time()
st = Student(load_subgraph(path), DEFAULT_GEOMETRY, DEFAULT_NEURONS, "per_edge", "dn_vpn", device, n_actions=N_ACTIONS, head="mlp")
print(json.dumps({"graph": path, "device": device, "w0": st.w0, "readout_cells": int(st.nodes.numel()), "build_s": round(time.time() - t0, 1)}), flush=True)
rng = np.random.default_rng(0)
for B in (12, 24, 64):
    state = st.init_state(B)
    gray = rng.integers(0, 255, (B, 120, 160), dtype=np.uint8); rgb = rng.integers(0, 255, (B, 60, 80, 3), dtype=np.uint8)
    with torch.no_grad():
        for i in range(13):
            if i == 3:
                if device == "mps": torch.mps.synchronize()
                t = time.time()
            lg = st.decide(gray, rgb, state)
        lg.cpu()
    dt = (time.time() - t) / 10
    print(json.dumps({"batch": B, "s_per_decision": round(dt, 3), "env_decisions_per_s": round(B / dt, 1), "finite": bool(torch.isfinite(lg).all())}), flush=True)
