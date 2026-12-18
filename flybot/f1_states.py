"""F1: run each graph on the Doom segments and keep the readout cells' rates (docs/PREREG.md, F1).

    ext/venv/bin/python -m flybot.f1_states --mapping stretch --arms real weights signs degree:1 ...
    ext/venv/bin/python -m flybot.f1_states --eye ext/runs/f1/eye_smoke.npz --arms degree:99 --tag smoke

flyvis's activity for the hand-over cell types (ext/runs/f1/eye_<mapping>.npz, from flybot/f1_eye.py) is clamped onto
the matching MaleCNS cells by side and eye column, two steps of the core a frame. 'eyeshuffle' is the real wiring with
the eye's columns permuted. Writes ext/runs/f1/states_<mapping>_<arm>.npy [segments, frames, readout cells] float16
and results/f1_states_<mapping>.json.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from flybot.core import Core, Graph
from flybot.p_stage import HANDOVER, MOTION, handover, pick_gain

ROOT = Path(__file__).resolve().parent.parent
TYPES = HANDOVER + MOTION
STEPS_PER_FRAME = 2
BATCH = 16


def readout_cells(g, clamped):
    keep = np.isin(g.superclass, ['descending_neuron', 'visual_projection'])
    keep[clamped] = False
    return np.nonzero(keep)[0]


def run_arm(g, eye, spec, device, scale, out_path):
    name, _, seed = spec.partition(':')
    t0 = time.time()
    pre, post, value = g.arm('real' if name == 'eyeshuffle' else name, int(seed or 0))
    moved = g.moved
    core = Core(pre, post, value, g.n, device)
    idx, col, typ = handover(g, eye, False, TYPES)
    if name == 'eyeshuffle':                        # one permutation of the 721 columns, for every type and both eyes
        perm = np.r_[np.random.default_rng(int(seed or 0)).permutation(721), 721]
        col = perm[col]
    left = g.side[idx] == 'L'
    col = np.where(np.isin(g.side[idx], ['L', 'R']), col, 721)             # a cell on neither side gets the grey value
    idx_t = torch.from_numpy(idx).to(device)

    def clamp(arr):                                 # [..., 721] -> the same with a 722nd column, the mean
        a = np.clip(np.maximum(arr.astype(np.float32), 0) / scale, 0, 1)
        return np.concatenate([a, a.mean(-1, keepdims=True)], -1)

    grey = np.stack([clamp(eye[f'grey_{ct}']) for ct in TYPES])           # [types, 722]
    gain, gain_rows = pick_gain(core, idx_t, torch.from_numpy(grey[typ, col]).to(device), device)
    read = readout_cells(g, idx)
    read_t = torch.from_numpy(read).to(device)
    n_seg, frames = eye['targets'].shape[:2]
    states = np.lib.format.open_memmap(out_path, 'w+', np.float16, (n_seg, frames, len(read)))
    for s0 in range(0, n_seg, BATCH):
        ss = slice(s0, min(s0 + BATCH, n_seg))
        tab = np.stack([np.stack([clamp(eye[f'act_{ct}_{e}'][ss]) for e in 'RL']) for ct in TYPES])  # [types, 2, B, T, 722]
        cv = torch.from_numpy(tab[typ, left.astype(int), :, :, col]).to(device)                      # [m, B, T]
        r = torch.zeros(g.n, cv.shape[1], device=device)
        for t in range(frames):
            for _ in range(STEPS_PER_FRAME):
                r = core.step(r, gain, idx_t, cv[:, :, t])
            states[ss, t] = r[read_t].T.cpu().numpy().astype(np.float16)
    states.flush()
    x = np.asarray(states[:, 30:], np.float32)
    return {'arm': spec, 'gain': gain, 'gain_search': gain_rows, 'connections': int(len(value)),
            'share_of_receivers_moved': moved, 'clamped_cells': int(len(idx)),
            'clamped_not_covered': int((col == 721).sum()), 'readout_cells': int(len(read)),
            'mean_rate': float(x.mean()), 'share_of_cells_that_vary': float((x.std((0, 1)) > 1e-3).mean()),
            'seconds': time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--mapping', default='stretch')
    ap.add_argument('--eye')
    ap.add_argument('--tag')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    tag = a.tag or a.mapping
    g = Graph()
    eye = np.load(ROOT / (a.eye or f'ext/runs/f1/eye_{a.mapping}.npz'))
    scale = float(np.quantile(np.concatenate([np.maximum(eye[f'act_{ct}_{e}'].astype(np.float32), 0).ravel()[::97]
                                              for ct in HANDOVER for e in 'RL']), 0.999))
    out = ROOT / 'results' / f'f1_states_{tag}.json'
    report = json.loads(out.read_text()) if out.exists() else {'eye': str(a.eye or a.mapping), 'scale': scale,
                                                               'device': device, 'arms': []}
    for spec in a.arms:
        with torch.no_grad():
            row = run_arm(g, eye, spec, device, scale,
                          ROOT / 'ext' / 'runs' / 'f1' / f"states_{tag}_{spec.replace(':', '')}.npy")
        row['load'] = os.getloadavg()
        report['arms'] = [r for r in report['arms'] if r['arm'] != spec] + [row]
        print(spec, 'gain', row['gain'], 'mean rate', round(row['mean_rate'], 4), 'varying',
              round(row['share_of_cells_that_vary'], 3), f"{row['seconds']:.0f}s", flush=True)
        out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
