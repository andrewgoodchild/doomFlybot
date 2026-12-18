"""Stage R5: do the haltere's sensory neurons drive the wing's steering motor neurons on their own side? (docs/PREREG.md)

    ext/venv/bin/python -m flybot.r5_halt --arms real weights signs degree:1 ... [--out results/r5_halt.json]

The eye is held at stage R's grey screen (the deep hand-over, the gain by stage P's rule, as in stage R). The haltere's
205 sensory neurons (ext/data/graph/r5_cells.npz, from flybot/r5_cells.py) are clamped too: at zero, or one side at a
level and the other at zero. The level is invented: a rate model has no wingbeat, and real halteres signal by timing.
For each motor neuron type with one cell a side the reading is

    D = (right - left with the right haltere driven) - (right - left with the left haltere driven)

positive when the cell on the driven haltere's side is the more active. A motor neuron's side is its cell body's.
Nothing is fitted.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from flybot.core import Core, Graph
from flybot.p_stage import HANDOVER, MOTION, clamp_table, handover, pick_gain

ROOT = Path(__file__).resolve().parent.parent
TYPES = HANDOVER + MOTION
PRIMARY = 'b1 MN'                                   # registered: haltere afferents excite the b1 motor neuron of their side
OTHERS = ['b2 MN', 'b3 MN', 'i1 MN', 'hg1 MN']      # other wing steering motor neurons, for description
LEVELS = (0.2, 0.5, 1.0)                            # the driven side's clamp; 0.5 is the registered one
REGISTERED = 0.5
STEPS, WINDOW = 100, 50
FLOOR = 1e-3


def run_arm(g, eye, table, cells, spec, device):
    name, _, seed = spec.partition(':')
    t0 = time.time()
    core = Core(*g.arm(name, int(seed or 0)), g.n, device)
    idx, col, typ = handover(g, eye, False, TYPES)
    col = np.where(np.isin(g.side[idx], ['L', 'R']), col, 721)
    grey = table[typ, 0, int(eye['lead']) - 1, col]                            # the grey screen before stage P's gratings start
    gain, gain_rows = pick_gain(core, torch.from_numpy(idx).to(device), torch.from_numpy(grey).to(device), device)
    conds = [('none', 0.0, 0.0)] + [(f'{s}_{lv}', lv * (s == 'right'), lv * (s == 'left')) for lv in LEVELS for s in ('right', 'left')]
    aff, right = cells['aff'], cells['aff_right']
    assert not np.isin(aff, idx).any()
    drive = np.stack([np.where(right, r, l) for _, r, l in conds], 1).astype(np.float32)        # [afferents, conditions]
    cv = torch.from_numpy(np.concatenate([np.repeat(grey[:, None], len(conds), 1), drive])).to(device)
    idx_t = torch.from_numpy(np.concatenate([idx, aff])).to(device)
    r = torch.zeros(g.n, len(conds), device=device); acc = torch.zeros_like(r)
    for t in range(STEPS):
        r = core.step(r, gain, idx_t, cv)
        if t >= STEPS - WINDOW:
            acc += r / WINDOW
    drift = float((r - acc).abs().mean())
    motor = np.nonzero(np.isin(g.superclass, ['vnc_motor', 'cb_motor']))[0]
    rate = acc[torch.from_numpy(motor).to(device)].cpu().numpy()               # [motor neurons, conditions]
    row = {m: k for k, m in enumerate(motor)}
    ci = {c[0]: k for k, c in enumerate(conds)}

    def pair(ct):
        i = np.nonzero(g.type == ct)[0]
        rr, ll = i[g.side[i] == 'R'], i[g.side[i] == 'L']
        return (row[int(rr[0])], row[int(ll[0])]) if len(rr) == 1 and len(ll) == 1 and rr[0] in row and ll[0] in row else None

    def reading(ct, lv):
        rc, lc = pair(ct)
        s = rate[rc] - rate[lc]
        return float(s[ci[f'right_{lv}']] - s[ci[f'left_{lv}']])

    def detail(ct):
        rc, lc = pair(ct)
        return {'D': {str(lv): reading(ct, lv) for lv in LEVELS},
                'rate_right_cell': {c: float(rate[rc, k]) for c, k in ci.items()},
                'rate_left_cell': {c: float(rate[lc, k]) for c, k in ci.items()}}

    out = {'arm': spec, 'gain': gain, 'gain_search': gain_rows, 'afferents': int(len(aff)), 'drift_at_end': drift,
           'primary': detail(PRIMARY), 'others': {ct: detail(ct) for ct in OTHERS}}
    d = out['primary']['D'][str(REGISTERED)]
    out['passes'] = bool(d > FLOOR)
    types = sorted({t for t in g.type[motor] if t and pair(t)})                # every motor type with one cell a side
    alld = np.array([reading(t, REGISTERED) for t in types])
    out['all_motor_pairs'] = {'pairs': len(types), 'D_over_floor': int((alld > FLOOR).sum()),
                              'D_under_minus_floor': int((alld < -FLOOR).sum()), 'mean_abs_D': float(np.abs(alld).mean())}
    out['seconds'] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', default='results/r5_halt.json')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = os.environ.get('FLYBOT_DEVICE') or ('mps' if torch.backends.mps.is_available() else 'cpu')
    g = Graph()
    eye = np.load(ROOT / 'ext/runs/p/eye_fx.npz')
    scale = float(np.quantile(np.concatenate([np.maximum(eye[f'act_{ct}'].astype(np.float32), 0).ravel()[::97]
                                              for ct in HANDOVER]), 0.999))
    table = clamp_table(eye, scale, TYPES)
    cells = np.load(ROOT / 'ext/data/graph/r5_cells.npz')
    out = ROOT / a.out
    report = json.loads(out.read_text()) if out.exists() else {'primary': PRIMARY, 'others': OTHERS, 'levels': LEVELS,
                                                               'registered_level': REGISTERED, 'floor': FLOOR, 'arms': []}
    for spec in a.arms:
        with torch.no_grad():
            row = run_arm(g, eye, table, cells, spec, device)
        row['device'], row['load'] = device, os.getloadavg()
        report['arms'] = [r for r in report['arms'] if r['arm'] != spec] + [row]
        print(spec, 'gain', row['gain'], PRIMARY, [round(v, 4) for v in row['primary']['D'].values()],
              'others', [round(row['others'][c]['D'][str(REGISTERED)], 4) for c in OTHERS], 'passes', row['passes'],
              f"{row['seconds']:.0f}s", flush=True)
        out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
