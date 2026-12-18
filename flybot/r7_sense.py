"""Stage R7: do smell or wind neurons on one antenna turn the steering neurons to that side? (docs/PREREG.md)

    ext/venv/bin/python -m flybot.r7_sense --arms real weights signs degree:1 ... [--out results/r7_sense.json]
    ext/venv/bin/python -m flybot.r7_sense --cells r7b_cells.npz --groups food cva both fly --out results/r7b_sense.json ...

As stage R5, with other senses and a reading in the brain. The eye is held at stage R's grey screen. The antenna's
sensory neurons (ext/data/graph/r7_cells.npz, from flybot/r7_cells.py) are clamped: all at zero, or one group on one
side at a level. The level is invented. For each descending type with one cell a side the reading is

    D = (right - left with the right antenna driven) - (right - left with the left antenna driven)

positive when the cell on the driven side is the more active. A descending neuron's side is its cell body's; DNa02
turns the fly to its own side. Nothing is fitted.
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
GROUPS = ('smell', 'co2', 'wind')
PRIMARY, OTHER = 'DNa02', 'DNa01'                   # the steering descending neurons
LEVELS = (0.2, 0.5, 1.0)
REGISTERED = 0.5
STEPS, WINDOW = 100, 50
FLOOR = 1e-3


def run_arm(g, eye, table, cells, spec, device):
    name, _, seed = spec.partition(':')
    t0 = time.time()
    core = Core(*g.arm(name, int(seed or 0)), g.n, device)
    idx, col, typ = handover(g, eye, False, TYPES)
    col = np.where(np.isin(g.side[idx], ['L', 'R']), col, 721)
    grey = table[typ, 0, int(eye['lead']) - 1, col]
    gain, gain_rows = pick_gain(core, torch.from_numpy(idx).to(device), torch.from_numpy(grey).to(device), device)
    aff = np.unique(np.concatenate([cells[k] for k in GROUPS]))               # co2 lies inside smell
    assert not np.isin(aff, idx).any()
    conds = ['none'] + [f'{k}_{s}_{lv}' for k in GROUPS for lv in LEVELS for s in ('right', 'left')]
    drive = np.zeros((len(aff), len(conds)), np.float32)
    for c, cond in enumerate(conds[1:], 1):
        k, s, lv = cond.split('_')
        on = cells[k][cells[k + '_right'] == (s == 'right')]
        drive[np.searchsorted(aff, on), c] = float(lv)
    cv = torch.from_numpy(np.concatenate([np.repeat(grey[:, None], len(conds), 1), drive])).to(device)
    idx_t = torch.from_numpy(np.concatenate([idx, aff])).to(device)
    r = torch.zeros(g.n, len(conds), device=device); acc = torch.zeros_like(r)
    for t in range(STEPS):
        r = core.step(r, gain, idx_t, cv)
        if t >= STEPS - WINDOW:
            acc += r / WINDOW
    drift = float((r - acc).abs().mean())
    dn = np.nonzero(g.superclass == 'descending_neuron')[0]
    rate = acc[torch.from_numpy(dn).to(device)].cpu().numpy()                  # [descending neurons, conditions]
    row = {int(m): k for k, m in enumerate(dn)}
    ci = {c: k for k, c in enumerate(conds)}
    pairs = {}
    for ct in sorted({t for t in g.type[dn] if t}):
        i = np.nonzero(g.type == ct)[0]
        rr, ll = i[g.side[i] == 'R'], i[g.side[i] == 'L']
        if len(rr) == 1 and len(ll) == 1 and int(rr[0]) in row and int(ll[0]) in row:
            pairs[ct] = (row[int(rr[0])], row[int(ll[0])])

    def reading(ct, k, lv):
        rc, lc = pairs[ct]
        s = rate[rc] - rate[lc]
        return float(s[ci[f'{k}_right_{lv}']] - s[ci[f'{k}_left_{lv}']])

    out = {'arm': spec, 'gain': gain, 'gain_search': gain_rows, 'afferents': {k: int(len(cells[k])) for k in GROUPS},
           'drift_at_end': drift, 'groups': {}}
    for k in GROUPS:
        alld = np.array([reading(ct, k, REGISTERED) for ct in pairs])
        out['groups'][k] = {
            ct: {'D': {str(lv): reading(ct, k, lv) for lv in LEVELS},
                 'rate_right_cell': {c: float(rate[pairs[ct][0], j]) for c, j in ci.items() if c == 'none' or c.startswith(k)},
                 'rate_left_cell': {c: float(rate[pairs[ct][1], j]) for c, j in ci.items() if c == 'none' or c.startswith(k)}}
            for ct in (PRIMARY, OTHER)}
        out['groups'][k]['all_descending_pairs'] = {'pairs': len(pairs), 'D_over_floor': int((alld > FLOOR).sum()),
                                                    'D_under_minus_floor': int((alld < -FLOOR).sum()),
                                                    'mean_abs_D': float(np.abs(alld).mean())}
    out['seconds'] = time.time() - t0
    return out


def main():
    global GROUPS
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', default='results/r7_sense.json')
    ap.add_argument('--cells', default='r7_cells.npz', help='in ext/data/graph (stage R7b: r7b_cells.npz)')
    ap.add_argument('--groups', nargs='+', default=list(GROUPS))
    a = ap.parse_args()
    GROUPS = tuple(a.groups)
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = os.environ.get('FLYBOT_DEVICE') or ('mps' if torch.backends.mps.is_available() else 'cpu')
    g = Graph()
    eye = np.load(ROOT / 'ext/runs/p/eye_fx.npz')
    scale = float(np.quantile(np.concatenate([np.maximum(eye[f'act_{ct}'].astype(np.float32), 0).ravel()[::97]
                                              for ct in HANDOVER]), 0.999))
    table = clamp_table(eye, scale, TYPES)
    cells = np.load(ROOT / 'ext/data/graph' / a.cells)
    out = ROOT / a.out
    report = json.loads(out.read_text()) if out.exists() else {'primary': PRIMARY, 'other': OTHER, 'groups': GROUPS,
                                                               'levels': LEVELS, 'registered_level': REGISTERED,
                                                               'floor': FLOOR, 'arms': []}
    for spec in a.arms:
        with torch.no_grad():
            row = run_arm(g, eye, table, cells, spec, device)
        row['device'], row['load'] = device, os.getloadavg()
        report['arms'] = [r for r in report['arms'] if r['arm'] != spec] + [row]
        print(spec, 'gain', row['gain'], {k: [round(row['groups'][k][ct]['D'][str(REGISTERED)], 5) for ct in (PRIMARY, OTHER)]
                                           for k in GROUPS}, f"{row['seconds']:.0f}s", flush=True)
        out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
