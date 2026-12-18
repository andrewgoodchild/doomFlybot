"""Stage R7c: near-side release, and odour-gated wind steering (docs/PREREG.md).

    ext/venv/bin/python -m flybot.r7c_sense --arms real weights signs degree:1 ... [--out results/r7c_sense.json]

As stage R7b, with two changes, each applied by one rule to every graph alike.

Test A, near-side release. In the fly, an olfactory receptor neuron (ORN) releases about 40 % more transmitter from
its branch on its own side of the brain than from the branch that crosses (Gaudry and others 2013). Here every
connection from an ORN (stage R7's 'smell' cells, side by entry nerve) onto a receiver whose side is the ORN's own
has its value multiplied by RELEASE. The reading is R7's D on DNa02 for the 'food' and 'both' groups.

Test B, odour-gated wind steering. Flies turn upwind when they smell food. Wind neurons (Johnston's organ C and E)
on one side are driven at the registered level, with and without the food ORNs on both sides at the same level.
D_wind = (right - left with right wind) - (right - left with left wind), on DNa02; the gating is
G = |D_wind with odour| - |D_wind without|. Test B runs with the release rule off, as in R7.

The eye is held at stage R's grey screen; the gain is picked by stage R's rule on each graph with the release rule
on (test A) or off (test B). Nothing is fitted.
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
PRIMARY, OTHER = 'DNa02', 'DNa01'
RELEASE = 1.4
LEVELS = (0.2, 0.5, 1.0)
REGISTERED = 0.5
STEPS, WINDOW = 100, 50
FLOOR = 1e-3
A_GROUPS = ('food', 'both', 'cva', 'smell')       # food and both registered; cva and smell (every ORN) description


def load_cells():
    a, b = np.load(ROOT / 'ext/data/graph/r7_cells.npz'), np.load(ROOT / 'ext/data/graph/r7b_cells.npz')
    return {**{k: a[k] for k in a.files}, **{k: b[k] for k in b.files}}


def release(g, cells, pre, post, value):
    """Every ORN connection onto a receiver on the ORN's own side, times RELEASE."""
    orn_side = np.full(g.n, '', dtype=object)
    orn_side[cells['smell']] = np.where(cells['smell_right'], 'R', 'L')
    near = (orn_side[pre] != '') & (orn_side[pre] == g.side[post])
    value = value.copy()
    value[near] *= RELEASE
    return value, int(near.sum())


def simulate(g, eye, table, core, aff, conds, device):
    idx, col, typ = handover(g, eye, False, TYPES)
    col = np.where(np.isin(g.side[idx], ['L', 'R']), col, 721)
    grey = table[typ, 0, int(eye['lead']) - 1, col]
    gain, gain_rows = pick_gain(core, torch.from_numpy(idx).to(device), torch.from_numpy(grey).to(device), device)
    assert not np.isin(aff, idx).any()
    drive = np.zeros((len(aff), len(conds)), np.float32)
    for c, on in enumerate(conds.values()):
        for cells, lv in on:
            drive[np.searchsorted(aff, cells), c] = lv
    cv = torch.from_numpy(np.concatenate([np.repeat(grey[:, None], len(conds), 1), drive])).to(device)
    idx_t = torch.from_numpy(np.concatenate([idx, aff])).to(device)
    r = torch.zeros(g.n, len(conds), device=device); acc = torch.zeros_like(r)
    for t in range(STEPS):
        r = core.step(r, gain, idx_t, cv)
        if t >= STEPS - WINDOW:
            acc += r / WINDOW
    dn = np.nonzero(g.superclass == 'descending_neuron')[0]
    rate = acc[torch.from_numpy(dn).to(device)].cpu().numpy()
    row = {int(m): k for k, m in enumerate(dn)}
    pairs = {}
    for ct in sorted({t for t in g.type[dn] if t}):
        i = np.nonzero(g.type == ct)[0]
        rr, ll = i[g.side[i] == 'R'], i[g.side[i] == 'L']
        if len(rr) == 1 and len(ll) == 1 and int(rr[0]) in row and int(ll[0]) in row:
            pairs[ct] = (row[int(rr[0])], row[int(ll[0])])
    ci = {c: k for k, c in enumerate(conds)}
    diff = lambda ct, c: float(rate[pairs[ct][0], ci[c]] - rate[pairs[ct][1], ci[c]])
    return gain, gain_rows, pairs, diff


def run_arm(g, eye, table, cells, spec, device):
    name, _, seed = spec.partition(':')
    t0 = time.time()
    pre, post, value = g.arm(name, int(seed or 0))
    side = lambda k, right: cells[k][cells[k + '_right'] == right]
    aff = np.unique(np.concatenate([cells['smell'], cells['wind']]))
    out = {'arm': spec}

    # Test A: release rule on.
    value_a, n_near = release(g, cells, pre, post, value)
    core = Core(pre, post, value_a, g.n, device)
    conds = {'none': []}
    for k in A_GROUPS:
        for lv in LEVELS:
            for s in ('right', 'left'):
                conds[f'{k}_{s}_{lv}'] = [(side(k, s == 'right'), lv)]
    gain, rows, pairs, diff = simulate(g, eye, table, core, aff, conds, device)
    D = lambda ct, k, lv: diff(ct, f'{k}_right_{lv}') - diff(ct, f'{k}_left_{lv}')
    out['A'] = {'gain': gain, 'gain_search': rows, 'near_connections': n_near, 'groups': {}}
    for k in A_GROUPS:
        alld = np.array([D(ct, k, REGISTERED) for ct in pairs])
        out['A']['groups'][k] = {ct: {str(lv): D(ct, k, lv) for lv in LEVELS} for ct in (PRIMARY, OTHER)}
        out['A']['groups'][k]['all_descending_pairs'] = {'pairs': len(pairs), 'D_over_floor': int((alld > FLOOR).sum()),
                                                         'D_under_minus_floor': int((alld < -FLOOR).sum())}
    del core

    # Test B: release rule off, wind on one side with and without food on both sides.
    core = Core(pre, post, value, g.n, device)
    food = cells['food']
    conds = {'none': [], 'odour': [(food, REGISTERED)]}
    for s in ('right', 'left'):
        w = side('wind', s == 'right')
        conds[f'wind_{s}'] = [(w, REGISTERED)]
        conds[f'wind_{s}_odour'] = [(w, REGISTERED), (food, REGISTERED)]
    gain, rows, pairs, diff = simulate(g, eye, table, core, aff, conds, device)
    out['B'] = {'gain': gain, 'gain_search': rows}
    for ct in (PRIMARY, OTHER):
        without = diff(ct, 'wind_right') - diff(ct, 'wind_left')
        with_ = diff(ct, 'wind_right_odour') - diff(ct, 'wind_left_odour')
        out['B'][ct] = {'D_wind': without, 'D_wind_odour': with_, 'G': abs(with_) - abs(without),
                        'odour_alone': diff(ct, 'odour') - diff(ct, 'none')}
    alls = [abs(diff(ct, 'wind_right_odour') - diff(ct, 'wind_left_odour'))
            - abs(diff(ct, 'wind_right') - diff(ct, 'wind_left')) for ct in pairs]
    out['B']['all_descending_pairs'] = {'pairs': len(pairs), 'G_over_floor': int((np.array(alls) > FLOOR).sum()),
                                        'G_under_minus_floor': int((np.array(alls) < -FLOOR).sum())}
    out['seconds'] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', default='results/r7c_sense.json')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = os.environ.get('FLYBOT_DEVICE') or ('mps' if torch.backends.mps.is_available() else 'cpu')
    g = Graph()
    eye = np.load(ROOT / 'ext/runs/p/eye_fx.npz')
    scale = float(np.quantile(np.concatenate([np.maximum(eye[f'act_{ct}'].astype(np.float32), 0).ravel()[::97]
                                              for ct in HANDOVER]), 0.999))
    table = clamp_table(eye, scale, TYPES)
    cells = load_cells()
    out = ROOT / a.out
    report = json.loads(out.read_text()) if out.exists() else {'primary': PRIMARY, 'other': OTHER, 'release': RELEASE,
                                                               'levels': LEVELS, 'registered_level': REGISTERED,
                                                               'floor': FLOOR, 'arms': []}
    for spec in a.arms:
        with torch.no_grad():
            row = run_arm(g, eye, table, cells, spec, device)
        row['device'], row['load'] = device, os.getloadavg()
        report['arms'] = [r for r in report['arms'] if r['arm'] != spec] + [row]
        print(spec, 'A', {k: round(row['A']['groups'][k][PRIMARY][str(REGISTERED)], 5) for k in A_GROUPS},
              'B', {k: round(v, 5) for k, v in row['B'][PRIMARY].items()}, f"{row['seconds']:.0f}s", flush=True)
        out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
