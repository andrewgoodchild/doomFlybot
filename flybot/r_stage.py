"""Stage R: a turning reflex with no trained readout (docs/PREREG.md, stage R).

    ext/venv/bin/python -m flybot.r_stage --arms real weights signs degree:1 ... [--out results/r_stage.json]

Stage P's gratings (ext/runs/p/eye_fx.npz, already computed by flyvis) are given to the two eyes separately. A scene
turning to the fly's right moves front-to-back over the right eye and back-to-front over the left. The deep hand-over
and the gain rule are stage P's. For each steering cell type with one cell a side the reading is

    D = (right - left under a right turn of the scene) - (right - left under a left turn)

in units of rate, positive when the cell on the side the scene moves toward is the more active, as recorded in the fly.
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
STEER = ['DNp15', 'DNa02', 'DNa01']                 # registered: more active on the side the fly turns toward
CHECK = ['HSN', 'HSE', 'HSS']                       # one step from the eye: excited by front-to-back motion
CONDS = {'turn_right': ('grating_back', 'grating_front'), 'turn_left': ('grating_front', 'grating_back'),   # (right eye, left eye)
         'expand': ('grating_back', 'grating_back'), 'contract': ('grating_front', 'grating_front')}
FLOOR = 1e-3                                        # a D smaller than this in size counts as no response


def run_arm(g, eye, table, spec, device):
    name, _, seed = spec.partition(':')
    t0 = time.time()
    pre, post, value = g.arm(name, int(seed or 0))
    moved = g.moved
    core = Core(pre, post, value, g.n, device)
    idx, col, typ = handover(g, eye, False, TYPES)
    col = np.where(np.isin(g.side[idx], ['L', 'R']), col, 721)                 # a cell on neither side gets the grey value
    left = g.side[idx] == 'L'
    idx_t = torch.from_numpy(idx).to(device)
    names = [str(x) for x in eye['names']]
    lead, steps = int(eye['lead']), table.shape[2]
    gain, gain_rows = pick_gain(core, idx_t, torch.from_numpy(table[typ, 0, lead - 1, col]).to(device), device)

    clip = {c: (names.index(r), names.index(l)) for c, (r, l) in CONDS.items()}
    cv = np.stack([np.where(left[:, None], table[typ, l, :, col], table[typ, r, :, col]) for r, l in clip.values()], 1)
    cv = torch.from_numpy(cv).to(device)                                       # [m, conditions, steps]
    dn = np.nonzero(g.superclass == 'descending_neuron')[0]
    dn_t = torch.from_numpy(dn).to(device)
    r = torch.zeros(g.n, len(CONDS), device=device)
    base = torch.zeros(len(dn), len(CONDS), device=device); acc = torch.zeros_like(base)
    watch = np.concatenate([np.nonzero(g.type == ct)[0] for ct in CHECK])
    watch_t = torch.from_numpy(watch).to(device)
    wbase = torch.zeros(len(watch), len(CONDS), device=device); wacc = torch.zeros_like(wbase)
    for t in range(steps):                          # windows as in stage P: 10 steps before the motion, then from 10 steps in
        r = core.step(r, gain, idx_t, cv[:, :, t])
        if lead - 10 <= t < lead:
            base += r[dn_t] / 10; wbase += r[watch_t] / 10
        if t >= lead + 10:
            acc += r[dn_t] / (steps - lead - 10); wacc += r[watch_t] / (steps - lead - 10)
    resp = dict(zip(dn.tolist() + watch.tolist(), torch.cat([acc - base, wacc - wbase]).cpu().numpy()))   # cell -> [conditions]
    rest = dict(zip(dn.tolist() + watch.tolist(), torch.cat([base, wbase])[:, 0].cpu().numpy()))
    ci = {c: k for k, c in enumerate(CONDS)}

    def pair(ct):                                   # (right cell, left cell) or None
        i = np.nonzero(g.type == ct)[0]
        rr, ll = i[g.side[i] == 'R'], i[g.side[i] == 'L']
        return (int(rr[0]), int(ll[0])) if len(rr) == 1 and len(ll) == 1 else None

    def reading(ct):
        rc, lc = pair(ct)
        s = resp[rc] - resp[lc]                     # right minus left, per condition
        return {'D': float(s[ci['turn_right']] - s[ci['turn_left']]), 'E': float(s[ci['expand']] - s[ci['contract']]),
                'right_minus_left': {c: float(s[k]) for c, k in ci.items()},
                'response_right': {c: float(resp[rc][k]) for c, k in ci.items()},
                'response_left': {c: float(resp[lc][k]) for c, k in ci.items()},
                'rest_right': float(rest[rc]), 'rest_left': float(rest[lc])}

    out = {'arm': spec, 'gain': gain, 'gain_search': gain_rows, 'connections': int(len(value)),
           'share_of_receivers_moved': moved, 'clamped_cells': int(len(idx)),
           'steer': {ct: reading(ct) for ct in STEER}, 'check': {ct: reading(ct) for ct in CHECK}}
    d = np.array([out['steer'][ct]['D'] for ct in STEER])
    out['steer_right_sign'] = int((d > FLOOR).sum()); out['steer_wrong_sign'] = int((d < -FLOOR).sum())
    out['check_right_sign'] = int(sum(out['check'][ct]['D'] > FLOOR for ct in CHECK))
    out['passes'] = bool(out['check_right_sign'] == len(CHECK) and out['steer_right_sign'] >= 2 and out['steer_wrong_sign'] == 0)
    dn_types = sorted({t for t in g.type[dn] if t and pair(t) and all(c in resp for c in pair(t))})
    alld = np.array([reading(t)['D'] for t in dn_types])    # every descending type with one cell a side, for description
    out['all_descending_pairs'] = {'pairs': len(dn_types), 'D_over_floor': int((alld > FLOOR).sum()),
                                   'D_under_minus_floor': int((alld < -FLOOR).sum()), 'mean_abs_D': float(np.abs(alld).mean())}
    out['seconds'] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', default='results/r_stage.json')
    ap.add_argument('--eye', default='ext/runs/p/eye_fx.npz')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = os.environ.get('FLYBOT_DEVICE') or ('mps' if torch.backends.mps.is_available() else 'cpu')
    g = Graph()
    eye = np.load(ROOT / a.eye)
    scale = float(np.quantile(np.concatenate([np.maximum(eye[f'act_{ct}'].astype(np.float32), 0).ravel()[::97]
                                              for ct in HANDOVER]), 0.999))
    table = clamp_table(eye, scale, TYPES)
    out = ROOT / a.out
    report = json.loads(out.read_text()) if out.exists() else {'eye': a.eye, 'handover': TYPES, 'scale': scale, 'steer': STEER,
                                                               'floor': FLOOR, 'conditions': CONDS, 'arms': []}
    for spec in a.arms:
        with torch.no_grad():
            row = run_arm(g, eye, table, spec, device)
        row['device'], row['load'] = device, os.getloadavg()
        report['arms'] = [r for r in report['arms'] if r['arm'] != spec] + [row]
        print(spec, 'gain', row['gain'], 'HS', [round(row['check'][c]['D'], 4) for c in CHECK],
              'steer', [round(row['steer'][c]['D'], 4) for c in STEER], 'passes', row['passes'], f"{row['seconds']:.0f}s", flush=True)
        out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
