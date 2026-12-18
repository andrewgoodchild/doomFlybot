"""Stage SP: stages R and R7b again, in a spiking model of the connectome (docs/PREREG.md, stage SP).

    ext/venv/bin/python -m flybot.sp_stage --arms real weights signs degree:1 ... [--out results/sp_stage.json]

The rate model is replaced by flybot/spike.py (leaky integrate-and-fire, the published constants of Shiu and others
2024, raw synapse counts). Everything else is kept from the stages it repeats:

- warm-up: 50 steps (0.5 s) of grey with nothing driven, so the network settles first.
- eye: stage R's hand-over (12 types and the 8 motion types, ext/runs/p/eye_fx.npz), 250 steps of 10 ms, the motion
  or smell starting at step `lead`; each clamped cell fires as a Poisson process at its clamp value times 200 Hz.
- conditions, in one batch: grey (eye at grey, no smell); turn_right and turn_left (stage R's gratings, each eye its
  own clip); food_right, food_left, both_right, both_left (eye at grey; R7b's ORNs on one side at 0.5 from `lead`).
  Every ORN not driven is clamped at 0, as in R7b.
- reading: a cell's response is its rate from 10 steps after `lead` to the end minus its rate in the 10 steps before,
  in Hz, averaged over trials. For a type with one cell a side, D = (right - left in the right condition) -
  (right - left in the left condition), positive when the cell on the side the scene turns toward, or the smell is
  on, is the more active. Its standard error over trials is reported beside it.

Nothing is fitted, and no constant is chosen per graph.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from flybot.core import Graph
from flybot.p_stage import HANDOVER, MOTION, clamp_table, handover
from flybot.spike import Spiking

ROOT = Path(__file__).resolve().parent.parent
TYPES = HANDOVER + MOTION
STEER = ['DNp15', 'DNa02', 'DNa01']
CHECK = ['HSN', 'HSE', 'HSS']
CONDS = ['grey', 'turn_right', 'turn_left', 'food_right', 'food_left', 'both_right', 'both_left']
SMELL_LEVEL = 0.5
TRIALS = 8
WARM = 50                                           # steps of grey, nothing driven, before stage R's clips
FLOOR = 1.0                                         # Hz


class Rates:
    """Clamp values per 10 ms step: [eye cells + ORNs, conditions]. WARM steps of grey with nothing driven come
    first, so the network settles before stage R's clips start; `lead` counts from the start of the run."""
    def __init__(self, eye_vals, grey, orn_drive, lead):
        self.eye_vals, self.grey, self.orn_drive, self.lead = eye_vals, grey, orn_drive, lead
        self.steps = WARM + eye_vals.shape[2]

    def __call__(self, k):
        if k < WARM:
            return torch.from_numpy(np.concatenate([np.repeat(self.grey[:, None], len(CONDS), 1),
                                                    np.zeros_like(self.orn_drive)]).astype(np.float32))
        e = self.eye_vals[:, :, k - WARM]                                # [m_eye, 2] for the two turns
        eye = np.concatenate([self.grey[:, None], e, np.repeat(self.grey[:, None], 4, 1)], 1)
        orn = self.orn_drive if k >= self.lead else np.zeros_like(self.orn_drive)
        return torch.from_numpy(np.concatenate([eye, orn]).astype(np.float32))


def run_arm(g, eye, table, cells, spec, device, seed):
    name, _, s = spec.partition(':')
    t0 = time.time()
    pre, post, value = g.arm(name, int(s or 0), normalise=False)
    net = Spiking(pre, post, value, g.n, device)
    idx, col, typ = handover(g, eye, False, TYPES)
    col = np.where(np.isin(g.side[idx], ['L', 'R']), col, 721)
    left = g.side[idx] == 'L'
    names = [str(x) for x in eye['names']]
    lead = int(eye['lead']) + WARM                    # the step the motion or smell starts, counted from the run's start
    back, front = names.index('grating_back'), names.index('grating_front')
    grey = table[typ, 0, lead - WARM - 1, col]
    turns = [(back, front), (front, back)]           # stage R's (right eye clip, left eye clip) for each turn
    eye_vals = np.stack([np.where(left[:, None], table[typ, l, :, col], table[typ, r, :, col]) for r, l in turns], 1)
    orns = cells['smell']
    assert not np.isin(orns, idx).any()
    orn_drive = np.zeros((len(orns), len(CONDS)), np.float32)
    for c, cond in enumerate(CONDS):
        if cond.startswith(('food_', 'both_')):
            k, sd = cond.split('_')
            on = cells[k][cells[k + '_right'] == (sd == 'right')]
            orn_drive[np.searchsorted(orns, on), c] = SMELL_LEVEL
    rates = Rates(eye_vals, grey, orn_drive, lead)

    dn = np.nonzero(g.superclass == 'descending_neuron')[0]
    hs = np.concatenate([np.nonzero(g.type == ct)[0] for ct in CHECK])
    watch = np.concatenate([dn, hs])
    with torch.no_grad():
        counts, activity = net.run(np.concatenate([idx, orns]), rates, 10.0, watch, TRIALS, seed=seed, free_watch=True)
    counts = counts.cpu().numpy() * 100.0                                    # spikes per 10 ms step -> Hz
    base = counts[:, :, lead - 10:lead].mean(2)
    resp = (counts[:, :, lead + 10:].mean(2) - base).reshape(len(watch), len(CONDS), TRIALS)    # [cells, conds, trials]
    row = {int(c): k for k, c in enumerate(watch)}
    ci = {c: k for k, c in enumerate(CONDS)}

    def pair(ct):
        i = np.nonzero(g.type == ct)[0]
        rr, ll = i[g.side[i] == 'R'], i[g.side[i] == 'L']
        if len(rr) == 1 and len(ll) == 1 and int(rr[0]) in row and int(ll[0]) in row:
            return row[int(rr[0])], row[int(ll[0])]
        return None

    def reading(ct, right, left_):
        rc, lc = pair(ct)
        d = (resp[rc, ci[right]] - resp[lc, ci[right]]) - (resp[rc, ci[left_]] - resp[lc, ci[left_]])   # [trials]
        return {'D': float(d.mean()), 'se': float(d.std(ddof=1) / np.sqrt(TRIALS)),
                'rate_right_cell_grey': float(base[rc].mean()), 'rate_left_cell_grey': float(base[lc].mean())}

    tests = {'turn': ('turn_right', 'turn_left'), 'food': ('food_right', 'food_left'), 'both': ('both_right', 'both_left')}
    out = {'arm': spec, 'connections': int(len(value)), 'seconds': None,
           'activity_grey': {'mean_hz': float(np.mean([a[0] for a in activity[WARM:lead]])),
                             'share_over_100hz': float(np.mean([a[1] for a in activity[WARM:lead]]))},
           'activity_by_step': activity,
           'check': {ct: reading(ct, *tests['turn']) for ct in CHECK},
           'steer': {t: {ct: reading(ct, *tests[t]) for ct in STEER} for t in tests}}
    sig = lambda r: r['D'] > FLOOR and r['D'] > 2 * r['se']
    neg = lambda r: r['D'] < -FLOOR and r['D'] < -2 * r['se']
    st = out['steer']['turn']
    out['turn_check_right_sign'] = int(sum(sig(out['check'][c]) for c in CHECK))
    out['turn_steer_right_sign'] = int(sum(sig(st[c]) for c in STEER))
    out['turn_steer_wrong_sign'] = int(sum(neg(st[c]) for c in STEER))
    out['turn_passes'] = bool(out['turn_check_right_sign'] == 3 and out['turn_steer_right_sign'] >= 2
                              and out['turn_steer_wrong_sign'] == 0)
    dn_types = sorted({t for t in g.type[dn] if t and pair(t)})
    out['all_descending_pairs'] = {t: {'pairs': len(dn_types),
                                       'D_over_floor': int(sum(reading(c, *tests[t])['D'] > FLOOR for c in dn_types)),
                                       'D_under_minus_floor': int(sum(reading(c, *tests[t])['D'] < -FLOOR for c in dn_types))}
                                   for t in tests}
    out['seconds'] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', default='results/sp_stage.json')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = 'mps'
    g = Graph()
    eye = np.load(ROOT / 'ext/runs/p/eye_fx.npz')
    scale = float(np.quantile(np.concatenate([np.maximum(eye[f'act_{ct}'].astype(np.float32), 0).ravel()[::97]
                                              for ct in HANDOVER]), 0.999))
    table = clamp_table(eye, scale, TYPES)
    c7, c7b = np.load(ROOT / 'ext/data/graph/r7_cells.npz'), np.load(ROOT / 'ext/data/graph/r7b_cells.npz')
    cells = {**{k: c7[k] for k in c7.files}, **{k: c7b[k] for k in c7b.files}}
    cells['smell'] = np.sort(cells['smell'])
    out = ROOT / a.out
    report = json.loads(out.read_text()) if out.exists() else {'conditions': CONDS, 'trials': TRIALS, 'floor_hz': FLOOR,
                                                               'smell_level': SMELL_LEVEL, 'steer': STEER, 'check': CHECK,
                                                               'arms': []}
    for spec in a.arms:
        row = run_arm(g, eye, table, cells, spec, device, a.seed)
        row['device'], row['load'] = device, os.getloadavg()
        report['arms'] = [r for r in report['arms'] if r['arm'] != spec] + [row]
        print(spec, 'grey Hz', round(row['activity_grey']['mean_hz'], 2), 'over100', round(row['activity_grey']['share_over_100hz'], 4),
              'HS', [round(row['check'][c]['D'], 1) for c in CHECK],
              {t: [round(row['steer'][t][c]['D'], 1) for c in STEER] for t in row['steer']},
              'turn passes', row['turn_passes'], f"{row['seconds']:.0f}s", flush=True)
        out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
