"""Stage R9a: PS321 (bIPS) and DNp15 under compound rotation + translation, open loop (docs/PREREG.md, stage R9a).

    ext/venv/bin/python -m flybot.r9a_stage --arms real ps321swap typecol:1 ... [--out results/r9a_stage.json]

Stage R's rate model, hand-over and gain rule, unchanged. The eyes get flyvis's response to gratings at the speeds a
scene rotating at 1 cycle a second (30 degrees a second, stage R's speed) plus forward translation at T times that gives
each eye (ext/runs/p/eye_r9a_fx.npz, from flybot/r9a_eye.py; the clamp scale is stage R's, from eye_fx.npz):

    rotR_T: right eye 1 + T, left eye -1 + T      rotL_T: right eye -1 + T, left eye 1 + T      T = 0, 0.71, 1.42, 2.14
    trans: both eyes +1 (translation alone)       grey: no motion

Silencing a cell holds its rate at 0 for the whole run. The gain is picked once per graph, intact, by stage P's rule,
and kept for every silencing. 'ps321swap' is the real graph with each PS321's synapses onto DNp15 moved to the DNp15
on the other side. The matched control type is picked by the rule in CONTROL_RULE.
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
TS = [0.0, 0.71, 1.42, 2.14]
CONDS = {'grey': None, **{f'rotR_{t}': (1 + t, -1 + t) for t in TS}, **{f'rotL_{t}': (-1 + t, 1 + t) for t in TS},
         'trans': (1.0, 1.0)}                                   # (right eye, left eye) speed, cycles a second
FLOOR = 1e-3
HS = ['HSN', 'HSE', 'HSS']
WATCH = ['DNp15', 'DNa02', 'DNa01', 'PS321', 'H2'] + HS
FULL = ['intact', 'ps321_L', 'ps321_R', 'ps321_both', 'dnp15_L', 'dnp15_R', 'ctrl_L', 'ctrl_R', 'ctrl_both']
SHORT = ['intact', 'ps321_L', 'ps321_R', 'ps321_both']
FULL_ARMS = ('real', 'ps321swap', 'typecol')
CONTROL_RULE = ('a brain cell type (superclass not vnc_*) with exactly one cell a side, both GABAergic, other than PS321, '
                'with a synapse onto at least one descending neuron and none onto DNp15, HSN, HSE, HSS or H2, whose '
                'total output synapses are closest to PS321\'s; on the real graph')


def name_of(v):
    return f'v{v:+.2f}'


def pair(g, ct):
    i = np.nonzero(g.type == ct)[0]
    rr, ll = i[g.side[i] == 'R'], i[g.side[i] == 'L']
    assert len(rr) == 1 and len(ll) == 1, ct
    return int(rr[0]), int(ll[0])


def control_type(g):
    w = g.weight.astype(np.int64)
    out = np.bincount(g.pre, w, g.n)
    avoid = np.nonzero(np.isin(g.type, ['DNp15', 'H2'] + HS))[0]
    onto_avoid = np.zeros(g.n, bool); onto_avoid[g.pre[np.isin(g.post, avoid)]] = True
    dn = np.nonzero(g.superclass == 'descending_neuron')[0]
    onto_dn = np.zeros(g.n, bool); onto_dn[g.pre[np.isin(g.post, dn)]] = True
    target = out[list(pair(g, 'PS321'))].sum()
    best = None
    for ct in sorted({t for t in g.type if t}):
        if ct == 'PS321':
            continue
        ii = np.nonzero(g.type == ct)[0]
        if len(ii) != 2 or sorted(g.side[ii]) != ['L', 'R'] or any(g.nt[i] != 'gaba' for i in ii):
            continue
        if any(str(g.superclass[i]).startswith('vnc') for i in ii) or onto_avoid[ii].any() or not onto_dn[ii].all():
            continue
        key = (abs(out[ii].sum() - target), ct)
        best = min(best, key) if best else key
    return best[1]


def graph_arm(g, spec):
    name, _, seed = spec.partition(':')
    if name != 'ps321swap':
        return g.arm(name, int(seed or 0))
    (pr, pl), (dr, dl) = pair(g, 'PS321'), pair(g, 'DNp15')
    keep = g.post
    post = g.post.copy()
    m = np.isin(g.pre, [pr, pl])
    post[m & (keep == dr)], post[m & (keep == dl)] = dl, dr
    g.post = post
    try:
        return g.arm('real')
    finally:
        g.post = keep


def run_arm(g, eye, table, spec, ctrl, device):
    t0 = time.time()
    pre, post, value = graph_arm(g, spec)
    core = Core(pre, post, value, g.n, device)
    idx, col, typ = handover(g, eye, False, TYPES)
    col = np.where(np.isin(g.side[idx], ['L', 'R']), col, 721)
    left = g.side[idx] == 'L'
    idx_t = torch.from_numpy(idx).to(device)
    names = [str(x) for x in eye['names']]
    lead, steps = int(eye['lead']), table.shape[2]
    grey_val = table[typ, 0, lead - 1, col]
    gain, gain_rows = pick_gain(core, idx_t, torch.from_numpy(grey_val).to(device), device)

    cols = []
    for c, sp in CONDS.items():
        if sp is None:
            cols.append(np.repeat(grey_val[:, None], steps, 1))
        else:
            r, l = names.index(name_of(sp[0])), names.index(name_of(sp[1]))
            cols.append(np.where(left[:, None], table[typ, l, :, col], table[typ, r, :, col]))
    cv = torch.from_numpy(np.stack(cols, 1)).to(device)                       # [m, conditions, steps]

    cells = {ct: pair(g, ct) for ct in WATCH + [ctrl]}
    silence = {'intact': [], 'ps321_L': [cells['PS321'][1]], 'ps321_R': [cells['PS321'][0]],
               'ps321_both': list(cells['PS321']), 'dnp15_L': [cells['DNp15'][1]], 'dnp15_R': [cells['DNp15'][0]],
               'ctrl_L': [cells[ctrl][1]], 'ctrl_R': [cells[ctrl][0]], 'ctrl_both': list(cells[ctrl])}
    watch = np.array([i for ct in WATCH for i in cells[ct]])
    watch_t = torch.from_numpy(watch).to(device)
    which = FULL if spec.partition(':')[0] in FULL_ARMS else SHORT
    out = {'arm': spec, 'gain': gain, 'gain_search': gain_rows, 'connections': int(len(value)), 'control_type': ctrl,
           'interventions': {}}
    for iv in which:
        sil = torch.tensor(silence[iv], dtype=torch.long, device=device)
        r = torch.zeros(g.n, len(CONDS), device=device)
        base = torch.zeros(len(watch), len(CONDS), device=device); win = torch.zeros_like(base)
        for t in range(steps):
            r = core.step(r, gain, idx_t, cv[:, :, t])
            if len(sil):
                r[sil] = 0.0
            if lead - 10 <= t < lead:
                base += r[watch_t] / 10
            if t >= lead + 10:
                win += r[watch_t] / (steps - lead - 10)
        base, win = base.cpu().numpy(), win.cpu().numpy()
        row = {}
        for ct in WATCH:
            rc, lc = (int(np.nonzero(watch == c)[0][0]) for c in cells[ct])
            row[ct] = {side: {'base': dict(zip(CONDS, map(float, base[k]))), 'window': dict(zip(CONDS, map(float, win[k])))}
                       for side, k in (('R', rc), ('L', lc))}
        out['interventions'][iv] = row
    out['readings'] = readings(out)
    out['seconds'] = time.time() - t0
    return out


def resp(row, ct, side, c):
    x = row[ct][side]
    return x['window'][c] - x['base'][c]


def readings(out):
    """The registered quantities, per intervention (docs/PREREG.md, stage R9a)."""
    res = {}
    for iv, row in out['interventions'].items():
        rd = {}
        rl = lambda ct, c: resp(row, ct, 'R', c) - resp(row, ct, 'L', c)
        for ct in ['DNp15', 'DNa02', 'DNa01'] + HS:
            rd[f'D_{ct}'] = {str(t): rl(ct, f'rotR_{t}') - rl(ct, f'rotL_{t}') for t in TS}
            ai = {}
            for t in TS:
                vals = []
                for c, s in ((f'rotR_{t}', 1), (f'rotL_{t}', -1)):
                    a, b = resp(row, ct, 'R', c), resp(row, ct, 'L', c)
                    if abs(a) + abs(b) > FLOOR:
                        vals.append(s * (a - b) / (abs(a) + abs(b)))
                ai[str(t)] = float(np.mean(vals)) if len(vals) == 2 else None
            rd[f'AI_{ct}'] = ai
        d0 = rd['D_DNp15']['0.0']
        rd['retention_DNp15'] = {str(t): (rd['D_DNp15'][str(t)] / d0 if abs(d0) > FLOOR else None) for t in TS}
        rd['bias_DNp15'] = float(np.mean([row['DNp15']['R']['window'][c] - row['DNp15']['L']['window'][c]
                                          for c in ('grey', 'rotR_0.0', 'rotL_0.0')]))
        ps = row['PS321']
        rd['ps321_trans'] = float(np.mean([resp(row, 'PS321', s, 'trans') for s in 'RL']))
        rd['ps321_rot'] = float(np.mean([resp(row, 'PS321', s, c) for s in 'RL' for c in ('rotR_0.0', 'rotL_0.0')]))
        rd['ps321_rest'] = float(np.mean([ps[s]['base']['grey'] for s in 'RL']))
        res[iv] = rd
    iv = res
    out_r = {'per_intervention': res,
             'bias_contrast': iv['ps321_L']['bias_DNp15'] - iv['ps321_R']['bias_DNp15'],
             'bias_both_minus_intact': iv['ps321_both']['bias_DNp15'] - iv['intact']['bias_DNp15'],
             'translation_preference': iv['intact']['ps321_trans'] - iv['intact']['ps321_rot']}
    ri, rb = iv['intact']['retention_DNp15']['2.14'], iv['ps321_both']['retention_DNp15']['2.14']
    out_r['retention_fast_loss'] = (ri - rb) if ri is not None and rb is not None else None
    if 'ctrl_L' in iv:
        out_r['control_bias_contrast'] = iv['ctrl_L']['bias_DNp15'] - iv['ctrl_R']['bias_DNp15']
        out_r['dnp15_bias_contrast'] = iv['dnp15_L']['bias_DNp15'] - iv['dnp15_R']['bias_DNp15']
    return out_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', default='results/r9a_stage.json')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = os.environ.get('FLYBOT_DEVICE') or ('mps' if torch.backends.mps.is_available() else 'cpu')
    g = Graph()
    ref = np.load(ROOT / 'ext/runs/p/eye_fx.npz')                 # stage R's eye file sets the clamp scale
    scale = float(np.quantile(np.concatenate([np.maximum(ref[f'act_{ct}'].astype(np.float32), 0).ravel()[::97]
                                              for ct in HANDOVER]), 0.999))
    eye = np.load(ROOT / 'ext/runs/p/eye_r9a_fx.npz')
    table = clamp_table(eye, scale, TYPES)
    ctrl = control_type(g)
    out = ROOT / a.out
    report = json.loads(out.read_text()) if out.exists() else {'conditions': {k: v for k, v in CONDS.items()}, 'ts': TS,
                                                               'floor': FLOOR, 'scale': scale, 'control_rule': CONTROL_RULE,
                                                               'control_type': ctrl, 'arms': []}
    for spec in a.arms:
        with torch.no_grad():
            row = run_arm(g, eye, table, spec, ctrl, device)
        row['device'], row['load'] = device, os.getloadavg()
        report['arms'] = [r for r in report['arms'] if r['arm'] != spec] + [row]
        rd = row['readings']
        print(spec, 'gain', row['gain'], 'ctrl', ctrl, 'D_DNp15', {k: round(v, 4) for k, v in rd['per_intervention']['intact']['D_DNp15'].items()},
              'bias_contrast', round(rd['bias_contrast'], 5), 'trans_pref', round(rd['translation_preference'], 5),
              'retention_loss', rd['retention_fast_loss'], 'ps321_rest', round(rd['per_intervention']['intact']['ps321_rest'], 4),
              f"{row['seconds']:.0f}s", flush=True)
        out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
