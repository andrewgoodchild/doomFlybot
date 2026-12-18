"""Stage P: does the model see like a fly? (docs/PREREG.md)

    ext/venv/bin/python -m flybot.p_stage --arms real mirror weights signs degree:1 degree:2 type:1 type:2
    ext/venv/bin/python -m flybot.p_stage --arms degree:99 --out results/p_smoke.json      # pipeline check, no real wiring

flyvis's activity for the hand-over cell types (ext/runs/p/eye_fx.npz, from flybot/eye_flyvis.py) is clamped onto the
matching MaleCNS cells by eye column. Everything else runs on the graph. 'mirror' is the real wiring with the eye's
front and back swapped, a check on which way the column grid points.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from flybot.core import Core, Graph

ROOT = Path(__file__).resolve().parent.parent
HANDOVER = ['L1', 'L2', 'L5', 'C3', 'Mi1', 'Mi4', 'Mi9', 'T1', 'Tm1', 'Tm2', 'Tm9', 'Tm20']
MOTION = ['T4a', 'T4b', 'T4c', 'T4d', 'T5a', 'T5b', 'T5c', 'T5d']      # added to the hand-over with --deep
MOTION_INPUT = {'T4': ['Mi1'], 'T5': ['Tm1', 'Tm2', 'Tm9']}           # a motion cell sits on its strongest input column
GAINS = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
KNOWN = {'T4a': 'back', 'T5a': 'back', 'T4b': 'front', 'T5b': 'front', 'T4c': 'up', 'T5c': 'up', 'T4d': 'down',
         'T5d': 'down'}
OPPOSITE = {'back': 'front', 'front': 'back', 'up': 'down', 'down': 'up'}
SPOTS = ['centre', 'front20', 'back20', 'up20', 'down20']
CHUNK = 7
EPS = 1e-6


def motion_columns(g):
    """hex1, hex2 for every T4 and T5 cell: the column from which it gets most synapses of its columnar inputs.
    Always from the real graph, so every arm clamps the same cells at the same columns. Made once per Graph object
    (it sorts all 25.6M connections) and kept on it; callers only read it."""
    if getattr(g, '_motion', None) is not None:
        return g._motion
    h1, h2 = g.hex1.copy(), g.hex2.copy()
    for fam, inputs in MOTION_INPUT.items():
        cells = np.nonzero(np.array([bool(t) and t[:2] == fam for t in g.type]))[0]
        src = np.isin(g.type, inputs) & ~np.isnan(g.hex1)
        m = src[g.pre] & np.isin(g.post, cells)
        key = (g.hex1[g.pre[m]] * 100 + g.hex2[g.pre[m]]).astype(np.int64)
        order = np.lexsort((key, g.post[m]))
        post, key, w = g.post[m][order], key[order], g.weight[m][order].astype(np.float64)
        start = np.r_[True, (post[1:] != post[:-1]) | (key[1:] != key[:-1])]
        tot = np.add.reduceat(w, np.nonzero(start)[0]); post, key = post[start], key[start]
        best = np.lexsort((tot, post))                                 # within a cell, the heaviest column last
        last = np.r_[post[best][1:] != post[best][:-1], True]
        h1[post[best][last]] = key[best][last] // 100; h2[post[best][last]] = key[best][last] % 100
    g._motion = h1, h2
    return h1, h2


def handover(g, eye, mirror, types):
    """Clamped cell indices, and for each its position in the eye file's per-type column list (721 = not covered)."""
    u, v = eye['u'], eye['v']
    col_of = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(u, v))}
    hex1, hex2 = motion_columns(g) if len(types) > len(HANDOVER) else (g.hex1, g.hex2)
    idx, col, typ = [], [], []
    for k, ct in enumerate(types):
        for i in np.nonzero((g.type == ct) & ~np.isnan(hex1))[0]:
            p, q = int(hex2[i]) - 19, int(hex1[i]) - 18              # the optic-lobe paper's origin, hex [18, 19]
            if mirror:
                p, q = q, p
            # flyvis is fed the canvas flipped left to right (its a-subtypes prefer image-left, results/p0), so on the
            # canvas a flyvis column sits at x = -v, y = u + v/2. One step of hex2 is back and up, of hex1 front and up.
            idx.append(i); typ.append(k); col.append(col_of.get((-q, q - p), 721))
    return np.array(idx), np.array(col), np.array(typ)


def clamp_table(eye, scale, types):
    """[types, clips, steps, 722]: relu(activity) / scale; column 721 is the type's value under grey."""
    lead = int(eye['lead'])
    tabs = []
    for ct in types:
        a = np.maximum(eye[f'act_{ct}'].astype(np.float32), 0) / scale
        grey = a[:, lead - 10:lead].mean(axis=(1, 2), keepdims=True)                # per clip, the same in all
        tabs.append(np.concatenate([a, np.broadcast_to(grey, a.shape[:2] + (1,))], axis=2))
    return np.clip(np.stack(tabs), 0, 1)


def pick_gain(core, idx_t, grey_val, device):
    """PREREG: the largest gain on the grid at which the network settles under a grey screen."""
    gains = torch.tensor(GAINS, device=device)[None]
    r = torch.zeros(core.n, len(GAINS), device=device)
    cv = grey_val[:, None].expand(-1, len(GAINS))
    free = torch.ones(core.n, dtype=torch.bool, device=device); free[idx_t] = False
    for step in range(100):
        if step == 80:
            r80 = r.clone()
        r = core.step(r, gains, idx_t, cv)
    drift = (r - r80)[free].abs().mean(0).cpu().numpy()
    hot = (r[free] > 0.9).float().mean(0).cpu().numpy()
    mean = r[free].mean(0).cpu().numpy()
    ok = (drift < 1e-3) & (hot < 0.05)
    chosen = GAINS[int(np.nonzero(ok)[0].max())] if ok.any() else GAINS[0]
    return chosen, [dict(gain=g, drift=float(d), share_over_0p9=float(h), mean_rate=float(m), settles=bool(o))
                    for g, d, h, m, o in zip(GAINS, drift, hot, mean, ok)]


def run_arm(g, eye, table, spec, device, types):
    name, _, seed = spec.partition(':')
    mirror = name == 'mirror'
    t0 = time.time()
    pre, post, value = g.arm('real' if mirror else name, int(seed or 0))
    core = Core(pre, post, value, g.n, device)
    idx, col, typ = handover(g, eye, mirror, types)
    idx_t = torch.from_numpy(idx).to(device)
    names = [str(x) for x in eye['names']]
    lead, steps = int(eye['lead']), table.shape[2]
    gain, gain_rows = pick_gain(core, idx_t, torch.from_numpy(table[typ, 0, lead - 1, col]).to(device), device)

    watch = {ct: np.nonzero(g.type == ct)[0] for ct in list(KNOWN) + ['HSN', 'HSE', 'HSS', 'H2', 'VS', 'LPLC2', 'LC4',
                                                                      'DNp01']}
    watch['descending'] = np.nonzero(g.superclass == 'descending_neuron')[0]
    watch_idx = torch.from_numpy(np.concatenate(list(watch.values()))).to(device)
    resp = {}                                       # clip -> [watched cells]: mean rate in the window minus baseline
    for c0 in range(0, len(names), CHUNK):
        cs = list(range(c0, min(c0 + CHUNK, len(names))))
        cv = torch.from_numpy(table[typ[:, None], np.array(cs)[None], :, col[:, None]]).to(device)  # [m, clips, steps]
        r = torch.zeros(g.n, len(cs), device=device)
        base = torch.zeros(len(watch_idx), len(cs), device=device)
        acc = torch.zeros_like(base)
        # discs change during the 2nd second of the stimulus; everything else moves from its first step
        late = torch.tensor([names[c].split('_')[0] in ('loom', 'recede', 'dim') for c in cs], device=device)
        start = lead + 100 * late                   # [clips]: first step of the motion
        end = torch.full_like(start, steps)         # to the end of the clip: 2 s of edge or grating, 1 s of disc
        for t in range(steps):
            r = core.step(r, gain, idx_t, cv[:, :, t])
            w = r[watch_idx]
            base += w * ((t >= start - 10) & (t < start)) / 10
            acc += w * ((t >= start + 10) & (t < end)) / (end - start - 10)          # read from 10 steps late
        for j, c in enumerate(cs):
            resp[names[c]] = (acc[:, j] - base[:, j]).cpu().numpy()
            resp['base:' + names[c]] = base[:, j].cpu().numpy()
    offs = np.cumsum([0] + [len(v) for v in watch.values()])
    R = {ct: {k: a[offs[i]:offs[i + 1]] for k, a in resp.items()} for i, ct in enumerate(watch)}

    def index(a, b):                                # contrast of two rectified responses, in [-1, 1]
        a, b = np.maximum(a, 0), np.maximum(b, 0)
        return (a - b) / (a + b + EPS)

    out = {'arm': spec, 'gain': gain, 'gain_search': gain_rows, 'clamped_cells': int(len(idx)),
           'clamped_not_covered': int((col == 721).sum()), 'connections': int(len(value)), 'direction': {},
           'tangential': {}, 'looming': {}}
    for ct, known in KNOWN.items():
        kind = 'edge_on' if ct.startswith('T4') else 'edge_off'       # T4 sees brightening edges, T5 darkening
        a, b = R[ct][f'{kind}_{known}'], R[ct][f'{kind}_{OPPOSITE[known]}']
        dsi = index(a, b)
        live = (np.maximum(a, 0) + np.maximum(b, 0)) > 1e-4
        out['direction'][ct] = {'cells': int(len(a)), 'responding': int(live.sum()),
                                'median_dsi': float(np.median(dsi[live])) if live.any() else 0.0,
                                'share_preferring_known': float((a[live] > b[live]).mean()) if live.any() else 0.0}
    out['direction']['mean_of_median_dsi'] = float(np.mean([out['direction'][ct]['median_dsi'] for ct in KNOWN]))
    for ct, (a, b) in {'HSN': ('back', 'front'), 'HSE': ('back', 'front'), 'HSS': ('back', 'front'),
                       'H2': ('front', 'back'), 'VS': ('down', 'up')}.items():
        ra, rb = R[ct][f'grating_{a}'], R[ct][f'grating_{b}']       # wide-field cells: the full-field grating
        out['tangential'][ct] = {'cells': int(len(ra)), 'known_prefers': a, 'prefer_known': int((ra > rb).sum()),
                                 'mean_known': float(ra.mean()), 'mean_opposite': float(rb.mean())}
    out['clamped_by_type'] = {ct: int((typ == k).sum()) for k, ct in enumerate(types)}
    for ct in ('LPLC2', 'LC4', 'DNp01', 'descending'):
        loom = np.mean([R[ct][f'loom_{s}'] for s in SPOTS], 0)
        rec = np.mean([R[ct][f'recede_{s}'] for s in SPOTS], 0)
        dim = np.mean([R[ct][f'dim_{s}'] for s in SPOTS], 0)
        li = index(loom, rec)
        ld = index(loom, dim)
        live = (np.maximum(loom, 0) + np.maximum(rec, 0)) > 1e-4
        out['looming'][ct] = {'cells': int(len(loom)), 'responding': int(live.sum()),
                              'median_index': float(np.median(li[live])) if live.any() else 0.0,
                              'share_loom_over_recede': float((loom[live] > rec[live]).mean()) if live.any() else 0.0,
                              'median_index_loom_over_dim': float(np.median(ld[live])) if live.any() else 0.0,
                              'share_loom_over_dim': float((loom[live] > dim[live]).mean()) if live.any() else 0.0,
                              'mean_loom': float(loom.mean()), 'mean_recede': float(rec.mean()),
                              'mean_dim': float(dim.mean()),
                              'baseline': float(R[ct]['base:loom_centre'].mean())}
    out['seconds'] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', default='results/p_stage.json')
    ap.add_argument('--deep', action='store_true', help='also hand over T4 and T5')
    ap.add_argument('--eye', default='ext/runs/p/eye_fx.npz')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    g = Graph()
    eye = np.load(ROOT / a.eye)
    scale = float(np.quantile(np.concatenate([np.maximum(eye[f'act_{ct}'].astype(np.float32), 0).ravel()[::97]
                                              for ct in HANDOVER]), 0.999))
    types = HANDOVER + MOTION if a.deep else HANDOVER
    table = clamp_table(eye, scale, types)
    report = {'eye': a.eye, 'handover': types, 'scale': scale, 'device': device, 'load': os.getloadavg(),
              'arms': []}
    for spec in a.arms:
        with torch.no_grad():
            row = run_arm(g, eye, table, spec, device, types)
        report['arms'].append(row)
        print(spec, 'gain', row['gain'], 'dsi', round(row['direction']['mean_of_median_dsi'], 3),
              'HS', [row['tangential'][k]['prefer_known'] for k in ('HSN', 'HSE', 'HSS')],
              'LPLC2', round(row['looming']['LPLC2']['median_index'], 3), f"{row['seconds']:.0f}s", flush=True)
        (ROOT / a.out).write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
