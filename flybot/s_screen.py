"""Stage S: which descending neurons carry the turn on the real graph but not on type-and-column rewires? A screen
(docs/PREREG.md, stage S). Runs in the flyvis environment and plays the game:

    FLYVIS_ROOT_DIR=ext/cache/flyvis ext/venv_flyvis/bin/python -X faulthandler -m flybot.s_screen --arms real typecol:1 typecol:2 random:1

Stage R4's open loop ('norm' input only) on MAP01 only, at 12 headings: the player is turned by R4's fixed random
turn rates. For every descending-neuron type with exactly one cell a side (384), the signal is the right cell's rate
minus the left's. Per arm and type: its correlation with the turn rate at lags 0 to 6 (R4's measure) and its spread.
The selection rule is applied by flybot/s_select.py, not here. Writes results/s_screen.json and
ext/runs/s/<arm>.npz.
"""
import argparse
import gc
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch

from flybot.r3_loop import Fly, shared
from flybot.r4_track import RATE_SD, corr_at, frames_for, normalise, rates
import flybot.r4_track as r4

ROOT = Path(__file__).resolve().parent.parent
STILL, TICS = 35, 150
HEADINGS = tuple(float(h) for h in range(0, 360, 30))


def pairs(g):
    """Descending-neuron types with exactly one cell on each side, and those cells' indices (left, right)."""
    dn = np.nonzero(g.superclass == 'descending_neuron')[0]
    types = sorted({t for t in g.type[dn] if t})
    out = []
    for t in types:
        L = [i for i in dn if g.type[i] == t and g.side[i] == 'L']
        R = [i for i in dn if g.type[i] == t and g.side[i] == 'R']
        if len(L) == 1 and len(R) == 1:
            out.append((t, L[0], R[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', default='results/s_screen.json')
    ap.add_argument('--maps', nargs='+', default=['MAP01'])
    ap.add_argument('--tics', type=int, default=TICS)
    ap.add_argument('--runs', default='ext/runs/s')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    r4.HEADINGS = HEADINGS                          # frames_for reads the headings from r4_track
    B = len(a.maps) * len(HEADINGS)
    rate = rates(B, a.tics)
    movie, worst = frames_for(None, a.maps, rate, STILL)
    P = pairs(shared()['graph'])
    names = [p[0] for p in P]
    left = torch.tensor([p[1] for p in P], device=device)
    right = torch.tensor([p[2] for p in P], device=device)
    out = ROOT / a.out
    report = json.loads(out.read_text()) if out.exists() else {
        'maps': a.maps, 'headings': HEADINGS, 'instances': B, 'still': STILL, 'tics': a.tics, 'rate_sd': RATE_SD,
        'worst_angle_error': worst, 'types': names, 'arms': []}
    (ROOT / a.runs).mkdir(parents=True, exist_ok=True)
    eyes = {}                                       # tic -> the eye's output; the loop is open, so shared by the arms
    for spec in a.arms:
        t0 = time.time()
        fly = Fly(spec, B, device)
        D = np.zeros((a.tics, len(P), B), np.float32)
        fill = None
        with torch.no_grad():
            for t in range(STILL + a.tics):
                grey = normalise(movie[t])
                mean = grey.mean((1, 2)); fill = mean if fill is None else fill + (mean - fill) / 35
                if t not in eyes:
                    eyes[t] = fly.see(grey, fill).cpu()
                fly.think(eyes[t])
                if t >= STILL:
                    D[t - STILL] = (fly.r[right] - fly.r[left]).cpu().numpy()
        corr = np.array([[corr_at(D[:, j], rate, k) for k in range(7)] for j in range(len(P))])   # [types, lags]
        row = {'arm': spec, 'gain': fly.gain, 'corr_by_lag': corr.round(5).tolist(),
               'signal_sd': D.std((0, 2)).round(7).tolist(), 'seconds': time.time() - t0,
               'seconds_eye': fly.seconds['eye'], 'seconds_core': fly.seconds['core'], 'load': os.getloadavg(),
               'max_rss_gb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30}
        np.savez(ROOT / a.runs / f"{spec.replace(':', '')}.npz", rate=rate, signal=D, types=np.array(names))
        report['arms'] = [r for r in report['arms'] if r['arm'] != spec] + [row]
        out.write_text(json.dumps(report))
        best = np.argsort(-np.abs(corr[:, 2]))[:5]
        print(spec, 'gain', fly.gain, 'top at lag 2:', [(names[j], round(float(corr[j, 2]), 3)) for j in best],
              f"{row['seconds']:.0f}s", flush=True)
        del fly
        gc.collect()
        if device == 'mps':
            torch.mps.empty_cache()


if __name__ == '__main__':
    main()
