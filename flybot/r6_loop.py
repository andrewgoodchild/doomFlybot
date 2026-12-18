"""Stage R6: the closed loop of stage R3 again, with a measure a spinning player cannot pass (docs/PREREG.md, stage R6).
Runs in the flyvis environment and plays the game, so it is started from a shell (CLAUDE.md):

    FLYVIS_ROOT_DIR=ext/cache/flyvis ext/venv_flyvis/bin/python -m flybot.r6_loop --arms shift real typecol:1 ...

As flybot/r3_loop.py (its game, eye, signal, standing-still map and drift), with three changes. Frames are brightened
as in stage R4 ('norm'). The signal is divided by its spread in stage R4's open-loop run under 'norm'
(results/r4_track.json). And every trial is run twice: with the fly's sign (the scene moving right turns the player
right) and with the sign reversed. The measure is how far the heading was held,

    held = 1 - |net turn over the drift| / (the drift alone)

1 for a held heading, 0 for turning as far as the drift, below 0 for turning further. A response to motion holds the
heading with the fly's sign and speeds the turn with the sign reversed. A signal that only depends on what the scene
looks like can hold the heading with either sign. Writes results/r6_loop.json and ext/runs/r6/<arm>.npz.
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
import torch.nn.functional as F

from flybot.r3_loop import CLIP, DEG_PER_PX, DRIFT_TICS, GRID, HEADINGS, MAPS, OMEGA, STILL, TARE, Fly, View, shift_of
from flybot.r4_track import normalise

ROOT = Path(__file__).resolve().parent.parent
KS = (1.0, 2.0, 4.0)                                # degrees a tic per unit of spread; 2 is the registered one
REGISTERED = 2.0


def clone_state(x):
    """A copy of a flyvis state with every tensor cloned. flyvis's containers (AutoDeref, a dict whose attributes
    are its keys) break copy.deepcopy, so this walks them; dict.items gives the stored values, not dereferenced."""
    from flyvis.utils.tensor_utils import RefTensor
    if isinstance(x, dict):                         # first: hasattr on flyvis's dict raises KeyError
        return type(x)({k: clone_state(v) for k, v in dict.items(x)})
    if torch.is_tensor(x) or isinstance(x, RefTensor):
        return x.clone()
    if isinstance(x, (list, tuple)):
        return type(x)(clone_state(v) for v in x)
    return x


def frames(views, pairs):
    big = np.stack([views[m].frame(a) for m, a in pairs])                         # [B, 120, 160]
    grey = F.interpolate(torch.as_tensor(big, dtype=torch.float32)[:, None], (96, 128), mode='area')[:, 0].numpy()
    return grey, normalise(grey)


def run_arm(spec, views, maps, headings, sigma, device, tics_drift, runs='ext/runs/r6', eyes=None):
    """eyes: a dict kept across arms. The eye's output does not depend on the graph, and the frames of the standing-still
    map and of the first STILL tics of the loop (the player has not turned yet) are the same for every arm, so the first
    arm records the eye's output there and later arms reuse it without playing those tics."""
    t0 = time.time()
    eyes = {} if eyes is None else eyes
    shift = spec == 'shift'
    ks = (1.0,) if shift else KS
    inst = [(m, h, d, k, sg) for m in range(len(maps)) for h in headings for d in (1.0, -1.0) for k in ks for sg in (1.0, -1.0)]
    B = len(inst)
    mi = np.array([i[0] for i in inst]); dirn = np.array([i[2] for i in inst])
    kk = np.array([i[3] for i in inst]); sgn = np.array([i[4] for i in inst])
    theta = np.array([views[i[0]].start + i[1] for i in inst])
    fly = None if shift else Fly(spec, B, device)
    T = STILL + tics_drift
    n_grid = int(round(360 / GRID))
    still = np.zeros((len(maps), n_grid + 1))        # [map, heading]: the signal settled on a still view
    with torch.no_grad():
        if not shift:
            todo = [(m, j) for m in range(len(maps)) for j in range(n_grid)]
            for c in range(0, len(todo), B):
                part = todo[c:c + B] + [todo[-1]] * (B - len(todo[c:c + B]))
                fly.reset(); acc = np.zeros(B)
                for t in range(STILL):
                    key = ('still', B, c, t)
                    if key not in eyes:
                        _, grey = frames(views, [(m, views[m].start + j * GRID) for m, j in part])
                        eyes[key] = fly.see(grey, np.full(B, 0.5)).cpu()
                    sig = fly.think(eyes[key])
                    if t >= STILL - TARE:
                        acc += sig / TARE
                for (m, j), v in zip(part, acc):
                    still[m, j] = v
            still[:, -1] = still[:, 0]
            fly.reset()
    seconds_still = time.time() - t0

    def resting(theta):
        x = ((theta - np.array([views[m].start for m in mi])) % 360.0) / GRID
        j = np.minimum(np.floor(x).astype(int), n_grid - 1)
        return still[mi, j] * (1 - (x - j)) + still[mi, j + 1] * (x - j)
    th_log, s_log = np.zeros((T + 1, B)), np.zeros((T, B))
    th_log[0] = theta
    prev = None
    with torch.no_grad():
        for t in range(T):
            key = ('start', B, t)                   # before the drift every instance still faces its start heading
            if not shift and t < STILL and key in eyes:
                s = fly.think(eyes[key])
            elif not shift and t < STILL:
                _, grey = frames(views, list(zip(mi, theta)))
                eyes[key] = fly.see(grey, np.full(B, 0.5)).cpu()                  # a brightened frame's mean is 0.5
                s = fly.think(eyes[key])
                if t == STILL - 1:
                    eyes[('start_state', B)] = clone_state(fly.state)         # flyvis's state when the drift starts
            else:
                if not shift and t == STILL and fly.state is None:               # the start was replayed from eyes
                    fly.state = clone_state(eyes[('start_state', B)])
                raw, grey = frames(views, list(zip(mi, theta)))
                if shift:                           # the yardstick reads the frames as the game gives them
                    s = shift_of(prev, raw) * DEG_PER_PX if prev is not None else np.zeros(B)
                    prev = raw
                else:
                    s = fly.signal(grey, np.full(B, 0.5))
            s_log[t] = s
            step = np.zeros(B)
            if t >= STILL:
                cmd = s if shift else (s - resting(theta)) / sigma
                step = np.clip(dirn * OMEGA - sgn * kk * cmd, -CLIP, CLIP)
            theta = theta + step
            th_log[t + 1] = theta
    net = th_log[-1] - th_log[STILL]
    held = 1 - np.abs(net) / (OMEGA * tics_drift)                                 # [B]
    at_limit = (np.abs(np.diff(th_log[STILL:], axis=0)) >= CLIP - 1e-9).mean(0)
    view = np.array([i[0] * 1000 + i[1] for i in inst])
    views_u = np.unique(view)
    draws = np.random.default_rng(0).integers(0, len(views_u), (2000, len(views_u)))
    rows = {}
    for k in ks:
        per = {sg: np.array([held[(view == v) & (kk == k) & (sgn == sg)].mean() for v in views_u]) for sg in (1.0, -1.0)}
        diff = per[1.0] - per[-1.0]
        q = lambda x: [float(np.quantile(x[draws].mean(1), p)) for p in (.025, .975)]
        rows[str(k)] = {'held': float(per[1.0].mean()), 'held_95': q(per[1.0]), 'held_by_view': per[1.0].tolist(),
                        'held_reversed': float(per[-1.0].mean()), 'held_reversed_95': q(per[-1.0]),
                        'held_reversed_by_view': per[-1.0].tolist(),
                        'difference': float(diff.mean()), 'difference_95': q(diff),
                        'share_of_tics_at_limit': float(at_limit[(kk == k) & (sgn == 1.0)].mean()),
                        'share_of_tics_at_limit_reversed': float(at_limit[(kk == k) & (sgn == -1.0)].mean())}
    reg = rows[str(1.0 if shift else REGISTERED)]
    out = {'arm': spec, 'gain': None if shift else fly.gain, 'sigma': None if shift else sigma, 'instances': B, 'by_k': rows,
           'holds': bool(reg['held'] >= 0.2 and reg['held_95'][0] > 0),
           'by_motion': bool(reg['held'] >= 0.2 and reg['held_95'][0] > 0 and reg['held_reversed'] < 0 and reg['difference_95'][0] > 0),
           'resting_signal_sd_over_headings': float(still.std()), 'worst_angle_error': max(v.worst for v in views),
           'seconds': time.time() - t0, 'seconds_still_map': seconds_still,
           'seconds_eye': None if shift else fly.seconds['eye'], 'seconds_core': None if shift else fly.seconds['core']}
    (ROOT / runs).mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / runs / f"{spec.replace(':', '')}.npz", theta=th_log, signal=s_log, instances=np.array(inst))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', default='results/r6_loop.json')
    ap.add_argument('--maps', nargs='+', default=list(MAPS))
    ap.add_argument('--headings', nargs='+', type=float, default=list(HEADINGS))
    ap.add_argument('--tics', type=int, default=DRIFT_TICS)
    ap.add_argument('--runs', default='ext/runs/r6', help='folder for the per-arm trajectories')
    ap.add_argument('--spread', nargs='*', default=[], help='more r4_track result files giving graphs\' spreads')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    sig = {}
    for f in ['results/r4_track.json'] + a.spread:  # each graph's spread under 'norm', from an open-loop run of r4_track
        sig.update({r['arm']: r['inputs']['norm']['signal_sd'] for r in json.loads((ROOT / f).read_text())['arms']})
    views = [View(m) for m in a.maps]
    eyes = {}                                       # the eye's output, shared by the arms (see run_arm)
    out = ROOT / a.out
    report = json.loads(out.read_text()) if out.exists() else {'omega': OMEGA, 'ks': KS, 'registered_k': REGISTERED, 'still': STILL,
                                                               'drift_tics': a.tics, 'maps': a.maps, 'headings': a.headings, 'arms': []}
    for spec in a.arms:
        if spec not in sig and spec != 'shift' and spec != 'degree:99':
            raise SystemExit(f'no spread for {spec}: run flybot.r4_track on it and pass --spread')
        sigma = sig.get(spec, 0.02)                  # 0.02 only for the smoke test's degree:99
        row = run_arm(spec, views, a.maps, a.headings, sigma, device, a.tics, a.runs, eyes)
        row['load'] = os.getloadavg()
        row['max_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30   # bytes on macOS; peak so far
        gc.collect()                                # free the arm's graph on the GPU before the next is built
        if device == 'mps':
            torch.mps.empty_cache()
        report['arms'] = [r for r in report['arms'] if r['arm'] != spec] + [row]
        print(spec, 'gain', row['gain'], {k: (round(v['held'], 3), round(v['held_reversed'], 3)) for k, v in row['by_k'].items()},
              'holds', row['holds'], 'by motion', row['by_motion'], f"{row['seconds']:.0f}s", flush=True)
        out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
