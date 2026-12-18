"""Stage R4: does a better-lit or wider view make the steering signal follow the turn more closely? (docs/PREREG.md)

Runs in the flyvis environment and plays the game, so it is started from a shell (CLAUDE.md):

    FLYVIS_ROOT_DIR=ext/cache/flyvis ext/venv_flyvis/bin/python -m flybot.r4_track --arms shift real typecol:1 ...

The loop is open. The player stands at the start of a map and is turned by a fixed, smooth random sequence of turn
rates, the same for every arm. The signal is stage R3's: the right DNp15 cell's rate minus the left's. The measure is
its correlation with the turn rate two tics earlier (stage R2's lag), each instance's own mean removed. Four inputs:

    plain      as stages F1 to R3 fed the eye
    norm       each frame's brightness set to mean 0.5 and standard deviation 0.2 before the eye
    wide       the game's field of view at 120 degrees in place of 90, so each eye is given 60 degrees
    wide_norm  both

Because the loop is open, the frames of each field of view are made once and reused for every arm. 'shift' is the
yardstick: a plain image-shift estimate. Writes results/r4_track.json and ext/runs/r4/<arm>.npz.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from flybot.r3_loop import MAPS, Fly, View, shift_of

ROOT = Path(__file__).resolve().parent.parent
STILL, TICS, LAG = 35, 150, 2
HEADINGS = (0.0, 60.0, 120.0, 180.0, 240.0, 300.0)
RATE_SD, RATE_CLIP, SMOOTH = 2.0, 6.0, 5             # degrees a tic; tics of boxcar smoothing
WIDE = 120
INPUTS = {'plain': (None, False), 'norm': (None, True), 'wide': (WIDE, False), 'wide_norm': (WIDE, True)}


def rates(B, tics):
    x = np.random.default_rng(0).normal(size=(tics + SMOOTH - 1, B))
    x = np.stack([np.convolve(x[:, b], np.ones(SMOOTH) / SMOOTH, 'valid') for b in range(B)], 1)
    return np.clip(x / x.std() * RATE_SD, -RATE_CLIP, RATE_CLIP)               # [tics, B]; positive raises ANGLE: a left turn


def frames_for(fov, maps, rate, still):
    """[T, B, 96, 128] grey frames in 0..1 for one field of view, and the largest error in the angle."""
    views = [View(m, fov) for m in maps]
    inst = [(m, h) for m in range(len(maps)) for h in HEADINGS]
    theta = np.array([views[m].start + h for m, h in inst])
    out = np.zeros((still + len(rate), len(inst), 96, 128), np.float32)
    for t in range(len(out)):
        if t >= still:
            theta = theta + rate[t - still]
        big = np.stack([views[m].frame(a) for (m, _), a in zip(inst, theta)])
        out[t] = F.interpolate(torch.as_tensor(big, dtype=torch.float32)[:, None], (96, 128), mode='area')[:, 0].numpy()
    worst = max(v.worst for v in views)
    for v in views:
        v.g.close()
    return out, worst


def normalise(grey):
    m, s = grey.mean((1, 2), keepdims=True), grey.std((1, 2), keepdims=True)
    return np.clip(0.5 + 0.2 * (grey - m) / np.maximum(s, 1e-3), 0, 1)


def corr_at(sig, rate, lag, pick=None):
    """Pooled correlation of sig[t] with rate[t - lag] over instances (columns), each column's mean removed."""
    y, x = sig[lag:], rate[:len(rate) - lag]
    if pick is not None:
        y, x = y[:, pick], x[:, pick]
    y, x = y - y.mean(0), x - x.mean(0)
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', default='results/r4_track.json')
    ap.add_argument('--maps', nargs='+', default=list(MAPS))
    ap.add_argument('--tics', type=int, default=TICS)
    ap.add_argument('--still', type=int, default=STILL)
    ap.add_argument('--runs', default='ext/runs/r4', help='folder for the per-arm signals')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    B = len(a.maps) * len(HEADINGS)
    rate = rates(B, a.tics)
    movie, worst = {}, {}
    for fov in (None, WIDE):
        movie[fov], worst[fov] = frames_for(fov, a.maps, rate, a.still)
    draws = np.random.default_rng(0).integers(0, B, (2000, B))
    out = ROOT / a.out
    report = json.loads(out.read_text()) if out.exists() else {
        'still': a.still, 'tics': a.tics, 'lag': LAG, 'maps': a.maps, 'headings': HEADINGS, 'wide': WIDE, 'instances': B,
        'worst_angle_error': {str(k): v for k, v in worst.items()},
        'mean_brightness': {str(k): float(v.mean()) for k, v in movie.items()}, 'arms': []}
    (ROOT / a.runs).mkdir(parents=True, exist_ok=True)
    eyes = {}                                       # (input, tic) -> the eye's output: the loop is open, so it is the
    for spec in a.arms:                             # same for every graph; the first arm makes it, the rest reuse it
        t0 = time.time()
        shift = spec == 'shift'
        fly = None if shift else Fly(spec, B, device)
        row, logs, boots = {'arm': spec, 'gain': None if shift else fly.gain, 'inputs': {}}, {}, {}
        for name, (fov, norm) in INPUTS.items():
            sig = np.zeros((a.tics, B))
            fill = None
            if fly:
                fly.reset()
            with torch.no_grad():
                for t in range(a.still + a.tics):
                    grey = movie[fov][t]
                    if norm:
                        grey = normalise(grey)
                    mean = grey.mean((1, 2)); fill = mean if fill is None else fill + (mean - fill) / 35
                    if shift:
                        s = shift_of(movie[fov][t - 1], movie[fov][t]) if t else np.zeros(B)
                    else:
                        if (name, t) not in eyes:
                            eyes[(name, t)] = fly.see(grey, fill).cpu()
                        s = fly.think(eyes[(name, t)])
                    if t >= a.still:
                        sig[t - a.still] = s
            lag = 0 if shift else LAG               # the shift between two frames is that tic's turn
            boot = np.array([corr_at(sig, rate, lag, d) for d in draws])
            boots[name] = boot
            row['inputs'][name] = {'corr': corr_at(sig, rate, lag), 'lo95': float(np.quantile(boot, .025)),
                                   'hi95': float(np.quantile(boot, .975)),
                                   'by_lag': [corr_at(sig, rate, k) for k in range(7)], 'signal_sd': float(sig.std())}
            logs[name] = sig
        for name in INPUTS:                         # each input minus plain, the same instances resampled in both
            if name != 'plain':
                d = boots[name] - boots['plain']
                row['inputs'][name]['minus_plain'] = {'mean': row['inputs'][name]['corr'] - row['inputs']['plain']['corr'],
                                                      'lo95': float(np.quantile(d, .025)), 'hi95': float(np.quantile(d, .975))}
        row['seconds'], row['load'] = time.time() - t0, os.getloadavg()
        if fly:
            row['seconds_eye'], row['seconds_core'] = fly.seconds['eye'], fly.seconds['core']
        np.savez(ROOT / a.runs / f"{spec.replace(':', '')}.npz", rate=rate, **logs)
        report['arms'] = [r for r in report['arms'] if r['arm'] != spec] + [row]
        print(spec, 'gain', row['gain'], {k: round(v['corr'], 3) for k, v in row['inputs'].items()}, f"{row['seconds']:.0f}s", flush=True)
        out.write_text(json.dumps(report, indent=1))
        del fly


if __name__ == '__main__':
    main()
