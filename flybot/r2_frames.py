"""Stage R2: does the turning signal of stage R appear on recorded Doom frames? (docs/PREREG.md, stage R2)

    ext/venv/bin/python -m flybot.r2_frames

Uses the states F1 already saved (ext/runs/f1/states_stretch_<arm>.npy). For each steering cell type the signal is the
right cell's rate minus the left cell's, with nothing fitted. It is correlated with the scene's sideways motion: the
recorded turn, which is positive when the scene moves to the right (checked by flybot/r2_shift.py). Writes
results/r2_frames.json. CPU only.
"""
import json
from pathlib import Path

import numpy as np

from flybot.core import Graph
from flybot.f1_states import TYPES, readout_cells
from flybot.p_stage import handover

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / 'ext' / 'runs' / 'f1'
STEER, CHECK = ['DNp15', 'DNa02', 'DNa01'], ['HSN', 'HSE', 'HSS']
WARM, LAG, LAGS, BOOT = 30, 2, range(0, 7), 1000


def main():
    g = Graph()
    eye = np.load(RUNS / 'eye_stretch.npz')
    idx, _, _ = handover(g, eye, False, TYPES)
    read = readout_cells(g, idx)
    turn = eye['targets'][..., 0].astype(np.float64)                  # [segments, frames]
    n_seg, frames = turn.shape
    draws = np.random.default_rng(0).integers(0, n_seg, (BOOT, n_seg))

    def column(ct, side):
        i = np.nonzero((g.type == ct) & (g.side == side))[0]
        assert len(i) == 1 and read[np.searchsorted(read, i[0])] == i[0]
        return int(np.searchsorted(read, i[0]))

    def corr(s, lag):                                                 # signal at frame t against the turn at t - lag
        a, b = s[:, WARM:], turn[:, WARM - lag:frames - lag]
        return a, b

    def stats(s):
        a, b = corr(s, LAG)
        if a.std() < 1e-9:
            return {'corr': 0.0, 'lo95': 0.0, 'hi95': 0.0, 'by_lag': [0.0] * len(LAGS), 'signal_sd': 0.0, 'signal_mean': float(a.mean())}
        boot = [np.corrcoef(a[d].ravel(), b[d].ravel())[0, 1] for d in draws]
        return {'corr': float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 'lo95': float(np.quantile(boot, .025)),
                'hi95': float(np.quantile(boot, .975)),
                'by_lag': [float(np.corrcoef(*[v.ravel() for v in corr(s, k)])[0, 1]) for k in LAGS],
                'signal_sd': float(a.std()), 'signal_mean': float(a.mean())}

    out = ROOT / 'results' / 'r2_frames.json'
    report = {'lag_frames': LAG, 'steer': STEER, 'check': CHECK, 'segments': n_seg, 'arms': {}}
    for p in sorted(RUNS.glob('states_stretch_*.npy')):
        arm = p.stem[len('states_stretch_'):]
        st = np.load(p, mmap_mode='r')
        row = {}
        for ct in CHECK + STEER:
            row[ct] = stats(np.asarray(st[:, :, column(ct, 'R')], np.float64) - np.asarray(st[:, :, column(ct, 'L')], np.float64))
        hs = sum(np.asarray(st[:, :, column(ct, 'R')], np.float64) - np.asarray(st[:, :, column(ct, 'L')], np.float64) for ct in CHECK)
        row['HS_sum'] = stats(hs)
        row['passes'] = bool(all(row[ct]['lo95'] > 0 for ct in CHECK) and row['DNp15']['lo95'] > 0
                             and not any(row[ct]['hi95'] < 0 for ct in STEER))
        report['arms'][arm] = row
        print(arm, 'HS', [round(row[c]['corr'], 3) for c in CHECK], 'steer', [round(row[c]['corr'], 3) for c in STEER],
              'passes', row['passes'], flush=True)
        out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
