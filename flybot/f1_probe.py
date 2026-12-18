"""F1: linear probes for the player's own motion, from each graph's readout cells (docs/PREREG.md, F1).

    ext/venv/bin/python -m flybot.f1_probe --mapping stretch

Ridge regression in its kernel form on the readout rates at lags of 0, 2 and 4 frames, five folds split by episode,
the penalty chosen inside each training set. Besides every states_<mapping>_<arm>.npy it probes flyvis's own output
('no_core') and a 16 x 12 copy of the frames ('pixels'). Writes results/f1_probe_<mapping>.json. CPU only.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / 'ext' / 'runs' / 'f1'
LAGS = (0, 2, 4)
WARM = 30                                           # frames dropped at the start of every segment
FOLDS = 5
PENALTIES = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]    # times the mean of the kernel's diagonal
TARGETS = ['turn', 'forward', 'sideways']
BOOT = 1000


def gram(states):
    """states [segments, frames, cells] -> the kernel [n, n] of the lagged features, n = segments * (frames - WARM)."""
    frames = states.shape[1]
    k = 0
    for lag in LAGS:
        x = torch.from_numpy(np.ascontiguousarray(states[:, WARM - lag:frames - lag]).astype(np.float32))
        x = x.reshape(-1, x.shape[-1])
        k = k + (x @ x.T).double()
    return k.numpy()


def centre(k_ab, k_bb_rows, k_a_cols, k_bb):
    """Centre a kernel block on the training set b's mean: k_ab [a, b], with the means it needs."""
    return k_ab - k_a_cols[:, None] - k_bb_rows[None] + k_bb


def fit_predict(k, y, tr, te, pen):
    ktr = k[np.ix_(tr, tr)]
    rows, tot = ktr.mean(0), ktr.mean()
    kc = centre(ktr, rows, rows, tot)
    lam = pen * np.trace(kc) / len(tr)
    mu = y[tr].mean(0)
    coef = np.linalg.solve(kc + lam * np.eye(len(tr)), y[tr] - mu)
    kte = k[np.ix_(te, tr)]
    return centre(kte, rows, kte.mean(1), tot) @ coef + mu


def r2(y, p):
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def probe(k, y, fold, group):
    """Out-of-fold predictions [n, targets] and the penalties chosen."""
    pred, chosen = np.zeros_like(y), []
    for f in range(FOLDS):
        tr, te = np.nonzero(fold != f)[0], np.nonzero(fold == f)[0]
        inner = fold[tr] == (f + 1) % FOLDS          # one of the four training folds held back to choose the penalty
        a, b = tr[~inner], tr[inner]
        score = [r2(y[b], fit_predict(k, y, a, b, pen)).mean() for pen in PENALTIES]
        pen = PENALTIES[int(np.argmax(score))]
        chosen.append(pen)
        pred[te] = fit_predict(k, y, tr, te, pen)
    return pred, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mapping', default='stretch')
    ap.add_argument('--tag')
    ap.add_argument('--eye')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    tag = a.tag or a.mapping
    eye = np.load(ROOT / (a.eye or f'ext/runs/f1/eye_{a.mapping}.npz'))
    y = eye['targets'][:, WARM:].reshape(-1, 3).astype(np.float64)
    per = eye['targets'].shape[1] - WARM
    episode = eye['segments'][:, 2]
    order = np.random.default_rng(0).permutation(len(episode))            # folds: segments dealt round, file by file
    order = order[np.argsort(eye['segments'][order, 0], kind='stable')]
    seg_fold = np.empty(len(episode), int); seg_fold[order] = np.arange(len(episode)) % FOLDS
    for e in np.unique(episode):                                           # one episode never straddles two folds
        seg_fold[episode == e] = seg_fold[episode == e][0]
    fold, group = np.repeat(seg_fold, per), np.repeat(np.arange(len(episode)), per)

    sets = {p.stem[len(f'states_{tag}_'):]: (lambda p=p: np.load(p, mmap_mode='r'))
            for p in sorted(RUNS.glob(f'states_{tag}_*.npy'))}
    sets['no_core'] = lambda: np.concatenate([eye[f'act_{ct}_{e}'] for ct in eye['types'] for e in 'RL'], -1)
    sets['pixels'] = lambda: eye['small'].reshape(*eye['small'].shape[:2], -1).astype(np.float32) / 255
    out = ROOT / 'results' / f'f1_probe_{tag}.json'
    report = {'targets': TARGETS, 'samples': int(len(y)), 'segments': int(len(episode)), 'lags': LAGS,
              'target_sd': y.std(0).tolist(), 'floor': 'a constant prediction scores 0', 'arms': {}}
    preds = {}
    for name, load in sets.items():
        pred, chosen = probe(gram(load()), y, fold, group)
        preds[name] = pred
        score = r2(y, pred)
        report['arms'][name] = {'r2': dict(zip(TARGETS, score.tolist())), 'mean_r2': float(score.mean()),
                                'penalties': chosen}
        print(name, 'mean R2', round(float(score.mean()), 4), [round(float(s), 3) for s in score], chosen, flush=True)
        out.write_text(json.dumps(report, indent=1))

    if 'real' in preds:                             # real minus each other arm, resampling whole segments
        rng = np.random.default_rng(0)
        n_seg = len(episode)
        err = {k: ((y - p) ** 2).reshape(n_seg, per, 3).sum(1) for k, p in preds.items()}
        yy = y.reshape(n_seg, per, 3)
        draws = rng.integers(0, n_seg, (BOOT, n_seg))

        def boot_r2(e):                             # [BOOT]: mean over targets of R2 on each resample
            sst = np.stack([((yy[d] - yy[d].mean((0, 1))) ** 2).sum((0, 1)) for d in draws])
            return (1 - e[draws].sum(1) / sst).mean(1)
        real = boot_r2(err['real'])
        for k in preds:
            if k != 'real':
                d = real - boot_r2(err[k])
                report['arms'][k]['real_minus_this'] = {'mean': float(d.mean()), 'lo95': float(np.quantile(d, 0.025)),
                                                        'hi95': float(np.quantile(d, 0.975))}
        out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
