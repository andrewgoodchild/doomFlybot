"""Stage S's selection rule (docs/PREREG.md, stage S), applied to results/s_screen.json. CPU only, seconds:

    ext/venv/bin/python -m flybot.s_select

At R2's lag of 2 tics. For each descending-neuron pair, s is the sign of the real graph's correlation and c its size.
Every other arm's correlation is taken in the real graph's direction (times s). A pair is a candidate if

    c >= MIN_REAL,  c - (each type-and-column rewire) >= MIN_GAP,  c - (the random graph) >= MIN_GAP

and up to PICK candidates are kept, largest c - (the better type-and-column rewire) first. Writes
results/s_select.json.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LAG, MIN_REAL, MIN_GAP, PICK = 2, 0.3, 0.15, 3
REWIRES, RANDOM = ('typecol:1', 'typecol:2'), 'random:1'


def main():
    s = json.loads((ROOT / 'results/s_screen.json').read_text())
    arms = {r['arm']: np.array(r['corr_by_lag'])[:, LAG] for r in s['arms']}
    sd = {r['arm']: np.array(r['signal_sd']) for r in s['arms']}
    names = s['types']
    real = arms['real']
    sign, c = np.sign(real), np.abs(real)
    tc = np.max([sign * arms[k] for k in REWIRES], 0)
    rnd = sign * arms[RANDOM]
    ok = (c >= MIN_REAL) & (c - tc >= MIN_GAP) & (c - rnd >= MIN_GAP)
    order = [j for j in np.argsort(-(c - tc)) if ok[j]]
    row = lambda j: {'type': names[j], 'sign': float(sign[j]), 'real': float(c[j]),
                     **{k: float(sign[j] * arms[k][j]) for k in arms if k != 'real'},
                     'real_minus_best_typecol': float(c[j] - tc[j]),
                     'spread': {k: float(sd[k][j]) for k in sd}}
    out = {'lag': LAG, 'min_real': MIN_REAL, 'min_gap': MIN_GAP, 'pick': PICK, 'pairs_screened': len(names),
           'candidates': len(order), 'picked': [row(j) for j in order[:PICK]],
           'other_candidates': [row(j) for j in order[PICK:]],
           'real_at_or_above_min': int((c >= MIN_REAL).sum()),
           'reference_DNp15': row(names.index('DNp15')) if 'DNp15' in names else None,
           'top10_real': [row(j) for j in np.argsort(-c)[:10]]}
    (ROOT / 'results/s_select.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('pairs_screened', 'real_at_or_above_min', 'candidates', 'picked')}, indent=1))


if __name__ == '__main__':
    main()
