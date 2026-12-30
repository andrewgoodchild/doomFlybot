"""How much of the drift a plain image-shift estimate can hold in stage R6's loop when its gain is not fixed at 1.
Not registered: run on 2026-12-31 after an outside review, to correct how the yardstick was described. Plays the game
(maps, headings and drift of stage R6); no fly model, no graph.

    ext/venv/bin/python -m flybot.r6_yardstick

Stages R3, R6 and R8 drove the yardstick at gain 1, straight from one tic's shift. A loop that turns back k times the
turn it sees leaves about 1 / (1 + k) of the drift, so gain 1 holds about half whatever the signal's quality. Here
the shift is smoothed, s <- (1 - a) s + a x, and the gain varied. The first row (a = 1, k = 1) must repeat stage R6.
'total' is the absolute turn summed tic by tic, 'net' the size of the net turn; the drift alone is 350 degrees.
Writes results/r6_yardstick.json.
"""
import json
import time

import numpy as np

from flybot.r3_loop import CLIP, DEG_PER_PX, DRIFT_TICS, HEADINGS, MAPS, OMEGA, ROOT, STILL, View, shift_of
from flybot.r6_loop import frames

GAINS, SMOOTH = (1.0, 2.0, 4.0, 8.0, 12.0), (1.0, 0.3, 0.1, 0.05)


def main():
    t0 = time.time()
    views = [View(m) for m in MAPS]
    inst = [(m, h, d, k, a) for m in range(len(MAPS)) for h in HEADINGS for d in (1.0, -1.0) for k in GAINS for a in SMOOTH]
    mi = [i[0] for i in inst]
    dirn, kk, aa = (np.array([i[c] for i in inst]) for c in (2, 3, 4))
    theta = np.array([views[i[0]].start + i[1] for i in inst])
    s, prev, log = np.zeros(len(inst)), None, [theta]
    for t in range(STILL + DRIFT_TICS):
        if t < STILL - 1:                                      # nothing moves before the drift starts
            continue
        raw, _ = frames(views, list(zip(mi, theta)))
        x = shift_of(prev, raw) * DEG_PER_PX if prev is not None else np.zeros(len(inst))
        prev = raw
        s = (1 - aa) * s + aa * x
        if t >= STILL:
            theta = theta + np.clip(dirn * OMEGA - kk * s, -CLIP, CLIP)
            log.append(theta)
    log = np.stack(log)
    net, total = np.abs(log[-1] - log[0]), np.abs(np.diff(log, axis=0)).sum(0)
    held = 1 - net / (OMEGA * DRIFT_TICS)
    rows = []
    for a in SMOOTH:
        for k in GAINS:
            m = (aa == a) & (kk == k)
            by_view = [float(held[m & np.array([i[:2] == (v, h) for i in inst])].mean()) for v in range(len(MAPS)) for h in HEADINGS]
            rows.append({'smoothing': a, 'gain': k, 'held': float(held[m].mean()), 'held_by_view_min': min(by_view),
                         'held_by_view_max': max(by_view), 'net': float(net[m].mean()), 'total': float(total[m].mean())})
            print(rows[-1], flush=True)
    out = {'registered': False, 'omega': OMEGA, 'drift_tics': DRIFT_TICS, 'maps': MAPS, 'headings': HEADINGS, 'rows': rows,
           'seconds': time.time() - t0}
    (ROOT / 'results/r6_yardstick.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
