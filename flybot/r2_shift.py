"""Stage R2's yardstick and sign check: how well does a plain image-shift estimate track the player's turning?

    ext/venv/bin/python -I flybot/r2_shift.py

For F1's 96 segments it finds, for each frame, the whole-pixel sideways shift (-12..12) of the grey image that best
matches the frame before, and correlates 'content moved right by d pixels' with the recorded turn (degrees a frame,
positive = the game's angle increasing). No fly graph is involved. Writes results/r2_shift.json.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WARM, MAXD = 30, 12
eye = np.load(ROOT / 'ext/runs/f1/eye_stretch.npz')
segs, turn, files = eye['segments'], eye['targets'][..., 0], [str(f) for f in eye['files']]
shift = np.zeros(turn.shape, np.float32)
mm = {}
for i, (fi, s, _) in enumerate(segs):
    if fi not in mm:
        mm[fi] = np.load(ROOT / f'ext/frames/frames_{files[fi]}.npy', mmap_mode='r')
    g = np.asarray(mm[fi][s - 1:s + turn.shape[1]], np.float32).mean(-1)          # [T + 1, 96, 128]
    a, b = g[:-1], g[1:]
    cost = [np.abs(b[:, :, MAXD + d:128 - MAXD + d] - a[:, :, MAXD:128 - MAXD]).mean((1, 2)) for d in range(-MAXD, MAXD + 1)]
    shift[i] = np.argmin(cost, 0) - MAXD                                           # content moved right by this many pixels
x, y = shift[:, WARM:], turn[:, WARM:]
rng = np.random.default_rng(0)
boot = [np.corrcoef(x[d].ravel(), y[d].ravel())[0, 1] for d in rng.integers(0, len(x), (1000, len(x)))]
out = {'corr_shift_right_with_turn': float(np.corrcoef(x.ravel(), y.ravel())[0, 1]), 'lo95': float(np.quantile(boot, .025)),
       'hi95': float(np.quantile(boot, .975)), 'degrees_per_pixel': 90 / 128,
       'slope_pixels_per_degree': float(np.polyfit(y.ravel(), x.ravel(), 1)[0]),
       'by_file': {files[f]: float(np.corrcoef(x[segs[:, 0] == f].ravel(), y[segs[:, 0] == f].ravel())[0, 1]) for f in range(len(files))}}
(ROOT / 'results/r2_shift.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
