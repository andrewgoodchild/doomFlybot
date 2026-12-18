"""F1's eye: flyvis run on recorded Doom frames (docs/PREREG.md, F1). Runs in the flyvis environment:

    FLYVIS_ROOT_DIR=ext/cache/flyvis ext/venv_flyvis/bin/python flybot/f1_eye.py --mapping stretch

Segments of 150 frames are cut from the shared recordings (ext/frames, read-only), 16 from each of the six files, each
from a different episode. The screen is split down the middle: the right half goes to the right eye and the left half,
mirrored, to the left eye, so that in both the screen's midline lies at the front edge of the eye's field and +x on the
canvas points to the back, as in stage P. The canvas is then flipped left to right for flyvis, as in stage P.

    stretch   the half screen fills the canvas's height (4.2 canvas pixels a screen pixel, about 21 by 31 columns)
    true      the half screen at flyvis's nominal 5.8 degrees a column (about 8 by 12 columns)

Writes ext/runs/f1/eye_<mapping>.npz: activity [segments, frames, 721] float16 for each cell type and eye, flyvis's
state under a uniform grey screen, the probe targets, the episode of each segment and a 16 x 12 copy of the frames.
No MaleCNS state is computed here.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import flyvis
from flyvis.datasets.rendering import BoxEye
from flyvis.utils.activity_utils import LayerActivity

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / 'ext' / 'frames'
FILES = [f'{m}_{k}' for m in ('MAP01', 'MAP02', 'MAP03') for k in ('random', 'replay')]
SIZE, PX_PER_COL, DEG_PER_COL = 403, 13, 5.8
STEPS_PER_FRAME = 2
DT = 1 / 35 / STEPS_PER_FRAME                      # the game runs at 35 frames a second
TYPES = ['L1', 'L2', 'L5', 'C3', 'Mi1', 'Mi4', 'Mi9', 'T1', 'Tm1', 'Tm2', 'Tm9', 'Tm20',
         'T4a', 'T4b', 'T4c', 'T4d', 'T5a', 'T5b', 'T5c', 'T5d']
SCALE = {'stretch': SIZE / 96, 'true': (PX_PER_COL / DEG_PER_COL) * 90 / 128}


def pick_segments(per_file, frames, seed=0):
    """(file, first frame, episode) for each segment, and the targets [segments, frames, 3]."""
    rng = np.random.default_rng(seed)
    segs, targets = [], []
    for fi, name in enumerate(FILES):
        m = np.load(FRAMES / f'meta_{name}.npz')
        ep, var = m['episode'], m['variables'].astype(np.float64)
        d = np.diff(var[:, :2], axis=0, prepend=var[:1, :2])              # movement since the frame before
        heading = np.deg2rad(var[:, 2])
        fwd = d[:, 0] * np.cos(heading) + d[:, 1] * np.sin(heading)
        side = -d[:, 0] * np.sin(heading) + d[:, 1] * np.cos(heading)
        turn = (np.diff(var[:, 2], prepend=var[0, 2]) + 180) % 360 - 180
        first = np.r_[0, np.nonzero(np.diff(ep))[0] + 1]
        length = np.diff(np.r_[first, len(ep)])
        ok = np.nonzero(length >= frames + 1)[0]
        for e in rng.choice(ok, per_file, replace=False):
            s = first[e] + 1 + rng.integers(0, length[e] - frames)        # never an episode's first frame
            segs.append((fi, int(s), fi * 100000 + int(ep[s])))
            targets.append(np.stack([turn[s:s + frames], fwd[s:s + frames], side[s:s + frames]], 1))
    return segs, np.array(targets, np.float32)


def canvases(grey, mapping):
    """grey [T, 96, 128] in 0..1 -> [2 eyes (R, L), T, SIZE, SIZE], already flipped for flyvis."""
    k = SCALE[mapping]
    h, w = min(SIZE, round(96 * k)), min(SIZE, round(64 * k))
    out = torch.full((2, grey.shape[0], SIZE, SIZE), float(grey.mean()))
    top = (SIZE - h) // 2
    for eye, half in enumerate((grey[:, :, 64:], grey[:, :, :64].flip(-1))):
        out[eye, :, top:top + h, :w] = F.interpolate(half[:, None], (h, w), mode='bilinear', antialias=True)[:, 0]
    return out.flip(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mapping', choices=list(SCALE), required=True)
    ap.add_argument('--per-file', type=int, default=16)
    ap.add_argument('--frames', type=int, default=150)
    ap.add_argument('--out')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    network = flyvis.NetworkView(flyvis.results_dir / 'flow/0000/000').init_network()
    eye = BoxEye(extent=15, kernel_size=PX_PER_COL)
    nodes = network.connectome.nodes
    segs, targets = pick_segments(a.per_file, a.frames)
    acts = {f'act_{ct}_{e}': np.zeros((len(segs), a.frames, 721), np.float16) for ct in TYPES for e in 'RL'}
    small = np.zeros((len(segs), a.frames, 12, 16), np.uint8)
    mm = {}
    with torch.no_grad():
        flat = eye(torch.full((1, 60, SIZE, SIZE), 0.5))
        la = LayerActivity(network.simulate(flat, DT, initial_state=network.fade_in_state(1.0, DT, flat[:, 0])),
                           network.connectome, keepref=True)
        grey_state = {f'grey_{ct}': la[ct][0, -1].cpu().numpy().astype(np.float32) for ct in TYPES}
        for i, (fi, s, _) in enumerate(segs):
            if fi not in mm:
                mm[fi] = np.load(FRAMES / f'frames_{FILES[fi]}.npy', mmap_mode='r')
            rgb = torch.from_numpy(np.ascontiguousarray(mm[fi][s:s + a.frames])).float() / 255
            grey = rgb.mean(-1)
            small[i] = (F.adaptive_avg_pool2d(grey[:, None], (12, 16))[:, 0] * 255).round().byte().numpy()
            movie = eye(canvases(grey, a.mapping).repeat_interleave(STEPS_PER_FRAME, dim=1))    # [2, T * 2, 1, 721]
            resp = network.simulate(movie, DT, initial_state=network.fade_in_state(1.0, DT, movie[:, 0]))
            la = LayerActivity(resp, network.connectome, keepref=True)
            for ct in TYPES:
                x = la[ct][:, STEPS_PER_FRAME - 1::STEPS_PER_FRAME].cpu().numpy().astype(np.float16)
                acts[f'act_{ct}_R'][i], acts[f'act_{ct}_L'][i] = x[0], x[1]
            print('segment', i, FILES[fi], s, flush=True)
    idx = nodes.layer_index['Mi1'][:]
    out = Path(a.out) if a.out else ROOT / 'ext' / 'runs' / 'f1' / f'eye_{a.mapping}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, u=nodes.u[:][idx], v=nodes.v[:][idx], types=np.array(TYPES), mapping=a.mapping, dt=DT,
             files=np.array(FILES), segments=np.array(segs), targets=targets, small=small, **grey_state, **acts)
    print('wrote', out)


if __name__ == '__main__':
    main()
