"""Stage R9a's eye input: flyvis on horizontal gratings at the speeds compound rotation + translation gives each eye
(docs/PREREG.md, stage R9a). Runs in the flyvis environment:

    FLYBOT_FLIP_X=1 FLYVIS_ROOT_DIR=ext/cache/flyvis ext/venv_flyvis/bin/python -m flybot.r9a_eye

Each eye sees a square grating, 30 degrees a cycle, moving front-to-back at v cycles a second (v < 0: back-to-front),
drawn exactly as stage P's grating_back is (v = 1 gives the same clip; checked below). A scene rotating to the fly's
right moves at +1 over the right eye and -1 over the left; forward translation adds +T over both. With the paper's
ratios T = 0, 0.71, 1.42, 2.14 (Methods, compound optic flow) and translation alone (T = 1, no rotation), the eyes
need the speeds in SPEEDS. Writes ext/runs/p/eye_r9a_fx.npz (as stage P's eye file, one clip per speed).
"""
import os
from pathlib import Path

import numpy as np
import torch

import flyvis
from flyvis.datasets.rendering import BoxEye
from flyvis.utils.activity_utils import LayerActivity

from flybot.eye_flyvis import BODY, DT, LEAD, MOTION, PX_PER_COL, PX_PER_DEG, SHALLOW, SIZE

ROOT = Path(__file__).resolve().parent.parent
SPEEDS = [1.0, -1.0, 1.71, -0.29, 2.42, 0.42, 3.14, 1.14]       # cycles a second, front-to-back positive


def clip_name(v):
    return f'v{v:+.2f}'


def clips(flip_x):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    xx = (xx - SIZE // 2) / PX_PER_DEG
    t = np.arange(BODY, dtype=np.float32) * DT
    x = []
    for v in SPEEDS:
        phase = xx[None] / 30.0 - t[:, None, None] * v
        body = (np.floor(phase * 2) % 2).astype(np.float32)
        x.append(np.concatenate([np.full((LEAD, SIZE, SIZE), 0.5, np.float32), body]))
    x = np.stack(x)
    if flip_x:
        x = x[..., ::-1]
    return [clip_name(v) for v in SPEEDS], np.ascontiguousarray(x)


def main():
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    flip_x = os.environ.get('FLYBOT_FLIP_X') == '1'
    assert flip_x, 'stages R onward use the flipped eye (eye_fx.npz)'
    view = flyvis.NetworkView(flyvis.results_dir / 'flow/0000/000')
    network = view.init_network()
    eye = BoxEye(extent=15, kernel_size=PX_PER_COL)
    nodes = network.connectome.nodes
    names, x = clips(flip_x)
    acts = {}
    with torch.no_grad():
        for i in range(0, len(names), 4):
            movie = eye(torch.from_numpy(x[i:i + 4]).to(flyvis.device))
            state = network.fade_in_state(1.0, DT, movie[:, 0])
            resp = network.simulate(movie, DT, initial_state=state)
            la = LayerActivity(resp, network.connectome, keepref=True)
            for ct in SHALLOW + MOTION:
                acts.setdefault(ct, []).append(la[ct].cpu().numpy().astype(np.float16))
            print('simulated', i, flush=True)
    acts = {k: np.concatenate(v) for k, v in acts.items()}
    idx = nodes.layer_index['Mi1'][:]
    u, v = nodes.u[:][idx], nodes.v[:][idx]
    old = np.load(ROOT / 'ext/runs/p/eye_fx.npz')                  # v = +1 must reproduce stage P's grating_back
    k = [str(n) for n in old['names']].index('grating_back')
    worst = max(float(np.abs(acts[ct][0].astype(np.float32) - old[f'act_{ct}'][k].astype(np.float32)).max())
                for ct in SHALLOW + MOTION)
    print('largest difference from stage P grating_back:', worst, flush=True)
    np.savez(ROOT / 'ext/runs/p/eye_r9a_fx.npz', u=u, v=v, names=np.array(names), lead=LEAD, dt=DT,
             speeds=np.array(SPEEDS), check_vs_grating_back=worst, **{f'act_{k}': a for k, a in acts.items()})


if __name__ == '__main__':
    main()
