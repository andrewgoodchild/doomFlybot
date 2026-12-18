"""The eye: flyvis (Lappalainen et al. 2024) run on stage P's synthetic stimuli. Runs in the flyvis environment:

    FLYVIS_ROOT_DIR=ext/cache/flyvis ext/venv_flyvis/bin/python flybot/eye_flyvis.py

Stimuli are drawn on a 403 x 403 canvas in eye-centred coordinates: 13 pixels a column, 5.8 degrees a column by
flyvis's own nominal figure, +x toward the back of the eye's field and +y down. One run serves both eyes, each seeing
the same thing in its own frame. Writes

    ext/runs/p/eye.npz            activity [clips, steps, 721] float16 for each handed-over cell type, u, v, clip names
    results/p0_flyvis_check.json  flyvis's own T4 and T5 direction tuning, to check it is being used correctly

No MaleCNS state is computed here.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

import flyvis
from flyvis.datasets.rendering import BoxEye
from flyvis.utils.activity_utils import LayerActivity

ROOT = Path(__file__).resolve().parent.parent
SIZE, PX_PER_COL, DEG_PER_COL = 403, 13, 5.8
PX_PER_DEG = PX_PER_COL / DEG_PER_COL
DT = 0.01
LEAD, BODY = 50, 200                               # steps of grey, then steps of stimulus
SHALLOW = ['L1', 'L2', 'L5', 'C3', 'Mi1', 'Mi4', 'Mi9', 'T1', 'Tm1', 'Tm2', 'Tm9', 'Tm20']
MOTION = ['T4a', 'T4b', 'T4c', 'T4d', 'T5a', 'T5b', 'T5c', 'T5d']
DIRS = {'back': (1, 0), 'front': (-1, 0), 'up': (0, -1), 'down': (0, 1)}      # direction of motion on the canvas
OPP = {'back': 'front', 'front': 'back', 'up': 'down', 'down': 'up'}
SPOTS = {'centre': (0, 0), 'front20': (-20, 0), 'back20': (20, 0), 'up20': (0, -20), 'down20': (0, 20)}  # degrees


def clips(flip_x=False, flip_y=False):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    xx = (xx - SIZE // 2) / PX_PER_DEG; yy = (yy - SIZE // 2) / PX_PER_DEG        # degrees from the centre
    t = np.arange(BODY, dtype=np.float32) * DT
    out = {}
    grey = np.full((BODY, SIZE, SIZE), 0.5, np.float32)
    out['flash_on'] = np.where(t[:, None, None] < 0.5, 1.0, 0.5) * np.ones_like(grey)
    out['flash_off'] = np.where(t[:, None, None] < 0.5, 0.0, 0.5) * np.ones_like(grey)
    for name, (dx, dy) in DIRS.items():            # square grating, 30 degrees a cycle, 1 cycle a second
        phase = (xx * dx + yy * dy)[None] / 30.0 - t[:, None, None] * 1.0
        out[f'grating_{name}'] = (np.floor(phase * 2) % 2).astype(np.float32)
    for name, (dx, dy) in DIRS.items():            # flyvis's own test: an edge sweeping -30 to +30 degrees in 2 s
        along = xx * dx + yy * dy
        front = (-30 + 30 * t)[:, None, None]
        swept = (along[None] >= -30) & (along[None] <= front)
        out[f'edge_on_{name}'] = np.where(swept, 1.0, 0.5).astype(np.float32)
        out[f'edge_off_{name}'] = np.where(swept, 0.0, 0.5).astype(np.float32)
    for name, (cx, cy) in SPOTS.items():           # a dark disc on grey, radius 5 to 60 degrees over the 2nd second
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)[None]
        grow = np.clip(5 + 55 * (t - 1), 5, 60)[:, None, None]       # 1 s still, then 1 s of change, so the
        shrink = np.clip(60 - 55 * (t - 1), 5, 60)[:, None, None]    # disc's appearance is over before it moves
        out[f'loom_{name}'] = np.where(r < grow, 0.0, 0.5).astype(np.float32)
        out[f'recede_{name}'] = np.where(r < shrink, 0.0, 0.5).astype(np.float32)
        level = np.clip(0.5 - 0.5 * (t - 1), 0.0, 0.5)[:, None, None]                 # same disc at full size, only darkening
        out[f'dim_{name}'] = np.where(r < 60, level, 0.5).astype(np.float32) * np.ones_like(grey)
    names = list(out)
    x = np.stack([np.concatenate([np.full((LEAD, SIZE, SIZE), 0.5, np.float32), out[n].astype(np.float32)])
                  for n in names])
    if flip_x:
        x = x[..., ::-1]
    if flip_y:
        x = x[..., ::-1, :]
    return names, np.ascontiguousarray(x)


def main():
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    view = flyvis.NetworkView(flyvis.results_dir / 'flow/0000/000')
    network = view.init_network()
    eye = BoxEye(extent=15, kernel_size=PX_PER_COL)
    nodes = network.connectome.nodes
    names, x = clips(flip_x=os.environ.get('FLYBOT_FLIP_X') == '1', flip_y=os.environ.get('FLYBOT_FLIP_Y') == '1')
    acts = {}
    with torch.no_grad():
        for i in range(0, len(names), 7):          # a few clips at a time keeps memory small
            movie = eye(torch.from_numpy(x[i:i + 7]).to(flyvis.device))           # [b, T, 1, 721]
            state = network.fade_in_state(1.0, DT, movie[:, 0])
            resp = network.simulate(movie, DT, initial_state=state)               # [b, T, cells]
            la = LayerActivity(resp, network.connectome, keepref=True)
            for ct in SHALLOW + MOTION:
                acts.setdefault(ct, []).append(la[ct].cpu().numpy().astype(np.float16))
            print('simulated', i, flush=True)
    acts = {k: np.concatenate(v) for k, v in acts.items()}
    idx = nodes.layer_index['Mi1'][:]
    u, v = nodes.u[:][idx], nodes.v[:][idx]

    # flyvis's own motion tuning at the central column: peak response over the stimulus, above the grey baseline
    centre = int(np.nonzero((u == 0) & (v == 0))[0][0])
    check = {'model': 'flow/0000/000', 'dt': DT, 'flip_x': os.environ.get('FLYBOT_FLIP_X') == '1',
             'flip_y': os.environ.get('FLYBOT_FLIP_Y') == '1', 'central_cell_peak_above_baseline': {},
             'known': {'T4a': 'back', 'T5a': 'back', 'T4b': 'front', 'T5b': 'front', 'T4c': 'up', 'T5c': 'up',
                       'T4d': 'down', 'T5d': 'down'}}
    for ct in MOTION:
        row = {}
        kind = 'edge_on' if ct.startswith('T4') else 'edge_off'       # T4 sees brightening edges, T5 darkening
        for d in DIRS:
            a = acts[ct][names.index(f'{kind}_{d}'), :, centre].astype(np.float32)
            row[d] = float(a[LEAD:].max() - a[LEAD - 10:LEAD].mean())
            g = acts[ct][names.index(f'grating_{d}'), :, centre].astype(np.float32)
            row['grating_' + d] = float(g[LEAD:].max() - g[LEAD - 10:LEAD].mean())
        row['prefers'] = max(DIRS, key=lambda d: row[d])
        row['dsi'] = (row[check['known'][ct]] - row[OPP[check['known'][ct]]]) / (
            abs(row[check['known'][ct]]) + abs(row[OPP[check['known'][ct]]]) + 1e-6)
        check['central_cell_peak_above_baseline'][ct] = row
    check['agree_with_known'] = {ct: check['central_cell_peak_above_baseline'][ct]['prefers'] == k
                                 for ct, k in check['known'].items()}
    check['baseline_and_range'] = {ct: {'grey': float(acts[ct][0, LEAD - 1].astype(np.float32).mean()),
                                        'min': float(acts[ct].min()), 'max': float(acts[ct].max())}
                                   for ct in SHALLOW + MOTION}
    suffix = ('_fx' if check['flip_x'] else '') + ('_fy' if check['flip_y'] else '')
    out = ROOT / 'ext' / 'runs' / 'p'
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f'eye{suffix}.npz', u=u, v=v, names=np.array(names), lead=LEAD, dt=DT,
             **{f'act_{k}': a for k, a in acts.items()})
    (ROOT / 'results' / f'p0_flyvis_check{suffix}.json').write_text(json.dumps(check, indent=1))
    for k, r in check['central_cell_peak_above_baseline'].items():
        print(k, r['prefers'], round(r['dsi'], 2), {d: round(r[d], 3) for d in DIRS})
    print(check['agree_with_known'])


if __name__ == '__main__':
    main()
