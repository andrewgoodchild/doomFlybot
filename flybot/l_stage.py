"""Stage L: stage P's looming test again, with a fairer hand-over and a finer gain search (docs/PREREG.md, stage L).

    ext/venv/bin/python -m flybot.l_stage --arms real typecol:1 ... [--out results/l_stage.json]

Stage P's stimuli, readings and deep hand-over (ext/runs/p/eye_fx.npz), with two changes made after an outside review
(docs/LAB_NOTEBOOK.md, 2026-12-10):

- Hand-over: each type's voltage is taken relative to its own grey-screen value and divided by its own spread,
      rate = clip(0.25 + 0.25 * (v - grey_type) / sd_type, 0, 1)
  so every type sits at 0.25 under grey and none is zeroed or squeezed by another type's range. Stage P used
  relu(v) / one scale for all types, which held L1 and L2 at 0 throughout.
- Gain: the same rule as stage P's (the largest gain at which the graph settles under grey), on a grid eight times
  finer, 2^(i/8) from 0.25 to 64.

Everything else is flybot/p_stage.py's run_arm, unchanged.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from flybot import p_stage
from flybot.core import Graph
from flybot.p_stage import HANDOVER, MOTION

ROOT = Path(__file__).resolve().parent.parent
TYPES = HANDOVER + MOTION
GAINS = [2 ** (i / 8) for i in range(-16, 49)]
CHUNK = 9
BASE, SPAN = 0.25, 0.25


def table_v2(eye):
    """[types, clips, steps, 722] as p_stage.clamp_table, with the per-type mapping above; column 721 is grey."""
    lead = int(eye['lead'])
    tabs, info = [], {}
    for ct in TYPES:
        v = eye[f'act_{ct}'].astype(np.float32)                                  # [clips, steps, 721]
        grey = float(v[:, lead - 10:lead].mean())                                 # one grey value a type
        sd = float((v[:, lead:] - grey).std()) + 1e-6
        a = np.clip(BASE + SPAN * (v - grey) / sd, 0, 1)
        tabs.append(np.concatenate([a, np.full(a.shape[:2] + (1,), BASE, np.float32)], axis=2))
        info[ct] = {'grey': grey, 'sd': sd, 'share_at_0': float((a == 0).mean()), 'share_at_1': float((a == 1).mean())}
    return np.stack(tabs), info


def pick_gain_fine(core, idx_t, grey_val, device):
    """Stage P's rule on GAINS, evaluated CHUNK gains at a time (memory)."""
    rows = []
    for c in range(0, len(GAINS), CHUNK):
        p_stage.GAINS = GAINS[c:c + CHUNK]
        _, part = p_stage.ORIGINAL_PICK_GAIN(core, idx_t, grey_val, device)
        rows += part
    ok = [r['gain'] for r in rows if r['settles']]
    return (max(ok) if ok else GAINS[0]), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', default='results/l_stage.json')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    p_stage.ORIGINAL_PICK_GAIN = p_stage.pick_gain
    p_stage.pick_gain = pick_gain_fine                                            # run_arm looks it up at call time
    g = Graph()
    eye = np.load(ROOT / 'ext/runs/p/eye_fx.npz')
    table, info = table_v2(eye)
    out = ROOT / a.out
    report = json.loads(out.read_text()) if out.exists() else {'handover': TYPES, 'mapping': f'clip({BASE} + {SPAN} * (v - grey) / sd, 0, 1)',
                                                               'types': info, 'gains': GAINS, 'arms': []}
    for spec in a.arms:
        with torch.no_grad():
            row = p_stage.run_arm(g, eye, table, spec, device, TYPES)
        row['load'] = os.getloadavg()
        report['arms'] = [r for r in report['arms'] if r['arm'] != spec] + [row]
        lp, dn = row['looming']['LPLC2'], row['looming']['DNp01']
        print(spec, 'gain', round(row['gain'], 3), 'HS', [row['tangential'][k]['prefer_known'] for k in ('HSN', 'HSE', 'HSS')],
              'LPLC2 vs dim', round(lp['median_index_loom_over_dim'], 3), round(lp['share_loom_over_dim'], 2),
              'DNp01 vs dim', round(dn['median_index_loom_over_dim'], 3), f"{row['seconds']:.0f}s", flush=True)
        out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
