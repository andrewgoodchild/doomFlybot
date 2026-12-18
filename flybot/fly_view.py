"""A picture of what the model fly is shown: one recorded Doom frame, the two eyes' 721 columns, and some cell types.

    FLYVIS_ROOT_DIR=ext/cache/flyvis ext/venv_flyvis/bin/python flybot/fly_view.py [--segment N --frame T]

Reads ext/runs/f1/eye_stretch.npz (F1's eye) and the recorded frames; renders the eyes' input again with the same
BoxEye. Each pair of discs is drawn as on the screen: left eye on the left, the screen's midline between them.
Writes results/fly_view.png; with --video 60 --tmp DIR it writes the frames of a clip, played there and back, for
ffmpeg (results/fly_view.gif). Description only, nothing is measured here.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from flyvis.datasets.rendering import BoxEye

from f1_eye import FRAMES, PX_PER_COL, canvases

ROOT = Path(__file__).resolve().parent.parent
SHOW = ['L1', 'Mi1', 'Tm9', 'T4a', 'T4b', 'T4c', 'T4d']


def discs(ax, x, y, left, right, cmap, lo, hi, title, size=13):
    for vals, sign, off in ((left, 1, -14.5), (right, -1, 14.5)):      # midline at the inner edge of each disc
        ax.scatter(sign * x + off, y, c=vals, s=size, marker='h', cmap=cmap, vmin=lo, vmax=hi, linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.set_aspect('equal'); ax.axis('off')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--segment', type=int)
    ap.add_argument('--frame', type=int)
    ap.add_argument('--flip-y', action='store_true')
    ap.add_argument('--video', type=int, default=0, help='frames in the clip; writes PNGs to --tmp for ffmpeg')
    ap.add_argument('--tmp')
    ap.add_argument('--pick', choices=['turn', 'forward'], default='turn', help='how the segment is chosen')
    ap.add_argument('--oneway', action='store_true', help='play the clip forwards only')
    a = ap.parse_args()
    eye = np.load(ROOT / 'ext/runs/f1/eye_stretch.npz')
    turn = eye['targets'][:, :, 0]
    fwd = eye['targets'][:, :, 1]
    if a.segment is None and a.pick == 'forward':   # the brighter segment that travels furthest forwards
        bright = eye['small'].mean((1, 2, 3))
        a.segment = int(np.where(bright >= np.median(bright), fwd[:, 30:].sum(1), -np.inf).argmax())
        a.frame = 90
    if a.segment is None:                           # the frame in the middle of the strongest steady turn
        smooth = np.stack([np.convolve(t, np.ones(9) / 9, 'same') for t in turn])
        smooth[:, :40] = 0; smooth[:, -5:] = 0
        bright = eye['small'].mean((2, 3))          # only among the brighter half of the frames
        smooth[bright < np.median(bright)] = 0
        a.segment, a.frame = np.unravel_index(np.abs(smooth).argmax(), smooth.shape)
    fi, s, _ = eye['segments'][a.segment]
    name = str(eye['files'][fi])
    frames = np.load(FRAMES / f'frames_{name}.npy', mmap_mode='r')[s:s + turn.shape[1]]
    grey = torch.from_numpy(np.ascontiguousarray(frames[a.frame])).float().mean(-1)[None] / 255
    eye_model = BoxEye(extent=15, kernel_size=PX_PER_COL)
    with torch.no_grad():
        seen = eye_model(canvases(grey, 'stretch'))[:, 0, 0].numpy()                                   # [R, L] x 721
    u, v = eye['u'].astype(float), eye['v'].astype(float)
    x, y = u + v / 2, v * np.sqrt(3) / 2            # pointy-top hex centres; checked against the frame by eye
    x, y = y, -x                                    # flyvis's canvas x runs up the disc; the midline is at +y of the hex
    if a.flip_y:
        y = -y

    acts = {ct: [eye[f'act_{ct}_{e}'][a.segment].astype(np.float32) - eye[f'grey_{ct}'] for e in 'LR'] for ct in SHOW}

    def draw(t, seen, top, scale):
        fig = plt.figure(figsize=(13, 9.5), facecolor='white')
        gs = fig.add_gridspec(3, 4, height_ratios=[1.25, 1, 1], hspace=0.18, wspace=0.05)
        ax = fig.add_subplot(gs[0, :2])
        ax.imshow(frames[t]); ax.axvline(63.5, color='w', lw=0.8, ls=':'); ax.axis('off')
        ax.set_title(f'Game frame, 128 x 96 ({name}): forward {fwd[a.segment, t]:4.1f} units, turning '
                     f'{"left" if turn[a.segment, t] > 0 else "right"} {abs(turn[a.segment, t]):.0f} deg a frame',
                     fontsize=10)
        discs(fig.add_subplot(gs[0, 2:]), x, y, seen[1], seen[0], 'gray', 0, top,
              'What reaches the eyes: 721 columns each (left | right)', size=46)
        for k, ct in enumerate(SHOW + [None]):
            ax = fig.add_subplot(gs[1 + k // 4, k % 4])
            if ct is None:
                ax.axis('off')
                ax.text(0, 0.5, 'Cell panels: voltage minus its value\nunder a grey screen.\n'
                                'Red above, blue below.\n\nT4a to T4d each prefer one direction\nof motion.',
                        fontsize=10, va='center')
                continue
            l, r = acts[ct][0][t], acts[ct][1][t]
            m = scale[ct] if scale else np.quantile(np.abs(np.r_[l, r]), 0.99) + 1e-6
            discs(ax, x, y, l, r, 'RdBu_r', -m, m, ct)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.02)
        return fig

    out = ROOT / 'results' / 'fly_view.png'
    if not a.video:
        fig = draw(a.frame, seen, seen.max(), None)
        fig.savefig(out, dpi=130, bbox_inches='tight')
        print('wrote', out, 'segment', a.segment, 'frame', a.frame, 'mean brightness', float(grey.mean()))
        return
    lo = max(30, min(a.frame - a.video // 2, len(frames) - a.video))      # a clip around the chosen frame
    ts = range(lo, lo + a.video)
    g = torch.from_numpy(np.ascontiguousarray(frames[lo:lo + a.video])).float().mean(-1) / 255
    with torch.no_grad():
        clip = eye_model(canvases(g, 'stretch'))[:, :, 0].numpy()                                      # [R, L] x T x 721
    scale = {ct: np.quantile(np.abs(np.stack(acts[ct])[:, lo:lo + a.video]), 0.995) + 1e-6 for ct in SHOW}
    tmp = Path(a.tmp); tmp.mkdir(parents=True, exist_ok=True)
    plt.rcParams['savefig.bbox'] = 'standard'        # flyvis sets 'tight', which changes the size frame to frame
    for k, t in enumerate(ts):
        fig = draw(t, clip[:, k], float(np.quantile(clip, 0.999)), scale)
        fig.savefig(tmp / f'f{k:03d}.png', dpi=72)
        plt.close(fig)
    order = list(range(a.video)) + ([] if a.oneway else list(range(a.video - 2, 0, -1)))        # there and back, so the loop has no jump
    for k, src in enumerate(order):
        (tmp / f'l{k:03d}.png').unlink(missing_ok=True)
        (tmp / f'l{k:03d}.png').symlink_to(tmp / f'f{src:03d}.png')
    print('frames in', tmp, 'count', len(order), 'clip', lo, lo + a.video)

if __name__ == '__main__':
    main()
