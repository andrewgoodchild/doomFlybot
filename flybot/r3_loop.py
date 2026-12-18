"""Stage R3: the turning reflex closed around the game (docs/PREREG.md, stage R3). Runs in the flyvis environment and
plays the game, so it is started from a shell (CLAUDE.md):

    FLYVIS_ROOT_DIR=ext/cache/flyvis ext/venv_flyvis/bin/python -m flybot.r3_loop --arms shift real typecol:1 ...

The player stands at the start of a map and only turns. After a second of standing still the view is turned at a steady
rate (the drift). The fly's command is added to it: the right DNp15 cell's rate minus the left's, less the value that
difference settles to when the player stands still at that heading (measured first, every 2 degrees round the circle),
divided by its spread on recorded play (results/r2_frames.json), times a gain k, turning the player the way the scene
moves. Nothing is fitted. Without the standing-still map, any signal that depends on what the scene looks like locks the
heading in place at high gain, whatever the wiring (smoke test, 2026-12-05). 'shift' is the yardstick: the same loop
driven by a plain image-shift estimate.

The scene does not change and the player does not move, so one game a map serves every instance: each tic the game is
turned to the instance's angle and the frame taken. Writes results/r3_loop.json and ext/runs/r3/<arm>.npz.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import vizdoom as vzd

ROOT = Path(__file__).resolve().parent.parent
SIZE, STEPS_PER_FRAME = 403, 2
DT = 1 / 35 / STEPS_PER_FRAME
STILL, TARE, DRIFT_TICS = 35, 20, 175               # tics standing still, of which the last TARE set the resting value
GRID = 2.0                                          # degrees between headings of the standing-still map
OMEGA, KS, CLIP = 2.0, (2.0, 6.0, 20.0), 10.0       # drift in degrees a tic; gains in degrees a tic per unit of spread
MAPS, HEADINGS = ('MAP01', 'MAP02', 'MAP03'), (0.0, 120.0, 240.0)
DEG_PER_PX, MAXD = 90 / 128, 12


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


class View:
    """One game on one map; frame(angle) turns the player there and returns the grey frame [96, 128] in 0..1."""

    def __init__(self, doom_map, fov=None):         # fov: stage R4's wider view; None leaves the game's 90 degrees
        g = vzd.DoomGame()
        g.set_doom_game_path(os.path.join(os.path.dirname(vzd.__file__), 'freedoom2.wad'))
        g.set_doom_map(doom_map); g.set_doom_skill(1); g.set_mode(vzd.Mode.PLAYER)
        g.set_screen_resolution(vzd.ScreenResolution.RES_160X120); g.set_screen_format(vzd.ScreenFormat.RGB24)
        g.set_window_visible(False); g.set_render_hud(False); g.set_render_weapon(False); g.set_render_crosshair(False)
        g.set_render_messages(False); g.set_render_decals(False); g.set_render_particles(False)
        g.set_available_buttons([vzd.Button.TURN_LEFT_RIGHT_DELTA]); g.set_available_game_variables([vzd.GameVariable.ANGLE])
        g.set_episode_timeout(0); g.add_game_args('+freelook 0 -nomonsters'); g.set_seed(0)
        g.init(); g.new_episode()
        if fov:
            g.send_game_command(f'fov {fov}')
        self.g = g
        for _ in range(10):                         # the game ignores turning for its first few tics
            g.make_action([0.0], 1)
        a0 = self.angle(); g.make_action([10.0], 1)
        assert abs(abs(wrap(self.angle() - a0)) - 10.0) < 0.1
        self.sign = 1.0 if wrap(self.angle() - a0) > 0 else -1.0                 # what a positive delta does to ANGLE
        self.start = self.angle()
        self.worst = 0.0

    def angle(self):
        return float(self.g.get_state().game_variables[0])

    def frame(self, target):
        self.g.make_action([self.sign * wrap(target - self.angle())], 1)
        st = self.g.get_state()
        self.worst = max(self.worst, abs(wrap(float(st.game_variables[0]) - target)))
        return st.screen_buffer.mean(-1) / 255.0                                  # [120, 160]


def shift_of(prev, cur):
    """[B] whole pixels by which the picture moved right between two grey frames [B, 96, 128]."""
    cost = [np.abs(cur[:, :, MAXD + d:128 - MAXD + d] - prev[:, :, MAXD:128 - MAXD]).mean((1, 2)) for d in range(-MAXD, MAXD + 1)]
    return np.argmin(cost, 0) - MAXD


_SHARED = {}                                        # loaded once per process and used by every arm: none is changed by one


def shared():
    """flyvis, its box eye, the hand-over's grey values and the MaleCNS graph."""
    if not _SHARED:
        import flyvis
        from flyvis.datasets.rendering import BoxEye
        from flybot.core import Graph
        _SHARED['net'] = flyvis.NetworkView(flyvis.results_dir / 'flow/0000/000').init_network()
        _SHARED['box'] = BoxEye(extent=15, kernel_size=13)
        e = np.load(ROOT / 'ext/runs/f1/eye_stretch.npz')                    # 830 MB, of which only these are used
        _SHARED['eye'] = {k: e[k] for k in e.files if k in ('u', 'v') or k.startswith('grey_')}
        _SHARED['scale'] = json.loads((ROOT / 'results/f1_states_stretch.json').read_text())['scale']
        _SHARED['graph'] = Graph()
    return _SHARED


class Fly:
    """flyvis and one graph, stepped a tic at a time for B instances. signal(grey, fill) -> right minus left DNp15 [B].
    signal is see (the eye: flyvis, the same for every graph) then think (the graph); a caller that has the eye's
    output for these frames already can call think alone. Seconds spent in each are kept in self.seconds."""

    def __init__(self, spec, B, device):
        from flybot.core import Core
        from flybot.f1_states import TYPES
        from flybot.p_stage import handover, pick_gain
        self.B, self.device, self.types = B, device, TYPES
        s = shared()
        self.net, self.box, self.scale, eye, g = s['net'], s['box'], s['scale'], s['eye'], s['graph']
        self.layer = [torch.as_tensor(self.net.connectome.nodes.layer_index[ct][:]) for ct in TYPES]
        self.seconds = {'eye': 0.0, 'core': 0.0}
        name, _, seed = spec.partition(':')
        core = Core(*g.arm(name, int(seed or 0)), g.n, device)
        idx, col, typ = handover(g, eye, False, TYPES)
        col = np.where(np.isin(g.side[idx], ['L', 'R']), col, 721)
        self.typ, self.left, self.col = torch.as_tensor(typ), torch.as_tensor((g.side[idx] == 'L').astype(np.int64)), torch.as_tensor(col)
        self.idx_t = torch.from_numpy(idx).to(device)
        grey = np.stack([self.clamp(torch.as_tensor(eye[f'grey_{ct}'])[None]).numpy()[0] for ct in TYPES])
        self.gain, _ = pick_gain(core, self.idx_t, torch.from_numpy(grey[typ, col]).to(device), device)
        cell = lambda side: int(np.nonzero((g.type == 'DNp15') & (g.side == side))[0][0])
        self.pair = torch.tensor([cell('R'), cell('L')], device=device)
        self.core, self.n = core, g.n
        self.reset()

    def reset(self):
        self.r, self.state = torch.zeros(self.n, self.B, device=self.device), None

    def clamp(self, a):                             # [..., 721] -> [..., 722]: relu / scale, and the mean as the last column
        a = torch.clamp(torch.relu(a.float()) / self.scale, 0, 1)
        return torch.cat([a, a.mean(-1, keepdim=True)], -1)

    def signal(self, grey, fill):
        return self.think(self.see(grey, fill))

    def see(self, grey, fill):
        """The eye on this tic's frames [B, 96, 128] -> the clamped cells' values [m, B] on the device."""
        t0 = time.perf_counter()
        B = self.B
        g = torch.as_tensor(grey, dtype=torch.float32)                           # [B, 96, 128]
        k = SIZE / 96; h, w = min(SIZE, round(96 * k)), min(SIZE, round(64 * k))  # the 'stretch' layout of flybot/f1_eye.py
        canv = torch.as_tensor(fill, dtype=torch.float32)[None, :, None, None].repeat(2, 1, SIZE, SIZE)
        top = (SIZE - h) // 2
        for e, half in enumerate((g[:, :, 64:], g[:, :, :64].flip(-1))):          # right eye, then left eye mirrored
            canv[e, :, top:top + h, :w] = F.interpolate(half[:, None], (h, w), mode='bilinear', antialias=True)[:, 0]
        movie = self.box(canv.flip(-1).reshape(2 * B, 1, SIZE, SIZE)).repeat(1, STEPS_PER_FRAME, 1, 1)   # [2B, 2, 1, 721]
        if self.state is None:
            self.state = self.net.fade_in_state(1.0, DT, movie[:, 0])
        self.state = self.net.simulate(movie, DT, initial_state=self.state, as_states=True)[-1]
        act = self.state.nodes.activity                                          # [2B, cells]
        tab = torch.stack([self.clamp(act[:, i]).reshape(2, B, 722) for i in self.layer])   # [types, eye, B, 722]
        cv = tab[self.typ, self.left, :, self.col].to(self.device)               # [m, B]
        self.seconds['eye'] += time.perf_counter() - t0
        return cv

    def think(self, cv):
        """One tic of the graph with the clamped cells at cv [m, B] -> right minus left DNp15 [B]."""
        t0 = time.perf_counter()
        cv = cv.to(self.device)
        parts = []                                  # the network step, 18 instances at a time (memory); no writes into
        for c in range(0, self.B, 18):              # slices, which have given wrong values on the Apple GPU before
            rc = self.r[:, c:c + 18].clone()
            for _ in range(STEPS_PER_FRAME):
                rc = self.core.step(rc, self.gain, self.idx_t, cv[:, c:c + 18])
            parts.append(rc)
        self.r = torch.cat(parts, 1)
        rl = self.r[self.pair].cpu().numpy()                                     # waits for the GPU, so the time is true
        self.seconds['core'] += time.perf_counter() - t0
        return rl[0] - rl[1]


def run_arm(spec, views, maps, headings, ks, sigma, device, tics_drift):
    t0 = time.time()
    shift = spec == 'shift'
    ks = (1.0,) if shift else ks
    inst = [(m, h, d, k) for m in range(len(maps)) for h in headings for d in (1.0, -1.0) for k in ks]
    B = len(inst)
    mi = np.array([i[0] for i in inst]); dirn = np.array([i[2] for i in inst]); kk = np.array([i[3] for i in inst])
    theta = np.array([views[m].start + h for m, h, _, _ in inst])
    fly = None if shift else Fly(spec, B, device)
    T = STILL + tics_drift
    n_grid = int(round(360 / GRID))
    still = np.zeros((len(maps), n_grid + 1))        # [map, heading]: the signal settled on a still view
    with torch.no_grad():
        if not shift:
            todo = [(m, j) for m in range(len(maps)) for j in range(n_grid)]
            for c in range(0, len(todo), B):
                part = todo[c:c + B] + [todo[-1]] * (B - len(todo[c:c + B]))
                fly.reset(); fill = None; acc = np.zeros(B)
                for t in range(STILL):
                    big = np.stack([views[m].frame(views[m].start + j * GRID) for m, j in part])
                    grey = F.interpolate(torch.as_tensor(big, dtype=torch.float32)[:, None], (96, 128), mode='area')[:, 0].numpy()
                    mean = grey.mean((1, 2)); fill = mean if fill is None else fill + (mean - fill) / 35
                    sig = fly.signal(grey, fill)
                    if t >= STILL - TARE:
                        acc += sig / TARE
                for (m, j), v in zip(part, acc):
                    still[m, j] = v
            still[:, -1] = still[:, 0]
            fly.reset()

    def resting(theta):                             # the standing-still map at each instance's heading, by interpolation
        x = ((theta - np.array([views[m].start for m in mi])) % 360.0) / GRID
        j = np.minimum(np.floor(x).astype(int), n_grid - 1)
        return still[mi, j] * (1 - (x - j)) + still[mi, j + 1] * (x - j)
    th_log, s_log = np.zeros((T + 1, B)), np.zeros((T, B))
    th_log[0] = theta
    fill, prev = None, None
    with torch.no_grad():
        for t in range(T):
            big = np.stack([views[m].frame(a) for m, a in zip(mi, theta)])       # [B, 120, 160]
            grey = F.interpolate(torch.as_tensor(big, dtype=torch.float32)[:, None], (96, 128), mode='area')[:, 0].numpy()
            mean = grey.mean((1, 2))
            fill = mean if fill is None else fill + (mean - fill) / 35           # the canvas outside the screen: a running mean
            s = shift_of(prev, grey) * DEG_PER_PX if shift and prev is not None else (np.zeros(B) if shift else fly.signal(grey, fill))
            prev = grey
            s_log[t] = s
            step = np.zeros(B)
            if t >= STILL:                                                       # the scene moving right raises s; the fly turns right
                step = np.clip(dirn * OMEGA - kk * (s - (0.0 if shift else resting(theta))) / (1.0 if shift else sigma), -CLIP, CLIP)
            theta = theta + step
            th_log[t + 1] = theta
    net = th_log[-1] - th_log[STILL]                                              # degrees turned over the drift
    rows = {}
    for k in ks:
        c, bias = [], []
        for m in range(len(maps)):
            for h in headings:
                sel = lambda d: [i for i, x in enumerate(inst) if x == (m, h, d, k)][0]
                up, dn = net[sel(1.0)], net[sel(-1.0)]
                c.append(1 - (up - dn) / (2 * OMEGA * tics_drift)); bias.append((up + dn) / (2 * tics_drift))
        c = np.array(c); rng = np.random.default_rng(0)
        boot = c[rng.integers(0, len(c), (2000, len(c)))].mean(1)
        rows[str(k)] = {'compensation_by_view': c.tolist(), 'mean': float(c.mean()), 'lo95': float(np.quantile(boot, .025)),
                        'hi95': float(np.quantile(boot, .975)), 'bias_degrees_a_tic': float(np.mean(bias)),
                        'signal_sd_in_drift': float(s_log[STILL:][:, kk == k].std())}
    best = max(rows, key=lambda k: rows[k]['mean'])
    out = {'arm': spec, 'gain': None if shift else fly.gain, 'sigma': None if shift else sigma, 'instances': B, 'by_k': rows,
           'best_k': best, 'passes': bool(rows[best]['mean'] >= 0.2 and rows[best]['lo95'] > 0),
           'resting_signal_mean': float(still.mean()), 'resting_signal_sd_over_headings': float(still.std()),
           'tare_error_at_start': float(np.abs(s_log[STILL - TARE:STILL].mean(0) - resting(th_log[0])).mean()), 'worst_angle_error': max(v.worst for v in views),
           'seconds': time.time() - t0, 'seconds_a_tic': (time.time() - t0) / T}
    (ROOT / 'ext/runs/r3').mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / 'ext/runs/r3' / f"{spec.replace(':', '')}.npz", theta=th_log, signal=s_log, instances=np.array(inst))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', default='results/r3_loop.json')
    ap.add_argument('--maps', nargs='+', default=list(MAPS))
    ap.add_argument('--headings', nargs='+', type=float, default=list(HEADINGS))
    ap.add_argument('--tics', type=int, default=DRIFT_TICS)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    sig = json.loads((ROOT / 'results/r2_frames.json').read_text())['arms']
    views = [View(m) for m in a.maps]
    out = ROOT / a.out
    report = json.loads(out.read_text()) if out.exists() else {'omega': OMEGA, 'ks': KS, 'still': STILL, 'drift_tics': a.tics,
                                                               'maps': a.maps, 'headings': a.headings, 'arms': []}
    for spec in a.arms:
        key = spec.replace(':', '')
        sigma = sig[key]['DNp15']['signal_sd'] if key in sig else 0.02           # 0.02 only for the smoke test's degree:99
        row = run_arm(spec, views, a.maps, a.headings, KS, sigma, device, a.tics)
        row['load'] = os.getloadavg()
        report['arms'] = [r for r in report['arms'] if r['arm'] != spec] + [row]
        print(spec, 'gain', row['gain'], {k: round(v['mean'], 3) for k, v in row['by_k'].items()}, 'passes', row['passes'],
              'angle error', round(row['worst_angle_error'], 3), f"{row['seconds']:.0f}s", flush=True)
        out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
