"""Can the eye (flyvis and its box eye) run on the Apple GPU and give the CPU's numbers? (Not registered; a tool.)

    FLYBOT_THREADS=4 nice -n 10 ext/venv_flyvis/bin/python -m flybot.bench_eye

The eye is now most of a closed-loop graph's time (about 1250 s of 1885 s in the 2026-12-15 speed check) and runs
on the CPU, so it slows whenever the machine is loaded. This runs Fly.see's steps (box eye, then flyvis's simulate
carrying its state from tic to tic) on the same random frames on the CPU and on the GPU, and reports the largest
difference in every cell's activity and the seconds a tic. The GPU passes if that difference is at most 1e-5 of
the CPU's largest activity, after all tics. Writes results/f0_bench_eye.json.
"""
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
B, TICS = 18, 20


def move_indices(net, device):
    """flyvis keeps index tensors as plain attributes (not buffers), which .to() leaves on the CPU: move them."""
    def mv(v):
        if torch.is_tensor(v) and not isinstance(v, torch.nn.Parameter):
            return v.to(device)
        if isinstance(v, dict) and not isinstance(v, torch.nn.Module):
            for k in list(dict.keys(v)):
                dict.__setitem__(v, k, mv(dict.__getitem__(v, k)))
        return v
    objs = [net, *net.node_params.values(), *net.edge_params.values()]
    for o in objs:
        for k, v in list(vars(o).items()):
            if not k.startswith('_parameters') and not k.startswith('_buffers') and not k.startswith('_modules'):
                vars(o)[k] = mv(v)


def run(device, canvases):
    import flyvis
    from flyvis.datasets.rendering import BoxEye
    from flybot.r3_loop import DT, STEPS_PER_FRAME, SIZE
    flyvis.device = torch.device(device)            # flyvis makes its internal tensors on this
    net = flyvis.NetworkView(flyvis.results_dir / 'flow/0000/000').init_network().to(device)
    move_indices(net, device)
    box = BoxEye(extent=15, kernel_size=13)          # not a torch module: stays on the CPU, timed apart
    state, acts, secs, box_s = None, [], [], []
    with torch.no_grad():
        for canv in canvases:
            t0 = time.perf_counter()
            movie = box(canv.reshape(2 * B, 1, SIZE, SIZE)).repeat(1, STEPS_PER_FRAME, 1, 1)
            box_s.append(time.perf_counter() - t0)
            movie = movie.to(device)
            with torch.device(device):              # flyvis makes some tensors on the default device
                if state is None:
                    state = net.fade_in_state(1.0, DT, movie[:, 0])
                state = net.simulate(movie, DT, initial_state=state, as_states=True)[-1]
            act = state.nodes.activity.cpu()        # waits for the device, so the time is true
            secs.append(time.perf_counter() - t0)
            acts.append(act)
    return torch.stack(acts), secs, box_s


def main():
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    from flybot.r3_loop import SIZE
    g = torch.Generator().manual_seed(0)
    canvases = [torch.rand(2, B, SIZE, SIZE, generator=g) for _ in range(TICS)]
    report = {'torch': torch.__version__, 'B': B, 'tics': TICS, 'load_before': os.getloadavg()}
    cpu, cpu_s, box_s = run('cpu', canvases)
    report['cpu_seconds_per_tic'] = float(np.median(cpu_s[1:]))
    report['box_eye_seconds_per_tic'] = float(np.median(box_s[1:]))
    try:
        gpu, gpu_s, _ = run('mps', canvases)
        scale = float(cpu.abs().max())
        diff = (gpu - cpu).abs().amax(dim=tuple(range(1, cpu.dim())))      # per tic
        report.update(mps_seconds_per_tic=float(np.median(gpu_s[1:])),
                      max_diff_relative_by_tic=[float(d) / scale for d in diff],
                      max_diff_relative=float(diff.max()) / scale, finite=bool(torch.isfinite(gpu).all()))
        report['passes'] = report['finite'] and report['max_diff_relative'] <= 1e-5
    except Exception:
        report['mps_error'] = traceback.format_exc()[-1500:].replace(str(ROOT) + '/', '<repo>/')
        report['passes'] = False
    report['load_after'] = os.getloadavg()
    print(json.dumps({k: v for k, v in report.items() if k != 'max_diff_relative_by_tic'}, indent=1))
    (ROOT / 'results/f0_bench_eye.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
