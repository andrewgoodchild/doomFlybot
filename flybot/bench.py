"""F0b: how fast is one step of the core on this Mac (docs/PREREG.md).

    ext/venv/bin/python flybot/bench.py
    ext/venv/bin/python flybot/bench.py --graph ext/data/graph/edges.npz     # the real graph, to results/f0_bench_real.json

One step is y = W x for a sparse W [n, n] and a state x [n, batch]. W is random with the size of the fly graph, so
this needs no download. Writes results/f0_bench.json. Short by design (about two minutes); the machine is shared.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
N = 165_000
SIZES = {'full_25.6M': 25_600_000, 'pruned_4.6M': 4_600_000}
BATCHES = (1, 16, 72)
THREADS = int(os.environ.get('FLYBOT_THREADS', 4))
BUDGET_MS = 21.6                                  # PREREG F0b: per frame-step
MPS_TEMP_LIMIT = 3e9                              # bytes; the gather path makes an [nnz, batch] float32 temporary


def timed(fn, sync=lambda: None, reps=5):
    fn(); sync()                                   # warm up
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1e3)


def graphs(path):
    """(name, n, row, col, value) with rows sorted; row is the receiving neuron."""
    rng = np.random.default_rng(0)
    if path:
        e = np.load(path)
        o = np.argsort(e['post'], kind='stable')
        r, c = e['post'][o].astype(np.int64), e['pre'][o].astype(np.int64)
        yield f'real_{len(r) / 1e6:.1f}M', int(max(r.max(), c.max())) + 1, r, c, e['weight'][o].astype(np.float32)
        return
    for name, nnz in SIZES.items():
        yield (name, N, np.sort(rng.integers(0, N, nnz)), rng.integers(0, N, nnz),
               rng.standard_normal(nnz).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--graph')
    a = ap.parse_args()
    torch.set_num_threads(THREADS)
    rows_out = []
    report = {'graph_file': a.graph, 'threads': THREADS, 'torch': torch.__version__, 'load_before': os.getloadavg(),
              'budget_ms_per_frame_step': BUDGET_MS, 'rows': rows_out}
    mps = torch.backends.mps.is_available()
    for name, N, r, c, v in graphs(a.graph):
        nnz = len(r)
        crow = np.zeros(N + 1, np.int64); np.add.at(crow, r + 1, 1); crow = np.cumsum(crow)
        W = torch.sparse_csr_tensor(torch.from_numpy(crow), torch.from_numpy(c), torch.from_numpy(v), size=(N, N))
        if mps:
            rg, cg, vg = (torch.from_numpy(a).to('mps') for a in (r, c, v))
        for b in BATCHES:
            x = torch.randn(N, b)
            ms = timed(lambda: W @ x)
            rows_out.append(dict(graph=name, device='cpu', method='sparse_csr', batch=b, ms=ms, ms_per_frame=ms / b))
            print(rows_out[-1], flush=True)
            if not mps:
                continue
            xg = x.to('mps')
            try:                                   # torch's own sparse multiply on the GPU, if this build has it
                Wg = torch.sparse_coo_tensor(torch.stack([rg, cg]), vg, (N, N)).coalesce()
                ms = timed(lambda: torch.sparse.mm(Wg, xg), torch.mps.synchronize)
                rows_out.append(dict(graph=name, device='mps', method='sparse_coo', batch=b, ms=ms, ms_per_frame=ms / b))
            except Exception as e:
                rows_out.append(dict(graph=name, device='mps', method='sparse_coo', batch=b, error=str(e)[:200]))
            print(rows_out[-1], flush=True)
            if nnz * b * 4 > MPS_TEMP_LIMIT:
                rows_out.append(dict(graph=name, device='mps', method='gather_index_add', batch=b,
                                     skipped='temporary over 3 GB'))
            else:
                try:
                    def step():
                        return torch.zeros(N, b, device='mps').index_add_(0, rg, xg[cg] * vg[:, None])
                    ms = timed(step, torch.mps.synchronize)
                    rows_out.append(dict(graph=name, device='mps', method='gather_index_add', batch=b, ms=ms,
                                         ms_per_frame=ms / b))
                except Exception as e:
                    rows_out.append(dict(graph=name, device='mps', method='gather_index_add', batch=b,
                                         error=str(e)[:200]))
            print(rows_out[-1], flush=True)
        if mps:
            del rg, cg, vg
            torch.mps.empty_cache()
    report['load_after'] = os.getloadavg()
    best = {}
    for row in rows_out:
        if 'ms_per_frame' in row and row['ms_per_frame'] < best.get(row['graph'], {'ms_per_frame': 1e9})['ms_per_frame']:
            best[row['graph']] = row
    report['best'] = best
    report['meets_budget'] = {g: row['ms_per_frame'] <= BUDGET_MS for g, row in best.items()}
    out = ROOT / 'results' / ('f0_bench_real.json' if a.graph else 'f0_bench.json')
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({'best': best, 'meets_budget': report['meets_budget']}, indent=1))


if __name__ == '__main__':
    main()
