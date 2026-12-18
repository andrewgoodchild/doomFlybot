"""How fast can one step of the core be? The current step against a hand-written GPU kernel (not registered; a tool).

    FLYBOT_THREADS=4 nice -n 10 ext/venv/bin/python -m flybot.bench_spmm                    # real graph and one rewiring
    FLYBOT_THREADS=4 nice -n 10 ext/venv/bin/python -m flybot.bench_spmm --synthetic        # no graph files needed

The step's costly part is x = W r: for every connection, the sender's rate times the connection's value, summed onto
the receiver. flybot/core.py does it as a gather into a [connections, B] temporary and an index_add_ (atomic adds).
Candidates, each checked against that reference on the same inputs:

    index_add_int32   the reference with 32-bit indices (half the index traffic), if this build accepts them
    index_add_sorted  the reference with connections sorted by receiver (fewer atomic collisions, better locality)
    csr_kernel        a Metal kernel, one thread per (receiver, instance), summing that receiver's row in CSR form.
                      No temporary and no atomics; the sum's order differs, so it matches to rounding, not bit for bit

Each case (graph, batch, method) runs in its own process: on 2026-12-15 one GPU fault (the reference at batch 36, a
3.5 GB temporary) left the process's GPU stream dead, and every later case returned NaN in near-zero time.
Temporaries over 2 GB are skipped. Two memory probes repeat Fly.think's pattern (6 chunks of 18, 2 steps each) with
and without waiting for the GPU between chunks, and record the GPU driver's allocation before the final wait.

Short by design (a few minutes of GPU). Writes results/f0_bench_spmm.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
BATCHES = (18, 36, 108)
TEMP_LIMIT = 2e9                                     # bytes: the reference's [connections, B] float32 temporary
CHECK = 4                                           # instances checked against float64
METHODS = ('csr_kernel', 'index_add', 'index_add_sorted', 'index_add_int32')
PROBES = ('think_nosync', 'think_sync')

KERNEL = """
#include <metal_stdlib>
using namespace metal;
// y[i, b] = sum over k in row i of val[k] * x[col[k], b]; x and y are [n, B] row-major
kernel void csr_spmm(device const int*   rowptr [[buffer(0)]],
                     device const int*   col    [[buffer(1)]],
                     device const float* val    [[buffer(2)]],
                     device const float* x      [[buffer(3)]],
                     device float*       y      [[buffer(4)]],
                     device const int*   dims   [[buffer(5)]],      // n, B
                     uint tid [[thread_position_in_grid]]) {
    uint n = dims[0], B = dims[1];
    if (tid >= n * B) return;
    uint i = tid / B, b = tid % B;                // neighbouring threads: the same row, neighbouring instances
    float s = 0.0f;
    for (int k = rowptr[i]; k < rowptr[i + 1]; ++k) s += val[k] * x[(uint)col[k] * B + b];
    y[tid] = s;
}
"""


def sync():
    torch.mps.synchronize()


def timed(fn, reps=5):
    fn(); sync()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1e3)


def graph(spec):
    """(n, pre, post, value) as numpy, value float32."""
    if spec == 'synthetic':
        rng = np.random.default_rng(0)
        n, e = 165_122, 24_500_000
        d = rng.lognormal(0, 1.2, n); d = np.floor(d / d.sum() * e).astype(np.int64)   # skewed in-degree, as in the
        post = rng.permutation(np.repeat(np.arange(n), d)); e = len(post)                # real graph (median 100, max 11.5k)
        return n, rng.integers(0, n, e), post, (rng.standard_normal(e) * 0.01).astype(np.float32)
    from flybot.core import Graph
    g = Graph()
    name, _, seed = spec.partition(':')
    pre, post, value = g.arm(name, int(seed or 0))
    return g.n, pre, post, value


def run_case(spec, B, method):
    """One case in this process -> a row."""
    dev = 'mps'
    n, pre, post, value = graph(spec)
    e = len(pre)
    row = dict(graph=spec, batch=B, method=method)
    if method in METHODS[1:] and e * B * 4 > TEMP_LIMIT:
        return dict(row, skipped=f'temporary {e * B * 4 / 1e9:.2f} GB over the limit')
    r_cpu = torch.rand(n, B, generator=torch.Generator().manual_seed(B))
    r = r_cpu.to(dev)
    if method in PROBES:                            # Fly.think: chunks of 18, two steps each, one wait at the end
        pre_t, post_t = torch.from_numpy(pre.astype(np.int64)).to(dev), torch.from_numpy(post.astype(np.int64)).to(dev)
        val_t = torch.from_numpy(value).to(dev)[:, None]
        sync(); torch.mps.empty_cache(); base = torch.mps.driver_allocated_memory()
        peak, parts = 0, []
        for c in range(0, B, 18):
            rc = r[:, c:c + 18].clone()
            for _ in range(2):
                y = rc[pre_t]; y.mul_(val_t)
                rc = torch.tanh(torch.zeros_like(rc).index_add_(0, post_t, y))
                del y
                peak = max(peak, torch.mps.driver_allocated_memory())
            parts.append(rc)
            if method == 'think_sync':
                sync()
        out = torch.cat(parts, 1); peak = max(peak, torch.mps.driver_allocated_memory()); sync()
        return dict(row, driver_gb_base=base / 2**30, driver_gb_peak_before_wait=peak / 2**30,
                    driver_gb_after_wait=torch.mps.driver_allocated_memory() / 2**30, finite=bool(torch.isfinite(out).all()))
    if method == 'csr_kernel':
        o = np.argsort(post, kind='stable')
        rowptr = np.zeros(n + 1, np.int64); np.add.at(rowptr, post[o] + 1, 1); rowptr = np.cumsum(rowptr)
        rowptr_t = torch.from_numpy(rowptr.astype(np.int32)).to(dev)
        col_t = torch.from_numpy(pre[o].astype(np.int32)).to(dev)
        flat_val = torch.from_numpy(value[o]).to(dev)
        dims = torch.tensor([n, B], dtype=torch.int32, device=dev)
        lib = torch.mps.compile_shader(KERNEL)

        def fn():
            y = torch.empty_like(r)
            lib.csr_spmm(rowptr_t, col_t, flat_val, r, y, dims, threads=n * B)
            return y
    else:
        if method == 'index_add_sorted':
            o = np.argsort(post, kind='stable'); p_, q_, v_ = pre[o], post[o], value[o]
        else:
            p_, q_, v_ = pre, post, value
        dt = torch.int32 if method == 'index_add_int32' else torch.int64
        pre_t = torch.from_numpy(p_.astype(np.int64)).to(dev).to(dt)
        post_t = torch.from_numpy(q_.astype(np.int64)).to(dev).to(dt)
        val_t = torch.from_numpy(v_).to(dev)[:, None]

        def fn():
            y = r[pre_t]; y.mul_(val_t)
            return torch.zeros_like(r).index_add_(0, post_t, y)
    # the truth, for the first CHECK instances (columns are independent): float64 on the CPU
    truth = torch.zeros(n, CHECK, dtype=torch.float64).index_add_(
        0, torch.from_numpy(post.astype(np.int64)),
        r_cpu[:, :CHECK].double()[torch.from_numpy(pre.astype(np.int64))] * torch.from_numpy(value).double()[:, None])
    y = fn(); sync()
    err = float((y[:, :CHECK].cpu().double() - truth).abs().max()) / max(float(truth.abs().max()), 1e-30)
    ms = timed(fn)
    return dict(row, ms=ms, ms_per_instance=ms / B, max_error_relative=err,
                ok=bool(np.isfinite(err) and err < 1e-4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--out', default='results/f0_bench_spmm.json')
    ap.add_argument('--case', help='internal: graph,batch,method; runs one case and prints its row')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('FLYBOT_THREADS', 4)))
    assert torch.backends.mps.is_available(), 'needs the Apple GPU'
    if a.case:
        spec, B, method = a.case.split(',')
        print('ROW ' + json.dumps(run_case(spec, int(B), method)), flush=True)
        return
    specs = ('synthetic',) if a.synthetic else ('real', 'degree:1')
    cases = [(s, B, m) for s in specs for B in BATCHES for m in METHODS] + [(s, 108, p) for s in specs[:1] for p in PROBES]
    rows = []
    report = {'torch': torch.__version__, 'load_before': os.getloadavg(), 'temp_limit_bytes': TEMP_LIMIT, 'rows': rows}
    for spec, B, method in cases:
        p = subprocess.run([sys.executable, '-m', 'flybot.bench_spmm', '--case', f'{spec},{B},{method}'],
                           cwd=ROOT, capture_output=True, text=True)
        got = [l[4:] for l in p.stdout.splitlines() if l.startswith('ROW ')]
        row = json.loads(got[-1]) if got else dict(graph=spec, batch=B, method=method, error=f'exit {p.returncode}',
                                                   stderr_tail=p.stderr[-600:])
        rows.append(row); print(row, flush=True)
        (ROOT / a.out).write_text(json.dumps(report, indent=1))
    report['load_after'] = os.getloadavg()
    (ROOT / a.out).write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
