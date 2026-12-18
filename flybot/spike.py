"""A spiking model of the connectome: leaky integrate-and-fire neurons, as in Shiu and others (2024, Nature).

    dv/dt = (V_REST - v + g) / TAU_M        dg/dt = -g / TAU_SYN
    a spike when v >= V_TH; then v = V_RESET and the neuron is silent for T_REF
    each spike of j adds W_SYN * s_j * w_ij to g_i after DELAY

w_ij is the synapse count from j to i, with no division by the receiver's total input; s_j the sign of j's predicted
transmitter (flybot/core.py). The constants are the published ones, not tuned here, and the same for every graph.
Clamped cells (the eye's hand-over, sensory neurons) do not integrate: each fires as a Poisson process at
value * MAX_RATE, value in [0, 1] as in the rate model. Columns of the state are independent instances. Conditions
share their random numbers trial by trial (common random numbers), so a difference between conditions is not
swamped by the clamped cells' own noise.

The synaptic sum runs in a Metal kernel over the graph in CSR form (flybot/bench_spmm.py), on the Apple GPU only.
"""
import numpy as np
import torch

from flybot.bench_spmm import KERNEL

V_REST, V_RESET, V_TH = -52.0, -52.0, -45.0        # mV
TAU_M, TAU_SYN, T_REF, DELAY = 20.0, 5.0, 2.2, 1.8  # ms
W_SYN = 0.275                                      # mV per synapse
DT = 0.1                                           # ms
MAX_RATE = 200.0                                   # Hz, for a clamp value of 1


class Spiking:
    def __init__(self, pre, post, value, n, device='mps', w_syn=W_SYN):
        assert device == 'mps', 'the CSR kernel is Metal only'
        self.n, self.device = n, device
        o = np.argsort(post, kind='stable')
        rowptr = np.zeros(n + 1, np.int64); np.add.at(rowptr, post[o] + 1, 1); rowptr = np.cumsum(rowptr)
        self.rowptr = torch.from_numpy(rowptr.astype(np.int32)).to(device)
        self.col = torch.from_numpy(pre[o].astype(np.int32)).to(device)
        self.val = torch.from_numpy((value[o] * w_syn).astype(np.float32)).to(device)
        self.lib = torch.mps.compile_shader(KERNEL)
        self.delay = int(round(DELAY / DT))
        self.ref_steps = int(round(T_REF / DT))

    def spmm(self, x):
        y = torch.empty_like(x)
        dims = torch.tensor([self.n, x.shape[1]], dtype=torch.int32, device=self.device)
        self.lib.csr_spmm(self.rowptr, self.col, self.val, x.contiguous(), y, dims, threads=self.n * x.shape[1])
        return y

    def run(self, clamp_idx, rates, step_ms, watch, trials, seed=0, free_watch=None):
        """clamp_idx [m]; rates(k) -> [m, C] clamp values for rate step k (each step_ms long), for k in range(K);
        K = rates.steps. Runs C conditions x trials instances; condition c, trial t is column c * trials + t.
        Returns spike counts [len(watch), C * trials, K] and, if free_watch is given, the mean rate in Hz of all
        free neurons and the share above 100 Hz per rate step (for the activity check)."""
        dev, n = self.device, self.n
        C = rates(0).shape[1]
        B = C * trials
        gen = torch.Generator(device=dev); gen.manual_seed(seed)
        v = torch.full((n, B), V_REST, device=dev)
        g = torch.zeros(n, B, device=dev)
        ref = torch.zeros(n, B, device=dev)
        ring = [torch.zeros(n, B, device=dev) for _ in range(self.delay)]
        idx_t = torch.as_tensor(clamp_idx, device=dev)
        watch_t = torch.as_tensor(watch, device=dev)
        free = torch.ones(n, dtype=torch.bool, device=dev); free[idx_t] = False
        decay_g = float(np.exp(-DT / TAU_SYN))
        sub = int(round(step_ms / DT))
        K = rates.steps
        counts = torch.zeros(len(watch), B, K, device=dev)
        activity = []
        for k in range(K):
            p = (rates(k).to(dev) * MAX_RATE * DT / 1000.0).repeat_interleave(trials, 1)     # [m, B]
            tot = torch.zeros(n, B, device=dev)
            for s in range(sub):
                arriving = ring[(k * sub + s) % self.delay]
                g = g * decay_g + self.spmm(arriving)
                live = ref <= 0
                v = torch.where(live, v + DT / TAU_M * (V_REST - v + g), v)
                ref = ref - 1
                spike = (v >= V_TH) & live
                v = torch.where(spike, torch.full_like(v, V_RESET), v)
                ref = torch.where(spike, torch.full_like(ref, self.ref_steps), ref)
                u = torch.rand(len(clamp_idx), trials, generator=gen, device=dev).repeat(1, C)   # shared by conditions
                spike[idx_t] = u < p
                v[idx_t] = V_REST
                sf = spike.float()
                ring[(k * sub + s) % self.delay] = sf
                tot += sf
            counts[:, :, k] = tot[watch_t]
            if free_watch is not None:
                hz = tot[free] * (1000.0 / step_ms)
                activity.append((float(hz.mean()), float((hz > 100).float().mean())))
        return counts, activity
