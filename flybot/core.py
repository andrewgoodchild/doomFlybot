"""The core: the MaleCNS graph run as a fixed rate network, and the rewired graphs it is compared with.

    r <- (1 - a) r + a tanh(relu(g * sum_j s_j w_ij r_j / in_i))

w_ij is the synapse count from j to i, in_i the total synapses onto i, s_j the sign of j's transmitter, g one global
gain, a the leak. Clamped cells (the eye's hand-over) are overwritten after every step. Nothing is trained.
"""
from pathlib import Path

import numpy as np
import pyarrow.feather as feather
import torch

ROOT = Path(__file__).resolve().parent.parent
G = ROOT / 'ext' / 'data' / 'graph'
SIGN = {'acetylcholine': 1.0, 'gaba': -1.0, 'glutamate': -1.0, 'histamine': -1.0}     # PREREG: everything else is 0
ALPHA = 0.5                                                                         # a 20 ms leak at a 10 ms step
ARMS = ('real', 'weights', 'signs', 'degree', 'type', 'typecol', 'random')


class Graph:
    def __init__(self):
        t = feather.read_table(G / 'nodes.feather')
        col = lambda name: np.array(t[name].to_pylist(), dtype=object)
        self.type, self.superclass, self.side, self.nt = col('type'), col('superclass'), col('side'), col('nt')
        self.hex1 = t['hex1'].to_numpy(zero_copy_only=False)
        self.hex2 = t['hex2'].to_numpy(zero_copy_only=False)
        self.n = len(self.type)
        e = np.load(G / 'edges.npz')
        self.pre, self.post, self.weight = e['pre'].astype(np.int64), e['post'].astype(np.int64), e['weight']
        self.sign = np.array([SIGN.get(x, 0.0) for x in self.nt], np.float32)
        self._blocks = {}                          # 'type' / 'typecol' -> (block, by_block); the same for every seed

    def blocks(self, name):
        """For 'type' and 'typecol': each connection's block, and the connections sorted by block (stable). Neither
        depends on the seed, so they are made once per graph and reused by every seed."""
        if name not in self._blocks:
            label = np.array([t if t else f'None:{s}' for t, s in zip(self.type, self.superclass)], dtype=object)
            _, code = np.unique(label, return_inverse=True)
            if name == 'type':                     # the type pair
                block = code[self.pre] * (code.max() + 1) + code[self.post]
            else:                                  # the sender's type, and the receiver's type, side and eye column
                from flybot.p_stage import motion_columns
                h1, h2 = motion_columns(self)
                where = np.where(np.isnan(h1), -1, h1 * 100 + h2).astype(np.int64)
                label = np.array([f'{t or "None"}|{s}|{d}|{c}' for t, s, d, c in
                                  zip(self.type, self.superclass, self.side, where)], dtype=object)
                _, place = np.unique(label, return_inverse=True)       # receivers are swapped only inside one of these
                block = code[self.pre] * (place.max() + 1) + place[self.post]
            self._blocks[name] = block, np.argsort(block, kind='stable')
        return self._blocks[name]

    def arm(self, name, seed=0, normalise=True):
        """(pre, post, value) for one arm of the null ladder. value is sign * weight / total input of the receiver,
        or sign * weight (the synapse count) with normalise=False, for the spiking model (flybot/spike.py)."""
        rng = np.random.default_rng(seed)
        pre, post, w, sign = self.pre, self.post, self.weight.astype(np.float32), self.sign
        if name == 'weights':                      # the graph kept, strengths permuted across connections
            w = rng.permutation(w)
        elif name == 'signs':                      # which neurons excite and inhibit permuted
            sign = rng.permutation(sign)
        elif name == 'degree':                     # every sender keeps its connections, receivers are permuted
            post = rng.permutation(post)
        elif name in ('type', 'typecol'):          # receivers permuted among connections of the same type pair;
            block, by_block = self.blocks(name)    # typecol: the receiver also keeps its side and eye column
            order = np.lexsort((rng.random(len(block)), block))      # sorted by block, random inside each block
            post = post.copy()
            post[by_block] = self.post[order]
        elif name == 'random':                     # only the numbers of neurons and connections are kept
            pre, post, w = rng.integers(0, self.n, len(pre)), rng.integers(0, self.n, len(pre)), rng.permutation(w)
        elif name != 'real':
            raise ValueError(name)
        self.moved = float((post != self.post).mean())                # share of connections with a new receiver
        total = np.bincount(post, w, self.n).astype(np.float32)
        value = sign[pre] * w / np.maximum(total[post], 1.0) if normalise else sign[pre] * w
        keep = value != 0
        return pre[keep], post[keep], value[keep]


class Core:
    def __init__(self, pre, post, value, n, device):
        self.n, self.device = n, device
        self.pre = torch.from_numpy(pre).to(device)
        self.post = torch.from_numpy(post).to(device)
        self.value = torch.from_numpy(value).to(device)[:, None]

    def step(self, r, gain, clamp_idx=None, clamp_val=None):
        """r [n, B]; gain a float or [1, B]; clamp_val [m, B]."""
        y = r[self.pre]                             # a new [connections, B] tensor (a gather, not a view)
        y.mul_(self.value)                          # in place: one such temporary in place of two
        x = torch.zeros_like(r).index_add_(0, self.post, y)
        r = (1 - ALPHA) * r + ALPHA * torch.tanh(torch.relu(gain * x))
        if clamp_idx is not None:
            r[clamp_idx] = clamp_val
        return r
