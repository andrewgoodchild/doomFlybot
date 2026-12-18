"""F0c: cut the neuron-to-neuron graph out of the MaleCNS flat files. Self-contained; reads downloaded data:

    ext/venv/bin/python -I flybot/build_graph.py

The weight table covers every segment in the volume (152 million rows, mostly fragments). This keeps the rows whose
two ends are both bodies with status 'Traced', and writes

    ext/data/graph/edges.npz      pre, post (int32 index into nodes), weight (int32 synapse count)
    ext/data/graph/nodes.feather  bodyId, type, superclass, side, hex1, hex2, nt (consensus transmitter)
    results/f0_graph.json         the counts

No sign or gain is chosen here; that belongs to a stage's pre-registration.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'ext' / 'data' / 'malecns_v1'
OUT = ROOT / 'ext' / 'data' / 'graph'
EYE_TYPES = ['R1-R6', 'R7', 'R8', 'L1', 'L2', 'L3', 'L4', 'L5', 'Mi1', 'Tm1', 'Tm2', 'Tm3', 'T4a', 'T4b', 'T4c',
             'T4d', 'T5a', 'T5b', 'T5c', 'T5d']
REFLEX_TYPES = ['LPLC2', 'LPLC1', 'LC4', 'LC6', 'DNp01', 'DNp02', 'DNp04', 'DNp11', 'HSN', 'HSE', 'HSS']


def q(a):
    return {k: float(np.quantile(a, v)) for k, v in (('0.5', 0.5), ('0.9', 0.9), ('0.99', 0.99), ('max', 1.0))}


def main():
    ann = feather.read_table(DATA / 'body-annotations-male-cns-v1.0-minconf-0.5.feather')
    ann = ann.filter(pc.equal(ann['status'], 'Traced'))
    order = np.argsort(ann['bodyId'].to_numpy())
    ids = ann['bodyId'].to_numpy()[order]
    n = len(ids)
    col = lambda name: np.array(ann[name].to_pylist(), dtype=object)[order]
    typ, sup, inst, soma = col('type'), col('superclass'), col('instance'), col('somaSide')
    side = np.array([(i[-1] if i and i[-2:] in ('_L', '_R') else (s or '')) for i, s in zip(inst, soma)], dtype=object)
    hex1 = ann['assignedOlHex1'].to_numpy(zero_copy_only=False)[order]
    hex2 = ann['assignedOlHex2'].to_numpy(zero_copy_only=False)[order]

    nt_t = feather.read_table(DATA / 'body-neurotransmitters-male-cns-v1.0.feather', columns=['body', 'consensus_nt'])
    nb = nt_t['body'].to_numpy(); nv = np.array(nt_t['consensus_nt'].to_pylist(), dtype=object)
    o = np.argsort(nb); nb, nv = nb[o], nv[o]
    pos = np.clip(np.searchsorted(nb, ids), 0, len(nb) - 1)
    nt = np.where(nb[pos] == ids, nv[pos], 'missing').astype(object)

    w = feather.read_table(DATA / 'connectome-weights-male-cns-v1.0-minconf-0.5.feather', memory_map=True)
    total_rows, total_weight = w.num_rows, int(pc.sum(w['weight']).as_py())
    idset = pa.array(ids)
    w = w.filter(pc.and_(pc.is_in(w['body_pre'], value_set=idset), pc.is_in(w['body_post'], value_set=idset)))
    pre = np.searchsorted(ids, w['body_pre'].to_numpy()).astype(np.int32)
    post = np.searchsorted(ids, w['body_post'].to_numpy()).astype(np.int32)
    wt = w['weight'].to_numpy().astype(np.int32)
    self_loops = int((pre == post).sum())

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / 'edges.npz', pre=pre, post=post, weight=wt)
    feather.write_feather(pa.table({'bodyId': ids, 'type': pa.array(typ, pa.string()),
                                    'superclass': pa.array(sup, pa.string()), 'side': pa.array(side, pa.string()),
                                    'hex1': hex1, 'hex2': hex2, 'nt': pa.array(nt, pa.string())}),
                          OUT / 'nodes.feather')

    out_w = np.bincount(pre, wt, n); in_w = np.bincount(post, wt, n)
    out_d = np.bincount(pre, minlength=n); in_d = np.bincount(post, minlength=n)
    by_nt = {k: {'neurons': int((nt == k).sum()), 'share_of_output_weight': float(out_w[nt == k].sum() / wt.sum())}
             for k in sorted(set(nt))}

    def census(names):
        rows = {}
        for name in names:
            m = typ == name
            row = {'cells': int(m.sum()), 'by_side': dict(Counter(side[m]))}
            has = m & ~np.isnan(hex1)
            if has.any():
                row['with_hex'] = int(has.sum())
                row['distinct_hex_by_side'] = {s: len(set(zip(hex1[has & (side == s)], hex2[has & (side == s)])))
                                               for s in ('L', 'R')}
                row['in_weight_median'] = float(np.median(in_w[m])); row['out_weight_median'] = float(np.median(out_w[m]))
            rows[name] = row
        return rows

    dn = np.array([bool(t) and t.startswith('DN') for t in typ])
    report = {
        'neurons': n, 'connections': int(len(wt)), 'synapses': int(wt.sum()), 'self_loops': self_loops,
        'table_rows': total_rows, 'table_synapses': total_weight,
        'share_of_table_synapses_kept': float(wt.sum() / total_weight),
        'connections_at_least': {str(k): int((wt >= k).sum()) for k in (1, 2, 3, 5, 10, 20)},
        'synapse_share_at_least': {str(k): float(wt[wt >= k].sum() / wt.sum()) for k in (2, 3, 5, 10)},
        'neurons_with_no_input': int((in_d == 0).sum()), 'neurons_with_no_output': int((out_d == 0).sum()),
        'in_degree': q(in_d), 'out_degree': q(out_d), 'weight': q(wt),
        'transmitter': by_nt,
        'superclass': dict(Counter(s or 'None' for s in sup).most_common()),
        'hex': {'cells_with_hex': int((~np.isnan(hex1)).sum()),
                'hex1_range': [float(np.nanmin(hex1)), float(np.nanmax(hex1))],
                'hex2_range': [float(np.nanmin(hex2)), float(np.nanmax(hex2))],
                'types_with_hex': dict(Counter(t or 'None' for t in typ[~np.isnan(hex1)]).most_common(40))},
        'eye_types': census(EYE_TYPES), 'reflex_types': census(REFLEX_TYPES),
        'descending': {'cells': int(dn.sum()), 'types': len(set(typ[dn])), 'by_side': dict(Counter(side[dn]))},
    }
    (ROOT / 'results' / 'f0_graph.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ('neurons', 'connections', 'synapses', 'share_of_table_synapses_kept',
                                             'connections_at_least', 'transmitter')}, indent=1))


if __name__ == '__main__':
    main()
