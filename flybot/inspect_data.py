"""F0a: what is in the MaleCNS flat files (docs/PREREG.md). Self-contained; reads downloaded data, so run isolated:

    ext/venv/bin/python -I flybot/inspect_data.py

Writes results/f0_import.json. The download page documents no columns for these files, so nothing here assumes a
column name: columns are found by what they hold.
"""
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'ext' / 'data' / 'malecns_v1'
FILES = {
    'annotations': 'body-annotations-male-cns-v1.0-minconf-0.5.feather',
    'transmitters': 'body-neurotransmitters-male-cns-v1.0.feather',
    'weights': 'connectome-weights-male-cns-v1.0-minconf-0.5.feather',
}
TYPES = {  # PREREG F0a: cell types the later stages depend on, as regular expressions on a type name
    'R1-R6': r'^R[1-6](-[1-6])?$', 'L1': r'^L1$', 'L2': r'^L2$', 'L3': r'^L3$', 'Mi1': r'^Mi1$', 'Tm1': r'^Tm1$',
    'T4': r'^T4[a-d]?$', 'T5': r'^T5[a-d]?$', 'LPLC2': r'^LPLC2$', 'LC4': r'^LC4$', 'DNp01': r'^DNp01$',
    'descending (DN*)': r'^DN',
}


def is_text(t):
    return pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_dictionary(t)


def counts(col, top=40):
    vc = pc.value_counts(col.cast(pa.string()) if pa.types.is_dictionary(col.type) else col)
    rows = sorted(((str(v['values']), int(v['counts'])) for v in vc.to_pylist()), key=lambda r: -r[1])
    return {'unique': len(rows), 'top': rows[:top]}


def describe(table):
    out = {'rows': table.num_rows, 'columns': {}}
    for name in table.column_names:
        col = table[name]
        d = {'type': str(col.type), 'nulls': col.null_count}
        if is_text(col.type):
            d.update(counts(col))
        elif pa.types.is_integer(col.type) or pa.types.is_floating(col.type):
            mm = pc.min_max(col).as_py()
            d.update(min=mm['min'], max=mm['max'])
        out['columns'][name] = d
    return out


def main():
    report = {}
    tables = {}
    for key, fname in FILES.items():
        path = DATA / fname
        if not path.exists():
            raise SystemExit(f'missing {path}; run flybot/fetch.sh first')
        tables[key] = feather.read_table(path, memory_map=True)
        report[key] = {'file': fname, 'bytes': path.stat().st_size}
        print(key, tables[key].num_rows, tables[key].schema, flush=True)

    ann = tables['annotations']
    report['annotations'].update(describe(ann))
    report['transmitters'].update(describe(tables['transmitters']))

    # cell types asked for in the pre-registration, looked for in every text column of the annotations
    found = {}
    for name in ann.column_names:
        if not is_text(ann[name].type):
            continue
        vals = ann[name].cast(pa.string())
        hits = {}
        for label, pattern in TYPES.items():
            n = pc.sum(pc.fill_null(pc.match_substring_regex(vals, pattern), False)).as_py() or 0
            if n:
                hits[label] = int(n)
        if hits:
            found[name] = hits
    report['cell_types_by_column'] = found
    report['columns_that_look_like_eye_coordinates'] = [
        c for c in ann.column_names if re.search(r'hex|column|ommat|retin|coord', c, re.I)]
    report['columns_that_look_like_side'] = [c for c in ann.column_names if re.search(r'side|hemi', c, re.I)]

    # the weight table: integer columns are ids or weights; the weight is the one with the small maximum
    w = tables['weights']
    wd = {'rows': w.num_rows, 'columns': {}}
    for name in w.column_names:
        col = w[name]
        d = {'type': str(col.type)}
        if pa.types.is_integer(col.type) or pa.types.is_floating(col.type):
            mm = pc.min_max(col).as_py()
            d.update(min=mm['min'], max=mm['max'])
            if mm['max'] is not None and mm['max'] < 10_000_000:      # a count, not a body id
                q = pc.quantile(col, q=[0.5, 0.9, 0.99, 0.999]).to_pylist()
                d.update(quantiles=dict(zip(['0.5', '0.9', '0.99', '0.999'], q)), sum=pc.sum(col).as_py(),
                         at_least={str(k): int(pc.sum(pc.greater_equal(col, k)).as_py()) for k in (1, 2, 3, 5, 10, 20)})
            else:
                d['unique'] = int(pc.count_distinct(col).as_py())
        elif is_text(col.type):
            d.update(counts(col, top=20))
        wd['columns'][name] = d
    report['weights'].update(wd)

    out = ROOT / 'results' / 'f0_import.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print('wrote', out)


if __name__ == '__main__':
    main()
