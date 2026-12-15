#!/usr/bin/env python3
"""Create a compact result summary and exact memcpy totals from Nsight SQLite."""
import argparse
import csv
from pathlib import Path
import sqlite3
from statistics import median
from gpu_plot import kernel_totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    d = args.directory
    with (d / 'runs.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    batches = sorted({int(r['batch']) for r in rows})
    lines = [f'# {d.name} results', '', 'Median of paired uninstrumented CLI runs. Nsight totals cover the full process, including startup and model loading.', '',
             '| Batch | Before tok/s | After tok/s | Gain | Before wall ms | After wall ms |',
             '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for b in batches:
        def value(side, metric):
            return median(float(r[metric]) for r in rows if int(r['batch']) == b and r['side'] == side)
        old, new = value('before','tok_s'), value('after','tok_s')
        lines.append(f'| {b} | {old:.2f} | {new:.2f} | {(new/old-1)*100:+.2f}% | {value("before","wall_ms"):.1f} | {value("after","wall_ms"):.1f} |')
    lines += ['', '## Nsight Systems GPU kernel totals', '', 'Time in milliseconds for the complete profiled process. Compare corresponding kernel families and inspect the trace for the decode region.', '',
              '| Batch | Side | Projection | FFN | Attention | Argmax | Norm | Other |',
              '| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for b in batches:
        for side in ('before','after'):
            totals = kernel_totals(d,b,side)
            if totals:
                lines.append(f'| {b} | {side} | ' + ' | '.join(f'{totals.get(k,0):.3f}' for k in ('projection','ffn','attention','argmax','norm','other')) + ' |')
    lines += ['', '## Device transfers', '', 'Exact bytes and GPU operation time from the Nsight SQLite export. Includes model upload and other initialization transfers.', '',
              '| Batch | Side | Direction | Count | Bytes | GPU time ms |',
              '| ---: | :--- | :--- | ---: | ---: | ---: |']
    for b in batches:
        for side in ('before','after'):
            db = d / f'b{b}_{side}.sqlite'
            if not db.exists(): continue
            with sqlite3.connect(db) as conn:
                for kind, name in ((1,'H2D'),(2,'D2H')):
                    count, size, ns = conn.execute('SELECT count(*), coalesce(sum(bytes),0), coalesce(sum(end-start),0) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=?',(kind,)).fetchone()
                    lines.append(f'| {b} | {side} | {name} | {count} | {size} | {ns/1e6:.3f} |')
    (d / 'summary.md').write_text('\n'.join(lines)+'\n')
    print(d / 'summary.md')


if __name__ == '__main__':
    main()
