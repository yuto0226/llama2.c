#!/usr/bin/env python3
"""Plot paired GPU profile runs and summarize Nsight Systems kernel CSVs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import statistics


def medians(rows, metric):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['stage'], int(row['batch']), row['side'])].append(float(row[metric]))
    return {k: statistics.median(v) for k, v in grouped.items()}


def kernel_totals(directory, batch, side):
    path = directory / f'b{batch}_{side}.cuda_gpu_kern_sum.csv'
    if not path.exists():
        return {}
    lines = path.read_text().splitlines()
    header = next((i for i, line in enumerate(lines) if 'Total Time' in line and 'Name' in line), None)
    if header is None:
        return {}
    totals = defaultdict(float)
    for row in csv.DictReader(lines[header:]):
        name = row.get('Name', '')
        value = row.get('Total Time (ns)', row.get('Total Time', ''))
        if not name or not value:
            continue
        try:
            ns = float(value.replace(',', ''))
        except ValueError:
            continue
        lower = name.lower()
        family = next((label for label, terms in (
            ('ffn', ('ffn_', 'swiglu', 'ffn>')),
            ('projection', ('matvec', 'matmul_tiled', 'gemm', 'gemvx', 'cutlass::kernel2', 'splitkreduce_kernel')),
            ('attention', ('scores_kernel', 'softmax_kernel', 'weighted_sum', 'rope_cache')),
            ('argmax', ('argmax',)),
            ('norm', ('rmsnorm',)),
        ) if any(term in lower for term in terms)), 'other')
        totals[family] += ns / 1e6
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directories', type=Path, nargs='+', help='Stage result directories')
    p.add_argument('--out', type=Path, default=Path('gpu_profile.png'))
    args = p.parse_args()
    rows = []
    for directory in args.directories:
        with (directory / 'runs.csv').open(newline='') as f:
            rows.extend(csv.DictReader(f))
    if not rows: p.error('No run data')
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit('Plotting requires matplotlib: python3 -m pip install matplotlib') from exc
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, ylabel in zip(axes, ('tok_s', 'wall_ms'), ('Aggregate tok/s', 'CLI wall time (ms)')):
        values = medians(rows, metric)
        for stage in sorted({r['stage'] for r in rows}):
            batches = sorted({b for s, b, side in values if s == stage and side == 'before'})
            for side, style in [('before', '--'), ('after', '-')]:
                ax.plot(batches, [values[(stage, b, side)] for b in batches],
                        marker='o', linestyle=style, label=f'{stage} {side}')
        ax.set_xlabel('Batch size'); ax.set_ylabel(ylabel); ax.grid(True, alpha=.3)
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(args.out, dpi=180)
    # Nsight Systems stats cover the whole process, including startup.
    # These bars are diagnostic kernel totals, not decode-only timing.
    for directory in args.directories:
        batches = sorted({int(r['batch']) for r in rows if r['stage'] == directory.name})
        for batch in batches:
            before = kernel_totals(directory, batch, 'before')
            after = kernel_totals(directory, batch, 'after')
            if not before or not after:
                continue
            names = sorted(set(before) | set(after))
            fig2, ax2 = plt.subplots(figsize=(9, 4))
            x = list(range(len(names)))
            ax2.bar([v - .2 for v in x], [before.get(n, 0) for n in names], .4, label='before')
            ax2.bar([v + .2 for v in x], [after.get(n, 0) for n in names], .4, label='after')
            ax2.set_xticks(x, names, rotation=30, ha='right')
            ax2.set_ylabel('Total GPU kernel time (ms), full process')
            ax2.set_title(f'{directory.name} B={batch}')
            ax2.legend(); fig2.tight_layout()
            fig2.savefig(args.out.with_name(f'{args.out.stem}_{directory.name}_b{batch}_kernels.png'), dpi=180)
            plt.close(fig2)
    for stage in sorted({r['stage'] for r in rows}):
        vals = medians(rows, 'tok_s')
        for b in sorted({batch for s, batch, side in vals if s == stage}):
            before, after = vals[(stage, b, 'before')], vals[(stage, b, 'after')]
            print(f'{stage:16} B={b:3} before={before:10.2f} after={after:10.2f} gain={(after/before-1)*100:7.2f}%')
    print(args.out)


if __name__ == '__main__':
    main()
