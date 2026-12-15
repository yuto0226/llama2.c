#!/usr/bin/env python3
"""Dependency-free SVG charts for paired GPU runs and Nsight kernel totals."""
import argparse
import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median
from gpu_plot import kernel_totals

COLORS = ('#2563eb', '#ea580c', '#16a34a', '#9333ea', '#dc2626', '#0891b2')


def save_svg(path, title, xlabel, ylabel, series):
    width, height = 900, 520
    left, right, top, bottom = 100, 35, 60, 80
    points = [item for _, values in series for item in values]
    if not points:
        return
    xmin, xmax = min(x for x, _ in points), max(x for x, _ in points)
    ymin, ymax = 0, max(y for _, y in points) * 1.1
    if xmax == xmin: xmax += 1
    if ymax == 0: ymax = 1
    px = lambda x: left + (x-xmin)/(xmax-xmin)*(width-left-right)
    py = lambda y: height-bottom-y/ymax*(height-top-bottom)
    bits = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<text x="{width/2}" y="30" text-anchor="middle" font-size="20">{escape(title)}</text>',
            f'<path d="M{left} {top}V{height-bottom}H{width-right}" stroke="#333" fill="none"/>',
            f'<text x="{width/2}" y="{height-18}" text-anchor="middle">{escape(xlabel)}</text>',
            f'<text x="20" y="{height/2}" transform="rotate(-90 20 {height/2})" text-anchor="middle">{escape(ylabel)}</text>']
    for i in range(5):
        value = ymax*i/4
        y = py(value)
        bits.append(f'<line x1="{left}" x2="{width-right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/>')
        bits.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="12">{value:.0f}</text>')
    for x in sorted({x for _, values in series for x, _ in values}):
        bits.append(f'<text x="{px(x):.1f}" y="{height-bottom+22}" text-anchor="middle" font-size="12">{x}</text>')
    for idx, (label, values) in enumerate(series):
        color = COLORS[idx % len(COLORS)]
        coords = ' '.join(f'{px(x):.1f},{py(y):.1f}' for x, y in values)
        bits.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for x, y in values:
            bits.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="4" fill="{color}"/>')
        bits.append(f'<text x="{left+idx*165}" y="{height-52}" fill="{color}" font-size="13">{escape(label)}</text>')
    bits.append('</svg>')
    path.write_text('\n'.join(bits)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    directory = args.directory
    with (directory / 'runs.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    grouped = defaultdict(list)
    for row in rows:
        for metric in ('tok_s', 'wall_ms'):
            grouped[(row['side'], int(row['batch']), metric)].append(float(row[metric]))
    batches = sorted({int(row['batch']) for row in rows})
    for metric, label in [('tok_s', 'Aggregate tok/s'), ('wall_ms', 'CLI wall time (ms)')]:
        series = [(side, [(b, median(grouped[(side,b,metric)])) for b in batches])
                  for side in ('before', 'after')]
        save_svg(directory / f'{metric}.svg', f'{directory.name}: {label}', 'Batch size', label, series)
    for batch in batches:
        totals = {side: kernel_totals(directory, batch, side) for side in ('before','after')}
        if not all(totals.values()): continue
        families = sorted(set(totals['before']) | set(totals['after']))
        series = [(side, [(i+1, totals[side].get(name, 0)) for i, name in enumerate(families)])
                  for side in ('before','after')]
        save_svg(directory / f'b{batch}_kernels.svg', f'{directory.name}: B={batch} kernel totals',
                 'Kernel family: '+', '.join(f'{i+1}={name}' for i,name in enumerate(families)),
                 'GPU kernel time (ms), full process', series)
    for b in batches:
        before, after = (median(grouped[(side,b,'tok_s')]) for side in ('before','after'))
        print(f'B={b}: {before:.2f} -> {after:.2f} tok/s ({(after/before-1)*100:+.2f}%)')


if __name__ == '__main__':
    main()
