#!/usr/bin/env python3
"""Export Nsight Systems CPU IP samples into a per-symbol CSV."""
import argparse
import csv
from pathlib import Path
import sqlite3
import subprocess
import tempfile


def main():
    p = argparse.ArgumentParser()
    p.add_argument('report', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix='nsys-cpu-') as tmp:
        db = Path(tmp) / 'report.sqlite'
        subprocess.run(['nsys', 'export', '--type=sqlite', f'--output={db}',
                        str(args.report)], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        con = sqlite3.connect(db)
        rows = con.execute('''
            SELECT COALESCE(s.value, '[unresolved]') AS symbol, COUNT(*) AS samples
            FROM SAMPLING_CALLCHAINS c LEFT JOIN StringIds s ON s.id=c.symbol
            WHERE c.stackDepth=0 GROUP BY symbol ORDER BY samples DESC
        ''').fetchall()
    total = sum(n for _, n in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['symbol', 'samples', 'percent_of_ip_samples'])
        for name, count in rows:
            w.writerow([name, count, round(100 * count / total, 2)])
    print(f'{total} CPU IP samples -> {args.output}')


if __name__ == '__main__':
    main()
