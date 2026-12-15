#!/usr/bin/env python3
"""Export selected Nsight Compute metrics from an .ncu-rep into a small CSV."""
import argparse
import csv
import io
from pathlib import Path
import subprocess

METRICS = (
    'gpu__time_duration.sum',
    'launch__registers_per_thread',
    'launch__shared_mem_per_block_allocated',
    'sm__warps_active.avg.pct_of_peak_sustained_active',
    'dram__bytes_op_read.sum',
    'dram__bytes_op_write.sum',
    'lts__t_sectors_srcunit_tex_op_read.sum',
    'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum',
    'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum',
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('report', type=Path)
    args = p.parse_args()
    result = subprocess.run(['ncu', '--import', str(args.report), '--page', 'raw', '--csv'],
                            capture_output=True, text=True, check=True)
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    if len(rows) < 2:
        raise SystemExit('No Nsight Compute kernel metrics found')
    values = rows[-1]
    target = args.report.with_suffix('.metrics.csv')
    with target.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['kernel', 'metric', 'value', 'unit'])
        for metric in METRICS:
            if metric in values:
                writer.writerow([values['Kernel Name'], metric, values[metric], rows[0][metric]])
    print(target)


if __name__ == '__main__':
    main()
