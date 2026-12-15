#!/usr/bin/env python3
"""Paired CPU KV cache experiments on one allocated Slurm node per part."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
PARTS = {
    'layout': [('before', 'ce77ef4', []), ('after', '7af7983', [])],
    'fp16': [('fp32', '4f2b66d', []), ('fp16', '4f2b66d', ['-DKV_FP16'])],
}
RATE = re.compile(r'aggregate tok/s:\s*([0-9.]+)')


def call(cmd, **kwargs):
    return subprocess.run(cmd, check=True, cwd=ROOT, **kwargs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('part', choices=PARTS)
    p.add_argument('--model', type=Path, default=ROOT / 'stories15M.bin')
    p.add_argument('--tokens', type=int, default=256)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--reps', type=int, default=7)
    a = p.parse_args()
    model = a.model.resolve()
    if not model.is_file(): p.error(f'model missing: {model}')
    out = ROOT / 'results' / 'cpu' / 'kv_cache' / a.part
    out.mkdir(parents=True, exist_ok=True)
    build = ROOT / 'build' / 'cpu' / 'kv_cache' / a.part
    build.mkdir(parents=True, exist_ok=True)
    bins, commits = {}, {}
    for side, rev, flags in PARTS[a.part]:
        sha = call(['git', 'rev-parse', f'{rev}^{{commit}}'], capture_output=True,
                   text=True).stdout.strip()
        source = call(['git', 'show', f'{sha}:run.c'], capture_output=True).stdout
        src = build / f'{side}.c'
        src.write_bytes(source)
        binary = build / side
        call(['gcc', '-Ofast', '-march=native', '-pthread', '-g', *flags,
              str(src), '-lm', '-o', str(binary)])
        bins[side], commits[side] = binary, sha
    meta = dict(part=a.part, commits=commits, model=model.name,
                model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                tokens=a.tokens, batch=a.batch, threads=a.threads, reps=a.reps,
                seed=42, host=os.uname().nodename,
                slurm_job_id=os.getenv('SLURM_JOB_ID'),
                cpu=call(['lscpu'], capture_output=True, text=True).stdout.split('Model name:')[1].splitlines()[0].strip(),
                gcc=call(['gcc', '-dumpfullversion'], capture_output=True, text=True).stdout.strip(),
                nsys=call(['nsys', '--version'], capture_output=True, text=True).stdout.strip())
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    env = dict(os.environ, POOL_THREADS=str(a.threads))
    rows = []
    sides = [x[0] for x in PARTS[a.part]]
    for rep in range(a.reps):
        for side in (sides if rep % 2 == 0 else sides[::-1]):
            cmd = [str(bins[side]), str(model), '-t', '0', '-n', str(a.tokens),
                   '-s', '42', '-b', str(a.batch)]
            start = time.perf_counter()
            proc = call(cmd, capture_output=True, env=env)
            wall = (time.perf_counter() - start) * 1000
            stderr = proc.stderr.decode()
            matches = RATE.findall(stderr)
            if not matches: raise RuntimeError(f'no throughput from {side}: {stderr}')
            rows.append(dict(side=side, rep=rep + 1, aggregate_tok_s=matches[-1],
                             wall_ms=round(wall, 3),
                             stdout_sha256=hashlib.sha256(proc.stdout).hexdigest()))
    with (out / 'runs.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    for side in sides:
        cmd = [str(bins[side]), str(model), '-t', '0', '-n', str(a.tokens),
               '-s', '42', '-b', str(a.batch)]
        with (out / f'{side}.nsys.log').open('w') as log:
            call(['nsys', 'profile', '--trace=none', '--sample=process-tree',
                  f'--output={out / side}', '--force-overwrite=true', *cmd],
                 stdout=subprocess.DEVNULL, stderr=log, env=env)
    print(out / 'runs.csv')


if __name__ == '__main__':
    main()
