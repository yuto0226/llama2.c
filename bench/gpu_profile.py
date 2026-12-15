#!/usr/bin/env python3
"""Build historical CUDA commits and record paired decoding/profile runs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
STAGES = ROOT / 'bench' / 'gpu_stages'
RATE = re.compile(r'aggregate tok/s:\s*([0-9.]+)|achieved tok/s:\s*([0-9.]+)')


def run(cmd, *, cwd=None, stdout=None):
    return subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE if stdout is None else stdout,
                          stderr=subprocess.PIPE, text=True, check=True)


def require(tool):
    if shutil.which(tool) is None:
        raise SystemExit(f'Required tool unavailable: {tool}')


def snapshot(rev, directory):
    # Extract only tracked files. Resolve the revision first so a malformed name cannot
    # become an archive option or silently select a local, uncommitted checkout.
    sha = run(['git', 'rev-parse', '--verify', f'{rev}^{{commit}}'], cwd=ROOT).stdout.strip()
    archive = subprocess.run(['git', 'archive', '--format=tar', sha], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    with tarfile.open(fileobj=__import__('io').BytesIO(archive.stdout)) as tar:
        tar.extractall(directory, filter='data')
    return sha


def build(rev, target, directory, arch):
    directory.mkdir(parents=True)
    sha = snapshot(rev, directory)
    run(['make', target, f'CUDA_ARCH={arch}'], cwd=directory)
    executable = {'runopt': 'run', 'cuda': 'run_cuda', 'cublas': 'run_cublas'}[target]
    return sha, directory / executable


def decode(binary, model, batch, steps, seed, log):
    cmd = [str(binary), str(model), '-t', '0', '-s', str(seed), '-n', str(steps), '-b', str(batch)]
    started = time.perf_counter()
    with log.open('w') as out:
        proc = subprocess.run(cmd, stdout=out, stderr=subprocess.PIPE, text=True)
    wall_ms = (time.perf_counter() - started) * 1000
    if proc.returncode:
        raise RuntimeError(f'{binary.name} failed; see {log}: {proc.stderr[-1500:]}')
    matches = RATE.findall(proc.stderr)
    if not matches:
        raise RuntimeError(f'No tok/s in {binary.name} output: {proc.stderr[-1000:]}')
    digest = hashlib.sha256(log.read_bytes()).hexdigest()
    return float(next(v for v in matches[-1] if v)), wall_ms, digest


def profile_nsys(binary, model, batch, steps, seed, outdir, label):
    prefix = outdir / label
    scratch = outdir / 'nsys_tmp'
    scratch.mkdir(exist_ok=True)
    cmd = ['nsys', 'profile', '--trace=cuda,nvtx,osrt', '--sample=none',
           '--force-overwrite=true', '-o', str(prefix), str(binary), str(model),
           '-t', '0', '-s', str(seed), '-n', str(steps), '-b', str(batch)]
    with (outdir / f'{label}.nsys.log').open('w') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, 'TMPDIR': str(scratch)})
    report = prefix.with_suffix('.nsys-rep')
    for name in ('cuda_gpu_kern_sum', 'cuda_gpu_mem_time_sum', 'cuda_gpu_mem_size_sum',
                 'cuda_api_sum'):
        with (outdir / f'{label}.{name}.csv').open('w') as out:
            proc = subprocess.run(['nsys', 'stats', '--force-export=true',
                                   '--report', name, '--format', 'csv',
                                   str(report)], stdout=out, stderr=subprocess.PIPE, text=True,
                                  env={**os.environ, 'TMPDIR': str(scratch)})
            if proc.returncode:
                raise RuntimeError(f'nsys stats {name}: {proc.stderr}')


def profile_ncu(binary, model, batch, steps, seed, outdir, label, kernel):
    if not kernel:
        return
    require('ncu')
    cmd = ['ncu', '--set', 'full', '--target-processes', 'all',
           '--kernel-name', f'regex:{kernel}', '--launch-count', '1',
           '--export', str(outdir / label), '--force-overwrite',
           str(binary), str(model), '-t', '0', '-s', str(seed), '-n', str(steps), '-b', str(batch)]
    with (outdir / f'{label}.ncu.log').open('w') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not (outdir / f'{label}.ncu-rep').is_file():
        raise RuntimeError(f'Nsight Compute captured no kernel; inspect {outdir / (label + ".ncu.log")}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, choices=sorted(x.stem for x in STAGES.glob('*.json')))
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('build/gpu_profiles'))
    p.add_argument('--arch', default='sm_120')
    p.add_argument('--batch', type=int, nargs='+', default=[1, 4, 8, 16, 32, 64, 128])
    p.add_argument('--steps', type=int, default=128)
    p.add_argument('--reps', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--nsys', action='store_true', help='One uninstrumented trace per side and batch')
    p.add_argument('--ncu-kernel', help='Regex matching a representative kernel; profile one launch')
    p.add_argument('--ncu-side', choices=['before', 'after', 'both'], default='both',
                   help='Which side to inspect with Nsight Compute')
    args = p.parse_args()
    require('git'); require('make'); require('nvcc')
    if args.nsys: require('nsys')
    model = args.model.resolve()
    if not model.is_file(): p.error(f'Model not found: {model}')
    if args.steps < 2 or args.reps < 1 or any(b < 1 for b in args.batch):
        p.error('steps must be >=2, reps >=1 and batches >=1')
    stage = json.loads((STAGES / f'{args.stage}.json').read_text())
    out = args.out.resolve() / args.stage
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='llama-gpu-profile-') as tmp:
        builds = {}
        for side in ('before', 'after'):
            spec = stage[side]
            builds[side] = build(spec['rev'], spec.get('target', 'cuda'),
                                 Path(tmp) / side, args.arch)
        metadata = dict(stage=stage, commits={k: v[0] for k, v in builds.items()},
                        model=str(model), arch=args.arch, batches=args.batch,
                        steps=args.steps, reps=args.reps, seed=args.seed,
                        slurm_job_id=os.getenv('SLURM_JOB_ID'),
                        slurm_cpus_per_task=os.getenv('SLURM_CPUS_PER_TASK'),
                        pool_threads=os.getenv('POOL_THREADS'))
        if shutil.which('nvidia-smi'):
            gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version',
                                  '--format=csv,noheader'], capture_output=True, text=True)
            if gpu.returncode == 0:
                metadata['gpu'] = gpu.stdout.strip()
        (out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        rows = []
        for batch in args.batch:
            for rep in range(args.reps):
                # Alternate order to reduce temperature and clock drift bias.
                for side in (('before', 'after') if rep % 2 == 0 else ('after', 'before')):
                    sha, binary = builds[side]
                    label = f'b{batch}_r{rep}_{side}'
                    rate, wall_ms, digest = decode(binary, model, batch, args.steps, args.seed,
                                                   out / f'{label}.stdout.txt')
                    rows.append(dict(stage=args.stage, side=side, sha=sha, batch=batch,
                                     rep=rep, tok_s=rate, wall_ms=round(wall_ms, 3),
                                     stdout_sha256=digest))
                if rows[-1]['stdout_sha256'] != rows[-2]['stdout_sha256']:
                    raise RuntimeError(f'Greedy output mismatch at batch={batch}, rep={rep}; see stdout files')
            for side in ('before', 'after'):
                _, binary = builds[side]
                label = f'b{batch}_{side}'
                if args.nsys and stage[side].get('target', 'cuda') != 'runopt':
                    profile_nsys(binary, model, batch, args.steps, args.seed, out, label)
                if (args.ncu_kernel and args.ncu_side in (side, 'both')
                        and stage[side].get('target', 'cuda') != 'runopt'):
                    profile_ncu(binary, model, batch, args.steps, args.seed, out, label,
                                args.ncu_kernel)
            with (out / 'runs.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader(); writer.writerows(rows)
    print(out / 'runs.csv')


if __name__ == '__main__':
    main()
