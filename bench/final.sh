#!/usr/bin/env bash
# Summary: the original (upstream, OpenMP, B = 1) against the final build at
# B = 32, default split and the equal split, runs interleaved in one job.
# Run from a compute node:  srun --cpus-per-task=8 --time=00:10:00 bash bench/final.sh
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M=stories110M.bin
N=64
REPS=${REPS:-9}
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
echo "node=$(hostname) reps=$REPS"
gcc -Ofast -fopenmp -march=native -o "$W/up" bench/.src/up.c -lm || exit 1
gcc -Ofast -march=native -pthread -o "$W/cur" run.c -lm || exit 1
tok() { "$@" 2>&1 | grep -oE '(aggregate|achieved) tok/s: [0-9.]*' | tail -1 | awk '{print $NF}'; }
for r in $(seq $REPS); do
  echo "up_b1 $(OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores tok "$W/up" $M -t 0 -n $N -s 42)" >> "$W/runs"
  echo "cur_b1 $(POOL_THREADS=8 tok "$W/cur" $M -t 0 -n $N -s 42 -b 1)" >> "$W/runs"
  echo "cur_b32 $(POOL_THREADS=8 tok "$W/cur" $M -t 0 -n $N -s 42 -b 32)" >> "$W/runs"
  echo "static_b32 $(POOL_SCHED=static POOL_THREADS=8 tok "$W/cur" $M -t 0 -n $N -s 42 -b 32)" >> "$W/runs"
done
for k in up_b1 cur_b1 cur_b32 static_b32; do
  awk -v k=$k '$1==k {print $2}' "$W/runs" | sort -g | awk -v k=$k '{a[NR]=$0} END{printf "final_%s=%.2f\nfinal_%s_range=%.2f-%.2f\n", k, (a[int((NR+1)/2)]+a[int(NR/2)+1])/2, k, a[1], a[NR]}'
done
