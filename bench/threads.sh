#!/usr/bin/env bash
# Thread scaling of the chapter-03 build (equal row split) at B = 1, 8, 16, 32:
# 1, 2, 4, 8 threads, runs interleaved, median of REPS.
# Run from a compute node:  srun --cpus-per-task=8 --time=00:10:00 bash bench/threads.sh
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M=stories110M.bin
N=64
REPS=${REPS:-7}
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
echo "node=$(hostname) reps=$REPS"
gcc -Ofast -march=native -pthread -o "$W/cur" run.c -lm || exit 1
tok() { "$@" 2>&1 | grep -oE '(aggregate|achieved) tok/s: [0-9.]*' | tail -1 | awk '{print $NF}'; }
for r in $(seq $REPS); do
  for b in 1 8 16 32; do
    for t in 1 2 4 8; do
      echo "t${t}_b${b} $(POOL_SCHED=static POOL_THREADS=$t tok "$W/cur" $M -t 0 -n $N -s 42 -b $b)" >> "$W/runs"
    done
  done
done
for k in $(awk '{print $1}' "$W/runs" | sort -u); do
  awk -v k=$k '$1==k {print $2}' "$W/runs" | sort -g | awk -v k=$k '{a[NR]=$0} END{printf "%s=%.2f\n%s_range=%.2f-%.2f\n", k, (a[int((NR+1)/2)]+a[int(NR/2)+1])/2, k, a[1], a[NR]}'
done
