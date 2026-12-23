#!/usr/bin/env bash
# Hardware ceilings for the CPU slides, on one node: FMA throughput (scalar,
# AVX-512) on all cores and on each core alone, plus STREAM.
# Run from a compute node:  srun --cpus-per-task=8 --time=00:10:00 bash bench/peak.sh
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
echo "node=$(hostname)"
lscpu -e=CPU,CORE,MAXMHZ | awk 'NR>1 {printf "maxmhz_cpu%s=%s\n", $1, $3}'
lscpu | awk -F: '/L3 cache/ {gsub(/^ +/,"",$2); print "l3=" $2}'
gcc -O2 -march=native -fopenmp -o "$W/peak" bench/peak.c -lm || exit 1
for m in s v; do
  echo "peak_${m}_t8=$(OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores "$W/peak" $m 2>/dev/null)"
  for c in 0 1 2 3 4 5 6 7; do echo "peak_${m}_core$c=$(OMP_NUM_THREADS=1 taskset -c $c "$W/peak" $m 2>/dev/null)"; done
done
for t in 1 8; do echo "read_t$t=$(OMP_NUM_THREADS=$t OMP_PROC_BIND=close OMP_PLACES=cores "$W/peak" r 2>/dev/null)"; done
bash bench/stream.sh | grep -v '^node='
