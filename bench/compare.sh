#!/usr/bin/env bash
# The upstream OpenMP build against run.c's thread pool, median of REPS runs.
# Both decode one sequence, so this isolates the scheduling layer.
#   bench/compare.sh [model.bin] [n_tokens]
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${1:-stories110M.bin}"
N="${2:-64}"
REPS="${REPS:-5}"
cd "$ROOT"

med() {  # $1 binary, $2 thread env var
  local r
  for ((r = 0; r < REPS; r++)); do
    env "$2=$T" "./$1" "$MODEL" -t 0 -n "$N" -s 42 2>&1 \
      | grep -o 'achieved tok/s: [0-9.]*' | awk '{print $NF}'
  done | sort -g | awk '{a[NR]=$0} END{printf "%.2f", a[int((NR+1)/2)]}'
}

echo "host=$(hostname) nproc=$(nproc) model=$MODEL tokens=$N reps=$REPS"
printf "%-8s %10s %10s %8s\n" threads omp pool ratio
for T in ${THREADS:-1 2 4 8 16}; do
  o=$(med run_omp OMP_NUM_THREADS)
  p=$(med run POOL_THREADS)
  printf "%-8d %10s %10s %7sx\n" "$T" "$o" "$p" \
    "$(awk -v a="$p" -v b="$o" 'BEGIN{printf "%.2f", b ? a/b : 0}')"
done
