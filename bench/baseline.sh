#!/usr/bin/env bash
# Thread-scaling sweep over the upstream baselines, the reference these
# optimisations are measured against.
#   REPS=9 THREADS="1 2 4 8" bench/baseline.sh stories110M.bin 128
. "$(dirname "$0")/lib.sh"

NCPU=$(nproc)
THREADS="${THREADS:-$(awk -v n="$NCPU" 'BEGIN{
  for (t = 1; t <= n; t *= 2) printf "%d ", t
  if (t / 2 != n) printf "%d ", n
  printf "%d", 2 * n            # oversubscribed, to show negative scaling
}')}"

hdr
printf "%-14s %8s %9s %9s\n" config threads tok/s speedup
BASE=$(med ./run_O3 "$MODEL" -t 0 -n "$N" -s "$SEED")
row() { printf "%-14s %8s %9s %8.2fx\n" "$1" "$2" "$3" \
          "$(awk -v a="$3" -v b="$BASE" 'BEGIN{print b ? a/b : 0}')"; }

row "gcc -O3"    1 "$BASE"
row "gcc -Ofast" 1 "$(med ./run_Ofast "$MODEL" -t 0 -n "$N" -s "$SEED")"
for T in $THREADS; do
  export OMP_NUM_THREADS=$T
  row "+ -fopenmp" "$T" "$(med ./run_omp "$MODEL" -t 0 -n "$N" -s "$SEED")"
done
