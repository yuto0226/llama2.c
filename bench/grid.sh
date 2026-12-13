#!/usr/bin/env bash
# Aggregate tok/s over the two axes at once: threads (scheduling) x batch.
#   bench/grid.sh [model.bin] [n_tokens]
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
MODEL="${1:-stories110M.bin}"; N="${2:-64}"; REPS="${REPS:-3}"
med() {
  for ((r = 0; r < REPS; r++)); do
    POOL_THREADS="$1" ./run "$MODEL" -t 0 -n "$N" -s 42 -b "$2" 2>&1 >/dev/null \
      | grep -o 'aggregate tok/s: [0-9.]*' | awk '{print $NF}'
  done | sort -g | awk '{a[NR]=$0} END{printf "%.1f", a[int((NR+1)/2)]}'
}
BATCH="${BATCH:-1 2 4 8 16}"
echo "host=$(hostname) nproc=$(nproc) model=$MODEL tokens=$N reps=$REPS"
printf "%-9s" "T \\ B"; for B in $BATCH; do printf "%9s" "B=$B"; done; echo
for T in ${THREADS:-1 2 4 8}; do
  printf "%-9s" "T=$T"
  for B in $BATCH; do printf "%9s" "$(med "$T" "$B")"; done
  echo
done
