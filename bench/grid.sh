#!/usr/bin/env bash
# Aggregate tok/s over both axes at once: threads (scheduling) x batch
#   THREADS="1 2 4 8" BATCH="1 4 16" bench/grid.sh stories110M.bin 64
. "$(dirname "$0")/lib.sh"

BATCH="${BATCH:-1 2 4 8 16 32}"
hdr
printf "%-9s" "T \\ B"; for B in $BATCH; do printf "%9s" "B=$B"; done; echo
for T in ${THREADS:-1 2 4 8}; do
  printf "%-9s" "T=$T"
  for B in $BATCH; do
    printf "%9s" "$(POOL_THREADS=$T med ./run "$MODEL" -t 0 -n "$N" -s "$SEED" -b "$B")"
  done
  echo
done
