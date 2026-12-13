#!/usr/bin/env bash
# Cycles against instructions, which is what tells memory stalls from real
# work. Only these two events, so the counters are exact: asking for more
# makes perf time-share them and report extrapolated values.
#   bench/profile.sh [model.bin] [n_tokens] [threads] [batch]
. "$(dirname "$0")/lib.sh"
command -v perf >/dev/null || { echo "perf not found; run this on a cluster node" >&2; exit 1; }

T="${3:-8}"
B="${4:-1}"

gcc -Ofast -march=native -pthread -g -o run_prof run.c -lm

for t in 1 "$T"; do
  echo "########## POOL_THREADS=$t  B=$B ##########"
  POOL_THREADS=$t perf stat -e cycles,instructions \
    ./run_prof "$MODEL" -t 0 -n "$N" -s "$SEED" -b "$B" 2>&1 \
    | grep -E "tok/s|cycles|instructions|insn|seconds time"
done
