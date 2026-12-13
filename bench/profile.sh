#!/usr/bin/env bash
# Where does the time go at T threads? Symbol breakdown plus counters.
#   bench/profile.sh [model.bin] [n_tokens] [threads]
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${1:-stories110M.bin}"
N="${2:-48}"
T="${3:-8}"
cd "$ROOT"

gcc -Ofast -march=native -pthread -g -fno-omit-frame-pointer -o run_prof run.c -lm

for t in 1 "$T"; do
  echo "########## POOL_THREADS=$t ##########"
  POOL_THREADS=$t perf stat -e cycles,instructions,stalled-cycles-backend,cache-misses,LLC-load-misses \
    ./run_prof "$MODEL" -t 0 -n "$N" -s 42 2>&1 | grep -E "tok/s|cycles|instructions|misses|seconds|insn"
  echo "--- top symbols ---"
  POOL_THREADS=$t perf record -q -F 999 -g -o "perf_$t.data" \
    ./run_prof "$MODEL" -t 0 -n "$N" -s 42 >/dev/null 2>&1
  perf report -i "perf_$t.data" --stdio --no-children --percent-limit 1 2>/dev/null \
    | grep -E '^ +[0-9]' | head -8
done
