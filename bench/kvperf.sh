#!/usr/bin/env bash
# Hardware counters behind the KV layout slide: the commit before and after
# 7af7983 at context 256, B = 16, 8 threads. attn_kernel is kept out of line
# so perf can attribute events to it; counts are user space only.
# Three repetitions.
# Run from a compute node:  srun --cpus-per-task=8 --time=00:10:00 bash bench/kvperf.sh
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M=stories110M.bin
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
command -v perf >/dev/null || { echo "perf missing"; exit 1; }
echo "node=$(hostname)"
P=10007
for v in before_kv after_kv; do
  sed 's/^static void attn_kernel(/__attribute__((noinline)) static void attn_kernel(/' "bench/.src/$v.c" > "$W/$v.c"
  grep -q 'noinline)) static void attn_kernel' "$W/$v.c" || { echo "no attn_kernel in $v"; exit 1; }
  gcc -Ofast -march=native -pthread -g -o "$W/$v" "$W/$v.c" -lm || exit 1
done
for r in 1 2 3; do
for v in before_kv after_kv; do
  echo "tok_s_${v}_r$r=$(env POOL_THREADS=8 "$W/$v" $M -t 0 -n 256 -s 42 -b 16 2>&1 | grep -oE 'tok/s: [0-9.]*' | tail -1 | awk '{print $NF}')"
  for e in cycles instructions L1-dcache-loads L1-dcache-load-misses cache-misses dTLB-load-misses; do
    perf record -q -e $e:u -c $P -o "$W/d" -- env POOL_THREADS=8 "$W/$v" $M -t 0 -n 256 -s 42 -b 16 >/dev/null 2>&1
    perf report -i "$W/d" --no-children --sort=symbol -n --stdio 2>/dev/null | awk -v k="${e//-/_}_$v" -v P=$P '
      /^ *[0-9.]+%/ {tot+=$2; if ($0 ~ /attn_kernel/) a=$2}
      END {printf "%s_attn_r%s=%.0f %s_total_r%s=%.0f\n", k, R, a*P, k, R, tot*P}' R=$r
  done
done
done
