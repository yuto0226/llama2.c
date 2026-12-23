#!/usr/bin/env bash
# 03: cache counters for the compiler-vectorised and the hand-written batched
# matmul, user space only, whole run, B = 16 and 32.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M=stories110M.bin
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
echo "node=$(hostname)"
python3 - "$W/auto.c" <<'PY'
import pathlib, sys
L = pathlib.Path("run.c").read_text().split("\n"); fn = None; n = 0
for i, l in enumerate(L):
    if l.startswith("void matmul_kernel(") or l.startswith("static void matmul_group("): fn = 1
    if fn and l.strip() == "#ifdef __AVX512F__":
        L[i] = "#if defined(__AVX512F__) && !defined(NO_HAND)"; n += 1
    if l.startswith("}"): fn = None
assert n == 2, n
pathlib.Path(sys.argv[1]).write_text("\n".join(L))
PY
F="-Ofast -march=native -pthread"
gcc $F -DNO_HAND -o "$W/auto" "$W/auto.c" -lm || exit 1
gcc $F -o "$W/hand" run.c -lm || exit 1
E=cycles:u,instructions:u,L1-dcache-loads:u,L1-dcache-load-misses:u,l2_cache_req_stat.dc_access_in_l2:u,l2_cache_req_stat.dc_hit_in_l2:u
for B in 16 32; do
  for v in auto hand; do
    for r in 1 2 3; do
      POOL_THREADS=8 perf stat -x, -e $E "$W/$v" $M -t 0 -n 64 -s 42 -b $B 2>&1 >/dev/null \
        | awk -F, -v k="${v}_b${B}_r$r" '/tok\/s/ {split($0,a,": "); print "tok_" k "=" a[2]} NF>3 && $1 ~ /^[0-9]+$/ {e=$3; gsub(/[^A-Za-z0-9_]/,"_",e); print e "_" k "=" $1}'
    done
  done
done
