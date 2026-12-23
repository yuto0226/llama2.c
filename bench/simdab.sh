#!/usr/bin/env bash
# 03: the batched code with vectorisation off, with only the compiler's
# auto-vectorisation (hand-written batch paths compiled out), and with the
# hand-written batch-axis AVX-512 kernels; runs interleaved.
# Uses the chapter-03 equal row split (POOL_SCHED=static) unless POOL_SCHED is set.
# Run from a compute node:  srun --cpus-per-task=8 --time=00:10:00 bash bench/simdab.sh
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M=stories110M.bin
N=64
REPS=${REPS:-7}
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
echo "node=$(hostname) reps=$REPS"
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
gcc $F -mno-avx512f -fno-tree-vectorize -o "$W/scalar" run.c -lm || exit 1
gcc $F -DNO_HAND -o "$W/auto" "$W/auto.c" -lm || exit 1
gcc $F -o "$W/hand" run.c -lm || exit 1
tok() { "$@" 2>&1 | grep -oE '(aggregate|achieved) tok/s: [0-9.]*' | tail -1 | awk '{print $NF}'; }
for B in 1 16 32; do
  for r in $(seq $REPS); do
    for v in scalar auto hand; do
      echo "$v $B $(POOL_SCHED=${POOL_SCHED:-static} POOL_THREADS=8 tok "$W/$v" $M -t 0 -n $N -s 42 -b $B)" >> "$W/runs"
    done
  done
  for v in scalar auto hand; do
    awk -v v=$v -v b=$B '$1==v && $2==b {print $3}' "$W/runs" | sort -g | awk -v k="simd_${v}_b$B" '{a[NR]=$0} END{printf "%s=%.2f\n%s_range=%.2f-%.2f\n", k, (a[int((NR+1)/2)]+a[int(NR/2)+1])/2, k, a[1], a[NR]}'
  done
done
