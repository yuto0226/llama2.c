#!/usr/bin/env bash
# Follow-up measurements for the CPU slides, all on one node:
#   ceilings (FMA peak, STREAM), batching alone (same scalar binary, B = 1 vs
#   16), 1 rank at B = 4, per-thread busy time per dispatch at B = 1..32, and
#   the KV layout counters (three repetitions).
# The ceilings and the KV counters are their own jobs (bench/peak.sh,
# bench/kvperf.sh): the QOS caps a job at 10 minutes.
# Run from a compute node:  srun --cpus-per-task=8 --time=00:10:00 bash bench/verify.sh
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M=stories110M.bin
N=64
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
F="-Ofast -march=native -pthread"
med() {
  for r in 1 2 3 4 5; do
    "$@" 2>&1 | grep -oE '(aggregate|achieved) tok/s: [0-9.]*' | tail -1 | awk '{print $NF}'
  done | sort -g | awk '{a[NR]=$0} END{printf "%.2f", a[3]}'
}
echo "rev=$(cat bench/.src/rev 2>/dev/null)"
# batching alone: one scalar binary, only B changes
gcc $F -mno-avx512f -fno-tree-vectorize -o "$W/scalar" run.c -lm || exit 1
gcc $F -o "$W/cur" run.c -lm || exit 1
for B in 1 16; do echo "scalar_t8_b$B=$(POOL_THREADS=8 med "$W/scalar" $M -t 0 -n $N -s 42 -b $B)"; done
for B in 4 32; do echo "cur_t8_b$B=$(POOL_THREADS=8 med "$W/cur" $M -t 0 -n $N -s 42 -b $B)"; done
# per-thread busy time inside each dispatch, split by task kind
python3 - "$W" <<'PY'
import pathlib, sys
W = pathlib.Path(sys.argv[1]); s = pathlib.Path("run.c").read_text()
a = "static void pool_chunk(const Task* t, int id, int n) {\n"
assert s.count(a) == 1
s = s.replace(a, '''static double g_busy[64][2];
static double thr_now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static void pool_chunk_inner(const Task* t, int id, int n);
static void pool_chunk(const Task* t, int id, int n) {
    double t0 = thr_now();
    pool_chunk_inner(t, id, n);
    g_busy[id][t->kind == TASK_MATMUL ? 0 : 1] += thr_now() - t0;
}
static void pool_chunk_inner(const Task* t, int id, int n) {
''', 1)
b = '            fprintf(stderr, "achieved tok/s: %f\\n", (pos - 1) / secs);'
assert s.count(b) == 1
s = s.replace(b, '''            for (int i = 0; i < pool.nthreads; i++)
                fprintf(stderr, "busy%d: %.4f %.4f\\n", i, g_busy[i][0], g_busy[i][1]);
''' + b, 1)
(W / "cur_thr.c").write_text(s)
PY
gcc $F -o "$W/cur_thr" "$W/cur_thr.c" -lm || exit 1
for B in 1 16 32; do
  POOL_THREADS=8 "$W/cur_thr" $M -t 0 -n $N -s 42 -b $B 2>&1 >/dev/null \
    | awk -v B=$B '/^busy[0-9]+:/ {id=substr($1,5,length($1)-5); printf "busy_b%s_t%s_mm=%s busy_b%s_t%s_attn=%s\n", B, id, $2, B, id, $3}'
done
