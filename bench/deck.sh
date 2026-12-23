#!/usr/bin/env bash
# Every number on the CPU slides, from one revision, one node, one job.
# Run from a compute node:  srun --cpus-per-task=8 --time=00:10:00 bash bench/deck.sh
# Prints key=value lines; the two-node MPI result is bench/mpi.sh's job.
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M=stories110M.bin
N=64
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
export PATH=/opt/nova/openmpi/5.0.10/bin:$PATH
export LD_LIBRARY_PATH=/opt/nova/openmpi/5.0.10/lib:${LD_LIBRARY_PATH:-}

med() {                     # median aggregate tok/s of five runs
  local r
  for r in 1 2 3 4 5; do
    "$@" 2>&1 | grep -oE '(aggregate|achieved) tok/s: [0-9.]*' | tail -1 | awk '{print $NF}'
  done | sort -g | awk '{a[NR]=$0} END{printf "%.2f", a[3]}'
}
medkey() {                  # median of a "name: value" field the binary prints
  local key=$1; shift
  for r in 1 2 3 4 5; do "$@" 2>&1 >/dev/null | grep -oE "$key [0-9.]+" | awk '{print $NF}'; done \
    | sort -g | awk '{a[NR]=$0} END{printf "%.2f", a[3]}'
}
say() { echo "$1=$2"; }

# ---- variants, generated from the sources so they cannot drift ----
# The comparison sources come from git; a copy without .git (as rsynced to the
# cluster) reads them from bench/.src, which bench/deck-sync.sh fills
if git rev-parse --git-dir >/dev/null 2>&1; then
  git show upstream/master:run.c > "$W/up.c"
  git show ce77ef4:run.c > "$W/before_kv.c"
  git show 7af7983:run.c > "$W/after_kv.c"
  REV=$(git rev-parse --short HEAD)
else
  cp bench/.src/up.c bench/.src/before_kv.c bench/.src/after_kv.c "$W"/ || exit 1
  REV=$(cat bench/.src/rev)
fi
python3 - "$W" <<'PY'
import pathlib, re, sys
W = pathlib.Path(sys.argv[1]); src = pathlib.Path("run.c").read_text(); up = (W/"up.c").read_text()
def timers(s, fn, rest_decl):
    return s.replace(fn + " {", """static double sec_mm, sec_cls, sec_attn, sec_all;
static double sec_now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
#define TIMED(acc, stmt) do { double _t0 = sec_now(); stmt; acc += sec_now() - _t0; } while (0)
""" + rest_decl, 1)
# upstream with section timers
u = timers(up, "float* forward(Transformer* transformer, int token, int pos)",
 """static float* forward_inner(Transformer* transformer, int token, int pos);
float* forward(Transformer* transformer, int token, int pos) {
    double t0 = sec_now(); float* r = forward_inner(transformer, token, pos); sec_all += sec_now() - t0; return r;
}
static float* forward_inner(Transformer* transformer, int token, int pos) {""")
for line in re.findall(r"^ +matmul\(s->(?:q|k|v|xb2|hb|hb2|xb), [^\n]*;$", u, re.M):
    u = u.replace(line, re.sub(r"^( +)(matmul\(.*\));$", r"\1TIMED(sec_mm, \2);", line), 1)
u = u.replace("    matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);", "    TIMED(sec_cls, matmul(s->logits, x, w->wcls, p->dim, p->vocab_size));", 1)
u = u.replace("        // multihead attention. iterate over all heads", "        double _ta = sec_now();\n        // multihead attention. iterate over all heads", 1)
u = u.replace("        // final matmul to get the output of the attention", "        sec_attn += sec_now() - _ta;\n        // final matmul to get the output of the attention", 1)
u = u.replace('fprintf(stderr, "achieved tok/s: %f\\n", (pos-1) / (double)(end-start)*1000);',
 'fprintf(stderr, "sec_mm: %.2f sec_cls: %.2f sec_attn: %.2f sec_other: %.2f\\n", 100*sec_mm/sec_all, 100*sec_cls/sec_all, 100*sec_attn/sec_all, 100*(sec_all-sec_mm-sec_cls-sec_attn)/sec_all);\n        fprintf(stderr, "achieved tok/s: %f\\n", (pos-1) / (double)(end-start)*1000);', 1)
assert u.count("TIMED(sec_mm") == 7 and "sec_attn +=" in u
(W/"up_sec.c").write_text(u)
# current run.c with section timers
t = timers(src, "float* forward_batch(Transformer* transformer, int* tokens, int pos, int B)",
 """static float* forward_batch_inner(Transformer* transformer, int* tokens, int pos, int B);
float* forward_batch(Transformer* transformer, int* tokens, int pos, int B) {
    double t0 = sec_now(); float* r = forward_batch_inner(transformer, tokens, pos, B); sec_all += sec_now() - t0; return r;
}
static float* forward_batch_inner(Transformer* transformer, int* tokens, int pos, int B) {""")
for a, b in [("        matmul_group(s->xb, dim, B, qkv, 3);", "        TIMED(sec_mm, matmul_group(s->xb, dim, B, qkv, 3));"),
             ("        pool_dispatch();\n\n        matmul(s->xb2,", "        TIMED(sec_attn, pool_dispatch());\n\n        matmul(s->xb2,"),
             ("        matmul(s->xb2, s->xb, w->wo + l * dim * stride, dim, dim, B);", "        TIMED(sec_mm, matmul(s->xb2, s->xb, w->wo + l * dim * stride, dim, dim, B));"),
             ("        matmul_group(s->xb, dim, B, ffn, 2);", "        TIMED(sec_mm, matmul_group(s->xb, dim, B, ffn, 2));"),
             ("        matmul(s->xb, s->hb, w->w2 + l * dim * weight_stride(hidden_dim), hidden_dim, dim, B);", "        TIMED(sec_mm, matmul(s->xb, s->hb, w->w2 + l * dim * weight_stride(hidden_dim), hidden_dim, dim, B));"),
             ("    matmul(s->logits, s->x, w->wcls, dim, p->vocab_size, B);\n    return s->logits;", "    TIMED(sec_cls, matmul(s->logits, s->x, w->wcls, dim, p->vocab_size, B));\n    return s->logits;")]:
    assert t.count(a) == 1, a[:40]; t = t.replace(a, b, 1)
t = t.replace('            fprintf(stderr, "achieved tok/s: %f\\n", (pos - 1) / secs);',
 '            fprintf(stderr, "sec_mm: %.2f sec_cls: %.2f sec_attn: %.2f sec_other: %.2f\\n", 100*sec_mm/sec_all, 100*sec_cls/sec_all, 100*sec_attn/sec_all, 100*(sec_all-sec_mm-sec_cls-sec_attn)/sec_all);\n            fprintf(stderr, "achieved tok/s: %f\\n", (pos - 1) / secs);', 1)
assert "sec_mm: " in t
(W/"cur_sec.c").write_text(t)
# current run.c with the caller's wait share
old = src[src.index("static void pool_dispatch(void) {"):]; old = old[:old.index("\n}\n") + 3]
new = ('static double g_work_s, g_wait_s;\nstatic double mono(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }\n'
       + old.replace("    pool_chunk(&pool.task, 0, n);                       // caller takes chunk 0",
                     "    double t0 = mono();\n    pool_chunk(&pool.task, 0, n);                       // caller takes chunk 0\n    double t1 = mono();")
            .replace("        if (w < pool.spins) POOL_PAUSE(); else sched_yield();\n    }\n}",
                     "        if (w < pool.spins) POOL_PAUSE(); else sched_yield();\n    }\n    g_work_s += t1 - t0; g_wait_s += mono() - t1;\n}"))
assert "g_wait_s += mono()" in new
w = src.replace(old, new, 1).replace('            fprintf(stderr, "achieved tok/s: %f\\n", (pos - 1) / secs);',
 '            fprintf(stderr, "wait_share: %.2f\\n", 100.0 * g_wait_s / (g_work_s + g_wait_s));\n            fprintf(stderr, "achieved tok/s: %f\\n", (pos - 1) / secs);', 1)
assert "wait_share" in w
(W/"cur_wait.c").write_text(w)
# current run.c dispatching through OpenMP instead of the pool
o = src.replace(old, '''static void pool_dispatch(void) {
    if (!pool.inited) pool_init();
    int n = pool.nthreads;
    if (n == 1) { pool_chunk(&pool.task, 0, 1); return; }
    #pragma omp parallel for schedule(static) num_threads(n)
    for (int id = 0; id < n; id++) pool_chunk(&pool.task, id, n);
}
''', 1)
o = o.replace("    pool_bind(0);\n    for (int i = 1; i < n; i++) {", "    for (int i = 1; i < 0; i++) {", 1)
assert "omp parallel for" in o and "i < 0" in o
(W/"cur_omp.c").write_text(o)
PY
F="-Ofast -march=native -pthread"
gcc -O3 -o "$W/up_o3" "$W/up.c" -lm || exit 1
gcc -Ofast -fopenmp -march=native -o "$W/up_omp" "$W/up.c" -lm || exit 1
gcc -Ofast -fopenmp -march=native -o "$W/up_sec" "$W/up_sec.c" -lm || exit 1
gcc $F -o "$W/cur" run.c -lm || exit 1
gcc $F -mno-avx512f -fno-tree-vectorize -o "$W/scalar" run.c -lm || exit 1
gcc $F -o "$W/cur_sec" "$W/cur_sec.c" -lm || exit 1
gcc $F -o "$W/cur_wait" "$W/cur_wait.c" -lm || exit 1
gcc $F -fopenmp -o "$W/cur_omp" "$W/cur_omp.c" -lm || exit 1
gcc $F -o "$W/before_kv" "$W/before_kv.c" -lm || exit 1
gcc $F -o "$W/after_kv" "$W/after_kv.c" -lm || exit 1
mpicc $F -DUSE_MPI -o "$W/cur_mpi" run.c -lm || exit 1
say rev "$REV"
say node "$(hostname)"

# ---- 01 baseline ----
say up_o3_t1 "$(med "$W/up_o3" $M -t 0 -n $N -s 42)"
say up_omp_t1 "$(OMP_NUM_THREADS=1 med "$W/up_omp" $M -t 0 -n $N -s 42)"
say up_omp_t8 "$(OMP_NUM_THREADS=8 med "$W/up_omp" $M -t 0 -n $N -s 42)"
for k in sec_mm sec_cls sec_attn sec_other; do
  say up_$k "$(OMP_NUM_THREADS=8 medkey $k: "$W/up_sec" $M -t 0 -n $N -s 42)"
done
# ---- 02 batching ----
for T in 1 8; do for B in 1 32; do
  say grid_t${T}_b$B "$(POOL_THREADS=$T med "$W/cur" $M -t 0 -n $N -s 42 -b $B)"
done; done
# ---- 03 SIMD ----
say scalar_b16 "$(POOL_THREADS=8 med "$W/scalar" $M -t 0 -n $N -s 42 -b 16)"
say simd_b16 "$(POOL_THREADS=8 med "$W/cur" $M -t 0 -n $N -s 42 -b 16)"
if command -v perf >/dev/null; then
  for v in scalar cur; do
    perf record -q -F 999 -o "$W/$v.data" -- env POOL_THREADS=8 "$W/$v" $M -t 0 -n $N -s 42 -b 16 >/dev/null 2>&1
    perf report -i "$W/$v.data" --no-children --sort=symbol 2>/dev/null \
      | awk -v v=$v '/matmul_kernel/ && !m {gsub("%","",$1); print "perf_"v"_matmul="$1; m=1}
                     /pool_chunk/ && !p {gsub("%","",$1); print "perf_"v"_pool="$1; p=1}'
  done
fi
# ---- 04 dispatch ----
for B in 1 8 16 32; do say wait_b$B "$(POOL_THREADS=8 medkey wait_share: "$W/cur_wait" $M -t 0 -n $N -s 42 -b $B)"; done
for cfg in "8 16" "8 32" "16 32" "32 32"; do set -- $cfg
  say pool_t$1_b$2 "$(POOL_THREADS=$1 med "$W/cur" $M -t 0 -n $N -s 42 -b $2)"
  say omp_t$1_b$2 "$(OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS=$1 POOL_THREADS=$1 med "$W/cur_omp" $M -t 0 -n $N -s 42 -b $2)"
done
# ---- 05 KV layout ----
for n in 16 64 128 256; do say kvbefore_n$n "$(POOL_THREADS=8 med "$W/before_kv" $M -t 0 -n $n -s 42 -b 16)"; done
for n in 64 256; do say kvafter_n$n "$(POOL_THREADS=8 med "$W/after_kv" $M -t 0 -n $n -s 42 -b 16)"; done
# ---- 06 ranks inside one node ----
for cfg in "1 8 32" "2 4 16" "4 2 8" "8 1 4"; do set -- $cfg
  v=$(for r in 1 2 3 4 5; do POOL_THREADS=$2 mpirun --oversubscribe -np $1 --bind-to none "$W/cur_mpi" $M -t 0 -n $N -s 42 -b $3 2>&1 >/dev/null \
      | grep -oE 'aggregate tok/s: [0-9.]*' | tail -1 | awk '{print $NF}'; done | sort -g | awk '{a[NR]=$0} END{printf "%.2f", a[3]}')
  say ranks$1 "$v"
done
# ---- summary profile ----
for k in sec_mm sec_cls sec_attn sec_other; do
  say cur_$k "$(POOL_THREADS=8 medkey $k: "$W/cur_sec" $M -t 0 -n $N -s 42 -b 32)"
done
