#!/usr/bin/env bash
# 04: static row split against clock-weighted static ranges and dynamic row
# blocks of 16 / 64 / 256 rows, same binary, runs interleaved; then per-thread busy time and the caller's wait share under each.
# Run from a compute node:  srun --cpus-per-task=8 --time=00:10:00 bash bench/sched.sh
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M=stories110M.bin
N=64
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
F="-Ofast -march=native -pthread"
echo "node=$(hostname) reps=${REPS:-5} jobs_on_node=$(squeue -h -w $(hostname) 2>/dev/null | wc -l)"
gcc $F -o "$W/cur" run.c -lm || exit 1
python3 - "$W" <<'PY'
import pathlib, sys
W = pathlib.Path(sys.argv[1]); src = pathlib.Path("run.c").read_text()
mono = "static double mono(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }\n"
b = '            fprintf(stderr, "achieved tok/s: %f\\n", (pos - 1) / secs);'
assert src.count(b) == 1
# per-thread busy time, matmul and attention apart
a = "static void pool_chunk(const Task* t, int id, int n) {\n"
assert src.count(a) == 1
s = src.replace(a, "static double g_busy[64][2];\n" + mono + "static void pool_chunk_inner(const Task* t, int id, int n);\n"
    + a + "    double t0 = mono();\n    pool_chunk_inner(t, id, n);\n    g_busy[id][t->kind == TASK_MATMUL ? 0 : 1] += mono() - t0;\n}\n"
    + "static void pool_chunk_inner(const Task* t, int id, int n) {\n", 1)
# the caller's wait: from the end of its own share to the last worker done
c0 = "    pool_chunk(&pool.task, 0, n);                       // caller takes chunk 0\n"
c1 = "        if (w < pool.spins) POOL_PAUSE(); else sched_yield();\n    }\n}"
assert s.count(c0) == 1 and s.count(c1) == 1
s = s.replace(c0, "    double tw0 = mono();\n" + c0 + "    double tw1 = mono();\n", 1)
s = s.replace(c1, "        if (w < pool.spins) POOL_PAUSE(); else sched_yield();\n    }\n    g_work_s += tw1 - tw0; g_wait_s += mono() - tw1;\n}", 1)
s = s.replace("static double g_busy[64][2];\n", "static double g_busy[64][2];\nstatic double g_work_s, g_wait_s;\n", 1)
s = s.replace(b, '''            fprintf(stderr, "wait_share: %.2f\\n", 100.0 * g_wait_s / (g_work_s + g_wait_s));
            for (int i = 0; i < pool.nthreads; i++)
                fprintf(stderr, "busy%d: %.4f %.4f\\n", i, g_busy[i][0], g_busy[i][1]);
''' + b, 1)
(W / "cur_thr.c").write_text(s)
PY
gcc $F -o "$W/cur_thr" "$W/cur_thr.c" -lm || exit 1
# name:env pairs, all on one binary
CFG=${CFG:-"static:POOL_SCHED=static weighted:POOL_SCHED=weighted dyn16:POOL_SCHED=dynamic,POOL_BLOCK=16 dyn64:POOL_SCHED=dynamic,POOL_BLOCK=64 dyn256:POOL_SCHED=dynamic,POOL_BLOCK=256"}
REPS=${REPS:-5}
POOL_VERBOSE=1 POOL_SCHED=weighted POOL_THREADS=8 "$W/cur" $M -t 0 -n 2 -s 42 -b 32 2>&1 >/dev/null | awk '/pool weight/ {print "weight_t" $3 "=" $4}' | tr -d ':'
for B in 1 16 32; do
  for r in $(seq $REPS); do
    for c in $CFG; do
      name=${c%%:*}; envs=${c#*:}
      v=$(env ${envs//,/ } POOL_THREADS=8 "$W/cur" $M -t 0 -n $N -s 42 -b $B 2>&1 | grep -oE '(aggregate|achieved) tok/s: [0-9.]*' | tail -1 | awk '{print $NF}')
      echo "$name $B $v" >> "$W/runs"
    done
  done
  for c in $CFG; do
    name=${c%%:*}
    echo "sched_${name}_b$B=$(awk -v s=$name -v b=$B '$1==s && $2==b {print $3}' "$W/runs" | sort -g | awk '{a[NR]=$0} END{printf "%.2f", (a[int((NR+1)/2)]+a[int(NR/2)+1])/2}')"
    echo "sched_${name}_b${B}_iqr=$(awk -v s=$name -v b=$B '$1==s && $2==b {print $3}' "$W/runs" | sort -g | awk '{a[NR]=$0} END{printf "%.2f-%.2f", a[int(NR/4)+1], a[NR-int(NR/4)]}')"
    echo "sched_${name}_b${B}_range=$(awk -v s=$name -v b=$B '$1==s && $2==b {print $3}' "$W/runs" | sort -g | awk 'NR==1{lo=$0} {hi=$0} END{printf "%.2f-%.2f", lo, hi}')"
  done
done
for c in $CFG; do
  name=${c%%:*}; envs=${c#*:}
  env ${envs//,/ } POOL_THREADS=8 "$W/cur_thr" $M -t 0 -n $N -s 42 -b 32 2>&1 >/dev/null \
    | awk -v s=$name '/^wait_share:/ {print "wait_" s "_b32=" $2} /^busy[0-9]+:/ {id=substr($1,5,length($1)-5); printf "busy_%s_b32_t%s_mm=%s busy_%s_b32_t%s_attn=%s\n", s, id, $2, s, id, $3}'
done
