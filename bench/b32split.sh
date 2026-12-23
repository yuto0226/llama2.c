#!/usr/bin/env bash
# Time per decode step split into matmul, classifier, attention and the rest,
# on the current run.c, 8 threads, 64 tokens, B = 16 and B = 32.
# Run from a compute node:  srun --cpus-per-task=8 --time=00:05:00 bash bench/b32split.sh
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M=stories110M.bin
REPS=${REPS:-5}
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
echo "node=$(hostname) reps=$REPS md5=$(md5sum run.c | cut -c1-8)"
python3 - run.c "$W/src.c" <<'PY'
import sys, pathlib
s = pathlib.Path(sys.argv[1]).read_text()
head = "float* forward_batch(Transformer* transformer, int* tokens, int pos, int B) {"
assert s.count(head) == 1
s = s.replace(head, """static double sec_mm, sec_cls, sec_attn, sec_all; static long n_steps;
static double sec_now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
#define TIMED(acc, stmt) do { double _t0 = sec_now(); stmt; acc += sec_now() - _t0; } while (0)
static float* forward_batch_inner(Transformer* transformer, int* tokens, int pos, int B);
float* forward_batch(Transformer* transformer, int* tokens, int pos, int B) {
    double t0 = sec_now(); float* r = forward_batch_inner(transformer, tokens, pos, B); sec_all += sec_now() - t0; n_steps++; return r;
}
static float* forward_batch_inner(Transformer* transformer, int* tokens, int pos, int B) {""", 1)
for a, b in [("        matmul_group(s->xb, dim, B, qkv, 3);", "        TIMED(sec_mm, matmul_group(s->xb, dim, B, qkv, 3));"),
             ("        pool_dispatch();\n\n        matmul(s->xb2,", "        TIMED(sec_attn, pool_dispatch());\n\n        matmul(s->xb2,"),
             ("        matmul(s->xb2, s->xb, w->wo + l * dim * stride, dim, dim, B);", "        TIMED(sec_mm, matmul(s->xb2, s->xb, w->wo + l * dim * stride, dim, dim, B));"),
             ("        matmul_group(s->xb, dim, B, ffn, 2);", "        TIMED(sec_mm, matmul_group(s->xb, dim, B, ffn, 2));"),
             ("        matmul(s->xb, s->hb, w->w2 + l * dim * weight_stride(hidden_dim), hidden_dim, dim, B);", "        TIMED(sec_mm, matmul(s->xb, s->hb, w->w2 + l * dim * weight_stride(hidden_dim), hidden_dim, dim, B));"),
             ("    matmul(s->logits, s->x, w->wcls, dim, p->vocab_size, B);", "    TIMED(sec_cls, matmul(s->logits, s->x, w->wcls, dim, p->vocab_size, B));")]:
    assert s.count(a) == 1, a
    s = s.replace(a, b, 1)
p = '            fprintf(stderr, "achieved tok/s: %f\\n", (pos - 1) / secs);'
assert s.count(p) == 1
s = s.replace(p, p + '\n            fprintf(stderr, "split step_ms: %.4f mm_ms: %.4f cls_ms: %.4f attn_ms: %.4f\\n", 1000 * sec_all / n_steps, 1000 * sec_mm / n_steps, 1000 * sec_cls / n_steps, 1000 * sec_attn / n_steps);', 1)
pathlib.Path(sys.argv[2]).write_text(s)
PY
gcc -Ofast -march=native -pthread -o "$W/run" "$W/src.c" -lm || exit 1
for r in $(seq $REPS); do
  for b in 16 32; do
    out=$(POOL_THREADS=8 "$W/run" $M -t 0 -n 64 -s 42 -b $b 2>&1 >/dev/null)
    echo "b$b $(echo "$out" | grep -oE 'aggregate tok/s: [0-9.]*' | awk '{print $NF}') $(echo "$out" | grep -oE 'split step_ms: [0-9.]+ mm_ms: [0-9.]+ cls_ms: [0-9.]+ attn_ms: [0-9.]+' | awk '{print $3, $5, $7, $9}')" | tee -a "$W/runs"
  done
done
# the run with the median step time, all of its parts together
for b in 16 32; do
  awk -v k=b$b '$1==k' "$W/runs" | sort -k3 -g | awk -v b=$b '{a[NR]=$0} END{split(a[int((NR+1)/2)], m, " "); printf "b%d tok_s=%s step_ms=%s mm_ms=%s cls_ms=%s attn_ms=%s other_ms=%.4f\n", b, m[2], m[3], m[4], m[5], m[6], m[3]-m[4]-m[5]-m[6]}'
done
