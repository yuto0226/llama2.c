#!/usr/bin/env bash
# Share of decode time spent in attention as the generated length grows, on the
# revision before the KV layout change (ce77ef4), B = 16, 8 threads.
# Run from a compute node:  srun --cpus-per-task=8 --time=00:10:00 bash bench/kvattn.sh
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M=stories110M.bin
REPS=${REPS:-5}
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
echo "node=$(hostname) reps=$REPS"
if git rev-parse --git-dir >/dev/null 2>&1; then git show ce77ef4:run.c > "$W/src.c"; else cp bench/.src/before_kv.c "$W/src.c"; fi
python3 - "$W/src.c" <<'PY'
import sys, pathlib
f = pathlib.Path(sys.argv[1]); s = f.read_text()
head = "float* forward_batch(Transformer* transformer, int* tokens, int pos, int B) {"
assert s.count(head) == 1
s = s.replace(head, """static double sec_attn, sec_all;
static double sec_now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static float* forward_batch_inner(Transformer* transformer, int* tokens, int pos, int B);
float* forward_batch(Transformer* transformer, int* tokens, int pos, int B) {
    double t0 = sec_now(); float* r = forward_batch_inner(transformer, tokens, pos, B); sec_all += sec_now() - t0; return r;
}
static float* forward_batch_inner(Transformer* transformer, int* tokens, int pos, int B) {""", 1)
a = "        pool_dispatch();\n\n        matmul(s->xb2, s->xb, w->wo + l * dim * dim, dim, dim, B);"
assert s.count(a) == 1
s = s.replace(a, "        { double _t = sec_now(); pool_dispatch(); sec_attn += sec_now() - _t; }\n\n        matmul(s->xb2, s->xb, w->wo + l * dim * dim, dim, dim, B);", 1)
for x in ["        matmul_group(s->xb, dim, B, qkv, 3);",
          "        matmul(s->xb2, s->xb, w->wo + l * dim * dim, dim, dim, B);",
          "        matmul_group(s->xb, dim, B, ffn, 2);",
          "        matmul(s->xb, s->hb, w->w2 + l * dim * hidden_dim, hidden_dim, dim, B);"]:
    assert s.count(x) == 1, x
    s = s.replace(x, "        { double _t = sec_now(); " + x.strip() + " sec_mm += sec_now() - _t; }", 1)
x = "    matmul(s->logits, s->x, w->wcls, dim, p->vocab_size, B);"
assert s.count(x) == 1
s = s.replace(x, "    { double _t = sec_now(); " + x.strip() + " sec_cls += sec_now() - _t; }", 1)
s = s.replace("static double sec_attn, sec_all;", "static double sec_attn, sec_all, sec_mm, sec_cls;", 1)
p = '        fprintf(stderr, "achieved tok/s: %f\\n", (pos - 1) / secs);'
assert s.count(p) == 1
s = s.replace(p, p + '\n        fprintf(stderr, "attn_share: %.2f attn_ms_per_step: %.4f step_ms: %.4f mm_ms: %.4f cls_ms: %.4f\\n", 100 * sec_attn / sec_all, 1000 * sec_attn / pos, 1000 * sec_all / pos, 1000 * sec_mm / pos, 1000 * sec_cls / pos);', 1)
f.write_text(s)
PY
gcc -Ofast -march=native -pthread -o "$W/before" "$W/src.c" -lm || exit 1
for r in $(seq $REPS); do
  for n in 16 64 128 256; do
    out=$(POOL_THREADS=8 "$W/before" $M -t 0 -n $n -s 42 -b 16 2>&1 >/dev/null)
    echo "n$n $(echo "$out" | grep -oE 'aggregate tok/s: [0-9.]*' | awk '{print $NF}') $(echo "$out" | grep -oE 'attn_share: [0-9.]+ attn_ms_per_step: [0-9.]+ step_ms: [0-9.]+ mm_ms: [0-9.]+ cls_ms: [0-9.]+' | awk '{print $2, $4, $6, $8, $10}')" >> "$W/runs"
  done
done
for n in 16 64 128 256; do
  awk -v k=n$n '$1==k' "$W/runs" | sort -k3 -g | awk -v n=$n '{a[NR]=$0} END{split(a[int((NR+1)/2)], m, " "); printf "n%d tok_s=%s attn_share=%s attn_ms=%s step_ms=%s mm_ms=%s cls_ms=%s\n", n, m[2], m[3], m[4], m[5], m[6], m[7]}'
done
