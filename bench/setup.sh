#!/usr/bin/env bash
# Fetch the test models and build the three upstream baselines, out of
# upstream/master:run.c rather than the working tree, which is what changes.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"

for m in stories15M stories110M; do
  [ -f "$m.bin" ] || wget -q -O "$m.bin" \
    "https://huggingface.co/karpathy/tinyllamas/resolve/main/$m.bin"
done

git show upstream/master:run.c > /tmp/run_upstream.c
gcc -O3                            -o run_O3    /tmp/run_upstream.c -lm
gcc -Ofast -march=native           -o run_Ofast /tmp/run_upstream.c -lm
gcc -Ofast -march=native -fopenmp  -o run_omp   /tmp/run_upstream.c -lm

echo "ready: $(ls -1 run_O3 run_Ofast run_omp stories*.bin | tr '\n' ' ')"
