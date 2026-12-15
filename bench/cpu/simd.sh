#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p results/cpu/simd
model=${MODEL:-stories15M.bin}
tokens=${TOKENS:-256}
batch=${BATCH:-16}
threads=${THREADS:-4}
reps=${REPS:-7}
out=results/cpu/simd

# Both builds use this tree; disable AVX-512 and auto-vectorization only in
# the control build. Build on the target CPU so -march=native is reproducible.
gcc -Ofast -march=native -mno-avx512f -fno-tree-vectorize -pthread -g -o run_scalar run.c -lm
gcc -Ofast -march=native -pthread -g -o run_simd run.c -lm
{
  echo "host=$(hostname)"
  echo "commit=$(git rev-parse HEAD)"
  echo "cpu=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p')"
  echo "gcc=$(gcc -dumpfullversion) nsys=$(nsys --version)"
  echo "model=$model tokens=$tokens batch=$batch threads=$threads reps=$reps seed=42"
  echo 'scalar_flags=-Ofast -march=native -mno-avx512f -fno-tree-vectorize -pthread -g'
  echo 'simd_flags=-Ofast -march=native -pthread -g'
  echo 'variant,rep,aggregate_tok_s'
  for rep in $(seq 1 "$reps"); do
    for variant in scalar simd; do
      rate=$(POOL_THREADS="$threads" ./run_"$variant" "$model" -t 0 -n "$tokens" -s 42 -b "$batch" 2>&1 | sed -n 's/.*aggregate tok\/s: //p' | tail -1)
      test -n "$rate"
      echo "$variant,$rep,$rate"
    done
  done
} >"$out.csv"
for variant in scalar simd; do
  POOL_THREADS="$threads" nsys profile --trace=none --sample=process-tree \
    --output="$out-$variant" --force-overwrite=true \
    ./run_"$variant" "$model" -t 0 -n "$tokens" -s 42 -b "$batch" \
    >/dev/null 2>"$out-$variant.log"
done
