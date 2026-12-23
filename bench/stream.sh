#!/usr/bin/env bash
# Memory bandwidth ceiling for the bandwidth slide: McCalpin's STREAM 5.10 on
# one compute node, 1 and 8 threads. stream.c is not in git (its licence asks
# that results be reported as STREAM); fetch it into bench/.src first:
#   curl -o bench/.src/stream.c https://www.cs.virginia.edu/stream/FTP/Code/stream.c
# Run from a compute node:  srun --cpus-per-task=8 --mem=4G --time=00:05:00 bash bench/stream.sh
# Prints key=value lines, best rate in GB/s (10^9 bytes)
set -eu
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
# 3 arrays x 80M doubles = 1.92 GB, far beyond any cache
gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=80000000 -DNTIMES=20 bench/.src/stream.c -o "$W/stream"
echo "node=$(hostname)"
for t in 1 8; do
  OMP_NUM_THREADS=$t OMP_PROC_BIND=close OMP_PLACES=cores "$W/stream" \
    | awk -v t="$t" '/^(Copy|Scale|Add|Triad):/ {k=tolower(substr($1,1,length($1)-1)); printf "stream_t%s_%s=%.2f\n", t, k, $2/1000}'
done
