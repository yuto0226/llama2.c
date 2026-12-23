#!/usr/bin/env bash
# Ranks x threads inside one node, B = 32 in total, with every rank on its own
# cores. The pool binds its thread i to the same CPU in every process, so the
# deck's grid (POOL_BIND default, mpirun --bind-to none) stacked all ranks on
# the first cores. Here the pool does not bind and Open MPI gives each rank
# T cores of its own.
# Run from a compute node:  srun --cpus-per-task=8 --time=00:05:00 bash bench/ranks.sh
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH=/opt/nova/openmpi/5.0.10/bin:$PATH
export LD_LIBRARY_PATH=/opt/nova/openmpi/5.0.10/lib:${LD_LIBRARY_PATH:-}
M=stories110M.bin
REPS=${REPS:-5}
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
echo "node=$(hostname) reps=$REPS md5=$(md5sum run.c | cut -c1-8)"
mpicc -Ofast -march=native -pthread -DUSE_MPI -o "$W/run_mpi" run.c -lm || exit 1
for cfg in "1 8 32" "2 4 16" "4 2 8" "8 1 4"; do set -- $cfg
  mpirun --oversubscribe -np $1 --map-by ppr:$1:node:PE=$2 --bind-to core --report-bindings true 2>&1 | sed "s/^/bind r$1: /" | head -8
  v=$(for r in $(seq $REPS); do POOL_BIND=none POOL_THREADS=$2 mpirun --oversubscribe -np $1 --map-by ppr:$1:node:PE=$2 --bind-to core \
        "$W/run_mpi" $M -t 0 -n 64 -s 42 -b $3 2>&1 >/dev/null \
      | grep -oE 'aggregate tok/s: [0-9.]*' | tail -1 | awk '{print $NF}'; done | sort -g | tee "$W/r$1" | awk '{a[NR]=$0} END{printf "%.2f", a[int((NR+1)/2)]}')
  echo "spread_ranks$1=$v ($(tr '\n' ' ' < "$W/r$1"))"
done
